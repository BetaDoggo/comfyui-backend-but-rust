//! MiniMax H3 frame grid and latent geometry shared by inference and context windows.

pub(crate) const VCH: usize = 24;
pub(crate) const ACH: usize = 32;
pub(crate) const FRAME_PER_TOKEN: [usize; 5] = [1, 4, 4, 4, 4];

/// Snap a requested length to the model's grid without wrapping at the end of the integer range.
pub fn checked_align_frames(length: usize) -> Option<usize> {
    let steps = length.saturating_sub(5).div_ceil(17);
    steps.checked_mul(17)?.checked_add(5)
}

/// Frames of a clip: the model's 17k + 5 grid, at or above `length`.
/// Use [`checked_align_frames`] for an unvalidated frame count.
pub fn align_frames(length: usize) -> usize {
    checked_align_frames(length).expect("H3 frame count exceeds usize")
}

pub fn video_latent_t(frames: usize) -> usize {
    if frames <= 5 { 2 } else { (frames - 5) / 17 * 5 + 2 }
}

pub fn audio_latent_t(frames: usize) -> usize {
    (frames as f64 / 24.0 * 40.0).round_ties_even() as usize
}

/// The shape of one generation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    /// latent frames, height and width
    pub t: usize,
    pub h: usize,
    pub w: usize,
    pub audio_t: usize,
}

impl Shape {
    pub fn new(width: usize, height: usize, frames: usize) -> Self {
        Shape { t: video_latent_t(frames), h: height / 16, w: width / 16, audio_t: audio_latent_t(frames) }
    }

    /// One image for MiniMax-H3-Image: a single latent frame and no audio.
    pub fn image(width: usize, height: usize) -> Self {
        Shape { t: 1, h: height / 16, w: width / 16, audio_t: 0 }
    }

    /// ComfyUI stores the video and audio streams as separate tensors.
    pub fn check_noise(&self, video: &[usize], audio: Option<&[usize]>) -> anyhow::Result<()> {
        let expected = [1, VCH, self.t, self.h, self.w];
        let still = self.audio_t == 0 && self.t == 1 && video == [1, VCH, self.h, self.w];
        anyhow::ensure!(video == expected || still, "invalid --ref-noise video dimensions {video:?}, expected {expected:?}");
        let sound = [1, ACH, 2, self.audio_t];
        anyhow::ensure!(audio == (self.audio_t != 0).then_some(sound.as_slice()), "invalid --ref-noise audio dimensions {audio:?}, expected {sound:?}");
        Ok(())
    }

    pub fn video_len(&self) -> usize {
        VCH * self.t * self.h * self.w
    }

    pub fn audio_len(&self) -> usize {
        ACH * 2 * self.audio_t
    }

    pub(super) fn video_rows(&self) -> usize {
        self.t * self.h.div_ceil(2) * self.w.div_ceil(2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noise_streams_must_match_their_own_axes() {
        let sh = Shape::new(512, 256, 5);
        let video = [1, 24, 2, 16, 32];
        let audio = [1, 32, 2, 8];
        sh.check_noise(&video, Some(&audio)).unwrap();
        assert!(sh.check_noise(&[1, 24, 2, 32, 16], Some(&audio)).is_err());
        assert!(sh.check_noise(&video, Some(&[1, 32, 2, 7])).is_err());
        Shape::image(512, 256).check_noise(&[1, 24, 16, 32], None).unwrap();
    }

    #[test]
    fn frames_snap_to_the_grid() {
        assert_eq!((align_frames(1), align_frames(5), align_frames(12), align_frames(124)), (5, 5, 22, 124));
        let sh = Shape::new(512, 512, 5);
        assert_eq!((sh.t, sh.h, sh.w, sh.audio_t), (2, 32, 32, 8));
        assert_eq!(video_latent_t(124), 37);
    }

    #[test]
    fn rounding_never_wraps_to_a_short_clip() {
        let last = (usize::MAX - 5) / 17 * 17 + 5;
        assert_eq!(checked_align_frames(last), Some(last));
        assert_eq!(checked_align_frames(last + 1), None);
        assert_eq!(checked_align_frames(usize::MAX), None);
    }
}
