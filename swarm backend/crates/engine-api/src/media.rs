//! Concrete pixel and audio buffers. These are the only tensors the server
//! itself reads or writes (to decode SwarmUI's base64 inputs and to encode
//! outputs), so they use ComfyUI's layouts.

#[path = "../../../../src/audio_resample.rs"]
mod audio_resample;

use std::borrow::Cow;
use std::fmt;
use std::sync::Arc;

/// Pixel storage. ComfyUI always uses `f32`, but a 5 second 960x960 MiniMax H3
/// clip is ~1.4 GB as `f32`, so engines may hand back `U8` frames instead.
#[derive(Clone)]
pub enum PixelData {
    /// `0.0..=1.0`
    F32(Arc<Vec<f32>>),
    /// `0..=255`
    U8(Arc<Vec<u8>>),
}

impl PixelData {
    pub fn len(&self) -> usize {
        match self {
            PixelData::F32(v) => v.len(),
            PixelData::U8(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A batch of images (or video frames): ComfyUI `IMAGE`, layout `[B, H, W, C]`.
/// `C == 3` (RGB) for almost everything; `C == 4` (RGBA, straight alpha, 1.0 = opaque)
/// for alpha-capable VAEs such as Qwen Image 2.1's.
#[derive(Clone)]
pub struct ImageBatch {
    pub count: u32,
    pub height: u32,
    pub width: u32,
    pub channels: u32,
    pub data: PixelData,
}

// Video batches can contain more than u32::MAX channel values on 64-bit machines.
fn image_len(count: u32, height: u32, width: u32, channels: u32) -> usize {
    [count, height, width, channels].into_iter().try_fold(1usize, |n, d| n.checked_mul(d as usize))
        .expect("image batch dimensions overflow")
}

impl ImageBatch {
    pub fn from_f32(count: u32, height: u32, width: u32, channels: u32, data: Vec<f32>) -> Self {
        assert_eq!(data.len(), image_len(count, height, width, channels), "ImageBatch data length mismatch");
        Self { count, height, width, channels, data: PixelData::F32(Arc::new(data)) }
    }

    pub fn from_u8(count: u32, height: u32, width: u32, channels: u32, data: Vec<u8>) -> Self {
        assert_eq!(data.len(), image_len(count, height, width, channels), "ImageBatch data length mismatch");
        Self { count, height, width, channels, data: PixelData::U8(Arc::new(data)) }
    }

    pub fn frame_len(&self) -> usize {
        image_len(1, self.height, self.width, self.channels)
    }

    fn range(&self, index: u32) -> std::ops::Range<usize> {
        let len = self.frame_len();
        let start = index as usize * len;
        start..start + len
    }

    /// One frame as `f32` (borrowed when stored as `f32`).
    pub fn frame_f32(&self, index: u32) -> Cow<'_, [f32]> {
        match &self.data {
            PixelData::F32(v) => Cow::Borrowed(&v[self.range(index)]),
            PixelData::U8(v) => Cow::Owned(v[self.range(index)].iter().map(|&b| b as f32 / 255.0).collect()),
        }
    }

    pub fn has_alpha(&self) -> bool {
        self.channels == 4
    }

    /// One frame as 8-bit, all channels (borrowed when stored as `u8`).
    pub fn frame_u8(&self, index: u32) -> Cow<'_, [u8]> {
        match &self.data {
            PixelData::U8(v) => Cow::Borrowed(&v[self.range(index)]),
            PixelData::F32(v) => Cow::Owned(v[self.range(index)].iter().map(|&f| (f.clamp(0.0, 1.0) * 255.0).round() as u8).collect()),
        }
    }

    /// One frame as 16-bit, all channels (for `bit_depth = "16bit"`).
    pub fn frame_u16(&self, index: u32) -> Vec<u16> {
        self.frame_f32(index).iter().map(|&v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16).collect()
    }

    /// All frames as one contiguous 8-bit buffer, all channels.
    pub fn all_u8(&self) -> Cow<'_, [u8]> {
        match &self.data {
            PixelData::U8(v) => Cow::Borrowed(&v[..]),
            PixelData::F32(v) => Cow::Owned(v.iter().map(|&f| (f.clamp(0.0, 1.0) * 255.0).round() as u8).collect()),
        }
    }

    /// Selects `length` frames starting at `start` (ComfyUI `ImageFromBatch`, clamped the same way).
    pub fn slice(&self, start: u32, length: u32) -> Self {
        if self.count == 0 || (start == 0 && length >= self.count) {
            return self.clone();
        }
        let start = start.min(self.count - 1);
        let length = length.min(self.count - start).max(1);
        let len = self.frame_len();
        let r = start as usize * len..(start + length) as usize * len;
        let data = match &self.data {
            PixelData::F32(v) => PixelData::F32(Arc::new(v[r].to_vec())),
            PixelData::U8(v) => PixelData::U8(Arc::new(v[r].to_vec())),
        };
        Self { count: length, height: self.height, width: self.width, channels: self.channels, data }
    }

    /// Drops the alpha channel (ComfyUI `SplitImageWithAlpha`'s image output). Clones if already RGB.
    pub fn to_rgb(&self) -> Self {
        self.map_channels(3, |px, out| out.extend_from_slice(&px[..3]))
    }

    /// Adds an opaque alpha channel (what ComfyUI's `ImageBatch` pads with). Clones if already RGBA.
    pub fn to_rgba(&self) -> Self {
        self.map_channels(4, |px, out| {
            out.extend_from_slice(px);
            out.push(1.0);
        })
    }

    /// The alpha channel per pixel, `[B, H, W]` (all 1.0 for RGB).
    pub fn alpha(&self) -> Vec<f32> {
        let c = self.channels as usize;
        let mut out = Vec::with_capacity(image_len(self.count, self.height, self.width, 1));
        for i in 0..self.count {
            let f = self.frame_f32(i);
            if c == 4 {
                out.extend(f.chunks_exact(4).map(|p| p[3]));
            } else {
                out.extend(std::iter::repeat(1.0).take(f.len() / c));
            }
        }
        out
    }

    fn map_channels(&self, to: u32, f: impl Fn(&[f32], &mut Vec<f32>)) -> Self {
        if self.channels == to {
            return self.clone();
        }
        let c = self.channels as usize;
        let mut out = Vec::with_capacity(image_len(self.count, self.height, self.width, to));
        for i in 0..self.count {
            for px in self.frame_f32(i).chunks_exact(c) {
                f(px, &mut out);
            }
        }
        Self::from_f32(self.count, self.height, self.width, to, out)
    }

    /// A new batch made of the given frames, in order (repeats allowed). Used for boomerang /
    /// trim. Panics on an out-of-range index or an empty list.
    pub fn frames(&self, indices: &[u32]) -> Self {
        assert!(!indices.is_empty(), "an image batch needs at least one frame");
        let len = self.frame_len();
        let data = match &self.data {
            PixelData::U8(v) => PixelData::U8(Arc::new(indices.iter().flat_map(|&i| &v[i as usize * len..(i as usize + 1) * len]).copied().collect())),
            PixelData::F32(v) => PixelData::F32(Arc::new(indices.iter().flat_map(|&i| &v[i as usize * len..(i as usize + 1) * len]).copied().collect())),
        };
        Self { count: u32::try_from(indices.len()).expect("too many frames"), height: self.height, width: self.width, channels: self.channels, data }
    }

    /// Concatenates two batches of identical frame size. (ComfyUI's `ImageBatch` node resizes
    /// the second input first; the server does that before calling this.)
    pub fn concat(&self, other: &ImageBatch) -> Self {
        assert_eq!((self.width, self.height, self.channels), (other.width, other.height, other.channels));
        let data = match (&self.data, &other.data) {
            (PixelData::U8(a), PixelData::U8(b)) => PixelData::U8(Arc::new([a.as_slice(), b.as_slice()].concat())),
            _ => {
                let mut v = Vec::with_capacity(self.data.len() + other.data.len());
                for i in 0..self.count {
                    v.extend_from_slice(&self.frame_f32(i));
                }
                for i in 0..other.count {
                    v.extend_from_slice(&other.frame_f32(i));
                }
                PixelData::F32(Arc::new(v))
            }
        };
        Self { count: self.count.checked_add(other.count).expect("too many frames"), height: self.height, width: self.width, channels: self.channels, data }
    }
}

/// ComfyUI `MASK`, layout `[B, H, W]`, `f32` in `0.0..=1.0`.
#[derive(Clone)]
pub struct Mask {
    pub count: u32,
    pub height: u32,
    pub width: u32,
    pub data: Arc<Vec<f32>>,
}

/// ComfyUI `AUDIO`: `{"waveform": [B, C, N], "sample_rate": int}`. Stored planar,
/// one `Vec<f32>` per channel (`-1.0..=1.0`), batch size 1.
#[derive(Clone)]
pub struct AudioData {
    pub sample_rate: u32,
    pub channels: Vec<Arc<Vec<f32>>>,
}

impl AudioData {
    pub fn num_samples(&self) -> usize {
        self.channels.first().map(|c| c.len()).unwrap_or(0)
    }

    pub fn duration_seconds(&self) -> f64 {
        if self.sample_rate == 0 {
            return 0.0;
        }
        self.num_samples() as f64 / self.sample_rate as f64
    }

    /// Mono is duplicated into two channels (as ComfyUI's `AudioConcat` does); anything else is unchanged.
    pub fn to_stereo(&self) -> Self {
        match self.channels.as_slice() {
            [mono] => Self { sample_rate: self.sample_rate, channels: vec![mono.clone(), mono.clone()] },
            _ => self.clone(),
        }
    }

    /// Samples per channel after resampling, without allocating the result.
    pub fn resampled_len(&self, rate: u32) -> usize {
        audio_resample::output_len(self.num_samples(), self.sample_rate, rate)
    }

    /// Windowed-sinc resampling, shared with H3 reference audio.
    pub fn resampled(&self, rate: u32) -> Self {
        if rate == self.sample_rate || self.sample_rate == 0 {
            return self.clone();
        }
        let channels = self.channels.iter()
            .map(|c| Arc::new(audio_resample::resample(c, self.sample_rate, rate)))
            .collect();
        Self { sample_rate: rate, channels }
    }

    /// ComfyUI `AudioConcat`: `self` then `other`. Mono inputs become stereo and the
    /// lower sample rate is resampled up to the higher one.
    pub fn concat(&self, other: &AudioData) -> Self {
        let rate = self.sample_rate.max(other.sample_rate);
        let (a, b) = (self.resampled(rate).to_stereo(), other.resampled(rate).to_stereo());
        assert_eq!(a.channels.len(), b.channels.len(), "can't join audio with different channel counts");
        let channels = a.channels.iter().zip(&b.channels).map(|(x, y)| Arc::new([x.as_slice(), y.as_slice()].concat())).collect();
        Self { sample_rate: rate, channels }
    }

    /// `SwarmEnsureAudio`: prepends silence so the clip lasts at least `seconds`.
    pub fn pad_start_to(&self, seconds: f64) -> Self {
        let target = (seconds * self.sample_rate as f64) as usize;
        if target <= self.num_samples() {
            return self.clone();
        }
        let missing = target - self.num_samples();
        let channels = self.channels.iter().map(|c| {
            let mut samples = Vec::with_capacity(target);
            samples.resize(missing, 0.0);
            samples.extend_from_slice(c);
            Arc::new(samples)
        }).collect();
        Self { sample_rate: self.sample_rate, channels }
    }
}

/// ComfyUI `VIDEO` (as produced by `SwarmLoadVideoB64` / consumed by `GetVideoComponents`).
#[derive(Clone, Debug)]
pub struct VideoClip {
    pub frames: ImageBatch,
    pub fps: f64,
    pub audio: Option<AudioData>,
}

// Summaries only: these hold megabytes of samples, and requests get logged with `{:?}`.

impl fmt::Debug for PixelData {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PixelData::F32(v) => write!(f, "F32[{}]", v.len()),
            PixelData::U8(v) => write!(f, "U8[{}]", v.len()),
        }
    }
}

impl fmt::Debug for ImageBatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ImageBatch({}x{}x{}, {} frame(s), {:?})", self.width, self.height, self.channels, self.count, self.data)
    }
}

impl fmt::Debug for Mask {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Mask({}x{}, {} frame(s))", self.width, self.height, self.count)
    }
}

impl fmt::Debug for AudioData {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "AudioData({} Hz, {} ch, {:.2}s)", self.sample_rate, self.channels.len(), self.duration_seconds())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alpha_helpers() {
        let rgb = ImageBatch::from_u8(1, 1, 2, 3, vec![255, 0, 0, 0, 255, 0]);
        let rgba = rgb.to_rgba();
        assert!(rgba.has_alpha());
        assert_eq!(rgba.alpha(), vec![1.0, 1.0]);
        assert_eq!(rgba.to_rgb().frame_u8(0).as_ref(), rgb.frame_u8(0).as_ref());
        let half = ImageBatch::from_f32(1, 1, 1, 4, vec![0.2, 0.4, 0.6, 0.5]);
        assert_eq!(half.alpha(), vec![0.5]);
        assert_eq!(half.to_rgb().frame_f32(0).as_ref(), &[0.2, 0.4, 0.6]);
    }

    #[test]
    fn full_and_empty_slices_share_their_storage() {
        for count in [0, 2] {
            let b = ImageBatch::from_u8(count, 1, 1, 3, vec![1; count as usize * 3]);
            let entire = b.slice(0, u32::MAX);
            assert_eq!(entire.count, count);
            let (PixelData::U8(a), PixelData::U8(b)) = (&b.data, &entire.data) else { panic!() };
            assert!(Arc::ptr_eq(a, b));
        }
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn long_video_lengths_do_not_wrap_at_four_gib() {
        assert_eq!(image_len(512, 2048, 2048, 3), 6_442_450_944);
    }

    #[test]
    fn frame_selection() {
        let b = ImageBatch::from_u8(3, 1, 1, 1, vec![10, 20, 30]);
        let boomerang = b.frames(&[0, 1, 2, 2, 1, 0]);
        assert_eq!(boomerang.count, 6);
        assert_eq!(boomerang.all_u8().as_ref(), &[10, 20, 30, 30, 20, 10]);
    }

    #[test]
    fn audio_join_resamples_before_duplicating_mono() {
        let mono = AudioData { sample_rate: 16000, channels: vec![Arc::new(vec![0., 1., -0.5, 0.25])] };
        let last = AudioData { sample_rate: 32000, channels: vec![Arc::new(vec![0.75])] };
        let joined = mono.concat(&last);
        assert_eq!(joined.num_samples(), 9);
        assert_eq!(joined.channels[0], joined.channels[1]);
        assert!((joined.channels[0][1] - 0.73684174).abs() < 1e-6);
        assert_eq!(joined.channels[0][8], 0.75);
    }

    #[test]
    fn audio_helpers() {
        let mono = AudioData { sample_rate: 8000, channels: vec![Arc::new(vec![0.5; 8000])] };
        let stereo = AudioData { sample_rate: 16000, channels: vec![Arc::new(vec![0.1; 4000]), Arc::new(vec![0.2; 4000])] };
        let joined = mono.concat(&stereo);
        assert_eq!(joined.sample_rate, 16000);
        assert_eq!(joined.channels.len(), 2);
        assert!((joined.duration_seconds() - 1.25).abs() < 1e-9);
        assert_eq!(joined.channels[1][16000 + 10], 0.2);
        let padded = stereo.pad_start_to(0.5);
        assert_eq!(padded.num_samples(), 8000);
        assert_eq!((padded.channels[0][0], padded.channels[0][7999]), (0.0, 0.1));
        assert_eq!(stereo.pad_start_to(0.1).num_samples(), 4000);
    }
}
