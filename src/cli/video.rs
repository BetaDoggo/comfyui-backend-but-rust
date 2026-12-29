//! FFmpeg input and output for H3. These paths also run in the host test suite.
use anyhow::{bail, Context, Result};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

pub(crate) struct Frames {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

pub(crate) fn read_frames(path: &Path) -> Result<Frames> {
    let out = Command::new("ffmpeg")
        .args(["-hide_banner", "-nostdin", "-xerror", "-i"])
        .arg(path)
        .args(["-map", "0:v:0", "-r", "24", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        .output()
        .context("running ffmpeg")?;
    let log = String::from_utf8_lossy(&out.stderr);
    if !out.status.success() {
        bail!("ffmpeg failed on {}: {}", path.display(), log.trim());
    }
    decoded(&log, out.stdout)
}

fn decoded(log: &str, rgb: Vec<u8>) -> Result<Frames> {
    // Rotation metadata can swap width and height between input and output.
    let (_, output) = log.rsplit_once("Output #0").context("missing ffmpeg output stream")?;
    let (width, height) = output.lines().find(|l| l.contains("Stream #") && l.contains("Video:"))
        .and_then(|line| line.split([' ', ',']).find_map(|word| {
            let (w, h) = word.split_once('x')?;
            Some((w.parse::<usize>().ok()?, h.parse::<usize>().ok()?))
        })).context("missing decoded video dimensions")?;
    let size = width.checked_mul(height).and_then(|n| n.checked_mul(3)).context("video frame size overflow")?;
    if size == 0 || rgb.is_empty() || rgb.len() % size != 0 {
        bail!("missing or incomplete video frame");
    }
    Ok(Frames { width, height, rgb })
}

/// Only remove a file we exclusively created, including on encoder failure.
struct Scratch(PathBuf);

impl Scratch {
    fn write(out: &Path, extension: &str, data: &[u8]) -> Result<Self> {
        for n in 0..100 {
            let path = out.with_extension(format!("{}.{}.{extension}", std::process::id(), n));
            match std::fs::File::create_new(&path) {
                Ok(mut file) => {
                    let scratch = Self(path);
                    let result = file.write_all(data);
                    drop(file);
                    result?;
                    return Ok(scratch);
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.into()),
            }
        }
        bail!("couldn't reserve a temporary file for {}", out.display())
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Encode with ffmpeg, which reads the frames from a pipe and the audio from a WAV next to the output.
pub(crate) fn write_video(out: &Path, rgb: &[u8], w: usize, h: usize, stereo: &[f32]) -> Result<()> {
    if stereo.len() % 2 != 0 {
        bail!("incomplete stereo sample");
    }
    let data = u32::try_from(stereo.len()).ok().and_then(|n| n.checked_mul(2))
        .filter(|n| *n <= u32::MAX - 36).context("audio too large for WAV")?;
    let mut b = Vec::with_capacity(44 + data as usize);
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + data).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&2u16.to_le_bytes());
    b.extend_from_slice(&32000u32.to_le_bytes());
    b.extend_from_slice(&(32000u32 * 4).to_le_bytes());
    b.extend_from_slice(&4u16.to_le_bytes());
    b.extend_from_slice(&16u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&data.to_le_bytes());
    for v in stereo {
        b.extend_from_slice(&((v * 32767.0).round() as i16).to_le_bytes());
    }
    let wav = Scratch::write(out, "wav", &b)?;
    let mut child = Command::new("ffmpeg")
        .args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{w}x{h}"), "-r", "24", "-i", "-", "-i"])
        .arg(&wav.0)
        .args(["-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest"])
        .arg(out)
        .stdin(std::process::Stdio::piped())
        .spawn()
        .context("running ffmpeg")?;
    let written = child.stdin.take().unwrap().write_all(rgb);
    let status = child.wait()?;
    written.context("sending frames to ffmpeg")?;
    if !status.success() {
        bail!("ffmpeg failed");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn use_decoded_dimensions_and_require_whole_frames() {
        let log = "Stream #0:0: Video: mpeg4, 4x2\nOutput #0, rawvideo\n  Stream #0:0: Video: rawvideo, rgb24, 2x4, 24 fps";
        let frames = decoded(log, vec![0; 24]).unwrap();
        assert_eq!((frames.width, frames.height), (2, 4));
        for len in [0, 23, 25] {
            assert!(decoded(log, vec![0; len]).is_err());
        }
        assert!(decoded(&log.replace("2x4", "0x4"), vec![0; 24]).is_err());
    }

    #[test]
    fn scratch_files_never_replace_a_neighbor() -> Result<()> {
        let out = std::env::temp_dir().join("h3-temporary.mp4");
        let first = Scratch::write(&out, "wav", b"keep")?;
        let second = Scratch::write(&out, "wav", b"new")?;
        let path = second.0.clone();
        assert_ne!(first.0, path);
        drop(second);
        assert!(!path.exists());
        assert_eq!(std::fs::read(&first.0)?, b"keep");
        Ok(())
    }

    #[test]
    #[ignore = "requires ffmpeg with libx264, AAC and display_rotation"]
    fn video_roundtrip_preserves_neighbor_and_rotates() -> Result<()> {
        let dir = std::env::temp_dir();
        let original = Scratch::write(&dir.join("h3-roundtrip"), "mp4", &[])?;
        let rotated = Scratch::write(&dir.join("h3-turn"), "mp4", &[])?;
        let path = original.0.with_extension("wav");
        let mut file = std::fs::File::create_new(&path)?;
        let neighbor = Scratch(path);
        file.write_all(b"keep")?;
        drop(file);
        write_video(&original.0, &vec![100; 64 * 32 * 3 * 12], 64, 32, &vec![0.0; 32000])?;
        assert_eq!(std::fs::read(&neighbor.0)?, b"keep");
        assert!(Command::new("ffmpeg").args(["-y", "-v", "error", "-display_rotation", "90", "-i"])
            .arg(&original.0).args(["-c", "copy"]).arg(&rotated.0).status()?.success());
        let frames = read_frames(&rotated.0)?;
        assert_eq!((frames.width, frames.height, frames.rgb.len()), (32, 64, 32 * 64 * 3 * 12));
        Ok(())
    }
}
