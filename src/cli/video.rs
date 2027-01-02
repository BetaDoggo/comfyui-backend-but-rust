//! FFmpeg input and output for the video models. These paths also run in the host test suite.
use anyhow::{bail, Context, Result};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

pub(super) fn parse_windows(value: &str) -> Result<diffusion::h3window::ContextWindows> {
    use diffusion::h3window::{ContextWindows, Fuse};
    let (length, overlap) = value.split_once(',').context("expected LENGTH,OVERLAP in frames")?;
    ContextWindows::from_frames(length.trim().parse()?, overlap.trim().parse()?, Fuse::Pyramid, true)
}

impl super::Args {
    pub(crate) fn out(&self) -> &Path {
        self.out.as_deref().unwrap_or(Path::new("output.png"))
    }

    pub(crate) fn video_out(&self) -> Result<&Path> {
        let path = self.out.as_deref().unwrap_or(Path::new("output.mp4"));
        match path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase().as_str() {
            "" | "png" | "jpg" | "jpeg" | "gif" | "webp" | "bmp" | "webm" => bail!("video needs a container supporting H.264 and AAC, e.g. --out output.mp4"),
            _ => Ok(path),
        }
    }

    pub(crate) fn video_frames(&self) -> Result<usize> {
        let requested = self.frames.unwrap_or(5);
        if requested == 0 {
            bail!("--frames must be positive");
        }
        let frames = diffusion::h3::checked_align_frames(requested).context("--frames exceeds the H3 frame grid")?;
        // The decoded clip must fit a single Vec of RGB floats.
        let bytes = [self.width, self.height, frames, size_of::<[f32; 3]>()].into_iter().try_fold(1usize, usize::checked_mul);
        if bytes.is_none_or(|n| n > isize::MAX as usize) {
            bail!("--frames, --width and --height give a decoded video too large to address");
        }
        Ok(frames)
    }
}

/// Image2pipe gives each frame a small PPM header containing its dimensions
/// after autorotation. Only one 8-bit frame has to be resident at a time.
pub(crate) fn read_frames(
    path: &Path, limit: usize, consume: impl FnMut(usize, usize, &[u8]) -> Result<()> + Send,
) -> Result<()> {
    let command = &mut Command::new("ffmpeg");
    command.args(["-hide_banner", "-nostdin", "-xerror", "-i"]).arg(path)
        .args(["-map", "0:v:0", "-r", "24", "-frames:v", &limit.to_string(), "-f", "image2pipe", "-c:v", "ppm", "-pix_fmt", "rgb24", "pipe:1"]);
    let result = super::media_process::run_with_reader(command, None::<fn(std::process::ChildStdin) -> std::io::Result<()>>, || false, |pipe| {
        read_ppm(std::io::BufReader::new(pipe), consume).map_err(std::io::Error::other)?;
        Ok(Vec::new())
    }).with_context(|| format!("decoding {}", path.display()))?;
    if !result.status.success() {
        bail!("ffmpeg failed on {}: {}", path.display(), String::from_utf8_lossy(&result.stderr).trim());
    }
    Ok(())
}

fn read_ppm(mut input: impl std::io::BufRead, mut consume: impl FnMut(usize, usize, &[u8]) -> Result<()>) -> Result<()> {
    let mut rgb = Vec::new();
    let mut line = String::new();
    let mut count = 0;
    loop {
        line.clear();
        if input.read_line(&mut line)? == 0 {
            break;
        }
        anyhow::ensure!(line.trim() == "P6", "invalid RGB frame header");
        line.clear();
        input.read_line(&mut line)?;
        let (w, h) = line.trim().split_once(' ').context("missing frame dimensions")?;
        let (w, h) = (w.parse::<usize>()?, h.parse::<usize>()?);
        let bytes = w.checked_mul(h).and_then(|v| v.checked_mul(3)).context("frame size overflow")?;
        anyhow::ensure!(bytes > 0 && bytes <= 512 << 20, "invalid or oversized RGB frame");
        line.clear();
        input.read_line(&mut line)?;
        anyhow::ensure!(line.trim() == "255", "expected 8-bit RGB");
        rgb.resize(bytes, 0);
        input.read_exact(&mut rgb)?;
        consume(w, h, &rgb)?;
        count += 1;
    }
    anyhow::ensure!(count != 0, "no decoded frames");
    Ok(())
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

/// Borrow decoded H3 pixels in [channel, frame, height, width] order.
pub(crate) struct PlanarFrames<'a> {
    data: &'a [f32],
    width: usize,
    height: usize,
}

impl<'a> PlanarFrames<'a> {
    pub fn new(data: &'a [f32], frames: usize, width: usize, height: usize) -> Result<Self> {
        let size = [frames, width, height, 3].into_iter().try_fold(1usize, usize::checked_mul)
            .context("decoded video size overflow")?;
        if size == 0 || data.len() != size {
            bail!("expected {frames} decoded RGB frames of {width}x{height}, got {} values", data.len());
        }
        Ok(Self { data, width, height })
    }

    fn pixels(&self) -> impl Iterator<Item = [f32; 3]> + '_ {
        let n = self.data.len() / 3;
        let (r, gb) = self.data.split_at(n);
        let (g, b) = gb.split_at(n);
        r.iter().zip(g).zip(b).map(|((&r, &g), &b)| [r, g, b])
    }

    /// Only the requested dump needs a second floating-point copy.
    pub fn dump_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(std::mem::size_of_val(self.data));
        for v in self.pixels().flatten() {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    /// Reuse one RGB24 frame as FFmpeg consumes the clip.
    pub fn write_rgb(&self, mut writer: impl Write) -> std::io::Result<()> {
        let bytes = self.width * self.height * 3;
        let mut frame = Vec::with_capacity(bytes);
        for pixel in self.pixels() {
            frame.extend(pixel.map(|v| (v * 255.0).round() as u8));
            if frame.len() == bytes {
                writer.write_all(&frame)?;
                frame.clear();
            }
        }
        Ok(())
    }
}

/// Encode with ffmpeg, which reads the frames `write` gives as RGB24 from a pipe and the audio from a WAV next to the
/// output.
pub(crate) fn write_video(out: &Path, (w, h): (usize, usize), fps: f64, write: impl FnOnce(std::process::ChildStdin) -> std::io::Result<()> + Send,
    stereo: &[f32], rate: u32) -> Result<()> {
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
    b.extend_from_slice(&rate.to_le_bytes());
    b.extend_from_slice(&(rate * 4).to_le_bytes());
    b.extend_from_slice(&4u16.to_le_bytes());
    b.extend_from_slice(&16u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&data.to_le_bytes());
    for v in stereo {
        b.extend_from_slice(&((v * 32767.0).round() as i16).to_le_bytes());
    }
    let wav = Scratch::write(out, "wav", &b)?;
    let mut command = Command::new("ffmpeg");
    command
        .args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{w}x{h}"), "-r", &fps.to_string(), "-i", "-", "-i"])
        .arg(&wav.0)
        .args(["-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest"])
        .arg(out);
    let result = super::media_process::run(&mut command, Some(write), || false)
        .context("running ffmpeg")?;
    if !result.status.success() {
        bail!("ffmpeg failed: {}", String::from_utf8_lossy(&result.stderr).trim());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoded_frames_interleave_in_time_order_and_only_rgb8_clips() -> Result<()> {
        let pixels = [1.2, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 0.5, -0.1, 0.0, 0.0, 1.0];
        let clip = PlanarFrames::new(&pixels, 2, 2, 1)?;
        let mut rgb = Vec::new();
        clip.write_rgb(&mut rgb)?;
        assert_eq!(rgb, [255, 0, 0, 0, 255, 0, 128, 0, 0, 0, 128, 255]);
        let values: Vec<_> = clip.dump_bytes().chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap())).collect();
        assert_eq!(values, [1.2, 0.0, -0.1, 0.0, 1.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 1.0]);
        assert!(PlanarFrames::new(&pixels, 3, 2, 1).is_err());
        assert!(PlanarFrames::new(&pixels, usize::MAX, 2, 1).is_err());
        assert!(PlanarFrames::new(&[], 0, 2, 1).is_err());
        assert!(clip.write_rgb(&mut [0; 7][..]).is_err());
        Ok(())
    }

    #[test]
    fn use_decoded_dimensions_and_require_whole_frames() {
        let valid = b"P6\n2 1\n255\nabcdef";
        for len in 0..valid.len() {
            assert!(read_ppm(&valid[..len], |_, _, _| Ok(())).is_err());
        }
        let mut count = 0;
        read_ppm(valid.repeat(2).as_slice(), |w, h, rgb| {
            assert_eq!((w, h, rgb), (2, 1, &b"abcdef"[..]));
            count += 1;
            Ok(())
        }).unwrap();
        assert_eq!(count, 2);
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
        let pixels = vec![0.4; 64 * 32 * 3 * 12];
        let clip = PlanarFrames::new(&pixels, 12, 64, 32)?;
        write_video(&original.0, (64, 32), 24.0, |pipe| clip.write_rgb(pipe), &vec![0.0; 32000], 32000)?;
        assert_eq!(std::fs::read(&neighbor.0)?, b"keep");
        assert!(Command::new("ffmpeg").args(["-y", "-v", "error", "-display_rotation", "90", "-i"])
            .arg(&original.0).args(["-c", "copy"]).arg(&rotated.0).status()?.success());
        for limit in [5, 24] {
            let mut count = 0;
            read_frames(&rotated.0, limit, |w, h, rgb| {
                assert_eq!((w, h, rgb.len()), (32, 64, 32 * 64 * 3));
                count += 1;
                Ok(())
            })?;
            assert_eq!(count, limit.min(12));
        }
        Ok(())
    }
}
