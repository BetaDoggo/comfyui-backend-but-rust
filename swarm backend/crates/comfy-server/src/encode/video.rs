use std::io::Write;
use std::path::Path;

use anyhow::{bail, Context, Result};
use swarm_engine_api::{AudioData, ImageBatch, VideoClip};

use super::audio::{decode_wav, wav_file};
use super::ffmpeg::{path_str, run_ffmpeg, TempFiles};
use super::images::gif_animated;

/// Borrow byte frames when the input matches the pipe format. Conversion
/// needs at most one frame of scratch space regardless of clip length.
pub(super) fn write_frames(out: &mut impl Write, frames: &ImageBatch, preserve_alpha: bool) -> std::io::Result<()> {
    let mut rgb = Vec::new();
    for i in 0..frames.count {
        let bytes = frames.frame_u8(i);
        match frames.channels {
            3 => out.write_all(&bytes)?,
            4 if preserve_alpha => out.write_all(&bytes)?,
            4 => {
                rgb.clear();
                rgb.extend(bytes.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]));
                out.write_all(&rgb)?;
            }
            _ => return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "video needs RGB or RGBA frames")),
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub struct AnimationOptions<'a> {
    pub format: &'a str,
    pub fps: f64,
    pub lossless: bool,
    pub quality: u8,
    pub method: &'a str,
}

impl AnimationOptions<'_> {
    fn compression_level(&self) -> &'static str {
        match self.method {
            "fastest" => "0",
            "slowest" => "6",
            _ => "4",
        }
    }

    pub fn validate(&self, has_audio: bool) -> Result<(), swarm_engine_api::EngineError> {
        use swarm_engine_api::EngineError::{InvalidInput, Unsupported};
        if !self.fps.is_finite() || self.fps <= 0.0 || self.quality > 100 {
            return Err(InvalidInput("animation needs a positive frame rate and quality between 0 and 100".into()));
        }
        if !matches!(self.format, "webp" | "gif" | "gif-hd" | "h264-mp4" | "h265-mp4" | "webm" | "prores") {
            return Err(Unsupported(format!("video format '{}'", self.format)));
        }
        if !matches!(self.method, "default" | "fastest" | "slowest") {
            return Err(Unsupported(format!("animation method '{}'", self.method)));
        }
        if has_audio && matches!(self.format, "webp" | "gif" | "gif-hd") {
            return Err(Unsupported(format!("{} cannot carry audio", self.format)));
        }
        // These are the fixed WebP fields sent for other codecs by the node and SwarmUI respectively.
        if self.format != "webp" && !matches!((self.lossless, self.quality, self.method), (true, 80, "default") | (false, 95, "default")) {
            return Err(Unsupported("custom lossless, quality and method settings require WebP".into()));
        }
        Ok(())
    }
}

/// Encodes frames (+ optional audio) like `SwarmSaveAnimationWS`. Returns `(format code, bytes)`.
/// Formats: `webp`, `gif`, `gif-hd`, `h264-mp4`, `h265-mp4`, `webm`, `prores`.
pub fn encode_video(ffmpeg: &str, temp_dir: &Path, frames: &ImageBatch, options: AnimationOptions<'_>, audio: Option<&AudioData>) -> Result<(u32, Vec<u8>)> {
    options.validate(audio.is_some())?;
    super::images::check_frame(frames, 0)?;
    let AnimationOptions { fps, format, lossless, quality, .. } = options;
    let quality = quality.to_string();
    if format == "gif" {
        return Ok((4, gif_animated(frames, fps)?));
    }
    let (ext, code, mut video_args, audio_args): (&str, u32, Vec<&str>, Vec<&str>) = match format {
        "h264-mp4" => ("mp4", 5, vec!["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19"], vec!["-c:a", "aac"]),
        "h265-mp4" => ("mp4", 5, vec!["-c:v", "libx265", "-pix_fmt", "yuv420p"], vec!["-c:a", "aac"]),
        "webm" => ("webm", 6, vec!["-pix_fmt", "yuv420p", "-crf", "23"], vec!["-c:a", "libvorbis"]),
        "prores" => ("mov", 7, vec!["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le"], vec!["-c:a", "pcm_s16le"]),
        "gif-hd" => ("gif", 4, vec!["-filter_complex", "split=2 [a][b]; [a] palettegen [pal]; [b] [pal] paletteuse"], vec![]),
        "webp" => {
            // Avoid a lossy chroma conversion on the way into the lossless encoder.
            let mut args = vec!["-c:v", "libwebp_anim", "-loop", "0", "-quality", &quality,
                "-lossless", if lossless { "1" } else { "0" }, "-compression_level", options.compression_level()];
            if lossless {
                args.extend(["-pix_fmt", "bgra"]);
            }
            ("webp", 3, args, vec![])
        }
        other => bail!("unknown video format '{other}'"),
    };
    let tmp = TempFiles::new(temp_dir);
    let out = tmp.path(&format!("out.{ext}"));
    let size = format!("{}x{}", frames.width, frames.height);
    let fps_s = format!("{fps}");
    let preserve_alpha = format == "webp" && frames.has_alpha();
    let pixel_format = if preserve_alpha { "rgba" } else { "rgb24" };
    let mut args: Vec<&str> = vec!["-v", "error", "-f", "rawvideo", "-pix_fmt", pixel_format, "-s", &size, "-r", &fps_s, "-i", "-", "-y"];
    let audio_path;
    if let (Some(a), false) = (audio, audio_args.is_empty()) {
        // Trim/pad to the video's duration, as the Swarm node does.
        let target = (frames.count as f64 / fps * a.sample_rate as f64) as usize;
        audio_path = tmp.path("audio.wav");
        wav_file(&audio_path, a, target)?;
        args.extend_from_slice(&["-i", path_str(&audio_path)?]);
        video_args.extend_from_slice(&audio_args);
    }
    args.extend_from_slice(&video_args);
    args.push(path_str(&out)?);
    run_ffmpeg(ffmpeg, &args, Some((frames, preserve_alpha)))?;
    Ok((code, std::fs::read(&out)?))
}

/// Decodes a video file (any container ffmpeg reads) into RGB frames, fps and audio.
pub fn decode_video(ffmpeg: &str, temp_dir: &Path, bytes: &[u8]) -> Result<VideoClip> {
    let tmp = TempFiles::new(temp_dir);
    let input = tmp.path("in.bin");
    std::fs::write(&input, bytes)?;
    let (raw, stderr) = run_ffmpeg(ffmpeg, &["-hide_banner", "-xerror", "-i", path_str(&input)?, "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"], None)?;
    // Autorotation happens before rawvideo output, so the input dimensions can be reversed.
    let (streams, output) = stderr.rsplit_once("Output #0").context("missing ffmpeg output stream")?;
    let (width, height, fps) = parse_video_stream_info(output).context("couldn't read decoded video geometry")?;
    let frame_len = (width as usize).checked_mul(height as usize).and_then(|n| n.checked_mul(3)).context("video frame size overflow")?;
    if frame_len == 0 || raw.is_empty() || raw.len() % frame_len != 0 {
        bail!("missing or incomplete video frame");
    }
    let count = u32::try_from(raw.len() / frame_len)?;
    let frames = ImageBatch::from_u8(count, height, width, 3, raw);
    let audio = if streams.lines().any(|l| l.trim_start().starts_with("Stream #") && l.contains("Audio:")) {
        let path = tmp.path("audio.wav");
        run_ffmpeg(ffmpeg, &["-v", "error", "-xerror", "-y", "-i", path_str(&input)?, "-map", "0:a:0", "-acodec", "pcm_f32le", path_str(&path)?], None)?;
        Some(decode_wav(&std::fs::read(&path)?)?)
    } else {
        None
    };
    Ok(VideoClip { frames, fps, audio })
}

/// A picture as one H.264 frame at `crf` keeps it, its sides cut to even lengths: `LTXVPreprocess`, which gives a still the
/// look of the video a model learned from.
pub fn compress_still(ffmpeg: &str, temp_dir: &Path, picture: &ImageBatch, crf: u32) -> Result<ImageBatch> {
    super::images::check_frame(picture, 0)?;
    if picture.count != 1 || picture.width < 2 || picture.height < 2 {
        bail!("compressing {} pictures of {}x{}", picture.count, picture.width, picture.height);
    }
    let tmp = TempFiles::new(temp_dir);
    let out = tmp.path("still.mp4");
    let (size, crf) = (format!("{}x{}", picture.width, picture.height), crf.to_string());
    let args = ["-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &size, "-r", "1", "-i", "-", "-y", "-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2:0:0",
        "-sws_flags", "bilinear", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", &crf, "-preset", "veryfast", path_str(&out)?];
    run_ffmpeg(ffmpeg, &args, Some((picture, false)))?;
    Ok(decode_video(ffmpeg, temp_dir, &std::fs::read(&out)?)?.frames)
}

/// Pulls `WxH` and `N fps` from ffmpeg's `Stream #0:0...: Video: ...` banner line.
pub(super) fn parse_video_stream_info(stderr: &str) -> Option<(u32, u32, f64)> {
    let line = stderr.lines().find(|l| l.contains("Stream #") && l.contains("Video:"))?;
    let mut dims = None;
    for tok in line.split([' ', ',']) {
        if let Some((w, h)) = tok.split_once('x') {
            if let (Ok(w), Ok(h)) = (w.parse::<u32>(), h.parse::<u32>()) {
                dims = Some((w, h));
                break;
            }
        }
    }
    let fps = line.split(',').map(str::trim).find_map(|p| p.strip_suffix(" fps")?.parse::<f64>().ok()).filter(|v| v.is_finite() && *v > 0.0)?;
    let (w, h) = dims?;
    Some((w, h, fps))
}
