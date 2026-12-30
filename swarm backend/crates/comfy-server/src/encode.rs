//! Media encoding/decoding at the SwarmUI boundary: decoding base64 inputs and
//! encoding outputs in the formats `SwarmSave*WS` produce. Images and WAV are
//! handled natively; video and compressed audio go through ffmpeg exactly the
//! way SwarmUI's own Python nodes call it.

use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "../../../../src/media_process.rs"]
mod media_process;

thread_local! {
    static ACTIVE_QUEUE: std::cell::RefCell<std::sync::Weak<crate::queue::PromptQueue>> = Default::default();
}

/// Bind cancellation to this worker for the duration of one graph, including
/// any custom nodes that call the public encoding functions.
pub(crate) fn with_queue<T>(queue: &std::sync::Arc<crate::queue::PromptQueue>, f: impl FnOnce() -> T) -> T {
    struct Restore(std::sync::Weak<crate::queue::PromptQueue>);
    impl Drop for Restore {
        fn drop(&mut self) {
            ACTIVE_QUEUE.set(std::mem::take(&mut self.0));
        }
    }
    let _restore = Restore(ACTIVE_QUEUE.replace(std::sync::Arc::downgrade(queue)));
    f()
}
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use image::codecs::gif::{GifEncoder, Repeat};
use image::codecs::jpeg::JpegEncoder;
use image::{Delay, DynamicImage, Frame, ImageBuffer, ImageFormat, Rgb, Rgba};
use swarm_engine_api::{AudioData, ImageBatch, Mask, VideoClip};

// ------------------------------------------------------------------ images ---

/// One frame as an 8-bit `DynamicImage`, RGBA when the batch has alpha.
fn image8(batch: &ImageBatch, index: u32) -> Result<DynamicImage> {
    let (w, h, raw) = (batch.width, batch.height, batch.frame_u8(index).into_owned());
    Ok(match batch.channels {
        3 => DynamicImage::ImageRgb8(ImageBuffer::from_raw(w, h, raw).ok_or_else(|| anyhow!("bad frame size"))?),
        4 => DynamicImage::ImageRgba8(ImageBuffer::from_raw(w, h, raw).ok_or_else(|| anyhow!("bad frame size"))?),
        c => bail!("unsupported image channel count {c}"),
    })
}

/// JPEG has no alpha; it's dropped (SwarmUI previews never need it).
pub fn jpeg(batch: &ImageBatch, index: u32, quality: u8) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    DynamicImage::ImageRgb8(image8(batch, index)?.into_rgb8()).write_with_encoder(JpegEncoder::new_with_quality(&mut out, quality))?;
    Ok(out)
}

/// RGB or RGBA PNG, matching the batch (SwarmUI keeps the alpha of alpha-capable models).
pub fn png8(batch: &ImageBatch, index: u32) -> Result<Vec<u8>> {
    let mut out = Cursor::new(Vec::new());
    image8(batch, index)?.write_to(&mut out, ImageFormat::Png)?;
    Ok(out.into_inner())
}

pub fn png16(batch: &ImageBatch, index: u32) -> Result<Vec<u8>> {
    let (w, h, raw) = (batch.width, batch.height, batch.frame_u16(index));
    let img = match batch.channels {
        3 => DynamicImage::ImageRgb16(ImageBuffer::<Rgb<u16>, _>::from_raw(w, h, raw).ok_or_else(|| anyhow!("bad frame size"))?),
        4 => DynamicImage::ImageRgba16(ImageBuffer::<Rgba<u16>, _>::from_raw(w, h, raw).ok_or_else(|| anyhow!("bad frame size"))?),
        c => bail!("unsupported image channel count {c}"),
    };
    let mut out = Cursor::new(Vec::new());
    img.write_to(&mut out, ImageFormat::Png)?;
    Ok(out.into_inner())
}

pub fn bmp(batch: &ImageBatch, index: u32) -> Result<Vec<u8>> {
    let mut out = Cursor::new(Vec::new());
    image8(batch, index)?.write_to(&mut out, ImageFormat::Bmp)?;
    Ok(out.into_inner())
}

pub fn gif_animated(batch: &ImageBatch, fps: f64) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    {
        let mut enc = GifEncoder::new_with_speed(&mut out, 10);
        enc.set_repeat(Repeat::Infinite)?;
        let delay = Delay::from_numer_denom_ms((1000.0 / fps.max(0.01)).round() as u32, 1);
        for i in 0..batch.count {
            let rgba: ImageBuffer<Rgba<u8>, Vec<u8>> = image8(batch, i)?.into_rgba8();
            enc.encode_frame(Frame::from_parts(rgba, 0, 0, delay))?;
        }
    }
    Ok(out)
}

/// Decodes any common image format into an `IMAGE` (1 frame) and `MASK` (`1 - alpha`,
/// or all zeros when the image has no alpha), like ComfyUI's `LoadImage`.
pub fn decode_image(bytes: &[u8]) -> Result<(ImageBatch, Mask)> {
    let img = image::load_from_memory(bytes).context("decoding image")?;
    let (w, h) = (img.width(), img.height());
    let pixels = w as usize * h as usize;
    if !img.color().has_alpha() {
        let rgb = ImageBatch::from_f32(1, h, w, 3, img.into_rgb32f().into_raw());
        return Ok((rgb, Mask { count: 1, height: h, width: w, data: Arc::new(vec![0.0; pixels]) }));
    }
    let rgba = img.into_rgba32f();
    let mut rgb = Vec::with_capacity(pixels * 3);
    let mut mask = Vec::with_capacity(pixels);
    for p in rgba.pixels() {
        rgb.extend_from_slice(&[p[0], p[1], p[2]]);
        mask.push(1.0 - p[3]);
    }
    Ok((ImageBatch::from_f32(1, h, w, 3, rgb), Mask { count: 1, height: h, width: w, data: Arc::new(mask) }))
}

/// Resizes every frame (ComfyUI `ImageScale` / `common_upscale`). `crop = "center"` scales
/// to cover then center-crops; otherwise the image is stretched.
pub fn resize(batch: &ImageBatch, width: u32, height: u32, method: &str, crop: &str) -> Result<ImageBatch> {
    use image::imageops::{self, FilterType};
    if width == batch.width && height == batch.height {
        return Ok(batch.clone());
    }
    let filter = match method {
        "nearest-exact" | "nearest" => FilterType::Nearest,
        "bilinear" | "area" => FilterType::Triangle,
        "bicubic" => FilterType::CatmullRom,
        _ => FilterType::Lanczos3,
    };
    let crop_rect = |ow: u32, oh: u32| {
        let (ow, oh, tw, th) = (ow as f64, oh as f64, width as f64, height as f64);
        let (cw, ch) = if ow / oh > tw / th { ((oh * tw / th).round(), oh) } else { (ow, (ow * th / tw).round()) };
        (((ow - cw) / 2.0).round() as u32, ((oh - ch) / 2.0).round() as u32, cw as u32, ch as u32)
    };
    fn scale<P: image::Pixel<Subpixel = f32> + 'static>(
        frame: ImageBuffer<P, Vec<f32>>,
        crop: Option<(u32, u32, u32, u32)>,
        width: u32,
        height: u32,
        filter: FilterType,
    ) -> Vec<f32> {
        match crop {
            Some((x, y, w, h)) => imageops::resize(&imageops::crop_imm(&frame, x, y, w, h).to_image(), width, height, filter).into_raw(),
            None => imageops::resize(&frame, width, height, filter).into_raw(),
        }
    }
    let crop = (crop == "center").then(|| crop_rect(batch.width, batch.height));
    let mut out = Vec::with_capacity((batch.count * width * height * batch.channels) as usize);
    for i in 0..batch.count {
        let raw = batch.frame_f32(i).into_owned();
        let bad = || anyhow!("bad frame size");
        out.extend(match batch.channels {
            3 => scale(ImageBuffer::<Rgb<f32>, _>::from_raw(batch.width, batch.height, raw).ok_or_else(bad)?, crop, width, height, filter),
            4 => scale(ImageBuffer::<Rgba<f32>, _>::from_raw(batch.width, batch.height, raw).ok_or_else(bad)?, crop, width, height, filter),
            1 => scale(ImageBuffer::<image::Luma<f32>, _>::from_raw(batch.width, batch.height, raw).ok_or_else(bad)?, crop, width, height, filter),
            c => bail!("unsupported image channel count {c}"),
        });
    }
    Ok(ImageBatch::from_f32(batch.count, height, width, batch.channels, out))
}

/// Bilinear mask resize (ComfyUI `resize_mask`).
pub fn resize_mask(mask: &Mask, width: u32, height: u32) -> Result<Mask> {
    use image::imageops::{self, FilterType};
    if mask.width == width && mask.height == height {
        return Ok(mask.clone());
    }
    let plane = (mask.width * mask.height) as usize;
    let mut out = Vec::with_capacity((mask.count * width * height) as usize);
    for b in 0..mask.count as usize {
        let frame: ImageBuffer<image::Luma<f32>, Vec<f32>> =
            ImageBuffer::from_raw(mask.width, mask.height, mask.data[b * plane..(b + 1) * plane].to_vec()).ok_or_else(|| anyhow!("bad mask size"))?;
        out.extend(imageops::resize(&frame, width, height, FilterType::Triangle).into_raw());
    }
    Ok(Mask { count: mask.count, height, width, data: Arc::new(out) })
}

// ------------------------------------------------------------------- audio ---

/// Write 16-bit PCM. For a video, trim or pad the channels as we interleave
/// them. This avoids allocating a second planar clip.
fn write_wav(out: &mut impl Write, audio: &AudioData, frames: usize) -> Result<()> {
    let channels = u16::try_from(audio.channels.len()).context("too many WAV channels")?;
    if channels == 0 || audio.sample_rate == 0 {
        bail!("WAV needs at least one channel and a positive sample rate");
    }
    let available = audio.num_samples();
    if audio.channels.iter().any(|c| c.len() != available) {
        bail!("WAV channels have different lengths");
    }
    let alignment = channels.checked_mul(2).context("too many WAV channels")?;
    let byte_rate = audio.sample_rate.checked_mul(u32::from(alignment)).context("WAV byte rate too high")?;
    let data_len = u32::try_from(frames).ok().and_then(|n| n.checked_mul(u32::from(alignment))).context("WAV data too long")?;
    let riff_len = data_len.checked_add(36).context("WAV file too long")?;
    out.write_all(b"RIFF")?;
    out.write_all(&riff_len.to_le_bytes())?;
    out.write_all(b"WAVEfmt ")?;
    out.write_all(&16u32.to_le_bytes())?;
    out.write_all(&1u16.to_le_bytes())?;
    out.write_all(&channels.to_le_bytes())?;
    out.write_all(&audio.sample_rate.to_le_bytes())?;
    out.write_all(&byte_rate.to_le_bytes())?;
    out.write_all(&alignment.to_le_bytes())?;
    out.write_all(&16u16.to_le_bytes())?;
    out.write_all(b"data")?;
    out.write_all(&data_len.to_le_bytes())?;
    for i in 0..frames.min(available) {
        for channel in &audio.channels {
            let sample = (channel[i].clamp(-1.0, 1.0) * 32767.0) as i16;
            out.write_all(&sample.to_le_bytes())?;
        }
    }
    if frames > available {
        let padding = (frames - available) * usize::from(alignment);
        let zeros = [0u8; 8192];
        for start in (0..padding).step_by(zeros.len()) {
            out.write_all(&zeros[..zeros.len().min(padding - start)])?;
        }
    }
    Ok(())
}

/// Encode well-formed audio as 16-bit PCM. For unvalidated inputs use [`try_wav`].
///
/// # Panics
/// Panics if the sample layout or size cannot be represented by PCM WAV.
pub fn wav(audio: &AudioData) -> Vec<u8> {
    try_wav(audio).expect("invalid PCM WAV input")
}

pub fn try_wav(audio: &AudioData) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    write_wav(&mut out, audio, audio.num_samples())?;
    Ok(out)
}

fn wav_file(path: &Path, audio: &AudioData, frames: usize) -> Result<()> {
    let mut out = std::io::BufWriter::new(std::fs::File::create_new(path)?);
    write_wav(&mut out, audio, frames)?;
    out.flush()?;
    Ok(())
}

/// Parses PCM (8/16/24/32-bit int) or IEEE float WAV.
pub fn decode_wav(bytes: &[u8]) -> Result<AudioData> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        bail!("not a WAV file");
    }
    let mut pos = 12;
    let mut alignment = 0;
    let (mut fmt, mut channels, mut rate, mut bits) = (0u16, 0u16, 0u32, 0u16);
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let len = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into()?) as usize;
        let body = &bytes[pos + 8..(pos + 8 + len).min(bytes.len())];
        if id == b"fmt " && body.len() >= 16 {
            fmt = u16::from_le_bytes(body[0..2].try_into()?);
            channels = u16::from_le_bytes(body[2..4].try_into()?);
            rate = u32::from_le_bytes(body[4..8].try_into()?);
            alignment = u16::from_le_bytes(body[12..14].try_into()?);
            bits = u16::from_le_bytes(body[14..16].try_into()?);
            if fmt == 0xFFFE && body.len() >= 26 {
                fmt = u16::from_le_bytes(body[24..26].try_into()?);
            }
        } else if id == b"data" {
            if channels == 0 {
                bail!("WAV data before fmt chunk");
            }
            if rate == 0 || !matches!((fmt, bits), (1, 8 | 16 | 24 | 32) | (3, 32)) {
                bail!("invalid WAV format {fmt} / {bits} bits at {rate} Hz");
            }
            let bps = (bits / 8) as usize;
            let frame = bps * channels as usize;
            if frame != alignment as usize || body.len() % frame != 0 || (len != u32::MAX as usize && len != body.len()) {
                bail!("truncated or misaligned WAV data");
            }
            let n = body.len() / frame;
            let mut chans = vec![Vec::with_capacity(n); channels as usize];
            for i in 0..n {
                for (c, chan) in chans.iter_mut().enumerate() {
                    let s = &body[i * frame + c * bps..i * frame + (c + 1) * bps];
                    let v = match (fmt, bits) {
                        (3, 32) => f32::from_le_bytes(s.try_into()?),
                        (1, 8) => (s[0] as f32 - 128.0) / 128.0,
                        (1, 16) => i16::from_le_bytes(s.try_into()?) as f32 / 32768.0,
                        (1, 24) => (i32::from_le_bytes([0, s[0], s[1], s[2]]) >> 8) as f32 / 8388608.0,
                        (1, 32) => i32::from_le_bytes(s.try_into()?) as f32 / 2147483648.0,
                        _ => bail!("unsupported WAV format {fmt} / {bits} bits"),
                    };
                    chan.push(v);
                }
            }
            return Ok(AudioData { sample_rate: rate, channels: chans.into_iter().map(Arc::new).collect() });
        }
        pos += 8 + len + (len & 1);
    }
    bail!("WAV has no data chunk")
}

/// Decodes any audio container: WAV natively, everything else through ffmpeg.
pub fn decode_audio(ffmpeg: &str, temp_dir: &Path, bytes: &[u8]) -> Result<AudioData> {
    if let Ok(a) = decode_wav(bytes) {
        return Ok(a);
    }
    let tmp = TempFiles::new(temp_dir);
    let input = tmp.path("in.bin");
    std::fs::write(&input, bytes)?;
    let out = tmp.path("out.wav");
    run_ffmpeg(ffmpeg, &["-v", "error", "-y", "-i", path_str(&input)?, "-vn", "-acodec", "pcm_f32le", path_str(&out)?], None)?;
    decode_wav(&std::fs::read(&out)?)
}

// ----------------------------------------------------------------- ffmpeg ---

/// Deletes its files on drop.
struct TempFiles {
    dir: PathBuf,
    stem: String,
    made: std::cell::RefCell<Vec<PathBuf>>,
}

impl TempFiles {
    fn new(dir: &Path) -> Self {
        Self { dir: dir.to_path_buf(), stem: format!("swarm_tmp_{}", uuid::Uuid::new_v4().simple()), made: Default::default() }
    }

    fn path(&self, suffix: &str) -> PathBuf {
        let p = self.dir.join(format!("{}_{suffix}", self.stem));
        self.made.borrow_mut().push(p.clone());
        p
    }
}

impl Drop for TempFiles {
    fn drop(&mut self) {
        for p in self.made.borrow().iter() {
            let _ = std::fs::remove_file(p);
        }
    }
}

fn path_str(p: &Path) -> Result<&str> {
    p.to_str().ok_or_else(|| anyhow!("non-UTF8 temp path"))
}

/// Feed RGB24 one frame at a time. Byte RGB is borrowed, and conversion of
/// floating point and alpha frames needs scratch space independent of clip length.
fn write_rgb_frames(out: &mut impl Write, frames: &ImageBatch) -> std::io::Result<()> {
    let mut rgb = Vec::new();
    for i in 0..frames.count {
        let bytes = frames.frame_u8(i);
        match frames.channels {
            3 => out.write_all(&bytes)?,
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

/// Runs ffmpeg, optionally feeding video frames and returning `(stdout, stderr)`.
fn run_ffmpeg(ffmpeg: &str, args: &[&str], stdin: Option<&ImageBatch>) -> Result<(Vec<u8>, String)> {
    let writer = stdin.map(|data| move |mut pipe: std::process::ChildStdin| write_rgb_frames(&mut pipe, data));
    let queue = ACTIVE_QUEUE.with_borrow(|q| q.upgrade());
    let out = media_process::run(Command::new(ffmpeg).args(args), writer, || queue.as_ref().is_some_and(|q| q.is_interrupted()))
        .with_context(|| format!("running ffmpeg ('{ffmpeg}')"))?;
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    if !out.status.success() {
        bail!("ffmpeg failed ({}): {}", out.status, stderr.trim());
    }
    Ok((out.stdout, stderr))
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
    let mut args: Vec<&str> = vec!["-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &size, "-r", &fps_s, "-i", "-", "-y"];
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
    run_ffmpeg(ffmpeg, &args, Some(frames))?;
    Ok((code, std::fs::read(&out)?))
}

/// Encodes audio like `SwarmSaveAudioWS`. Returns `(format code, bytes)`.
pub fn encode_audio(ffmpeg: &str, temp_dir: &Path, audio: &AudioData, format: &str) -> Result<(u32, Vec<u8>)> {
    let (ext, code, codec_args): (&str, u32, &[&str]) = match format {
        "wav" => return Ok((9, try_wav(audio)?)),
        "mp3" => ("mp3", 8, &["-c:a", "libmp3lame", "-q:a", "1"]),
        "flac" => ("flac", 10, &["-c:a", "flac"]),
        "ogg" => ("ogg", 11, &["-c:a", "libopus", "-b:a", "128k", "-ar", "48000"]),
        other => bail!("unknown audio format '{other}'"),
    };
    Ok((code, ffmpeg_audio(ffmpeg, temp_dir, audio, ext, codec_args)?))
}

/// Encodes audio to a file of extension `ext` with the given ffmpeg codec arguments.
pub fn ffmpeg_audio(ffmpeg: &str, temp_dir: &Path, audio: &AudioData, ext: &str, codec_args: &[&str]) -> Result<Vec<u8>> {
    let tmp = TempFiles::new(temp_dir);
    let input = tmp.path("in.wav");
    let out = tmp.path(&format!("out.{ext}"));
    wav_file(&input, audio, audio.num_samples())?;
    let mut args = vec!["-v", "error", "-y", "-i", path_str(&input)?];
    args.extend_from_slice(codec_args);
    args.push(path_str(&out)?);
    run_ffmpeg(ffmpeg, &args, None)?;
    Ok(std::fs::read(&out)?)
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

/// Pulls `WxH` and `N fps` from ffmpeg's `Stream #0:0...: Video: ...` banner line.
fn parse_video_stream_info(stderr: &str) -> Option<(u32, u32, f64)> {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsupported_animation_settings_and_failed_encoders_do_not_change_format() {
        let options = AnimationOptions { format: "webp", fps: 24., lossless: true, quality: 80, method: "default" };
        assert!(options.validate(true).is_err());
        assert!((AnimationOptions { quality: 101, ..options }).validate(false).is_err());
        assert!((AnimationOptions { method: "unknown", ..options }).validate(false).is_err());
        assert!((AnimationOptions { fps: f64::NAN, ..options }).validate(false).is_err());
        assert!((AnimationOptions { format: "gif", quality: 42, ..options }).validate(false).is_err());
        let dir = std::env::temp_dir();
        let missing = dir.join(uuid::Uuid::new_v4().to_string());
        let frames = ImageBatch::from_u8(2, 2, 2, 3, vec![0; 24]);
        assert!(encode_video(missing.to_str().unwrap(), &dir, &frames, options, None).is_err());
        let a = AudioData { sample_rate: 16000, channels: vec![Arc::new(vec![0.0; 16])] };
        assert!(encode_audio(missing.to_str().unwrap(), &dir, &a, "flac").is_err());
    }

    #[test]
    fn invalid_wav_headers_and_truncated_samples() {
        let data = wav(&AudioData { sample_rate: 16000, channels: vec![Arc::new(vec![0.5])] });
        for field in [24..28, 32..34, 34..36] {
            let mut bad = data.clone();
            bad[field].fill(0);
            assert!(decode_wav(&bad).is_err());
        }
        assert!(decode_wav(&data[..data.len() - 1]).is_err());
    }

    #[test]
    fn streamed_rgb_matches_batch_conversion_and_stops_on_write_failure() {
        let rgb = ImageBatch::from_u8(2, 1, 2, 3, (0..12).collect());
        let rgba = ImageBatch::from_u8(2, 1, 2, 4, (0..16).collect());
        let floats = ImageBatch::from_f32(2, 1, 1, 4, vec![-0.2, 0.5, 1.2, 0.0, 1.0, 0.0, 0.2, 1.0]);
        for frames in [rgb, rgba, floats.to_rgb(), floats] {
            let mut out = Vec::new();
            write_rgb_frames(&mut out, &frames).unwrap();
            assert_eq!(out, frames.to_rgb().all_u8().as_ref());
            assert!(write_rgb_frames(&mut &mut out[..1], &frames).is_err());
        }
    }

    #[test]
    fn wav_checks_lengths_before_writing_and_fits_the_video() {
        let mut audio = AudioData { sample_rate: 48000, channels: vec![Arc::new(vec![0.5, -0.5])] }.to_stereo();
        let mut out = Vec::new();
        for frames in [usize::MAX, u32::MAX as usize / 4] {
            assert!(write_wav(&mut out, &audio, frames).is_err());
            assert!(out.is_empty());
        }
        for frames in [1, 2, 3000] {
            out.clear();
            write_wav(&mut out, &audio, frames).unwrap();
            let back = decode_wav(&out).unwrap();
            assert_eq!(back.num_samples(), frames);
            assert_eq!(back.channels[0], back.channels[1]);
            assert!((back.channels[0][0] - 0.5).abs() < 0.001);
            assert!(back.channels[0].iter().skip(2).all(|v| *v == 0.0));
        }
        audio.sample_rate = u32::MAX;
        assert!(try_wav(&audio).is_err());
        audio.sample_rate = 48000;
        audio.channels[0] = Arc::new(vec![]);
        assert!(try_wav(&audio).is_err());
        audio.channels.clear();
        assert!(try_wav(&audio).is_err());
    }

    #[test]
    fn wav_roundtrip() {
        let a = AudioData { sample_rate: 16000, channels: vec![Arc::new(vec![0.0, 0.5, -0.5, 1.0])] };
        let back = decode_wav(&wav(&a)).unwrap();
        assert_eq!(back.sample_rate, 16000);
        assert_eq!(back.num_samples(), 4);
        assert!((back.channels[0][1] - 0.5).abs() < 0.001);
    }

    #[test]
    fn image_roundtrip_and_resize() {
        let b = ImageBatch::from_u8(1, 2, 3, 3, vec![255; 18]);
        let (img, mask) = decode_image(&png8(&b, 0).unwrap()).unwrap();
        assert_eq!((img.width, img.height, mask.data[0]), (3, 2, 0.0));
        let r = resize(&img, 8, 4, "lanczos", "center").unwrap();
        assert_eq!((r.width, r.height, r.count), (8, 4, 1));
    }

    #[test]
    #[ignore = "requires ffmpeg with display_rotation, MPEG-4 and libwebp_anim"]
    fn rotated_video_and_webp_roundtrip() {
        let dir = std::env::temp_dir();
        let tmp = TempFiles::new(&dir);
        let base = tmp.path("pattern.mp4");
        let rotated = tmp.path("rotated.mp4");
        run_ffmpeg("ffmpeg", &["-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x32:rate=30000/1001",
            "-frames:v", "4", "-c:v", "mpeg4", path_str(&base).unwrap()], None).unwrap();
        run_ffmpeg("ffmpeg", &["-v", "error", "-display_rotation", "90", "-i", path_str(&base).unwrap(),
            "-c", "copy", path_str(&rotated).unwrap()], None).unwrap();
        let clip = decode_video("ffmpeg", &dir, &std::fs::read(rotated).unwrap()).unwrap();
        assert_eq!((clip.frames.width, clip.frames.height, clip.frames.count), (32, 64, 4));
        assert!((clip.fps - 29.97).abs() < 0.001);
        assert!(clip.audio.is_none());

        // Make the second stream larger. Automatic selection would choose it over the first.
        let multi = tmp.path("multi.mkv");
        run_ffmpeg("ffmpeg", &["-v", "error", "-i", path_str(&base).unwrap(),
            "-f", "lavfi", "-i", "color=size=128x64:duration=0.15", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono:d=0.15",
            "-map", "0:v", "-map", "1:v", "-map", "2:a", "-c:v", "mpeg4", "-c:a", "pcm_s16le", path_str(&multi).unwrap()], None).unwrap();
        let selected = decode_video("ffmpeg", &dir, &std::fs::read(multi).unwrap()).unwrap();
        assert_eq!((selected.frames.width, selected.frames.height), (64, 32));
        let audio = selected.audio.unwrap();
        assert_eq!(audio.sample_rate, 16000);
        assert!(audio.num_samples() > 0);

        for (lossless, method) in [(true, "fastest"), (false, "slowest")] {
            let options = AnimationOptions { format: "webp", fps: clip.fps, lossless, quality: 73, method };
            let (code, bytes) = encode_video("ffmpeg", &dir, &clip.frames, options, None).unwrap();
            assert_eq!(code, 3);
            assert_eq!(&bytes[8..12], b"WEBP");
            assert!(bytes.windows(4).any(|tag| tag == b"ANIM"));
            if lossless {
                let first = image::load_from_memory_with_format(&bytes, ImageFormat::WebP).unwrap().to_rgb8();
                assert_eq!(first.as_raw().as_slice(), clip.frames.frame_u8(0).as_ref());
            }
        }
    }

    #[test]
    fn ffmpeg_banner_parse() {
        let s = "  Stream #0:0[0x1](und): Video: h264 (High) (avc1 / 0x31637661), yuv420p(progressive), 640x360 [SAR 1:1 DAR 16:9], 1203 kb/s, 24 fps, 24 tbr";
        assert_eq!(parse_video_stream_info(s), Some((640, 360, 24.0)));
    }
}
