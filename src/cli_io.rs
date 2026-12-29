//! File formats used by the command-line tools and generation commands.
use anyhow::{bail, Context, Result};
use diffusion::pipeline;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// RGB f32 [height, width, 3], 0 to 1.
pub(super) fn read_png(path: &Path) -> Result<diffusion::vision::PromptImage> {
    let mut decoder = png::Decoder::new(std::fs::File::open(path).with_context(|| format!("reading {}", path.display()))?);
    decoder.set_transformations(png::Transformations::normalize_to_color8() | png::Transformations::ALPHA);
    let mut reader = decoder.read_info()?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf)?;
    let channels = info.color_type.samples();
    let rgb = buf[..info.buffer_size()].chunks_exact(channels).flat_map(|px| {
        let (c, a) = (if channels >= 3 { [px[0], px[1], px[2]] } else { [px[0]; 3] }, px[channels - 1] as f32 / 255.0);
        // composite on white only where a pixel isn't opaque: `* 1.0 + 1.0 - 1.0` rounds values a hair below their 8-bit
        // level, and the lanczos resize (as ComfyUI's) truncates them back to the level below
        if channels % 2 == 0 && a < 1.0 { c.map(|v| v as f32 / 255.0 * a + 1.0 - a) } else { c.map(|v| v as f32 / 255.0) }
    }).collect();
    Ok(diffusion::vision::PromptImage { width: info.width as usize, height: info.height as usize, rgb })
}

/// A PNG as 8-bit RGB on white, and its alpha channel when it has transparency (`open_picture` of the SnapRef Moss node).
pub(super) fn read_png_alpha(path: &Path) -> Result<(Vec<u8>, Option<Vec<u8>>, usize, usize)> {
    let mut decoder = png::Decoder::new(std::fs::File::open(path).with_context(|| format!("reading {}", path.display()))?);
    decoder.set_transformations(png::Transformations::normalize_to_color8() | png::Transformations::ALPHA);
    let mut reader = decoder.read_info()?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf)?;
    let channels = info.color_type.samples();
    let (mut rgb, mut alpha) = (Vec::new(), Vec::new());
    for px in buf[..info.buffer_size()].chunks_exact(channels) {
        let c = if channels >= 3 { [px[0], px[1], px[2]] } else { [px[0]; 3] };
        let a = if channels % 2 == 0 { px[channels - 1] } else { 255 };
        alpha.push(a);
        // over white; Pillow's alpha_composite rounds partly transparent pixels slightly differently
        rgb.extend(c.map(|v| if a == 255 { v } else { ((v as f32 * a as f32 + 255.0 * (255 - a) as f32) / 255.0).round() as u8 }));
    }
    let transparent = alpha.iter().any(|a| *a < diffusion::snapref_moss::OPAQUE_FROM);
    Ok((rgb, transparent.then_some(alpha), info.width as usize, info.height as usize))
}

/// The frames of a video at 24 fps through ffmpeg, RGB 0 to 1.
pub(super) fn read_video(path: &Path) -> Result<Vec<diffusion::vision::PromptImage>> {
    let frames = crate::cli::video::read_frames(path)?;
    let (width, height) = (frames.width, frames.height);
    let pictures: Vec<_> = frames.rgb.chunks_exact(width * height * 3).map(|f| diffusion::vision::PromptImage {
        width, height, rgb: f.iter().map(|&v| v as f32 / 255.0).collect(),
    }).collect();
    eprintln!("{}: {} frames of {width}x{height}", path.display(), pictures.len());
    Ok(pictures)
}

/// The sound of a file through ffmpeg, as it decodes it, for `--ref-audio`.
pub(super) fn read_audio(path: &Path) -> Result<pipeline::H3Audio> {
    let probe = std::process::Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate,channels", "-of", "csv=p=0"])
        .arg(path)
        .output()
        .context("running ffprobe")?;
    let found = String::from_utf8_lossy(&probe.stdout);
    let (rate, channels) = found.trim().split_once(',').with_context(|| format!("{}: no sound", path.display()))?;
    let (rate, channels): (u32, usize) = (rate.trim().parse()?, channels.trim().parse()?);
    let out = std::process::Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-map", "0:a:0", "-f", "f32le", "-"])
        .output()
        .context("running ffmpeg")?;
    if !out.status.success() {
        bail!("ffmpeg failed on {}", path.display());
    }
    if rate == 0 || channels == 0 || out.stdout.is_empty() || out.stdout.len() % 4 != 0 || out.stdout.len() / 4 % channels != 0 {
        bail!("invalid or incomplete audio from {}", path.display());
    }
    let all: Vec<f32> = out.stdout.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let split: Vec<Vec<f32>> = (0..channels).map(|c| all.iter().skip(c).step_by(channels).copied().collect()).collect();
    eprintln!("{}: {} samples at {rate} Hz, {channels} channels", path.display(), all.len() / channels.max(1));
    pipeline::H3Audio::new(&split.iter().map(Vec::as_slice).collect::<Vec<_>>(), rate).with_context(|| path.display().to_string())
}

/// Minimal safetensors writer for debug dumps.
pub(super) fn write_safetensors(path: &Path, tensors: &BTreeMap<String, (String, Vec<usize>, Vec<u8>)>) -> Result<()> {
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for (k, (dt, shape, data)) in tensors {
        header.insert(k.clone(), serde_json::json!({"dtype": dt, "shape": shape, "data_offsets": [offset, offset + data.len()]}));
        offset += data.len();
    }
    let mut h = serde_json::to_vec(&serde_json::Value::Object(header))?;
    while h.len() % 8 != 0 {
        h.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + h.len() + offset);
    out.extend_from_slice(&(h.len() as u64).to_le_bytes());
    out.extend_from_slice(&h);
    for (_, _, d) in tensors.values() {
        out.extend_from_slice(d);
    }
    std::fs::write(path, out)?;
    Ok(())
}

pub(super) fn out_path(base: &Path, i: usize, count: usize) -> PathBuf {
    if count == 1 {
        return base.to_path_buf();
    }
    let stem = base.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    let ext = base.extension().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "png".into());
    base.with_file_name(format!("{stem}_{i}.{ext}"))
}

pub(super) fn read_rgba(path: &Path) -> Result<(Vec<u8>, usize, usize)> {
    let mut decoder = png::Decoder::new(std::fs::File::open(path).with_context(|| format!("reading {}", path.display()))?);
    decoder.set_transformations(png::Transformations::normalize_to_color8() | png::Transformations::ALPHA);
    let mut reader = decoder.read_info()?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf)?;
    let channels = info.color_type.samples();
    let rgba = buf[..info.buffer_size()]
        .chunks_exact(channels)
        .flat_map(|px| match channels {
            4 => [px[0], px[1], px[2], px[3]],
            3 => [px[0], px[1], px[2], 255],
            2 => [px[0], px[0], px[0], px[1]],
            _ => [px[0], px[0], px[0], 255],
        })
        .collect();
    Ok((rgba, info.width as usize, info.height as usize))
}

pub(super) fn write_rgba_png(path: &Path, rgba: &[u8], w: usize, h: usize) -> Result<()> {
    let mut enc = png::Encoder::new(std::io::BufWriter::new(std::fs::File::create(path)?), w as u32, h as u32);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header()?.write_image_data(rgba)?;
    Ok(())
}
