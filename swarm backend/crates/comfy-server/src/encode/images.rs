use crate::resample::ResizePlan;
use std::io::Cursor;
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use image::codecs::gif::{GifEncoder, Repeat};
use image::codecs::jpeg::JpegEncoder;
use image::{Delay, DynamicImage, Frame, ImageBuffer, ImageFormat, Rgb, Rgba};
use swarm_engine_api::{ImageBatch, Mask, PixelData};

/// Reject malformed batches before the frame accessors slice their backing buffer.
pub(super) fn check_frame(batch: &ImageBatch, index: u32) -> Result<()> {
    if index >= batch.count || !matches!(batch.channels, 3 | 4)
        || batch.data.len() != elements(batch.count, batch.width, batch.height, batch.channels)? {
        bail!("invalid RGB or RGBA frame {index} in batch of {}", batch.count);
    }
    Ok(())
}

/// One frame as an 8-bit `DynamicImage`, RGBA when the batch has alpha.
fn image8(batch: &ImageBatch, index: u32) -> Result<DynamicImage> {
    check_frame(batch, index)?;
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
    check_frame(batch, index)?;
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
    check_frame(batch, 0)?;
    if !fps.is_finite() || fps <= 0.0 {
        bail!("GIF needs a positive frame rate");
    }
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

fn elements(count: u32, width: u32, height: u32, channels: u32) -> Result<usize> {
    if width == 0 || height == 0 || !matches!(channels, 1 | 3 | 4) {
        bail!("invalid image dimensions {width}x{height} with {channels} channels");
    }
    [count, width, height, channels].into_iter().try_fold(1usize, |n, d| n.checked_mul(d as usize))
        .filter(|&n| n <= isize::MAX as usize / size_of::<f32>()).context("image size overflow")
}

/// BatchImagesNode and ImageBatch use the first frame size and add opaque
/// alpha to RGB inputs if any input is RGBA. Allocate the final batch once.
pub(crate) fn batch_images(images: &[&ImageBatch], limit: crate::env::FrameLimit) -> Result<ImageBatch> {
    let first = *images.first().context("expected at least one image")?;
    let (w, h) = (first.width, first.height);
    let channels = if images.iter().any(|b| b.has_alpha()) { 4 } else { 3 };
    let mut count = 0u32;
    let mut bytes_only = true;
    for &b in images {
        if !matches!(b.channels, 3 | 4) || b.data.len() != elements(b.count, b.width, b.height, b.channels)? {
            bail!("invalid RGB or RGBA image batch");
        }
        count = count.checked_add(b.count).context("too many frames")?;
        bytes_only &= matches!(b.data, PixelData::U8(_)) && (b.width, b.height, b.channels) == (w, h, channels);
    }
    if images.len() == 1 {
        return Ok(first.clone());
    }
    let shape = [count as usize, h as usize, w as usize, channels as usize];
    if bytes_only {
        let size = limit.elements::<u8>(shape).map_err(anyhow::Error::msg)?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(size)?;
        for b in images {
            bytes.extend_from_slice(&b.all_u8());
        }
        return Ok(ImageBatch::from_u8(count, h, w, channels, bytes));
    }
    let size = limit.elements::<f32>(shape).map_err(anyhow::Error::msg)?;
    let mut out = Vec::new();
    out.try_reserve_exact(size)?;
    let mut rgba = Vec::new();
    for &b in images.iter().filter(|b| b.count > 0) {
        let plan = if (b.width, b.height) == (w, h) {
            None
        } else {
            Some(ResizePlan::new([b.height as usize, b.width as usize, channels as usize],
                w as usize, h as usize, "bilinear", true)?)
        };
        for i in 0..b.count {
            let pixels = b.frame_f32(i);
            let frame = if b.channels == channels {
                pixels.as_ref()
            } else {
                rgba.clear();
                rgba.extend(pixels.chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], 1.0]));
                &rgba
            };
            if let Some(plan) = &plan {
                plan.append(frame, &mut out)?;
            } else {
                out.extend_from_slice(frame);
            }
        }
    }
    Ok(ImageBatch::from_f32(count, h, w, channels, out))
}

/// ComfyUI ImageScale. Share the same weights across a whole batch, even
/// when the source is bytes and has to be converted one frame at a time.
pub fn resize(batch: &ImageBatch, width: u32, height: u32, method: &str, crop: &str) -> Result<ImageBatch> {
    let method = if method == "nearest" { "nearest-exact" } else { method };
    if !matches!(crop, "disabled" | "center") {
        return Err(swarm_engine_api::EngineError::Unsupported(format!("image crop mode {crop}")).into());
    }
    if batch.data.len() != elements(batch.count, batch.width, batch.height, batch.channels)? {
        bail!("bad image batch size");
    }
    let len = elements(batch.count, width, height, batch.channels)?;
    if width == batch.width && height == batch.height {
        ResizePlan::validate_method(method, batch.channels as usize)?;
        return Ok(batch.clone());
    }
    if batch.count == 0 {
        ResizePlan::validate_method(method, batch.channels as usize)?;
        return Ok(ImageBatch::from_f32(0, height, width, batch.channels, Vec::new()));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(len)?;
    let plan = ResizePlan::new([batch.height as usize, batch.width as usize, batch.channels as usize],
        width as usize, height as usize, method, crop == "center")?;
    for i in 0..batch.count {
        plan.append(&batch.frame_f32(i), &mut out)?;
    }
    Ok(ImageBatch::from_f32(batch.count, height, width, batch.channels, out))
}

/// Bilinear mask resize (ComfyUI resize_mask).
pub fn resize_mask(mask: &Mask, width: u32, height: u32) -> Result<Mask> {
    if mask.data.len() != elements(mask.count, mask.width, mask.height, 1)? {
        bail!("bad mask size");
    }
    elements(mask.count, width, height, 1)?;
    if mask.width == width && mask.height == height {
        return Ok(mask.clone());
    }
    let shape = [mask.count as usize, mask.height as usize, mask.width as usize, 1];
    let out = crate::resample::common_upscale(&mask.data, shape, width as usize, height as usize, "bilinear", false)?;
    Ok(Mask { count: mask.count, height, width, data: Arc::new(out) })
}
