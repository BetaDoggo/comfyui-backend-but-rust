//! Pixel upscalers for ImageUpscaleWithModel and NVIDIA's RTX Video Super Resolution.

use std::path::Path;

use diffusion::{esrgan, nvvfx};
use swarm_engine_api::*;

use crate::{internal, unsupported, NativeEngine};

/// The VFX SDK's quality level for one pass.
fn vsr_mode(mode: NvidiaVsrMode) -> nvvfx::Mode {
    use nvvfx::Mode as M;
    use NvidiaVsrLevel as L;
    match mode {
        NvidiaVsrMode::Upscale(l) => match l {
            L::Low => M::Low,
            L::Medium => M::Medium,
            L::High => M::High,
            L::Ultra => M::Ultra,
        },
        NvidiaVsrMode::Deblur(l) => match l {
            L::Low => M::DeblurLow,
            L::Medium => M::DeblurMedium,
            L::High => M::DeblurHigh,
            L::Ultra => M::DeblurUltra,
        },
    }
}

/// What `ImageUpscaleWithModel` does with NVIDIA's model, which has no fixed factor: 4x at the best level, like the
/// usual ESRGAN models, so SwarmUI's resize to the target size afterwards only ever shrinks.
const VSR_MODEL_SCALE: u32 = 4;

impl NativeEngine {
    /// Frees the cached RTX Video Super Resolution effect.
    pub(crate) fn drop_vsr(&self) {
        self.vsr.lock().unwrap_or_else(|e| e.into_inner()).take();
    }

    /// One RTX Video Super Resolution pass of `mode` over `images`, to `width` x `height`. If the effect can't load or
    /// run, which is most often the GPU being full, the image models leave VRAM and it's tried once more.
    fn run_vsr(&self, model: &Path, mode: nvvfx::Mode, images: &ImageBatch, (width, height): (u32, u32), progress: &mut dyn ProgressSink) -> EngineResult<ImageBatch> {
        if images.channels != 3 {
            return Err(unsupported(format!("RTX Video Super Resolution of images with {} channels: it takes RGB", images.channels)));
        }
        if images.count == 0 {
            return Err(EngineError::InvalidInput("RTX Video Super Resolution without images".into()));
        }
        let input = (images.width as usize, images.height as usize);
        let output = (width as usize, height as usize);
        let mut slot = self.vsr.lock().unwrap_or_else(|e| e.into_inner());
        let attempt = |slot: &mut Option<nvvfx::SuperRes>, progress: &mut dyn ProgressSink| -> anyhow::Result<Option<Vec<u8>>> {
            if !slot.as_ref().is_some_and(|s| s.is(model, mode, input, output)) {
                // the old effect goes first, so its memory is free for the new one
                *slot = None;
                *slot = Some(nvvfx::SuperRes::new(model, mode, input, output)?);
            }
            let sr = slot.as_mut().expect("loaded above");
            let mut out = Vec::with_capacity(images.count as usize * output.0 * output.1 * 3);
            for f in 0..images.count {
                if progress.interrupted() {
                    return Ok(None);
                }
                let frame = match &images.data {
                    PixelData::U8(_) => sr.run(nvvfx::Frame::U8(&images.frame_u8(f)))?,
                    PixelData::F32(_) => sr.run(nvvfx::Frame::F32(&images.frame_f32(f)))?,
                };
                out.extend_from_slice(&frame);
                progress.progress(f + 1, images.count);
            }
            Ok(Some(out))
        };
        let out = match attempt(&mut slot, progress) {
            Ok(out) => out,
            Err(e) => {
                tracing::warn!("native: RTX Video Super Resolution failed ({e:#}); unloading the image models and trying again");
                *slot = None;
                self.gen().unload().map_err(internal)?;
                attempt(&mut slot, progress).map_err(internal)?
            }
        };
        let out = out.ok_or(EngineError::Interrupted)?;
        Ok(ImageBatch::from_u8(images.count, height, width, 3, out))
    }

    pub(crate) fn upscale_nvidia(&self, req: &NvidiaVsrRequest, progress: &mut dyn ProgressSink) -> EngineResult<ImageBatch> {
        if !nvvfx::is_model(&req.model.path) {
            return Err(unsupported(format!("RTX Video Super Resolution with {}, which isn't NVIDIA's {}", req.model.name, nvvfx::MODEL)));
        }
        let (w, h) = (req.images.width, req.images.height);
        match req.mode {
            NvidiaVsrMode::Deblur(_) if (req.width, req.height) != (w, h) => {
                return Err(EngineError::InvalidInput(format!("RTX Video Super Resolution deblurs at the image's size, {w}x{h}, not {}x{}", req.width, req.height)))
            }
            NvidiaVsrMode::Upscale(_) if req.width < w || req.height < h => {
                return Err(EngineError::InvalidInput(format!("RTX Video Super Resolution doesn't downscale: {w}x{h} to {}x{}", req.width, req.height)))
            }
            _ => {}
        }
        self.run_vsr(&req.model.path, vsr_mode(req.mode), &req.images, (req.width, req.height), progress)
    }

    fn upscale_rrdb(&self, weights: &esrgan::Checkpoint, img: &ImageBatch) -> EngineResult<ImageBatch> {
        if img.channels != 3 {
            return Err(unsupported("ESRGAN takes RGB images. Separate the alpha channel before upscaling."));
        }
        if img.count == 0 || img.width == 0 || img.height == 0 {
            return Err(EngineError::InvalidInput("ESRGAN needs a nonempty image".into()));
        }
        let mut gen = self.gen();
        let run = || -> anyhow::Result<ImageBatch> {
            let model = weights.load()?;
            let scale = model.scale() as u32;
            let mut rgb = Vec::new();
            for i in 0..img.count {
                let frame = model.frame(&img.frame_f32(i), img.height as usize, img.width as usize)?;
                if i == 0 { rgb = frame; } else { rgb.extend_from_slice(&frame); }
            }
            Ok(ImageBatch::from_f32(img.count, img.height * scale, img.width * scale, 3, rgb))
        };
        match run() {
            Err(e) if diffusion::cuda::is_out_of_memory(&e) => {
                gen.release_vram().map_err(internal)?;
                run().map_err(internal)
            }
            result => result.map_err(internal),
        }
    }

    pub(crate) fn upscale_with_model(&self, req: &UpscaleImageRequest) -> EngineResult<ImageBatch> {
        let file = &req.model.source;
        if !nvvfx::is_model(&file.path) {
            let weights = req.model.engine.downcast_ref::<esrgan::Checkpoint>().ok_or_else(|| unsupported("missing ESRGAN weights"))?;
            return self.upscale_rrdb(weights, &req.image);
        }
        let img = &req.image;
        let size = (img.width * VSR_MODEL_SCALE, img.height * VSR_MODEL_SCALE);
        self.run_vsr(&file.path, nvvfx::Mode::Ultra, img, size, &mut NullProgress)
    }
}
