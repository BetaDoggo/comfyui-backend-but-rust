//! WeGen2, which holds its own tokenizer, pixel patchify and sampler and draws in pixels.

use swarm_engine_api::*;

use crate::detect::wegen2_file;
use crate::{internal, NativeEngine};

fn check_file(model: &ModelFile) -> EngineResult<()> {
    if !wegen2_file(&model.path) {
        return Err(EngineError::InvalidInput(format!("{} isn't a WeGen2 file from tools/wegen2_convert.py", model.name)));
    }
    Ok(())
}

impl NativeEngine {
    pub(crate) fn generate_wegen2(&self, req: &WegenImageRequest, progress: &mut dyn ProgressSink) -> EngineResult<ImageBatch> {
        check_file(&req.model)?;
        if !req.width.is_multiple_of(32) || !req.height.is_multiple_of(32) || req.width == 0 || req.height == 0 {
            return Err(EngineError::InvalidInput("WeGen2 needs width and height positive multiples of 32".into()));
        }
        if req.batch_size == 0 || req.steps < 2 {
            return Err(EngineError::InvalidInput("WeGen2 needs at least one image and two schedule points".into()));
        }
        for (name, v) in [("cfg", req.cfg), ("image_cfg", req.image_cfg)] {
            if !(v.is_finite() && v >= 1.0) {
                return Err(EngineError::InvalidInput(format!("WeGen2's {name} must be at least 1, not {v}")));
            }
        }
        // every frame of every input is a picture, composited on white as the model's own load_image does
        let mut pictures = Vec::new();
        for b in &req.pictures {
            if !(b.channels == 3 || b.channels == 4) {
                return Err(EngineError::InvalidInput(format!("WeGen2 takes RGB or RGBA pictures, not {} channels", b.channels)));
            }
            for f in 0..b.count {
                let px = b.frame_f32(f);
                let rgb: Vec<u8> = px
                    .chunks_exact(b.channels as usize)
                    .flat_map(|p| {
                        let a = if b.channels == 4 { p[3].clamp(0.0, 1.0) } else { 1.0 };
                        [p[0], p[1], p[2]].map(|v| ((v.clamp(0.0, 1.0) * a + 1.0 - a) * 255.0).round() as u8)
                    })
                    .collect();
                pictures.push(
                    diffusion::wegen2::Picture::reference(&rgb, b.width as usize, b.height as usize, diffusion::wegen2::REFERENCE_PIXELS)
                        .map_err(internal)?,
                );
            }
        }
        if req.image_cfg > 1.0 && (pictures.is_empty() || req.cfg <= 1.0) {
            return Err(EngineError::InvalidInput("WeGen2's image_cfg above 1 needs pictures and cfg above 1".into()));
        }
        let mut gen = self.gen();
        gen.ensure_wegen2(&req.model.path).map_err(internal)?;
        let r = diffusion::pipeline::WegenRequest {
            prompt: req.prompt.clone(),
            width: req.width as usize,
            height: req.height as usize,
            seed: req.seed,
            images: req.batch_size as usize,
            steps: req.steps as usize,
            text_guidance: req.cfg as f32,
            image_guidance: req.image_cfg as f32,
            rescale: None,
            pictures,
            // the node has no attention input: flash, WeGen2's default
            int8_attention: false,
        };
        let images = gen
            .generate_wegen2(&r, |done, of| {
                progress.progress(done as u32, of as u32);
                !progress.interrupted()
            })
            .map_err(internal)?;
        drop(gen);
        let (w, h) = (req.width, req.height);
        Ok(ImageBatch::from_u8(images.len() as u32, h, w, 3, images.concat()))
    }

    pub(crate) fn load_wegen2(&self, model: &ModelFile) -> EngineResult<()> {
        check_file(model)?;
        self.gen().ensure_wegen2(&model.path).map_err(internal)
    }
}
