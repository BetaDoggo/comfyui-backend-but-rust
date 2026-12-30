//! DreamLite2, whose schedule and two guidances are its own.

use swarm_engine_api::*;

use crate::detect::dreamlite2_file;
use crate::{internal, NativeEngine};

fn check_file(files: &DreamLite2Files) -> EngineResult<()> {
    if !dreamlite2_file(&files.model.path) {
        return Err(EngineError::InvalidInput(format!("{} isn't a DreamLite2 diffusion model (dreamlite2_base or dreamlite2_mobile)", files.model.name)));
    }
    Ok(())
}

impl NativeEngine {
    pub(crate) fn generate_dreamlite2(&self, req: &DreamLite2ImageRequest, progress: &mut dyn ProgressSink) -> EngineResult<ImageBatch> {
        check_file(&req.files)?;
        if !req.width.is_multiple_of(32) || !req.height.is_multiple_of(32) || req.width == 0 || req.height == 0 {
            return Err(EngineError::InvalidInput("DreamLite2 needs width and height positive multiples of 32".into()));
        }
        if req.batch_size == 0 || req.steps == 0 {
            return Err(EngineError::InvalidInput("DreamLite2 needs at least one image and one step".into()));
        }
        for (name, v) in [("cfg", req.cfg), ("image_cfg", req.image_cfg)] {
            if !(v.is_finite() && v >= 1.0) {
                return Err(EngineError::InvalidInput(format!("DreamLite2's {name} must be at least 1, not {v}")));
            }
        }
        // every frame of every input is a picture, its alpha dropped as the model's own convert("RGB") does
        let mut pictures = Vec::new();
        for b in &req.pictures {
            if !(b.channels == 3 || b.channels == 4) {
                return Err(EngineError::InvalidInput(format!("DreamLite2 edits RGB or RGBA pictures, not {} channels", b.channels)));
            }
            for f in 0..b.count {
                let px = b.frame_f32(f);
                let rgb = px.chunks_exact(b.channels as usize).flat_map(|p| [p[0], p[1], p[2]]).map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect();
                pictures.push(diffusion::pipeline::DreamLite2Picture { rgb, width: b.width as usize, height: b.height as usize });
            }
        }
        let (mut width, mut height) = (req.width as usize, req.height as usize);
        if let Some(p) = pictures.first().filter(|_| req.match_picture) {
            (width, height) = diffusion::dreamlite2::edit_size(p.width, p.height);
        }
        let mut gen = self.gen();
        gen.ensure_dreamlite2(&req.files.model.path, &req.files.text_encoder.path, &req.files.vae.path).map_err(internal)?;
        let r = diffusion::pipeline::DreamLite2Request {
            prompt: req.prompt.clone(),
            negative: req.negative.clone(),
            width,
            height,
            seed: req.seed,
            images: req.batch_size as usize,
            steps: req.steps as usize,
            cfg: req.cfg as f32,
            image_cfg: req.image_cfg as f32,
            pictures,
        };
        let of = req.batch_size * req.steps;
        let mut done = 0;
        let images = gen
            .generate_dreamlite2(
                &r,
                |_, _| {
                    done += 1;
                    progress.progress(done, of);
                    !progress.interrupted()
                },
                None,
            )
            .map_err(internal)?;
        drop(gen);
        Ok(ImageBatch::from_u8(images.len() as u32, height as u32, width as u32, 3, images.concat()))
    }

    pub(crate) fn load_dreamlite2(&self, files: &DreamLite2Files) -> EngineResult<()> {
        check_file(files)?;
        self.gen().ensure_dreamlite2(&files.model.path, &files.text_encoder.path, &files.vae.path).map_err(internal)
    }
}
