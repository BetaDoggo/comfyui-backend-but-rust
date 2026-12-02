//! Beers-CPT, which holds its own text model, vision tower and sampler and draws in pixels.

use swarm_engine_api::*;

use crate::detect::beers_file;
use crate::{internal, NativeEngine};

fn check_file(model: &ModelFile) -> EngineResult<()> {
    if !beers_file(&model.path) {
        return Err(EngineError::InvalidInput(format!("{} isn't a shard of Beers-CPT (its folder holds both shards)", model.name)));
    }
    Ok(())
}

impl NativeEngine {
    pub(crate) fn generate_beers(&self, req: &BeersImageRequest, progress: &mut dyn ProgressSink) -> EngineResult<ImageBatch> {
        check_file(&req.model)?;
        if !req.width.is_multiple_of(32) || !req.height.is_multiple_of(32) || req.width == 0 || req.height == 0 {
            return Err(EngineError::InvalidInput("Beers-CPT needs width and height positive multiples of 32".into()));
        }
        if req.batch_size == 0 || req.steps == 0 {
            return Err(EngineError::InvalidInput("Beers-CPT needs at least one image and one step".into()));
        }
        for (name, v, min) in [("cfg", req.cfg, 1.0), ("image_cfg", req.image_cfg, 1.0), ("shift", req.shift, f64::MIN_POSITIVE), ("kappa", req.kappa, 0.0)] {
            if !(v.is_finite() && v >= min) {
                return Err(EngineError::InvalidInput(format!("Beers-CPT's {name} must be at least {min}, not {v}")));
            }
        }
        // every frame of every input is a picture, its alpha dropped as the model's own convert("RGB") does
        let mut pictures = Vec::new();
        for b in &req.pictures {
            if !(b.channels == 3 || b.channels == 4) {
                return Err(EngineError::InvalidInput(format!("Beers-CPT edits RGB or RGBA pictures, not {} channels", b.channels)));
            }
            for f in 0..b.count {
                let px = b.frame_f32(f);
                let rgb: Vec<f32> = px.chunks_exact(b.channels as usize).flat_map(|p| [p[0], p[1], p[2]]).collect();
                pictures.push(diffusion::beers::Picture::new(&rgb, b.width as usize, b.height as usize).map_err(internal)?);
            }
        }
        let edit = !pictures.is_empty();
        let mut gen = self.gen();
        gen.ensure_beers(&req.model.path).map_err(internal)?;
        let r = diffusion::pipeline::BeersRequest {
            prompt: req.prompt.clone(),
            negative: req.negative.clone(),
            width: req.width as usize,
            height: req.height as usize,
            seed: req.seed,
            images: req.batch_size as usize,
            steps: req.steps as usize,
            shift: req.shift,
            cfg: req.cfg as f32,
            image_cfg: if edit { req.image_cfg as f32 } else { 1.0 },
            kappa: req.kappa,
            pictures,
            noise: None,
        };
        let images = gen
            .generate_beers(
                &r,
                |done, of| {
                    progress.progress(done as u32, of as u32);
                    !progress.interrupted()
                },
                None,
            )
            .map_err(internal)?;
        drop(gen);
        let (w, h) = (req.width, req.height);
        Ok(ImageBatch::from_u8(images.len() as u32, h, w, 3, images.concat()))
    }

    pub(crate) fn load_beers(&self, model: &ModelFile) -> EngineResult<()> {
        check_file(model)?;
        self.gen().ensure_beers(&model.path).map_err(internal)
    }
}
