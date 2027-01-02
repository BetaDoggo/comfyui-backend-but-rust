//! MAGI-2 with one set of experts, which makes a video and its sound by its own schedules.

use swarm_engine_api::*;

use crate::detect::magi2_file;
use crate::{internal, NativeEngine};

fn check_file(files: &Magi2Files) -> EngineResult<()> {
    diffusion::magi2::check_unlocked().map_err(internal)?;
    if magi2_file(&files.model.path) {
        return Ok(());
    }
    if diffusion::st::SafeTensors::open(&files.model.path).is_ok_and(|s| diffusion::magi2::is_unpruned(|k| s.has(k))) {
        return Err(EngineError::Unsupported(diffusion::magi2::UNPRUNED.into()));
    }
    Err(EngineError::InvalidInput(format!("{} isn't a MAGI-2 file from tools/magi2_prune.py", files.model.name)))
}

impl NativeEngine {
    pub(crate) fn generate_magi2(&self, req: &Magi2VideoRequest, progress: &mut dyn ProgressSink) -> EngineResult<(ImageBatch, AudioData)> {
        check_file(&req.files)?;
        // what it can't make is the user's to change, not a fault in here
        diffusion::magi2::Shape::new(req.width as usize, req.height as usize, req.frames as usize, req.fps).map_err(|e| EngineError::InvalidInput(e.to_string()))?;
        if req.steps == 0 {
            return Err(EngineError::InvalidInput("MAGI-2 needs at least one step".into()));
        }
        for (name, v) in [("video_shift", req.video_shift), ("audio_shift", req.audio_shift)] {
            if !(v.is_finite() && v > 0.0) {
                return Err(EngineError::InvalidInput(format!("MAGI-2's {name} must be above 0, not {v}")));
            }
        }
        let loras: Vec<_> = req.lora.iter().filter(|(_, strength)| *strength != 0.0)
            .map(|(file, strength)| diffusion::lora::Lora { path: file.path.clone(), strength: *strength }).collect();
        let mut gen = self.gen();
        gen.ensure_magi2(&req.files.model.path).map_err(internal)?;
        gen.set_loras(&loras).map_err(internal)?;
        let r = diffusion::pipeline::Magi2Request {
            prompt: req.prompt.clone(),
            width: req.width as usize,
            height: req.height as usize,
            frames: req.frames as usize,
            fps: req.fps,
            seed: req.seed,
            steps: Some(req.steps as usize),
            shifts: (req.video_shift, req.audio_shift),
            te: req.files.text_encoder.path.clone(),
            vae: req.files.vae.path.clone(),
            audio_vae: req.files.audio_vae.path.clone(),
        };
        let clip = gen
            .generate_magi2(&r, |done, of| {
                progress.progress(done as u32, of as u32);
                !progress.interrupted()
            })
            .map_err(internal)?;
        drop(gen);
        let sound = AudioData { sample_rate: diffusion::magi2::AUDIO_RATE as u32, channels: clip.sound.into_iter().map(std::sync::Arc::new).collect() };
        Ok((ImageBatch::from_u8(clip.frames.len() as u32, req.height, req.width, 3, clip.frames.concat()), sound))
    }

    pub(crate) fn load_magi2(&self, files: &Magi2Files) -> EngineResult<()> {
        check_file(files)?;
        self.gen().ensure_magi2(&files.model.path).map_err(internal)
    }
}
