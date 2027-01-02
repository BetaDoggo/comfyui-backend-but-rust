//! MAGI-2 with one fixed set of experts: video with sound from a prompt (see [`crate::magi2`]). Its text encoder and
//! decoders are its own, and each is loaded for its part of a request only: none of them fits beside the model on a small
//! card, and the encoder's prompts are kept.

use super::{feedback, remember, touch, FamilyState, Generator, Kind, SharedTe, CONTEXTS};
use crate::cuda::Stream;
use crate::magi2::{self, Dit, Shape};
use crate::magi2te::TextEncoder;
use crate::magi2vae::{AudioDecoder, VideoDecoder};
use crate::{lora, offload, st};
use anyhow::{ensure, Context as _, Result};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

pub struct Magi2Request {
    pub prompt: String,
    /// Multiples of 16.
    pub width: usize,
    pub height: usize,
    /// The clip has at least this many: see [`Shape::new`].
    pub frames: usize,
    /// 12.5 or 25.
    pub fps: f64,
    pub seed: u64,
    /// None: 8 with a LoRA, which is there to need fewer, and else 16.
    pub steps: Option<usize>,
    /// The schedules' shifts, the video's and the sound's.
    pub shifts: (f64, f64),
    pub te: PathBuf,
    pub vae: PathBuf,
    pub audio_vae: PathBuf,
}

pub struct Magi2Clip {
    /// RGB8 [height][width][3] each.
    pub frames: Vec<Vec<u8>>,
    /// Left and right at [`magi2::AUDIO_RATE`].
    pub sound: [Vec<f32>; 2],
}

#[derive(Default)]
pub(super) struct Magi2 {
    model: Option<(PathBuf, Dit)>,
    /// Latest prompts' features by encoder and text, in RAM, most recent last.
    prompts: Vec<((PathBuf, String), Arc<Vec<f32>>)>,
}

impl FamilyState for Magi2 {
    fn set_loras(&mut self, loras: &[lora::Lora], st: &Stream) -> Result<()> {
        match &mut self.model {
            Some((_, m)) => m.set_loras(loras, st),
            None => super::nothing_for(loras, "MAGI-2 model"),
        }
    }

    fn set_text_encoder_loras(&mut self, _shared: Option<&mut SharedTe>, loras: &[lora::Lora], _st: &Stream) -> Result<()> {
        if !loras.is_empty() {
            return Err(lora::Unsupported("LoRAs on MAGI-2's text encoder".into()).into());
        }
        Ok(())
    }

    fn clear_prompts(&mut self) {
        self.prompts.clear();
    }

    /// Always flash: the sinks need the scores' log-sum-exp, which int8 attention doesn't give.
    fn set_int8_attention(&mut self, _on: bool) {}

    fn blocks(&mut self) -> Option<(&mut offload::WeightSet, &st::SafeTensors)> {
        self.model.as_mut().map(|(_, m)| m.blocks())
    }

    fn idle(&mut self) -> Result<()> {
        match &mut self.model {
            Some((_, m)) => m.park(),
            None => Ok(()),
        }
    }
}

impl Generator {
    /// Load MAGI-2 unless `path` is loaded, without LoRAs.
    pub fn ensure_magi2(&mut self, path: &Path) -> Result<()> {
        // before `enter`, which unloads the model in use
        magi2::check_unlocked()?;
        self.enter(Kind::Magi2)?;
        let super::Family::Magi2(f) = &mut self.family else { unreachable!() };
        if f.model.as_ref().is_some_and(|(p, _)| p == path) {
            return Ok(());
        }
        f.model = None;
        crate::cuda::trim_pool()?;
        let t0 = Instant::now();
        let mut m = Dit::load(path, self.env.threads, &self.env.st)?;
        m.attn_variant = self.env.attn_variant;
        eprintln!("MAGI-2 ready in {:.1}s", t0.elapsed().as_secs_f64());
        f.model = Some((path.to_path_buf(), m));
        Ok(())
    }

    /// The request's clip. `progress(step, of)` hears each step and stops the run with [`super::Cancelled`] by returning
    /// false.
    pub fn generate_magi2(&mut self, r: &Magi2Request, progress: impl FnMut(usize, usize) -> bool) -> Result<Magi2Clip> {
        self.env.check_size_of(r.width, r.height, magi2::STRIDE)?;
        let shape = Shape::new(r.width, r.height, r.frames, r.fps)?;
        ensure!(r.shifts.0 > 0.0 && r.shifts.1 > 0.0 && r.shifts.0.is_finite() && r.shifts.1.is_finite(), "MAGI-2's shifts are above 0");
        ensure!(r.steps != Some(0), "MAGI-2 needs at least one step");
        let st = &self.env.st;
        let super::Family::Magi2(f) = &mut self.family else { anyhow::bail!("no MAGI-2 model loaded") };
        let (_, m) = f.model.as_mut().context("no MAGI-2 model loaded")?;
        let steps = r.steps.unwrap_or(if m.has_loras() { magi2::STEPS_TURBO } else { magi2::STEPS });

        let key = (r.te.clone(), r.prompt.clone());
        if !touch(&mut f.prompts, |(k, _)| *k == key) {
            let t0 = Instant::now();
            // the encoder streams through the VRAM the model's layers have now
            m.park()?;
            st.sync()?;
            crate::cuda::trim_pool()?;
            let mut te = TextEncoder::load(&r.te, self.env.threads)?;
            let v = te.encode(&r.prompt, |i, of| feedback::update("encode_prompt", i, of).is_ok(), st)?;
            st.sync()?;
            drop(te);
            crate::cuda::trim_pool()?;
            eprintln!("MAGI-2 prompt: {} tokens in {:.1}s", v.len() / magi2::TEXT_C, t0.elapsed().as_secs_f64());
            remember(&mut f.prompts, (key, Arc::new(v)), CONTEXTS);
        }
        let features = f.prompts.last().unwrap().1.clone();
        let t0 = Instant::now();
        let text = m.embed(&features, st)?;
        let need = m.need(shape.video() + shape.audio + text.len);
        let (blocks, file) = m.blocks();
        self.env.rebalance(blocks, file, need, false)?;
        let latents = magi2::sample(m, magi2::noise(r.seed, &shape), &shape, &text, steps, r.shifts, progress, st)?;
        drop(text);
        eprintln!("MAGI-2 sampled {} frames in {:.1}s", shape.frames(), t0.elapsed().as_secs_f64());

        let t0 = Instant::now();
        m.park()?;
        st.sync()?;
        crate::cuda::trim_pool()?;
        let sound = AudioDecoder::load(&r.audio_vae)?.decode(&latents.audio, st)?;
        crate::cuda::trim_pool()?;
        let frames = VideoDecoder::load(&r.vae, true, st)?.decode(&latents.video, &shape, |i, of| feedback::update("decode_video", i, of).is_ok(), st)?;
        st.sync()?;
        crate::cuda::trim_pool()?;
        // the sound's last latent may run past the last frame
        let samples = (frames.len() as f64 / r.fps * magi2::AUDIO_RATE as f64).round() as usize;
        let sound = sound.map(|mut c| {
            c.truncate(samples);
            c
        });
        eprintln!("MAGI-2 decoded in {:.1}s", t0.elapsed().as_secs_f64());
        Ok(Magi2Clip { frames, sound })
    }
}
