//! LTX 2.5: video with sound from a prompt, and from pictures it starts with (see [`crate::ltx`]). Its text encoder and
//! VAEs are loaded for their part of a request only: none of them fits beside the model on a small card. Encoded prompts
//! are kept.

use super::{feedback, regions, remember, run_sampler, touch, Cond, FamilyState, Generator, Kind, Sampling, SharedTe, Side, Stats, Step, CONTEXTS, PLAIN};
use crate::cuda::{DevBuf, Stream};
use crate::ltx::{self, Context, Dit, Mask, Shape};
use crate::ltxte::TextEncoder;
use crate::ltxvae::{AudioVae, VideoVae};
use crate::samplers::ModelSampling;
use crate::st::f32_bytes;
use crate::{lora, offload, st};
use anyhow::{bail, ensure, Context as _, Result};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

pub struct LtxRequest {
    pub positive: Vec<Cond>,
    /// Read only under guidance, which the distilled model does without.
    pub negative: Vec<Cond>,
    pub shape: Shape,
    /// Its latent, and the mask of what is denoised, hold the video's values and then the sound's, as `noise` does.
    pub sampling: Sampling,
    pub noise: Vec<f32>,
    pub te: PathBuf,
}

#[derive(Default)]
pub(super) struct Ltx {
    model: Option<(PathBuf, Dit)>,
    /// Latest prompts as the model reads them, by encoder and text, in RAM, most recent last.
    prompts: Vec<((PathBuf, String), Arc<Vec<u8>>)>,
}

impl FamilyState for Ltx {
    fn set_loras(&mut self, loras: &[lora::Lora], _st: &Stream) -> Result<()> {
        match &mut self.model {
            Some((_, m)) => m.set_loras(loras),
            None => super::nothing_for(loras, "LTX 2.5 model"),
        }
    }

    fn set_text_encoder_loras(&mut self, _shared: Option<&mut SharedTe>, loras: &[lora::Lora], _st: &Stream) -> Result<()> {
        if !loras.is_empty() {
            return Err(lora::Unsupported("LoRAs on LTX 2.5's text encoder".into()).into());
        }
        Ok(())
    }

    fn clear_prompts(&mut self) {
        self.prompts.clear();
    }

    fn set_int8_attention(&mut self, on: bool) {
        if let Some((_, m)) = &mut self.model {
            if m.int8_attention != on {
                // the connectors a prompt goes through attend too
                self.prompts.clear();
                m.int8_attention = on;
            }
        }
    }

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

/// A prompt's text. ComfyUI gives Gemma no weights, so there are none to apply here.
fn text_of(c: &Cond) -> Result<String> {
    match c.prompt.chunks.as_slice() {
        [segments] if c.prompt.scale == 1.0 && segments.iter().all(|(_, w)| *w == 1.0) => Ok(segments.iter().map(|(t, _)| t.as_str()).collect()),
        _ => Err(lora::Unsupported("prompt weights, <break> and scaled conditioning on LTX 2.5".into()).into()),
    }
}

/// What [`Sampling::inpaint`] denoises of each frame and of the sound. Its values are the same over a frame.
fn mask_of(values: &[f32], shape: &Shape) -> Result<Mask> {
    let cells = shape.h * shape.w;
    let refuse = || lora::Unsupported("a mask over part of a frame or of the sound on LTX 2.5: it keeps or changes whole frames, and all of the sound".into());
    let (video, audio) = values.split_at(shape.video_len());
    let frames: Vec<f32> = (0..shape.t).map(|t| video[t * cells]).collect();
    if video.iter().enumerate().any(|(i, v)| *v != frames[i / cells % shape.t]) || audio.iter().any(|v| *v != audio[0]) {
        return Err(refuse().into());
    }
    Ok(Mask { frames, audio: audio[0] })
}

impl Generator {
    /// Load LTX 2.5 unless `path` is loaded, without LoRAs.
    pub fn ensure_ltx(&mut self, path: &Path) -> Result<()> {
        self.enter(Kind::Ltx)?;
        let super::Family::Ltx(f) = &mut self.family else { unreachable!() };
        if f.model.as_ref().is_some_and(|(p, _)| p == path) {
            return Ok(());
        }
        // a file's connectors made the prompts kept
        f.prompts.clear();
        f.model = None;
        crate::cuda::trim_pool()?;
        let t0 = Instant::now();
        let mut m = Dit::load(path, self.env.threads, &self.env.st)?;
        m.attn_variant = self.env.attn_variant;
        m.int8_attention = self.env.int8_attn;
        eprintln!("LTX 2.5 ready in {:.1}s", t0.elapsed().as_secs_f64());
        f.model = Some((path.to_path_buf(), m));
        Ok(())
    }

    /// The request's latents, the video's [128][t][h][w] and then the sound's [8][audio][16]. `progress` hears each step
    /// and stops the run with [`super::Cancelled`] by returning false.
    pub fn sample_ltx(&mut self, r: &LtxRequest, mut progress: impl FnMut(Step) -> bool) -> Result<(Vec<f32>, Stats)> {
        let shape = r.shape;
        let n = shape.video_len() + shape.audio_len();
        ensure!(r.noise.len() == n, "{} noise values for a clip of {n}", r.noise.len());
        ensure!(!r.positive.is_empty(), "LTX 2.5 needs a prompt");
        let mask = match &r.sampling.inpaint {
            Some(i) if i.differential.is_some() => return Err(lora::Unsupported("DifferentialDiffusion on LTX 2.5".into()).into()),
            Some(i) => {
                ensure!(i.mask.len() == n && r.sampling.latent.is_some(), "a mask needs the latent it keeps");
                Some(mask_of(&i.mask, &shape)?)
            }
            None => None,
        };
        if r.positive.iter().chain(&r.negative).any(|c| c.region.mask.is_some()) {
            return Err(lora::Unsupported("regional prompts on LTX 2.5".into()).into());
        }
        let st = &self.env.st;
        let super::Family::Ltx(f) = &mut self.family else { bail!("no LTX 2.5 model loaded") };
        let (_, m) = f.model.as_mut().context("no LTX 2.5 model loaded")?;
        let mut stats = Stats::default();

        let t0 = Instant::now();
        let guided = r.sampling.uses_negative();
        let sides = [&r.positive, &r.negative].map(|side| side.iter().map(text_of).collect::<Result<Vec<_>>>());
        let [positive, negative] = sides;
        let sides = [positive?, if guided { negative? } else { Vec::new() }];
        let mut texts: Vec<&String> = Vec::new();
        for text in sides.iter().flatten() {
            if !texts.contains(&text) {
                texts.push(text);
            }
        }
        let missing: Vec<&String> = texts.iter().copied().filter(|t| !f.prompts.iter().any(|((te, p), _)| *te == r.te && p == *t)).collect();
        if !missing.is_empty() {
            // the encoder streams through the VRAM the model's layers have now
            m.park()?;
            st.sync()?;
            crate::cuda::trim_pool()?;
            let mut te = TextEncoder::load(&r.te, self.env.threads)?;
            let features = missing.iter().map(|t| te.encode(t, |i, of| feedback::update("encode_prompt", i, of).is_ok(), st)).collect::<Result<Vec<_>>>()?;
            drop(te);
            st.sync()?;
            crate::cuda::trim_pool()?;
            for (text, features) in missing.into_iter().zip(features) {
                let v = m.connect(&features, st)?;
                remember(&mut f.prompts, ((r.te.clone(), text.clone()), Arc::new(v)), CONTEXTS.max(texts.len()));
            }
            st.sync()?;
            crate::cuda::trim_pool()?;
        }
        let mut contexts = Vec::with_capacity(texts.len());
        for text in &texts {
            ensure!(touch(&mut f.prompts, |((te, p), _)| *te == r.te && p == *text), "an encoded prompt left the cache");
            contexts.push(Context::new(&f.prompts.last().unwrap().1, st)?);
        }
        let which = |side: Side| -> Option<usize> {
            let text = sides[usize::from(side.negative)].get(side.entry)?;
            texts.iter().position(|t| *t == text)
        };
        stats.text_ms = t0.elapsed().as_secs_f64() * 1e3;

        m.prepare(&r.sampling.sigmas[..r.sampling.sigmas.len().saturating_sub(1)], mask.as_ref())?;
        let need = Dit::need(&shape);
        let (blocks, file) = m.blocks();
        self.env.rebalance(blocks, file, need, false)?;
        let mut model = |x: &DevBuf, den: &DevBuf, sigma: f32, side: Side, _: usize| -> Result<()> {
            let text = &contexts[which(side).context("no such conditioning entry")?];
            let mut x = crate::ltxvae::read(x, n, st)?;
            if let (Some(i), Some(latent)) = (&r.sampling.inpaint, &r.sampling.latent) {
                // what is kept goes in as it is, at a time of its own, and not noised as the sampler has it
                let noised = r.sampling.model_sampling.noise_scaling(sigma, &r.noise, Some(latent), false);
                for j in 0..n {
                    x[j] += (latent[j] - noised[j]) * (1.0 - i.mask[j]);
                }
            }
            let v = m.forward(&x, &shape, mask.as_ref(), sigma, text, st)?;
            let time = |j: usize| match &mask {
                Some(k) if j < shape.video_len() => k.frames[j / (shape.h * shape.w) % shape.t] * sigma,
                Some(k) => k.audio * sigma,
                None => sigma,
            };
            let out: Vec<f32> = (0..n).map(|j| x[j] - v[j] * time(j)).collect();
            ensure!(out.iter().all(|v| v.is_finite()), "LTX 2.5 gave values that aren't numbers");
            den.upload(0, &f32_bytes(&out), st)
        };
        let negative = if guided { regions(&r.negative) } else { PLAIN.to_vec() };
        let out = run_sampler(&r.sampling, &r.noise, [&regions(&r.positive), &negative], st, &mut stats, &mut model, &mut progress)?;
        Ok((out, stats))
    }

    /// The RGB frames, 0 to 255, of video latents [128][t][h][w].
    pub fn decode_ltx(&mut self, vae: &Path, latents: &[f32], shape: (usize, usize, usize), progress: impl FnMut(usize, usize) -> bool) -> Result<Vec<Vec<u8>>> {
        self.ltx_makes_room()?;
        let frames = VideoVae::load(vae)?.decode(latents, shape, progress, &self.env.st)?;
        self.env.st.sync()?;
        crate::cuda::trim_pool()?;
        Ok(frames)
    }

    /// The left and right channels at [`ltx::AUDIO_RATE`] of audio latents [8][t][16].
    pub fn decode_ltx_audio(&mut self, vae: &Path, latents: &[f32]) -> Result<[Vec<f32>; 2]> {
        self.ltx_makes_room()?;
        let sound = AudioVae::load(vae)?.decode(latents, &self.env.st)?;
        self.env.st.sync()?;
        crate::cuda::trim_pool()?;
        Ok(sound)
    }

    /// The latents [128][t][height / 32][width / 32] of 8n + 1 pictures, RGB from 0 to 1.
    pub fn encode_ltx(&mut self, vae: &Path, frames: &[&[f32]], width: usize, height: usize) -> Result<Vec<f32>> {
        self.ltx_makes_room()?;
        let z = VideoVae::load(vae)?.encode(frames, width, height, &self.env.st)?;
        self.env.st.sync()?;
        crate::cuda::trim_pool()?;
        Ok(z)
    }

    /// Before a VAE: whatever model is loaded gives its VRAM back.
    fn ltx_makes_room(&mut self) -> Result<()> {
        self.env.st.sync()?;
        self.idle()?;
        crate::cuda::trim_pool()
    }
}

/// The sigmas and sampler LTX 2.5 was distilled on, unless the caller names others.
pub fn ltx_sampling(sampler: Option<&str>, scheduler: Option<&str>, steps: Option<usize>, cfg: f64, seed: u64, (lw, lh): (usize, usize)) -> Result<Sampling> {
    let ms = ModelSampling::Flux { shift: ltx::SHIFT };
    let sampler = sampler.unwrap_or(ltx::SAMPLER);
    let steps = steps.unwrap_or(ltx::SIGMAS.len() - 1);
    let scheduler = scheduler.unwrap_or(if steps + 1 == ltx::SIGMAS.len() { "ltx25" } else { "simple" });
    Sampling::new(sampler, scheduler, ms, steps, cfg, seed, (lw, lh))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masks_keep_whole_frames() {
        let shape = Shape::new(64, 64, 9, 24.0).unwrap();
        let n = shape.video_len() + shape.audio_len();
        let cells = shape.h * shape.w;
        let mut v: Vec<f32> = (0..n).map(|i| if i < shape.video_len() && i / cells % shape.t == 0 { 0.3 } else { 1.0 }).collect();
        assert_eq!(mask_of(&v, &shape).unwrap(), Mask { frames: vec![0.3, 1.0], audio: 1.0 });
        v[1] = 0.0;
        assert!(mask_of(&v, &shape).unwrap_err().is::<lora::Unsupported>());
    }

    #[test]
    fn the_distilled_steps_are_the_default() {
        let s = ltx_sampling(None, None, None, 1.0, 1, (24, 16)).unwrap();
        assert_eq!((s.sigmas.as_slice(), s.sampler.as_str()), (ltx::SIGMAS.as_slice(), "euler_ancestral"));
        let s = ltx_sampling(Some("euler"), None, Some(4), 1.0, 1, (24, 16)).unwrap();
        assert_eq!((s.sigmas.len(), s.sampler.as_str()), (5, "euler"));
        assert_ne!(ltx_sampling(None, Some("simple"), Some(8), 1.0, 1, (24, 16)).unwrap().sigmas, ltx::SIGMAS);
    }
}
