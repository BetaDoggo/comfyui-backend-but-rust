//! Anima, its SnapRef adapters, and Refrain.

use diffusion::pipeline::{AnimaRequest, Cond, Prompt, RefrainPictures, RefrainRequest, SnapRefRequest};
use diffusion::preview;
use swarm_engine_api::*;

use crate::conds::{check_text_encoder_loras, conds, single_prompt, DeferredCond};
use crate::detect::{is_flux2_vae, is_h3_vae, is_ming_vae, is_qwen21_vae, Family};
use crate::pixels::rgb_f32;
use crate::sampling::{report, sampling, Plan};
use crate::settings::{ModelSettings, RefrainSettings};
use crate::{internal, unsupported, NativeEngine};

impl NativeEngine {
    pub(crate) fn sample_anima(&self, req: &SampleRequest, shape: (usize, usize, usize), settings: &ModelSettings, plan: &Plan, progress: &mut dyn ProgressSink)
        -> EngineResult<Vec<f32>> {
        let (batch, lh, lw) = shape;
        let mode = self.preview_mode(req);
        let file = req.model.source.as_ref().ok_or_else(|| unsupported("a model without a source file"))?;
        let sampling = sampling(req, settings, plan, batch)?;
        // every entry of both sides, as calc_cond_batch mixes them; SnapRef and the style reference act on each of the
        // side's evaluations as their wrappers do on each model call
        let positive = conds(&req.positive, Family::Anima, (lh, lw))?;
        let cond = positive[0].0;
        let text_encoder = &cond.text_encoder;
        let negative = if sampling.uses_negative() { conds(&req.negative, Family::Anima, (lh, lw))? } else { Vec::new() };
        for (c, _, _) in positive.iter().chain(&negative) {
            if c.text_encoder != *text_encoder {
                return Err(unsupported("conditioning entries from different text encoders"));
            }
            check_text_encoder_loras(cond, c)?;
        }
        let positive: Vec<Cond> = positive.into_iter().map(|(_, _, c)| c).collect();
        // unread at CFG 1
        let negative: Vec<Cond> = if negative.is_empty() {
            vec![Cond::plain(Prompt::new(Vec::new()))]
        } else {
            negative.into_iter().map(|(_, _, c)| c).collect()
        };
        let snapref = settings.snapref.as_deref().map(|p| self.snapref_request(p, cond)).transpose()?;
        if snapref.is_some() && settings.style.is_some() {
            return Err(unsupported("SnapRef and Broke Anima Style Reference on the same model"));
        }
        let refrain = self.refrain_request(&settings.refrain, cond)?;
        let steps = sampling.sigmas.len().saturating_sub(1);
        let style = settings.style.as_deref().map(|p| self.style_request(p, cond, steps, Family::Anima)).transpose()?;
        let mut gen = self.gen();
        gen.ensure_anima(&file.path).map_err(internal)?;
        gen.ensure_qwen3(text_encoder).map_err(internal)?;
        gen.set_int8_attention(settings.int8_attention);
        // --fp4-yolo's FP4 attention, unless the generation picked a backend
        gen.set_anima_fp4_attention(settings.fp4_attention || (self.fp4_yolo && !settings.attention_chosen)).map_err(internal)?;
        gen.set_loras(&settings.loras).map_err(internal)?;
        gen.set_text_encoder_loras(&cond.loras).map_err(internal)?;
        let r = AnimaRequest { positive, negative, width: lw * 8, height: lh * 8, sampling, noise: plan.noise(req, batch, (16, lh, lw)), snapref, style, refrain };
        let (latent, stats) = gen
            .sample_anima(&r, |step| report(mode, progress, batch, step, |x0| (preview::wan21(x0, lh, lw), lh, lw)), None)
            .map_err(internal)?;
        tracing::info!("anima: {batch} image(s): text {:.0} ms, sampling {:.0} ms", stats.text_ms, stats.sample_ms);
        Ok(latent)
    }

    /// The Refrain nodes' settings, None without any. `prompt` is the positive's conditioning, whose text encoder the
    /// pictures' empty prompt must share.
    fn refrain_request(&self, r: &RefrainSettings, prompt: &DeferredCond) -> EngineResult<Option<RefrainRequest>> {
        let Some(p) = &r.images else {
            if r.placement.is_some() {
                return Err(EngineError::InvalidInput("Refrain Placement needs Refrain Images with two characters before it".into()));
            }
            return Ok(r.passes.map(|n| RefrainRequest { passes: n as usize, pictures: None }));
        };
        let (cc, _) = single_prompt(&p.caption, Family::Anima)?;
        if cc.text_encoder != prompt.text_encoder {
            return Err(unsupported("a Refrain CLIP other than the prompt's text encoder"));
        }
        check_text_encoder_loras(prompt, cc)?;
        let vae = p.vae.source.as_ref().ok_or_else(|| unsupported("Refrain with the pixel-space VAE"))?;
        if is_qwen21_vae(vae) || is_ming_vae(vae) || is_flux2_vae(vae) || is_h3_vae(vae) {
            return Err(unsupported("Refrain with a VAE other than Anima's"));
        }
        let roles: Vec<&str> = p.roles.iter().map(String::as_str).collect();
        let strengths: Vec<f32> = p.references.iter().map(|(_, w)| *w as f32).collect();
        // the rules, before any picture is encoded
        diffusion::refrain::route(&roles, &p.mode, p.two_characters).map_err(|e| EngineError::InvalidInput(e.to_string()))?;
        let mut gen = self.gen();
        gen.ensure_vae(&vae.path).map_err(internal)?;
        let mut references = Vec::with_capacity(p.references.len());
        for (img, _) in &p.references {
            let (rgb, w, h) = diffusion::snapref::shrink(&rgb_f32(img), img.width as usize, img.height as usize, diffusion::refrain::MEGAPIXELS);
            references.push(gen.encode_image(&rgb, w, h, None).map_err(internal)?);
        }
        let mut pictures = RefrainPictures::new(references, &roles, &strengths, &p.mode, p.two_characters, p.fidelity as f32).map_err(internal)?;
        if let Some(placement) = r.placement {
            pictures = pictures.with_placement(placement).map_err(internal)?;
        }
        Ok(Some(RefrainRequest { passes: r.passes.map_or(diffusion::refrain::DEFAULT_PASSES, |n| n as usize), pictures: Some(pictures) }))
    }

    /// The SnapRef node's pictures, encoded as it does (`_encode_image`, after `_stitch` with `multi_layout` stitch), and
    /// its settings. `prompt` is the positive's conditioning, whose text encoder the caption must share.
    fn snapref_request(&self, p: &SnapRefPatch, prompt: &DeferredCond) -> EngineResult<SnapRefRequest> {
        let (cc, caption) = single_prompt(&p.caption, Family::Anima)?;
        if cc.text_encoder != prompt.text_encoder {
            return Err(unsupported("a SnapRef CLIP other than the prompt's text encoder"));
        }
        check_text_encoder_loras(prompt, cc)?;
        // style needs an adapter with a style branch, which the engine checks when it loads the adapter
        if let Some(m) = p.modes.iter().find(|m| !diffusion::snapref::MODES.contains(&m.as_str())) {
            return Err(EngineError::InvalidInput(format!("SnapRef mode {m}")));
        }
        if p.modes.len() != p.references.len() {
            return Err(EngineError::InvalidInput("SnapRef needs one mode per picture".into()));
        }
        if !p.mix && p.modes.windows(2).any(|w| w[0] != w[1]) {
            return Err(EngineError::InvalidInput("SnapRef pictures of different modes outside Mix".into()));
        }
        if p.stitch && p.modes.iter().any(|m| diffusion::snapref::DUO_MODES.contains(&m.as_str())) {
            return Err(EngineError::InvalidInput("SnapRef's two characters reads one picture per character, not stitched".into()));
        }
        if p.mix && (p.stitch || p.ref_in_uncond || p.ref_guidance.is_some()) {
            return Err(unsupported("SnapRef Mix with stitch, ref_in_uncond or reference guidance"));
        }
        if p.mix && p.references.len() > diffusion::snapref::MIX_PICTURES {
            return Err(EngineError::InvalidInput(format!("SnapRef Mix takes at most {} pictures", diffusion::snapref::MIX_PICTURES)));
        }
        if !(0.25..=2.0).contains(&p.ref_megapixels) {
            return Err(EngineError::InvalidInput(format!("ref_megapixels {} (0.25 to 2)", p.ref_megapixels)));
        }
        let vae = p.vae.source.as_ref().ok_or_else(|| unsupported("SnapRef with the pixel-space VAE"))?;
        if is_qwen21_vae(vae) || is_ming_vae(vae) || is_flux2_vae(vae) || is_h3_vae(vae) {
            return Err(unsupported("SnapRef with a VAE other than Anima's"));
        }
        let mut pictures: Vec<(Vec<f32>, usize, usize)> =
            p.references.iter().map(|(img, _)| (rgb_f32(img), img.width as usize, img.height as usize)).collect();
        let mut weights: Vec<f64> = p.references.iter().map(|(_, w)| *w).collect();
        let mut modes = p.modes.clone();
        if p.stitch && pictures.len() > 1 {
            pictures = vec![diffusion::snapref::stitch(&pictures)];
            weights = vec![1.0];
            modes.truncate(1);
        }
        let mut gen = self.gen();
        gen.ensure_vae(&vae.path).map_err(internal)?;
        let mut references = Vec::with_capacity(pictures.len());
        for (rgb, w, h) in &pictures {
            let (rgb, w, h) = diffusion::snapref::shrink(rgb, *w, *h, p.ref_megapixels);
            references.push(gen.encode_image(&rgb, w, h, None).map_err(internal)?);
        }
        Ok(SnapRefRequest {
            adapter: p.adapter.path.clone(),
            references,
            biases: weights.iter().map(|w| (p.strength + w.ln()) as f32).collect(),
            modes,
            mix: p.mix,
            caption,
            in_uncond: p.ref_in_uncond,
            uncond_bias: (p.fidelity < 1.0 && !p.ref_in_uncond).then(|| (1.0 - p.fidelity).max(1e-6).ln() as f32),
        })
    }
}
