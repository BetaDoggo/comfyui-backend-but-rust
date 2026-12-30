//! Krea 2.

use diffusion::pipeline::{Cond, KreaEntry, KreaRequest, Prompt, Reference};
use diffusion::preview;
use swarm_engine_api::*;

use crate::conds::{check_text_encoder_loras, conds, entry_references, DeferredCond};
use crate::detect::Family;
use crate::sampling::{report, sampling, Plan};
use crate::settings::ModelSettings;
use crate::{internal, unsupported, NativeEngine};

/// Krea 2's reference latents of one conditioning entry, and whether they take `index_timestep_zero`.
fn krea_references(m: &CondMeta) -> EngineResult<(Vec<Reference>, bool)> {
    let timestep_zero = match m.reference_latents_method.as_deref() {
        // the model reads them only with a method, as ComfyUI's Krea 2 has no default one
        None => return Ok((Vec::new(), false)),
        Some("index") => false,
        Some("index_timestep_zero") => true,
        Some(method) => return Err(unsupported(format!("reference latent method {method}"))),
    };
    Ok((entry_references(m, Family::Krea2)?, timestep_zero))
}

/// `SwarmAttnTokenWeights` on Krea 2: its conditioning's first entry, whose first chunk's `attn_token_weights` pairs the
/// pipeline works out. `None` when that entry has no weights, so the node leaves the model alone.
fn krea_attn_token_weights(c: &Conditioning, positive: &DeferredCond) -> EngineResult<Option<KreaEntry>> {
    let e = c.entries.first().ok_or_else(|| unsupported("SwarmAttnTokenWeights with an empty conditioning"))?;
    let cond = e.embedding.downcast_ref::<DeferredCond>().ok_or_else(|| unsupported("SwarmAttnTokenWeights on conditioning from another text encoder"))?;
    if cond.text_encoder != positive.text_encoder {
        return Err(unsupported("SwarmAttnTokenWeights on another text encoder's conditioning"));
    }
    let pieces = cond.prompt.clone().map_err(unsupported)?;
    let piece = pieces.into_iter().next().ok_or_else(|| unsupported("SwarmAttnTokenWeights with an empty prompt"))?;
    // only SwarmTextEncodeAdvanced records weights
    if !cond.leaves || piece.chunks.iter().flatten().all(|(_, w)| *w == 1.0) {
        return Ok(None);
    }
    let mut entry = KreaEntry::new(Prompt { chunks: piece.chunks, leaves: true, scale: 1.0 }, cond.images.clone());
    entry.leaves = true;
    Ok(Some(entry))
}

impl NativeEngine {
    pub(crate) fn sample_krea(&self, req: &SampleRequest, shape: (usize, usize, usize), settings: &ModelSettings, plan: &Plan, progress: &mut dyn ProgressSink)
        -> EngineResult<Vec<f32>> {
        let (batch, lh, lw) = shape;
        let mode = self.preview_mode(req);
        let file = req.model.source.as_ref().ok_or_else(|| unsupported("a model without a source file"))?;
        let sampling = sampling(req, settings, plan, batch)?;
        let positive = conds(&req.positive, Family::Krea2, (lh, lw))?;
        let negative = if sampling.uses_negative() { conds(&req.negative, Family::Krea2, (lh, lw))? } else { Vec::new() };
        // one text encoder, with one set of LoRAs, encodes every entry
        let cond = positive[0].0;
        for (c, _, _) in positive.iter().chain(&negative) {
            if c.text_encoder != cond.text_encoder {
                return Err(unsupported("prompts from different text encoders"));
            }
            check_text_encoder_loras(cond, c)?;
        }
        let entry = |(c, m, cond): (&DeferredCond, &CondMeta, Cond)| -> EngineResult<KreaEntry> {
            let (references, timestep_zero) = krea_references(m)?;
            Ok(KreaEntry { cond, leaves: c.leaves, images: c.images.clone(), references, timestep_zero })
        };
        let positive = positive.into_iter().map(entry).collect::<EngineResult<Vec<_>>>()?;
        let negative = negative.into_iter().map(entry).collect::<EngineResult<Vec<_>>>()?;
        let attn_token_weights = settings.attn_token_weights.as_ref().map(|c| krea_attn_token_weights(c, cond)).transpose()?.flatten();
        let steps = sampling.sigmas.len().saturating_sub(1);
        let style = settings.style.as_deref().map(|p| self.style_request(p, cond, steps, Family::Krea2)).transpose()?;
        let mut gen = self.gen();
        gen.ensure_krea(&file.path).map_err(internal)?;
        gen.ensure_te(&cond.text_encoder).map_err(internal)?;
        gen.set_int8_attention(settings.int8_attention);
        gen.set_loras(&settings.loras).map_err(internal)?;
        gen.set_text_encoder_loras(&cond.loras).map_err(internal)?;
        let r = KreaRequest {
            positive,
            negative,
            seed: req.noise_seed,
            width: lw * 8,
            height: lh * 8,
            sampling,
            noise: Some(plan.noise(req, batch, (16, lh, lw))),
            attn_token_weights,
            style,
        };
        let (latent, stats) = gen
            .sample_krea(&r, |step| report(mode, progress, batch, step, |x0| (preview::wan21(x0, lh, lw), lh, lw)), None)
            .map_err(internal)?;
        tracing::info!("krea2: {batch} image(s): text {:.0} ms, sampling {:.0} ms", stats.text_ms, stats.sample_ms);
        Ok(latent)
    }
}
