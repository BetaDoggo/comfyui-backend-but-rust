//! Ideogram 4.6. Its latents are Flux 2's outside the sampler, as ComfyUI's `LATENT` holds them: the model's own scale
//! (`process_in`) applies only while sampling, so VAE nodes, latent ops and reference latents need nothing of their own.

use diffusion::ideogram;
use diffusion::pipeline::{Cond, IdeogramRequest, Reference};
use diffusion::preview;
use swarm_engine_api::*;

use crate::conds::{check_text_encoder_loras, conds, entry_references, DeferredCond};
use crate::detect::Family;
use crate::sampling::{report, sampling, Plan};
use crate::settings::ModelSettings;
use crate::{internal, unsupported, NativeEngine};

/// An entry's reference latents, at the model's scale.
fn ideogram_references(m: &CondMeta) -> EngineResult<Vec<Reference>> {
    let mut refs = entry_references(m, Family::Ideogram)?;
    for r in &mut refs {
        ideogram::latent_in(&mut r.latent, r.height * r.width);
    }
    Ok(refs)
}

impl NativeEngine {
    /// Ideogram 4.6: text to image, and edits of the reference latents `ReferenceLatent` gives each conditioning entry.
    pub(crate) fn sample_ideogram(&self, req: &SampleRequest, shape: (usize, usize, usize), settings: &ModelSettings, plan: &Plan, progress: &mut dyn ProgressSink)
        -> EngineResult<Vec<f32>> {
        let (batch, lh, lw) = shape;
        let mode = self.preview_mode(req);
        let file = req.model.source.as_ref().ok_or_else(|| unsupported("a model without a source file"))?;
        if !settings.loras.is_empty() {
            return Err(unsupported("LoRAs on Ideogram 4.6's diffusion model"));
        }
        let mut sampling = sampling(req, settings, plan, batch)?;
        if let Some(l) = &mut sampling.latent {
            ideogram::latent_in(l, lh * lw);
        }
        let positive = conds(&req.positive, Family::Ideogram, (lh, lw))?;
        let negative = if sampling.uses_negative() { conds(&req.negative, Family::Ideogram, (lh, lw))? } else { Vec::new() };
        let first = positive[0].0;
        for (c, ..) in positive.iter().chain(&negative) {
            if c.text_encoder != first.text_encoder {
                return Err(unsupported("conditioning entries from different text encoders"));
            }
            check_text_encoder_loras(first, c)?;
        }
        let references = |side: &[(&DeferredCond, &CondMeta, Cond)]| side.iter().map(|(_, m, _)| ideogram_references(m)).collect::<EngineResult<Vec<_>>>();
        let (pos_refs, neg_refs) = (references(&positive)?, references(&negative)?);
        // SwarmTextEncodeAdvanced's images, which ComfyUI's Qwen3-VL tokenizer puts in front of the prompt
        let pictures = |side: &[(&DeferredCond, &CondMeta, Cond)]| side.iter().map(|(c, ..)| c.images.clone()).collect::<Vec<_>>();
        let (pos_pics, neg_pics) = (pictures(&positive), pictures(&negative));
        let mut gen = self.gen();
        gen.ensure_ideogram(&file.path).map_err(internal)?;
        gen.ensure_te(&first.text_encoder).map_err(internal)?;
        gen.set_int8_attention(settings.int8_attention);
        gen.set_loras(&settings.loras).map_err(internal)?;
        gen.set_text_encoder_loras(&first.loras).map_err(internal)?;
        let r = IdeogramRequest {
            positive: positive.into_iter().map(|(.., c)| c).collect(),
            negative: negative.into_iter().map(|(.., c)| c).collect(),
            width: lw * 16,
            height: lh * 16,
            sampling,
            noise: plan.noise(req, batch, (ideogram::CH, lh, lw)),
            references: [pos_refs, neg_refs],
            pictures: [pos_pics, neg_pics],
        };
        let preview = |x0: &[f32]| {
            let mut v = x0.to_vec();
            ideogram::latent_out(&mut v, lh * lw);
            (preview::flux2(&v, lh, lw), lh * 2, lw * 2)
        };
        let (mut latent, stats) = gen.sample_ideogram(&r, |step| report(mode, progress, batch, step, preview), None).map_err(internal)?;
        ideogram::latent_out(&mut latent, lh * lw);
        tracing::info!("ideogram 4.6: {batch} image(s): text {:.0} ms, sampling {:.0} ms", stats.text_ms, stats.sample_ms);
        Ok(latent)
    }
}
