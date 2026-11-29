//! SenseNova U1.6.

use diffusion::pipeline::{Cond, SenseNovaRequest};
use diffusion::preview;
use swarm_engine_api::*;

use crate::conds::{conds, DeferredCond};
use crate::detect::Family;
use crate::sampling::{report, sampling, Plan};
use crate::settings::ModelSettings;
use crate::{internal, unsupported, NativeEngine};

/// A SenseNova entry's reference pictures, each frame of a batch one (`split_reference_batches`), RGB as
/// `preprocess_reference` takes it: the first three channels, or fewer repeated round.
fn sensenova_references(m: &CondMeta) -> EngineResult<Vec<diffusion::sensenova::Reference>> {
    let mut out = Vec::new();
    for b in &m.reference_images {
        if b.width < 16 || b.height < 16 {
            return Err(unsupported(format!("a {}x{} reference picture on SenseNova (16 pixels or more a side)", b.width, b.height)));
        }
        let c = b.channels as usize;
        for f in 0..b.count {
            let rgb = b.frame_f32(f).chunks_exact(c).flat_map(|px| [px[0], px[1 % c], px[2 % c]]).collect();
            out.push(diffusion::sensenova::Reference { width: b.width as usize, height: b.height as usize, rgb });
        }
    }
    Ok(out)
}

impl NativeEngine {
    /// SenseNova U1.6 text to image and edits: each conditioning entry's prompt, with its reference pictures, runs through
    /// the checkpoint's text tower once, and the generation tower samples the pixels against its keys and values.
    pub(crate) fn sample_sensenova(&self, req: &SampleRequest, shape: (usize, usize, usize), settings: &ModelSettings, plan: &Plan, progress: &mut dyn ProgressSink)
        -> EngineResult<Vec<f32>> {
        let (batch, height, width) = shape;
        let mode = self.preview_mode(req);
        let file = req.model.source.as_ref().ok_or_else(|| unsupported("a model without a source file"))?;
        let sampling = sampling(req, settings, plan, batch)?;
        let positive = conds(&req.positive, Family::SenseNova, (height, width))?;
        let negative = if sampling.uses_negative() { conds(&req.negative, Family::SenseNova, (height, width))? } else { Vec::new() };
        let first = positive[0].0;
        for (c, ..) in positive.iter().chain(&negative) {
            if c.text_encoder != first.text_encoder {
                return Err(unsupported("conditioning entries from different text encoders"));
            }
            if !c.loras.is_empty() {
                return Err(unsupported("LoRAs on SenseNova's text tower"));
            }
        }
        if settings.attn_token_weights.is_some() {
            return Err(unsupported("SwarmAttnTokenWeights on SenseNova"));
        }
        let refs = |side: &[(&DeferredCond, &CondMeta, Cond)]| side.iter().map(|(_, m, _)| sensenova_references(m)).collect::<EngineResult<Vec<_>>>();
        let (positive_refs, negative_refs) = (refs(&positive)?, refs(&negative)?);
        let mut gen = self.gen();
        gen.ensure_sensenova(&file.path).map_err(internal)?;
        gen.ensure_sensenova_te(&first.text_encoder).map_err(internal)?;
        gen.set_int8_attention(settings.int8_attention);
        gen.set_loras(&settings.loras).map_err(internal)?;
        let r = SenseNovaRequest {
            text_encoder: first.text_encoder.clone(),
            positive: positive.into_iter().map(|(.., c)| c).collect(),
            negative: negative.into_iter().map(|(.., c)| c).collect(),
            positive_refs,
            negative_refs,
            width,
            height,
            sampling,
            noise: plan.noise(req, batch, (3, height, width)),
        };
        let (latent, stats) = gen
            .sample_sensenova(&r, |step| report(mode, progress, batch, step, |x0| (preview::pixels(x0, height, width, 8), height / 8, width / 8)))
            .map_err(internal)?;
        tracing::info!("sensenova: {batch} image(s): text {:.0} ms, sampling {:.0} ms", stats.text_ms, stats.sample_ms);
        Ok(latent)
    }
}
