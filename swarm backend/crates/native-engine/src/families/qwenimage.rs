//! Qwen-Image and Qwen-Image-Edit, whose latents are Krea 2's.

use diffusion::pipeline::{Cond, QwenImageEntry, QwenImageRequest, QwenPicture};
use diffusion::preview;
use diffusion::qwenimage::RefMethod;
use swarm_engine_api::*;

use crate::conds::{check_text_encoder_loras, conds, entry_references, DeferredCond};
use crate::detect::Family;
use crate::sampling::{report, sampling, Plan};
use crate::settings::ModelSettings;
use crate::{internal, unsupported, NativeEngine};

/// `FluxKontextMultiReferenceLatentMethod`'s method, `None` for the model's own.
fn method(m: &CondMeta) -> EngineResult<Option<RefMethod>> {
    Ok(Some(match m.reference_latents_method.as_deref() {
        None => return Ok(None),
        Some("index") => RefMethod::Index,
        Some("index_timestep_zero") => RefMethod::IndexTimestepZero,
        // ComfyUI's model takes any other name as offset
        Some("offset" | "uxo/uno") => RefMethod::Offset,
        Some(other) => return Err(unsupported(format!("reference latent method {other} on this model"))),
    }))
}

impl NativeEngine {
    /// Each conditioning entry is evaluated with its own prompt, pictures and reference latents.
    pub(crate) fn sample_qwen_image(&self, req: &SampleRequest, (batch, lh, lw): (usize, usize, usize), settings: &ModelSettings, plan: &Plan,
        progress: &mut dyn ProgressSink) -> EngineResult<Vec<f32>> {
        let mode = self.preview_mode(req);
        let file = req.model.source.as_ref().ok_or_else(|| unsupported("a model without a source file"))?;
        let sampling = sampling(req, settings, plan, batch)?;
        let positive = conds(&req.positive, Family::QwenImage, (lh, lw))?;
        let negative = if sampling.uses_negative() { conds(&req.negative, Family::QwenImage, (lh, lw))? } else { Vec::new() };
        let first = positive[0].0;
        for (c, ..) in positive.iter().chain(&negative) {
            if c.text_encoder != first.text_encoder {
                return Err(unsupported("conditioning entries from different text encoders"));
            }
            check_text_encoder_loras(first, c)?;
        }
        let entries = |side: &[(&DeferredCond, &CondMeta, Cond)]| side.iter().map(|(c, m, cond)| Ok(QwenImageEntry {
            cond: cond.clone(),
            template: c.template,
            pictures: c.numbers.iter().zip(&c.images).map(|(&number, image)| QwenPicture { number, image: image.clone() }).collect(),
            references: entry_references(m, Family::QwenImage)?,
            method: method(m)?,
        })).collect::<EngineResult<Vec<_>>>();
        let r = QwenImageRequest {
            positive: entries(&positive)?,
            negative: entries(&negative)?,
            width: lw * 8,
            height: lh * 8,
            sampling,
            noise: plan.noise(req, batch, (diffusion::qwenimage::CH, lh, lw)),
        };
        let mut gen = self.gen();
        gen.ensure_qwen_image(&file.path).map_err(internal)?;
        gen.ensure_qwen_image_te(&first.text_encoder).map_err(internal)?;
        // full attention unless the workflow asks for int8, whose codes can't hold this model's spikes in q and k
        gen.set_int8_attention(settings.attention_chosen && settings.int8_attention);
        gen.set_loras(&settings.loras).map_err(internal)?;
        gen.set_text_encoder_loras(&first.loras).map_err(internal)?;
        let (latent, stats) = gen
            .sample_qwen_image(&r, |step| report(mode, progress, batch, step, |x0| (preview::wan21(x0, lh, lw), lh, lw)), None)
            .map_err(internal)?;
        tracing::info!("qwen-image: {batch} image(s): text {:.0} ms, sampling {:.0} ms", stats.text_ms, stats.sample_ms);
        Ok(latent)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_methods() {
        let of = |m: Option<&str>| method(&CondMeta { reference_latents_method: m.map(str::to_string), ..CondMeta::default() });
        assert_eq!(of(None).unwrap(), None);
        assert_eq!(of(Some("index_timestep_zero")).unwrap(), Some(RefMethod::IndexTimestepZero));
        assert_eq!(of(Some("uxo/uno")).unwrap(), Some(RefMethod::Offset));
        assert!(matches!(of(Some("negative_index")), Err(EngineError::Unsupported(_))));
    }
}
