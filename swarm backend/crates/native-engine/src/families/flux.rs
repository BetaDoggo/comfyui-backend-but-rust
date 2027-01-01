//! Z-Image, FLUX.1 (Kontext and schnell too), Chroma, FLUX.2 (klein and dev), FLUX.3 and SD 3. Z-Image, Chroma and SD 3 share FLUX.1's VAE code, whose latents pass between
//! nodes at the sampler's scale ([`LatentFormat::Flux1`]); FLUX.2 and FLUX.3 share MOSS Image's.

use diffusion::flux::RefMethod;
use diffusion::pipeline::{FluxArch, FluxEntry, FluxRequest};
use diffusion::preview;
use diffusion::tiled::Tiles;
use swarm_engine_api::*;

use crate::conds::{check_text_encoder_loras, conds, entry_references};
use crate::detect::Family;
use crate::pixels::prompt_images;
use crate::sampling::{report, sampling, Plan};
use crate::settings::ModelSettings;
use crate::{internal, unsupported, HostLatent, NativeEngine};

/// `FluxKontextMultiReferenceLatentMethod`'s method, `None` for the model's own.
fn method(m: &CondMeta) -> EngineResult<Option<RefMethod>> {
    Ok(Some(match m.reference_latents_method.as_deref() {
        None => return Ok(None),
        Some("offset") => RefMethod::Offset,
        Some("index") => RefMethod::Index,
        Some("uxo/uno") => RefMethod::Uxo,
        Some(other) => return Err(unsupported(format!("reference latent method {other} on this model"))),
    }))
}

impl NativeEngine {
    pub(crate) fn sample_flux(&self, req: &SampleRequest, arch: FluxArch, shape: (usize, usize, usize), settings: &ModelSettings, plan: &Plan,
        progress: &mut dyn ProgressSink) -> EngineResult<Vec<f32>> {
        let (batch, lh, lw) = shape;
        let mode = self.preview_mode(req);
        let file = req.model.source.as_ref().ok_or_else(|| unsupported("a model without a source file"))?;
        let (family, name) = (Family::Flux(arch), arch.defaults().name);
        let positive = conds(&req.positive, family, (lh, lw))?;
        let sampling = sampling(req, settings, plan, batch)?;
        let negative = if sampling.uses_negative() { conds(&req.negative, family, (lh, lw))? } else { Vec::new() };
        let first = positive[0].0;
        for (c, ..) in positive.iter().chain(&negative) {
            if (&c.text_encoder, &c.clip_l, &c.sd3) != (&first.text_encoder, &first.clip_l, &first.sd3) {
                return Err(unsupported("conditioning entries from different text encoders"));
            }
            check_text_encoder_loras(first, c)?;
        }
        let entries = |side: &[(&crate::conds::DeferredCond, &CondMeta, diffusion::pipeline::Cond)]| side.iter().map(|(c, m, cond)| Ok(FluxEntry {
            cond: cond.clone(),
            guidance: m.guidance.map(|g| g as f32),
            references: entry_references(m, family)?,
            method: method(m)?,
            pictures: c.images.clone(),
        })).collect::<EngineResult<Vec<_>>>();
        let (ch, scale) = arch.latent();
        let r = FluxRequest {
            positive: entries(&positive)?,
            negative: entries(&negative)?,
            width: lw * scale,
            height: lh * scale,
            sampling,
            noise: plan.noise(req, batch, (ch, lh, lw)),
        };
        let mut gen = self.gen();
        gen.ensure_flux(&file.path).map_err(internal)?;
        match &first.clip_l {
            _ if arch == FluxArch::Sd3 => gen.ensure_sd3_te(first.sd3.each_ref().map(Option::as_deref)),
            clip if arch.t5() => gen.ensure_flux_te(&first.text_encoder, clip.as_deref()),
            _ => gen.ensure_te(&first.text_encoder),
        }.map_err(internal)?;
        gen.set_int8_attention(settings.int8_attention);
        gen.set_loras(&settings.loras).map_err(internal)?;
        gen.set_text_encoder_loras(&first.loras).map_err(internal)?;
        let preview = |x0: &[f32]| match arch.flux2_vae() {
            true => (preview::flux2(x0, lh, lw), lh * 2, lw * 2),
            false if arch == FluxArch::Sd3 => (preview::sd3(x0, lh, lw), lh, lw),
            false => (preview::flux1(x0, lh, lw), lh, lw),
        };
        let (latent, stats) = gen.sample_flux(&r, |step| report(mode, progress, batch, step, preview), None).map_err(internal)?;
        tracing::info!("{name}: {batch} image(s): text {:.0} ms, sampling {:.0} ms", stats.text_ms, stats.sample_ms);
        Ok(latent)
    }

    /// FLUX.1's VAE on `pixels`.
    pub(crate) fn encode_flux1(&self, file: &ModelFile, pixels: &ImageBatch, tiles: Option<Tiles>) -> EngineResult<Latent> {
        let mut gen = self.gen();
        gen.ensure_flux_vae(&file.path).map_err(internal)?;
        let frames = prompt_images(pixels);
        let (mut data, mut size) = (Vec::new(), (0, 0));
        for f in &frames {
            let r = gen.encode_flux(&f.rgb, f.width, f.height, tiles).map_err(internal)?;
            data.extend_from_slice(&r.latent);
            size = (r.height, r.width);
        }
        let (lh, lw) = size;
        let tensor = LatentTensor { format: LatentFormat::Flux1, shape: vec![frames.len(), diffusion::sdvae::FLUX_Z, lh, lw], data: Opaque::new(HostLatent::new(data)) };
        Ok(Latent::single(tensor, PixelInfo::image(lw as u32 * 8, lh as u32 * 8, frames.len() as u32)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_methods() {
        let of = |m: Option<&str>| method(&CondMeta { reference_latents_method: m.map(str::to_string), ..CondMeta::default() });
        assert_eq!(of(None).unwrap(), None);
        assert_eq!(of(Some("offset")).unwrap(), Some(RefMethod::Offset));
        assert_eq!(of(Some("uxo/uno")).unwrap(), Some(RefMethod::Uxo));
        assert!(matches!(of(Some("index_timestep_zero")), Err(EngineError::Unsupported(_))));
    }
}
