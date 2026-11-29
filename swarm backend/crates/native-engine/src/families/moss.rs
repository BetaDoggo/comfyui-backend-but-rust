//! MOSS Image, and the Flux 2 VAE's encoder.

use diffusion::pipeline::{Cond, MossRequest, Prompt};
use diffusion::preview;
use swarm_engine_api::*;

use crate::conds::{check_text_encoder_loras, conds, DeferredCond};
use crate::detect::Family;
use crate::sampling::{report, sampling, Plan};
use crate::settings::ModelSettings;
use crate::{internal, unsupported, HostLatent, NativeEngine};

impl NativeEngine {
    pub(crate) fn sample_moss(&self, req: &SampleRequest, shape: (usize, usize, usize), settings: &ModelSettings, plan: &Plan, progress: &mut dyn ProgressSink)
        -> EngineResult<Vec<f32>> {
        let (batch, lh, lw) = shape;
        let mode = self.preview_mode(req);
        let file = req.model.source.as_ref().ok_or_else(|| unsupported("a model without a source file"))?;
        // SwarmAttnTokenWeights needs nothing here: ComfyUI's MOSS Image attention never runs attn1_patch, so <weight>
        // is the hidden states' scaling alone
        let positive = conds(&req.positive, Family::Moss, (lh, lw))?;
        let cond = positive[0].0;
        let sampling = sampling(req, settings, plan, batch)?;
        let negative = if sampling.uses_negative() { conds(&req.negative, Family::Moss, (lh, lw))? } else { Vec::new() };
        for (c, _, _) in positive.iter().chain(&negative) {
            if c.text_encoder != cond.text_encoder {
                return Err(unsupported("prompts from different text encoders"));
            }
            check_text_encoder_loras(cond, c)?;
        }
        let entries = |side: Vec<(&DeferredCond, &CondMeta, Cond)>| side.into_iter().map(|(_, _, c)| c).collect::<Vec<_>>();
        let (positive, negative) = (entries(positive), entries(negative));
        let negative = if negative.is_empty() { vec![Cond::plain(Prompt::text(""))] } else { negative };
        let mut gen = self.gen();
        gen.ensure_moss(&file.path).map_err(internal)?;
        gen.ensure_qwen35(&cond.text_encoder).map_err(internal)?;
        gen.set_int8_attention(settings.int8_attention);
        gen.set_loras(&settings.loras).map_err(internal)?;
        gen.set_text_encoder_loras(&cond.loras).map_err(internal)?;
        let r = MossRequest {
            positive,
            negative,
            width: lw * 16,
            height: lh * 16,
            sampling,
            noise: plan.noise(req, batch, (diffusion::moss::CH, lh, lw)),
        };
        let (latent, stats) = gen
            .sample_moss(&r, |step| report(mode, progress, batch, step, |x0| (preview::flux2(x0, lh, lw), lh * 2, lw * 2)), None)
            .map_err(internal)?;
        tracing::info!("moss: {batch} image(s): text {:.0} ms, sampling {:.0} ms", stats.text_ms, stats.sample_ms);
        Ok(latent)
    }

    /// MOSS Image's Flux 2 VAE on `pixels`. Alpha is dropped, as ComfyUI's VAEEncode does.
    pub(crate) fn encode_flux2(&self, file: &ModelFile, pixels: &ImageBatch) -> EngineResult<Latent> {
        let c = pixels.channels as usize;
        if c < 3 {
            return Err(unsupported("VAE encoding of a greyscale image"));
        }
        let (w, h) = (pixels.width as usize, pixels.height as usize);
        let mut gen = self.gen();
        gen.ensure_flux2_vae(&file.path).map_err(internal)?;
        let (mut data, mut size) = (Vec::new(), (0, 0));
        for i in 0..pixels.count {
            let rgb: Vec<f32> = pixels.frame_f32(i).chunks_exact(c).flat_map(|px| [px[0], px[1], px[2]]).collect();
            let r = gen.encode_moss(&rgb, w, h).map_err(internal)?;
            data.extend_from_slice(&r.latent);
            size = (r.height, r.width);
        }
        let (lh, lw) = size;
        let tensor = LatentTensor {
            format: LatentFormat::Flux2,
            shape: vec![pixels.count as usize, diffusion::moss::CH, lh, lw],
            data: Opaque::new(HostLatent::new(data)),
        };
        Ok(Latent::single(tensor, PixelInfo::image(lw as u32 * 16, lh as u32 * 16, pixels.count)))
    }
}
