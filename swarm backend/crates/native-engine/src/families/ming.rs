//! Ming-Image.

use diffusion::tiled::Tiles;
use std::path::Path;

use diffusion::pipeline::{Cond, MingRequest};
use diffusion::preview;
use swarm_engine_api::*;

use crate::conds::{check_text_encoder_loras, conds, DeferredCond};
use crate::detect::Family;
use crate::sampling::{report, sampling, Plan};
use crate::settings::ModelSettings;
use crate::{internal, unsupported, HostLatent, NativeEngine};

/// The text encoder `dit` takes: `te`, or its neighbour of the diffusion model's version. The 0.1 and 0.2 encoders' parts
/// after the language model differ, only their names tell them apart, and SwarmUI asks for 0.1's whatever the model.
pub(crate) fn ming_text_encoder(dit: &str, te: &Path) -> EngineResult<std::path::PathBuf> {
    let version = |name: &str| ["0.1", "0.2"].into_iter().find(|v| name.contains(v));
    let name = te.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    match (version(dit), version(name)) {
        (Some(d), Some(t)) if d != t => {
            let own = te.with_file_name(name.replacen(t, d, 1));
            if !own.is_file() {
                return Err(unsupported(format!("{dit} with {name}: Ming-Image {d} needs its own text encoder, {}, beside it", own.file_name().unwrap().to_string_lossy())));
            }
            tracing::info!("ming-image: {} in place of {name}, for {dit}", own.display());
            Ok(own)
        }
        _ => Ok(te.to_path_buf()),
    }
}

impl NativeEngine {
    pub(crate) fn sample_ming(&self, req: &SampleRequest, shape: (usize, usize, usize), settings: &ModelSettings, plan: &Plan, progress: &mut dyn ProgressSink)
        -> EngineResult<Vec<f32>> {
        let (batch, lh, lw) = shape;
        let mode = self.preview_mode(req);
        let file = req.model.source.as_ref().ok_or_else(|| unsupported("a model without a source file"))?;
        let positive = conds(&req.positive, Family::Ming, (lh, lw))?;
        let cond = positive[0].0;
        let sampling = sampling(req, settings, plan, batch)?;
        let negative = if sampling.uses_negative() { conds(&req.negative, Family::Ming, (lh, lw))? } else { Vec::new() };
        for (c, _, _) in positive.iter().chain(&negative) {
            if c.text_encoder != cond.text_encoder {
                return Err(unsupported("prompts from different text encoders"));
            }
            check_text_encoder_loras(cond, c)?;
        }
        let text_encoder = ming_text_encoder(&file.name, &cond.text_encoder)?;
        let entries = |side: Vec<(&DeferredCond, &CondMeta, Cond)>| side.into_iter().map(|(_, _, c)| c).collect::<Vec<_>>();
        let mut gen = self.gen();
        gen.ensure_ming(&file.path).map_err(internal)?;
        gen.ensure_ming_te(&text_encoder).map_err(internal)?;
        gen.set_int8_attention(settings.int8_attention);
        gen.set_loras(&settings.loras).map_err(internal)?;
        gen.set_text_encoder_loras(&cond.loras).map_err(internal)?;
        let r = MingRequest {
            positive: entries(positive),
            negative: entries(negative),
            width: lw * 8,
            height: lh * 8,
            sampling,
            noise: plan.noise(req, batch, (diffusion::ming::CH, lh, lw)),
        };
        let (latent, stats) = gen
            .sample_ming(&r, |step| report(mode, progress, batch, step, |x0| (preview::ming(x0, lh, lw), lh, lw)), None)
            .map_err(internal)?;
        tracing::info!("ming-image: {batch} image(s): text {:.0} ms, sampling {:.0} ms", stats.text_ms, stats.sample_ms);
        Ok(latent)
    }

    /// Ming-Image's RGBA VAE on `pixels`, opaque where they have no alpha, as ComfyUI's VAE pads them.
    pub(crate) fn encode_ming(&self, file: &ModelFile, pixels: &ImageBatch, tiles: Option<Tiles>) -> EngineResult<Latent> {
        let c = pixels.channels as usize;
        if c < 3 {
            return Err(unsupported("VAE encoding of a greyscale image"));
        }
        let (w, h) = (pixels.width as usize, pixels.height as usize);
        let mut gen = self.gen();
        gen.ensure_ming_vae(&file.path).map_err(internal)?;
        let (mut data, mut size) = (Vec::new(), (0, 0));
        for i in 0..pixels.count {
            let rgba: Vec<f32> = pixels.frame_f32(i).chunks_exact(c).flat_map(|px| [px[0], px[1], px[2], if c == 4 { px[3] } else { 1.0 }]).collect();
            let r = gen.encode_ming(&rgba, w, h, tiles).map_err(internal)?;
            data.extend_from_slice(&r.latent);
            size = (r.height, r.width);
        }
        let (lh, lw) = size;
        let tensor = LatentTensor {
            format: LatentFormat::MingImage,
            shape: vec![pixels.count as usize, diffusion::ming::CH, lh, lw],
            data: Opaque::new(HostLatent::new(data)),
        };
        Ok(Latent::single(tensor, PixelInfo::image(lw as u32 * 8, lh as u32 * 8, pixels.count)))
    }

    /// Ming-Image's RGBA VAE: the latent `[batch, 16, lh, lw]` to `[batch, 8lh, 8lw, 4]`.
    pub(crate) fn decode_ming(&self, file: &ModelFile, batch: usize, (lh, lw): (usize, usize), latent: &[f32], tiles: Option<Tiles>, progress: &mut dyn ProgressSink) -> EngineResult<ImageBatch> {
        let (width, height) = (lw * 8, lh * 8);
        let mut gen = self.gen();
        gen.ensure_ming_vae(&file.path).map_err(internal)?;
        let mut rgba = Vec::with_capacity(batch * height * width * 4);
        for (i, image) in latent.chunks_exact(diffusion::ming::CH * lh * lw).enumerate() {
            if progress.interrupted() {
                return Err(EngineError::Interrupted);
            }
            rgba.extend_from_slice(&gen.decode_ming(image, width, height, tiles).map_err(internal)?);
            progress.progress(i as u32 + 1, batch as u32);
        }
        Ok(ImageBatch::from_u8(batch as u32, height as u32, width as u32, 4, rgba))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ming_text_encoder_follows_the_diffusion_model() {
        let dir = std::env::temp_dir().join(format!("ming_te_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (v1, v2) = (dir.join("ming_image_0.1_ling_mini_2.0.safetensors"), dir.join("ming_image_0.2_ling_mini_2.0.safetensors"));
        assert_eq!(ming_text_encoder("ming_image_0.2_design.safetensors", &v2).unwrap(), v2);
        assert_eq!(ming_text_encoder("renamed.safetensors", &v1).unwrap(), v1);
        // the 0.2 encoder isn't there yet
        assert!(matches!(ming_text_encoder("ming_image_0.2_design.safetensors", &v1), Err(EngineError::Unsupported(_))));
        std::fs::write(&v2, b"").unwrap();
        assert_eq!(ming_text_encoder("ming_image_0.2_design.safetensors", &v1).unwrap(), v2);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
