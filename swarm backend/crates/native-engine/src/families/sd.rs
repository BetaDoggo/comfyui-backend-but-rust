//! SD 1.x and SDXL.

use diffusion::tiled::Tiles;
use std::path::Path;

use diffusion::pipeline::{Cond, SdRequest, SizeCond};
use diffusion::preview;
use swarm_engine_api::*;

use crate::conds::{check_text_encoder_loras, conds, DeferredCond};
use crate::detect::{sd_file_is_xl, Family};
use crate::sampling::{report, sampling, Plan};
use crate::settings::ModelSettings;
use crate::{internal, unsupported, HostLatent, NativeEngine};

/// `SwarmAttnTokenWeights` on SD 1.x and SDXL. SwarmTextEncodeAdvanced only gives a prompt attention weights when its
/// tokenizer drops ComfyUI's `(x:2)` weights, and SD's CLIP keeps them, so a prompt from the checkpoint's CLIP has
/// none and the patch does nothing. Another text encoder's could have some, which ComfyUI's UNet can't take (its
/// `attn1_patch` returns three tensors, `attn1_token_weight_patch` a dict): refused.
fn sd_attn_token_weights(patch: Option<&Conditioning>, checkpoint: &Path) -> EngineResult<()> {
    let Some(e) = patch.and_then(|c| c.entries.first()) else {
        return Ok(());
    };
    match e.embedding.downcast_ref::<DeferredCond>() {
        Some(c) if c.text_encoder == checkpoint => Ok(()),
        _ => Err(unsupported("SwarmAttnTokenWeights with a prompt from another text encoder than the SD checkpoint's CLIP")),
    }
}

/// SD's entries of a side, each with the size conditioning of the prompt it came from: SDXL's `encode_adm` runs per
/// entry, on its own pooled output and sizes, and a prompt without sizes takes the latent's (`encode_model_conds`).
fn sd_entries(side: Vec<(&DeferredCond, &CondMeta, Cond)>, (lh, lw): (usize, usize)) -> (Vec<Cond>, Vec<SizeCond>) {
    let size = |c: &DeferredCond| match c.sdxl_size {
        Some(s) => SizeCond {
            width: s.width as f32,
            height: s.height as f32,
            crop_w: s.crop_w as f32,
            crop_h: s.crop_h as f32,
            target_width: s.target_width as f32,
            target_height: s.target_height as f32,
        },
        None => SizeCond::of(lw * 8, lh * 8),
    };
    side.into_iter().map(|(d, _, c)| (c, size(d))).unzip()
}

impl NativeEngine {
    /// SD 1.x and SDXL. Their latents pass between nodes raw, as in ComfyUI, and are scaled only for sampling.
    pub(crate) fn sample_sd(&self, req: &SampleRequest, shape: (usize, usize, usize), settings: &ModelSettings, plan: &Plan, progress: &mut dyn ProgressSink)
        -> EngineResult<Vec<f32>> {
        let (batch, lh, lw) = shape;
        let mode = self.preview_mode(req);
        let file = req.model.source.as_ref().ok_or_else(|| unsupported("a model without a source file"))?;
        let xl = sd_file_is_xl(file)?;
        let positive = conds(&req.positive, Family::Sd, (lh, lw))?;
        let cond = positive[0].0;
        let mut sampling = sampling(req, settings, plan, batch)?;
        let negative = if sampling.uses_negative() { conds(&req.negative, Family::Sd, (lh, lw))? } else { Vec::new() };
        for (c, _, _) in positive.iter().chain(&negative) {
            if c.text_encoder != file.path {
                return Err(unsupported("a CLIP from another checkpoint than the model's"));
            }
            if c.clip_layer != cond.clip_layer {
                return Err(unsupported("different CLIP Stop At Layer on the prompts"));
            }
            check_text_encoder_loras(cond, c)?;
        }
        sd_attn_token_weights(settings.attn_token_weights.as_ref(), &file.path)?;
        let scale = if xl { diffusion::sdvae::SDXL_SCALE } else { diffusion::sdvae::SD1_SCALE };
        // process_latent_in
        if let Some(l) = &mut sampling.latent {
            l.iter_mut().for_each(|v| *v *= scale);
        }
        let (positive, positive_size) = sd_entries(positive, (lh, lw));
        let (negative, negative_size) = sd_entries(negative, (lh, lw));
        let r = SdRequest {
            positive,
            negative,
            width: lw * 8,
            height: lh * 8,
            positive_size,
            negative_size,
            clip_layer: cond.clip_layer,
            v_pred: settings.v_pred,
            sampling,
            noise: plan.noise(req, batch, (diffusion::unet::CH, lh, lw)),
        };
        let mut gen = self.gen();
        gen.ensure_sd(&file.path).map_err(internal)?;
        gen.set_int8_attention(settings.int8_attention);
        gen.set_loras(&settings.loras).map_err(internal)?;
        gen.set_text_encoder_loras(&cond.loras).map_err(internal)?;
        let (mut latent, stats) = gen
            .sample_sd(&r, |step| report(mode, progress, batch, step, |x0| (preview::sd(x0, lh, lw, xl), lh, lw)), None)
            .map_err(internal)?;
        tracing::info!("{}: {batch} image(s): text {:.0} ms, sampling {:.0} ms", if xl { "sdxl" } else { "sd1" }, stats.text_ms, stats.sample_ms);
        // process_latent_out
        latent.iter_mut().for_each(|v| *v /= scale);
        Ok(latent)
    }

    /// An SD VAE on `pixels`, alpha dropped as ComfyUI's VAEEncode does: raw latents `[batch, 4, h/8, w/8]`.
    pub(crate) fn encode_sd(&self, file: &ModelFile, pixels: &ImageBatch, tiles: Option<Tiles>) -> EngineResult<Latent> {
        let c = pixels.channels as usize;
        if c < 3 {
            return Err(unsupported("VAE encoding of a greyscale image"));
        }
        let (w, h) = (pixels.width as usize, pixels.height as usize);
        let mut gen = self.gen();
        gen.ensure_sd_vae(&file.path).map_err(internal)?;
        let scale = gen.sd_vae_scale().ok_or_else(|| unsupported("an SD VAE"))?;
        let (mut data, mut size) = (Vec::new(), (0, 0));
        for i in 0..pixels.count {
            let rgb: Vec<f32> = pixels.frame_f32(i).chunks_exact(c).flat_map(|px| [px[0], px[1], px[2]]).collect();
            let r = gen.encode_sd(&rgb, w, h, tiles).map_err(internal)?;
            data.extend(r.latent.iter().map(|v| v / scale));
            size = (r.height, r.width);
        }
        let (lh, lw) = size;
        let tensor = LatentTensor {
            format: LatentFormat::Image4Ch,
            shape: vec![pixels.count as usize, diffusion::unet::CH, lh, lw],
            data: Opaque::new(HostLatent::new(data)),
        };
        Ok(Latent::single(tensor, PixelInfo::image(lw as u32 * 8, lh as u32 * 8, pixels.count)))
    }

    /// An SD VAE on raw latents `[batch, 4, lh, lw]`.
    pub(crate) fn decode_sd(&self, file: &ModelFile, batch: usize, channels: usize, (lh, lw): (usize, usize), latent: &[f32], tiles: Option<Tiles>, progress: &mut dyn ProgressSink)
        -> EngineResult<ImageBatch> {
        if channels != diffusion::unet::CH {
            return Err(unsupported(format!("an SD VAE on a {channels}-channel latent")));
        }
        let mut gen = self.gen();
        gen.ensure_sd_vae(&file.path).map_err(internal)?;
        let scale = gen.sd_vae_scale().ok_or_else(|| unsupported("an SD VAE"))?;
        let (width, height) = (lw * 8, lh * 8);
        let mut rgb = Vec::with_capacity(batch * height * width * 3);
        for (i, image) in latent.chunks_exact(channels * lh * lw).enumerate() {
            if progress.interrupted() {
                return Err(EngineError::Interrupted);
            }
            let scaled: Vec<f32> = image.iter().map(|v| v * scale).collect();
            rgb.extend_from_slice(&gen.decode_sd(&scaled, width, height, tiles).map_err(internal)?);
            progress.progress(i as u32 + 1, batch as u32);
        }
        Ok(ImageBatch::from_u8(batch as u32, height as u32, width as u32, 3, rgb))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prompts::prompt_pieces;
    use std::sync::Arc;

    /// SwarmTextEncodeAdvanced's conditioning of `prompt` at 10 steps from `text_encoder`, as `encode_text` gives it.
    fn swarm_cond(prompt: &str, text_encoder: &str, family: Family, sdxl_size: Option<SdxlSize>) -> Conditioning {
        let prompt = prompt_pieces(&ParsedPrompt::parse(prompt), 10, family);
        let cond = DeferredCond { text_encoder: text_encoder.into(), clip_l: None, sd3: Default::default(), encoder: Family::Sd, prompt, images: Vec::new(), template: Default::default(), numbers: Vec::new(), loras: Vec::new(), minimax: None, clip_layer: None, sdxl_size, leaves: true };
        Conditioning::single(Opaque::new(cond), CondMeta::default())
    }

    #[test]
    fn sd_entries_carry_their_own_size_conditioning() {
        let size = |width, height| SdxlSize { width, height, crop_w: 0, crop_h: 0, target_width: width, target_height: height };
        // a stepped prompt at 1024 and a region of another at 512x768, joined as ConditioningCombine does
        let stepped = swarm_cond("<fromto[0.5]:lake, pines>", "sdxl.safetensors", Family::Sd, Some(size(1024, 1024)));
        let mut region = swarm_cond("a stone bridge", "sdxl.safetensors", Family::Sd, Some(size(512, 768)));
        let mask = Mask { count: 1, height: 2, width: 2, data: Arc::new(vec![1.0, 0.0, 1.0, 0.0]) };
        region.entries[0].meta.mask = Some(CondMask { mask, strength: 0.5, set_area_to_bounds: false });
        // CLIPTextEncode sets no size: the latent's
        let plain = swarm_cond("fog", "sdxl.safetensors", Family::Sd, None);
        let all = Conditioning { entries: [stepped.entries, region.entries, plain.entries].concat() };
        let (entries, sizes) = sd_entries(conds(&all, Family::Sd, (4, 6)).unwrap(), (4, 6));
        let text = |c: &Cond| c.prompt.chunks[0][0].0.clone();
        assert_eq!(entries.iter().map(text).collect::<Vec<_>>(), ["lake", "pines", "a stone bridge", "fog"]);
        assert_eq!((entries[0].region.start_percent, entries[1].region.end_percent), (-0.001, 1.0));
        assert!(entries[2].region.mask.as_ref().is_some_and(|m| m.len() == 4 * 6) && entries[3].region.mask.is_none());
        let wh = |s: &SizeCond| (s.width, s.height, s.target_width, s.target_height);
        assert_eq!(sizes.iter().map(wh).collect::<Vec<_>>(),
            [(1024.0, 1024.0, 1024.0, 1024.0), (1024.0, 1024.0, 1024.0, 1024.0), (512.0, 768.0, 512.0, 768.0), (48.0, 32.0, 48.0, 32.0)]);
    }

    #[test]
    fn sd_takes_attention_weights_only_from_its_own_clip() {
        let checkpoint = Path::new("sdxl.safetensors");
        assert!(sd_attn_token_weights(None, checkpoint).is_ok());
        // SD's CLIP keeps (x:2) weights, so SwarmTextEncodeAdvanced gives its prompts no attention weights
        let own = swarm_cond("lake, <weight[1.5]:pines>", "sdxl.safetensors", Family::Sd, None);
        assert!(sd_attn_token_weights(Some(&own), checkpoint).is_ok());
        let other = swarm_cond("lake, <weight[1.5]:pines>", "qwen35.safetensors", Family::Moss, None);
        assert!(matches!(sd_attn_token_weights(Some(&other), checkpoint), Err(EngineError::Unsupported(_))));
    }
}
