//! Qwen Image 2.1.

use diffusion::tiled::Tiles;
use diffusion::pipeline::{Cond, Qwen21Request, Reference};
use diffusion::preview;
use diffusion::vision::PromptImage;
use swarm_engine_api::*;

use crate::conds::{check_text_encoder_loras, conds, entry_references, DeferredCond};
use crate::detect::Family;
use crate::sampling::{report, sampling, Plan};
use crate::settings::ModelSettings;
use crate::{internal, unsupported, HostLatent, NativeEngine};

/// A Qwen Image 2.1 entry's reference latents. Its model has no reference method, so the method is ignored.
fn qwen21_references(m: &CondMeta) -> EngineResult<Vec<Reference>> {
    entry_references(m, Family::Qwen21)
}

/// `SwarmAttnTokenWeights` on Qwen Image 2.1: the first `<break>` chunk of its conditioning's first entry, whose weights
/// SwarmTextEncodeAdvanced recorded, and that entry's prompt image count.
fn qwen21_attn_token_weights(c: &Conditioning) -> EngineResult<Option<(Vec<(String, f32)>, usize)>> {
    let Some(e) = c.entries.first() else { return Ok(None) };
    let cond = e.embedding.downcast_ref::<DeferredCond>().ok_or_else(|| unsupported("SwarmAttnTokenWeights on conditioning from another text encoder"))?;
    let pieces = cond.prompt.clone().map_err(unsupported)?;
    Ok(pieces.into_iter().next().and_then(|p| p.chunks.into_iter().next()).map(|chunk| (chunk, cond.images.len())))
}

impl NativeEngine {
    /// Qwen Image 2.1: text to image and edits. Prompt images go through the vision tower and, as the reference latents
    /// of the prompts, into the sequence. Each conditioning entry is evaluated with its own prompt, prompt images and
    /// reference latents.
    pub(crate) fn sample_qwen21(&self, req: &SampleRequest, shape: (usize, usize, usize), settings: &ModelSettings, plan: &Plan, progress: &mut dyn ProgressSink)
        -> EngineResult<Vec<f32>> {
        let (batch, lh, lw) = shape;
        let mode = self.preview_mode(req);
        let file = req.model.source.as_ref().ok_or_else(|| unsupported("a model without a source file"))?;
        let sampling = sampling(req, settings, plan, batch)?;
        let positive = conds(&req.positive, Family::Qwen21, (lh, lw))?;
        let negative = if sampling.uses_negative() { conds(&req.negative, Family::Qwen21, (lh, lw))? } else { Vec::new() };
        let first = positive[0].0;
        for (c, ..) in positive.iter().chain(&negative) {
            if c.text_encoder != first.text_encoder {
                return Err(unsupported("conditioning entries from different text encoders"));
            }
            check_text_encoder_loras(first, c)?;
        }
        let inputs = |side: &[(&DeferredCond, &CondMeta, Cond)]| -> EngineResult<(Vec<Vec<PromptImage>>, Vec<Vec<Reference>>)> {
            let images = side.iter().map(|(c, ..)| c.images.clone()).collect();
            let references = side.iter().map(|(_, m, _)| qwen21_references(m)).collect::<EngineResult<_>>()?;
            Ok((images, references))
        };
        let ((pos_images, pos_refs), (neg_images, neg_refs)) = (inputs(&positive)?, inputs(&negative)?);
        let attn_token_weights = settings.attn_token_weights.as_ref().map(qwen21_attn_token_weights).transpose()?.flatten();
        let mut gen = self.gen();
        gen.ensure_qwen21(&file.path).map_err(internal)?;
        gen.ensure_te(&first.text_encoder).map_err(internal)?;
        gen.set_int8_attention(settings.int8_attention);
        gen.set_loras(&settings.loras).map_err(internal)?;
        gen.set_text_encoder_loras(&first.loras).map_err(internal)?;
        let (width, height) = (lw * diffusion::vae21::SCALE, lh * diffusion::vae21::SCALE);
        let r = Qwen21Request {
            positive: positive.into_iter().map(|(.., c)| c).collect(),
            negative: negative.into_iter().map(|(.., c)| c).collect(),
            width,
            height,
            sampling,
            noise: plan.noise(req, batch, (diffusion::qwen21::CH, lh, lw)),
            images: [pos_images, neg_images],
            references: [pos_refs, neg_refs],
            attn_token_weights,
        };
        let (latent, stats) = gen
            .sample_qwen21(&r, |step| report(mode, progress, batch, step, |x0| (preview::qwen21(x0, lh, lw), lh, lw)), None)
            .map_err(internal)?;
        tracing::info!("qwen image 2.1: {batch} image(s): text {:.0} ms, sampling {:.0} ms", stats.text_ms, stats.sample_ms);
        Ok(latent)
    }

    /// Qwen Image 2.1's VAE on `pixels`, RGB or RGBA: the encoder pads RGB with opaque alpha, like ComfyUI.
    pub(crate) fn encode_qwen21(&self, file: &ModelFile, pixels: &ImageBatch, tiles: Option<Tiles>) -> EngineResult<Latent> {
        let c = pixels.channels as usize;
        if c < 3 {
            return Err(unsupported("VAE encoding of a greyscale image"));
        }
        let (w, h) = (pixels.width as usize, pixels.height as usize);
        let mut gen = self.gen();
        gen.ensure_vae21(&file.path).map_err(internal)?;
        let (mut data, mut size) = (Vec::new(), (0, 0));
        for i in 0..pixels.count {
            let rgba: Vec<f32> = pixels.frame_f32(i).chunks_exact(c).flat_map(|px| [px[0], px[1], px[2], if c == 4 { px[3] } else { 1.0 }]).collect();
            let r = gen.encode_image21(&rgba, w, h, tiles).map_err(internal)?;
            data.extend_from_slice(&r.latent);
            size = (r.height, r.width);
        }
        let (lh, lw) = size;
        let tensor = LatentTensor {
            format: LatentFormat::QwenImage21,
            shape: vec![pixels.count as usize, diffusion::qwen21::CH, lh, lw],
            data: Opaque::new(HostLatent::new(data)),
        };
        let scale = diffusion::vae21::SCALE as u32;
        Ok(Latent::single(tensor, PixelInfo::image(lw as u32 * scale, lh as u32 * scale, pixels.count)))
    }

    /// Qwen Image 2.1's RGBA VAE: the latent `[batch, 64, lh, lw]` to `[batch, 16lh, 16lw, 4]`.
    pub(crate) fn decode_qwen21(&self, file: &ModelFile, batch: usize, channels: usize, (lh, lw): (usize, usize), latent: &[f32], tiles: Option<Tiles>, progress: &mut dyn ProgressSink)
        -> EngineResult<ImageBatch> {
        if channels != diffusion::qwen21::CH {
            return Err(unsupported(format!("this VAE on a {channels}-channel latent")));
        }
        let scale = diffusion::vae21::SCALE;
        let (width, height) = (lw * scale, lh * scale);
        let mut gen = self.gen();
        gen.ensure_vae21(&file.path).map_err(internal)?;
        let mut rgba = Vec::with_capacity(batch * height * width * 4);
        for (i, image) in latent.chunks_exact(channels * lh * lw).enumerate() {
            if progress.interrupted() {
                return Err(EngineError::Interrupted);
            }
            rgba.extend_from_slice(&gen.decode_qwen21(image, width, height, tiles).map_err(internal)?);
            progress.progress(i as u32 + 1, batch as u32);
        }
        Ok(ImageBatch::from_u8(batch as u32, height as u32, width as u32, 4, rgba))
    }
}
