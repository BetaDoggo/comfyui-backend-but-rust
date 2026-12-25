//! SeedVR2, SwarmUI's restoration stage.

use diffusion::tiled::Tiles;
use std::path::Path;

use diffusion::lora::{self, Lora};
use diffusion::pipeline::SeedVrRequest;
use swarm_engine_api::*;

use crate::sampling::{report, sampling, schedule, Plan};
use crate::settings::ModelSettings;
use crate::{internal, unsupported, HostLatent, NativeEngine};

/// Why a SeedVR2 latent batch is refused.
const SEEDVR_BATCH: &str = "SeedVR2 on a batch of more than one clip latent (a batch of pictures is one clip after SeedVR2Preprocess)";

/// SwarmUI puts LoRAs that aren't confined to a section on every model it loads, SeedVR2's too, and ComfyUI skips the
/// keys that name nothing in it. So a LoRA for another model is skipped here too, and one that would patch SeedVR2 is
/// refused.
fn check_seedvr_loras(model: &Path, loras: &[Lora]) -> EngineResult<()> {
    if loras.is_empty() {
        return Ok(());
    }
    let st = diffusion::st::SafeTensors::open(model).map_err(internal)?;
    for l in loras {
        let name = l.path.file_name().unwrap_or(l.path.as_os_str()).to_string_lossy();
        let matched = lora::matched_modules(lora::Arch::SeedVr2, &st, "", &l.path).map_err(internal)?;
        if matched > 0 {
            return Err(unsupported(format!("LoRAs on SeedVR2 ({name} patches {matched} of its modules)")));
        }
        tracing::warn!("SeedVR2: skipping {name}, which patches none of its modules");
    }
    Ok(())
}

/// The `SeedVR2Conditioning` an entry list carries: its picture's or clip's latent, of the sampled latent's `shape`.
fn seedvr_condition<'a>(c: &'a Conditioning, shape: &[usize]) -> EngineResult<&'a [f32]> {
    let [entry] = c.entries.as_slice() else {
        return Err(unsupported("SeedVR2 with other conditioning than one SeedVR2Conditioning"));
    };
    let Some(cond) = &entry.meta.seedvr2 else {
        return Err(unsupported("SeedVR2 without SeedVR2Conditioning (it restores a picture and takes no prompt)"));
    };
    let m = &entry.meta;
    if m.multiplier != 1.0 || m.zeroed || m.mask.is_some() || !m.reference_latents.is_empty() || m.inpaint.is_some() || !m.controls.is_empty()
        || !m.embedding_ops.is_empty() || !m.gligen.is_empty() || !m.unclip.is_empty() || m.start_percent != 0.0 || m.end_percent != 1.0 {
        return Err(unsupported("conditioning changes on SeedVR2's conditioning"));
    }
    let LatentSamples::Single(t) = &cond.latent.samples else {
        return Err(unsupported("SeedVR2Conditioning of an audio/video latent"));
    };
    if t.shape != shape {
        return Err(unsupported(format!("a SeedVR2 condition of shape {:?} for a latent of shape {shape:?}", t.shape)));
    }
    let h = t.data.downcast_ref::<HostLatent>().ok_or_else(|| unsupported("a SeedVR2 condition this engine didn't encode"))?;
    Ok(&h.data)
}

impl NativeEngine {
    /// SeedVR2's restore of the picture or clip `SeedVR2Conditioning` carries: a clip (`[1, 16, T, H/8, W/8]`) is one
    /// sample over all its frames, as in ComfyUI.
    pub(crate) fn sample_seedvr(&self, req: &SampleRequest, settings: &ModelSettings, progress: &mut dyn ProgressSink) -> EngineResult<Latent> {
        let file = req.model.source.as_ref().ok_or_else(|| unsupported("a model without a source file"))?;
        check_seedvr_loras(&file.path, &settings.loras)?;
        let LatentSamples::Single(tensor) = &req.latent.samples else {
            return Err(unsupported("SeedVR2 on an audio/video latent"));
        };
        let (batch, frames, lh, lw) = match *tensor.shape.as_slice() {
            [b, 16, lh, lw] => (b, 1, lh, lw),
            [b, 16, t, lh, lw] if t > 0 => (b, t, lh, lw),
            _ => return Err(unsupported(format!("SeedVR2 on a latent of shape {:?}", tensor.shape))),
        };
        if batch != 1 {
            return Err(unsupported(SEEDVR_BATCH));
        }
        if tensor.format != LatentFormat::SeedVr2 {
            return Err(unsupported("SeedVR2 on a latent its VAE didn't encode"));
        }
        if frames > 1 && req.latent.noise_mask.is_some() {
            return Err(unsupported("a noise mask on a SeedVR2 clip"));
        }
        if frames > 1 && req.variation.is_some() {
            return Err(unsupported("Variation Seed on a SeedVR2 clip"));
        }
        let condition = seedvr_condition(&req.positive, &tensor.shape)?.to_vec();
        let finish = |data| {
            let t = LatentTensor { format: LatentFormat::SeedVr2, shape: tensor.shape.clone(), data: Opaque::new(HostLatent::new(data)) };
            Ok(req.latent.with_samples(LatentSamples::Single(t)))
        };
        // [16, frames, lh, lw] in the order of a [16, frames * lh, lw] picture, which is how the sampler sees it
        let flat = LatentTensor { format: tensor.format, shape: vec![1, 16, frames * lh, lw], data: tensor.data.clone() };
        let Some(sigmas) = schedule(req, settings, (lh, lw))? else {
            let plan = Plan::new(Vec::new(), &req.latent, &flat, settings)?;
            return finish(plan.latent.unwrap_or_else(|| vec![0.0; 16 * frames * lh * lw]));
        };
        let plan = Plan::new(sigmas, &req.latent, &flat, settings)?;
        let sampling = sampling(req, settings, &plan, 1)?;
        if sampling.uses_negative() && seedvr_condition(&req.negative, &tensor.shape)? != condition.as_slice() {
            return Err(unsupported("different pictures on SeedVR2's positive and negative conditioning"));
        }
        let noise = plan.noise(req, 1, (16, frames * lh, lw));
        let r = SeedVrRequest { width: lw * 8, height: lh * 8, frames, noise, sampling, condition };
        let mut gen = self.gen();
        gen.ensure_seedvr(&file.path).map_err(internal)?;
        gen.set_int8_attention(settings.int8_attention);
        // SeedVR2's latents have no preview colours in ComfyUI
        let (latent, stats) = gen.sample_seedvr(&r, |step| report(PreviewMode::None, progress, 1, step, |_| (Vec::new(), 0, 0))).map_err(internal)?;
        tracing::info!("seedvr2: {} latent frames of {}x{}: sampling {:.0} ms", r.frames, r.width, r.height, stats.sample_ms);
        finish(latent)
    }

    /// SeedVR2's VAE on a picture, or on a batch of frames as one clip (`[1, 16, T, H/8, W/8]`), as ComfyUI's.
    pub(crate) fn encode_seedvr(&self, file: &ModelFile, pixels: &ImageBatch, tiles: Option<Tiles>) -> EngineResult<Latent> {
        let (w, h) = (pixels.width as usize, pixels.height as usize);
        if w % 16 != 0 || h % 16 != 0 {
            return Err(unsupported(format!("SeedVR2 VAE encode of a {w}x{h} picture (SeedVR2Preprocess pads to multiples of 16)")));
        }
        let frames = pixels.count as usize;
        let mut gen = self.gen();
        gen.ensure_seedvr_vae(&file.path).map_err(internal)?;
        let c = pixels.channels as usize;
        let rgb: Vec<f32> = (0..pixels.count)
            .flat_map(|f| pixels.frame_f32(f).chunks_exact(c).flat_map(|px| [px[0], px[1.min(c - 1)], px[2.min(c - 1)]]).collect::<Vec<_>>())
            .collect();
        let (data, lt) = gen.encode_seedvr(&rgb, frames, w, h, tiles).map_err(internal)?;
        let shape = if frames == 1 { vec![1, 16, h / 8, w / 8] } else { vec![1, 16, lt, h / 8, w / 8] };
        let tensor = LatentTensor { format: LatentFormat::SeedVr2, shape, data: Opaque::new(HostLatent::new(data)) };
        let mut info = PixelInfo::image(w as u32, h as u32, 1);
        info.frames = pixels.count;
        Ok(Latent::single(tensor, info))
    }

    pub(crate) fn decode_seedvr(&self, vae: &VaeHandle, t: &LatentTensor, tiles: Option<Tiles>, progress: &mut dyn ProgressSink) -> EngineResult<ImageBatch> {
        let (frames, lh, lw) = match *t.shape.as_slice() {
            [1, 16, lh, lw] => (1, lh, lw),
            [1, 16, f, lh, lw] if f > 0 => (f, lh, lw),
            _ => return Err(unsupported(format!("SeedVR2 decode of a latent of shape {:?}", t.shape))),
        };
        let latent = t.data.downcast_ref::<HostLatent>().ok_or_else(|| unsupported("decoding a latent this engine didn't sample"))?;
        let file = vae.source.as_ref().ok_or_else(|| unsupported("the pixel-space VAE"))?;
        let mut gen = self.gen();
        gen.ensure_seedvr_vae(&file.path).map_err(internal)?;
        let (rgb, n) = gen.decode_seedvr(&latent.data, frames, lw * 8, lh * 8, tiles).map_err(internal)?;
        progress.progress(1, 1);
        Ok(ImageBatch::from_f32(n as u32, (lh * 8) as u32, (lw * 8) as u32, 3, rgb))
    }

    /// SeedVR2 clips: the most latent frames one evaluation fits, from this engine's own estimate.
    pub(crate) fn seedvr_frames_that_fit(&self, latent: &Latent) -> EngineResult<Option<usize>> {
        let LatentSamples::Single(t) = &latent.samples else { return Ok(None) };
        if t.format != LatentFormat::SeedVr2 {
            return Ok(None);
        }
        let (frames, lh, lw) = match *t.shape.as_slice() {
            [_, _, f, lh, lw] => (f, lh, lw),
            [_, _, lh, lw] => (1, lh, lw),
            _ => return Ok(None),
        };
        Ok(Some(self.gen().seedvr_frames_that_fit(lw * 8, lh * 8, frames).map_err(internal)?))
    }
}
