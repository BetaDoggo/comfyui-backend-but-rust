//! RelayVSR, the RelayVSR extension's video upscaler.

use diffusion::pipeline::Cancelled;
use swarm_engine_api::*;

use crate::detect::{check_dit, is_relayvsr_vae, read_header, Family};
use crate::pixels::frames_f32;
use crate::sampling::{sampling, schedule, Plan};
use crate::settings::ModelSettings;
use crate::{internal, unsupported, HostLatent, NativeEngine};

/// The `RelayVSRConditioning` an entry list carries.
fn relayvsr_condition(c: &Conditioning) -> EngineResult<&RelayVsrCondition> {
    let [entry] = c.entries.as_slice() else {
        return Err(unsupported("RelayVSR with other conditioning than one RelayVSRConditioning"));
    };
    let Some(cond) = &entry.meta.relayvsr else {
        return Err(unsupported("RelayVSR without RelayVSRConditioning (it upscales a video and takes no prompt)"));
    };
    let m = &entry.meta;
    if m.multiplier != 1.0 || m.zeroed || m.mask.is_some() || !m.reference_latents.is_empty() || m.inpaint.is_some() || !m.controls.is_empty()
        || !m.embedding_ops.is_empty() || !m.gligen.is_empty() || !m.unclip.is_empty() || m.start_percent != 0.0 || m.end_percent != 1.0
        || m.seedvr2.is_some() || !m.minimax_keyframes.is_empty() {
        return Err(unsupported("conditioning changes on RelayVSR's conditioning"));
    }
    Ok(cond)
}

impl NativeEngine {
    /// RelayVSR's keyframe latent from the keyframes `RelayVSRConditioning` carries: one evaluation of the model over
    /// every keyframe, as in ComfyUI.
    pub(crate) fn sample_relayvsr(&self, req: &SampleRequest, settings: &ModelSettings, progress: &mut dyn ProgressSink) -> EngineResult<Latent> {
        let file = req.model.source.as_ref().ok_or_else(|| unsupported("a model without a source file"))?;
        if !settings.loras.is_empty() {
            return Err(unsupported("LoRAs on RelayVSR"));
        }
        let LatentSamples::Single(tensor) = &req.latent.samples else {
            return Err(unsupported("RelayVSR on an audio/video latent"));
        };
        let &[1, ch, keys, lh, lw] = tensor.shape.as_slice() else {
            return Err(unsupported(format!("RelayVSR on a latent of shape {:?} (it upscales one clip from RelayVSRConditioning)", tensor.shape)));
        };
        if ch != diffusion::relayvsr::CH || tensor.format != LatentFormat::RelayVsr {
            return Err(unsupported("RelayVSR on a latent RelayVSRConditioning didn't make"));
        }
        if req.latent.noise_mask.is_some() {
            return Err(unsupported("a noise mask on RelayVSR"));
        }
        if req.variation.is_some() {
            return Err(unsupported("Variation Seed on RelayVSR"));
        }
        let cond = relayvsr_condition(&req.positive)?;
        let k = &cond.keyframes;
        if k.count as usize != keys {
            return Err(unsupported(format!("{} RelayVSR keyframes for a latent of {keys}", k.count)));
        }
        let finish = |data| {
            let t = LatentTensor { format: LatentFormat::RelayVsr, shape: tensor.shape.clone(), data: Opaque::new(HostLatent::new(data)) };
            Ok(req.latent.with_samples(LatentSamples::Single(t)))
        };
        // [48, keys, lh, lw] in the order of a [48, keys * lh, lw] picture, which is how the sampler sees it
        let flat = LatentTensor { format: tensor.format, shape: vec![1, ch, keys * lh, lw], data: tensor.data.clone() };
        let Some(sigmas) = schedule(req, settings, (lh, lw))? else {
            let plan = Plan::new(Vec::new(), &req.latent, &flat, settings)?;
            return finish(plan.latent.unwrap_or_else(|| vec![0.0; ch * keys * lh * lw]));
        };
        let plan = Plan::new(sigmas, &req.latent, &flat, settings)?;
        let sampling = sampling(req, settings, &plan, 1)?;
        // the model reads no prompt but the one stored in it, so CFG would need a negative that differs
        if sampling.uses_negative() {
            return Err(unsupported("CFG other than 1 on RelayVSR"));
        }
        let noise = plan.noise(req, 1, (ch, keys * lh, lw));
        let data = frames_f32(k);
        let r = diffusion::pipeline::RelayVsrRequest {
            keyframes: diffusion::pipeline::RelayVsrFrames { data: &data, count: keys, height: k.height as usize, width: k.width as usize, channels: k.channels as usize },
            lh,
            lw,
            sampling,
            noise,
        };
        let mut gen = self.gen();
        gen.ensure_relayvsr(&file.path).map_err(internal)?;
        gen.set_int8_attention(settings.int8_attention);
        // one step: the bar follows the blocks; RelayVSR's latents have no preview colours in ComfyUI
        let progress = std::cell::RefCell::new(progress);
        let (latent, stats) = gen
            .sample_relayvsr(
                &r,
                |_| !progress.borrow().interrupted(),
                |done, total| {
                    let mut p = progress.borrow_mut();
                    p.progress(done as u32, total as u32);
                    if p.interrupted() { Err(Cancelled.into()) } else { Ok(()) }
                },
            )
            .map_err(internal)?;
        tracing::info!("relayvsr: {keys} keyframes of {}x{}: sampling {:.0} ms", k.width, k.height, stats.sample_ms);
        finish(latent)
    }

    pub(crate) fn relayvsr_stride(&self, model: &ModelHandle) -> EngineResult<u32> {
        let file = model.source.as_ref().ok_or_else(|| unsupported("a model without a source file"))?;
        if check_dit(file)? != Family::RelayVsr {
            return Err(unsupported(format!("RelayVSRConditioning on {}, which isn't a RelayVSR model", file.name)));
        }
        let h = read_header(&file.path).map_err(internal)?;
        let p = diffusion::relayvsr::key_prefix(|k| h.get(k).is_some()).ok_or_else(|| unsupported("not a RelayVSR model"))?;
        let cin = h[format!("{p}lq_proj_in.conv1.weight")]["shape"][1].as_u64().ok_or_else(|| unsupported("RelayVSR without lq_proj_in.conv1"))?;
        let factor = diffusion::relayvsr::factor_of(cin as usize).map_err(|e| unsupported(e.to_string()))?;
        Ok((16 / factor) as u32)
    }

    pub(crate) fn decode_relayvsr(&self, req: &VsrDecodeRequest, progress: &mut dyn ProgressSink) -> EngineResult<ImageBatch> {
        let file = req.vae.source.as_ref().ok_or_else(|| unsupported("VSR Decode without a VAE file"))?;
        if !is_relayvsr_vae(file) {
            return Err(unsupported(format!("VSR Decode with {}, which isn't RelayVSR's Flash decoder", file.name)));
        }
        let LatentSamples::Single(t) = &req.latent.samples else {
            return Err(unsupported("VSR Decode of an audio/video latent"));
        };
        let &[1, ch, keys, lh, lw] = t.shape.as_slice() else {
            return Err(unsupported(format!("VSR Decode of a latent of shape {:?}", t.shape)));
        };
        if ch != diffusion::relayvsr::CH || t.format != LatentFormat::RelayVsr {
            return Err(unsupported("VSR Decode of a latent RelayVSR didn't sample"));
        }
        let latent = t.data.downcast_ref::<HostLatent>().ok_or_else(|| unsupported("decoding a latent this engine didn't sample"))?;
        let img = &req.images;
        if img.count == 0 {
            return Err(EngineError::InvalidInput("VSR Decode without frames".into()));
        }
        let data = frames_f32(img);
        let frames = diffusion::pipeline::RelayVsrFrames {
            data: &data,
            count: img.count as usize,
            height: img.height as usize,
            width: img.width as usize,
            channels: img.channels as usize,
        };
        let mut gen = self.gen();
        gen.ensure_relayvsr_vae(&file.path).map_err(internal)?;
        let factor = gen.relayvsr_vae_factor().unwrap_or(1);
        let rgb = gen
            .decode_relayvsr(&latent.data, keys, lh, lw, &frames, req.detail as f32, |done, total| {
                progress.progress(done as u32, total as u32);
                if progress.interrupted() { Err(Cancelled.into()) } else { Ok(()) }
            })
            .map_err(internal)?;
        Ok(ImageBatch::from_f32(img.count, img.height * factor as u32, img.width * factor as u32, 3, rgb))
    }
}
