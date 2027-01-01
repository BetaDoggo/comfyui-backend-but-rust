//! What every family's sampling shares: the schedule, noise masks, the batch's plan, progress and previews.

use diffusion::pipeline::{Inpaint, Sampling, Step};
use diffusion::samplers::{self, SigmaRange};
use swarm_engine_api::*;

use crate::settings::ModelSettings;
use crate::{internal, noise, unsupported, HostLatent};

/// Everything in a sampler request the pipeline can't run is refused here.
pub(crate) fn check_sample(req: &SampleRequest) -> EngineResult<()> {
    if !samplers::SAMPLERS.contains(&req.sampler.as_str()) {
        return Err(unsupported(format!("sampler {}", req.sampler)));
    }
    if !samplers::SCHEDULERS.contains(&req.scheduler.as_str()) {
        return Err(unsupported(format!("scheduler {}", req.scheduler)));
    }
    if req.model_negative.is_some() {
        return Err(unsupported("a separate Negative Model"));
    }
    match (req.sigma_min, req.sigma_max) {
        (None, None) => {}
        (Some(_), Some(_)) if !matches!(req.scheduler.as_str(), "karras" | "exponential") => {
            return Err(unsupported("sigma overrides outside Karras and exponential schedules"));
        }
        (Some(lo), Some(hi)) if lo > 0.0 && lo <= hi && hi.is_finite() => {}
        _ => return Err(EngineError::InvalidInput("set both sigma limits with 0 < min <= max, or neither".into())),
    }
    if !(req.rho.is_finite() && req.rho > 0.0) {
        return Err(EngineError::InvalidInput("rho must be finite and positive".into()));
    }
    if req.rho != 7.0 && (req.scheduler != "karras" || req.sigma_min.is_none()) {
        return Err(unsupported("custom rho without a Karras sigma range"));
    }
    if req.tile_size.is_some() {
        return Err(unsupported("tiled sampling"));
    }
    Ok(())
}

/// The sigmas a run takes: `KSampler.set_steps` for `denoise`, then the step range of `PatchedKSampler.sample`. `None`
/// when no step is left, and the latent comes back as it is.
pub(crate) fn schedule(req: &SampleRequest, settings: &ModelSettings, (lh, lw): (usize, usize)) -> EngineResult<Option<Vec<f32>>> {
    let range = req.sigma_min.zip(req.sigma_max).map(|(sigma_min, sigma_max)| SigmaRange { sigma_min, sigma_max, rho: req.rho });
    let schedule = |steps| samplers::sigmas(settings.model_sampling, &req.sampler, &req.scheduler, steps, (lw, lh), range);
    let (start, end) = (req.start_at_step as usize, req.end_at_step as usize);
    samplers::ksampler_sigmas(req.steps as usize, req.denoise, start, end, req.return_with_leftover_noise, schedule).map_err(internal)
}

/// `comfy.utils.reshape_mask`: a noise mask resized to the latent `[batch, channels, lh, lw]`, bilinearly.
fn denoise_mask(m: &Mask, format: LatentFormat, (batch, channels, lh, lw): (usize, usize, usize, usize)) -> EngineResult<Vec<f32>> {
    let (count, h, w) = (m.count as usize, m.height as usize, m.width as usize);
    if m.data.len() != count * h * w {
        return Err(EngineError::InvalidInput(format!("a noise mask of {} values for {count}x{h}x{w}", m.data.len())));
    }
    // ComfyUI's image latents of these models are 5D, where a batch of masks is resized across the batch
    if count > 1 && !matches!(format, LatentFormat::Flux1 | LatentFormat::Flux2) {
        return Err(unsupported("a batch of different noise masks on this model's latents"));
    }
    let resized = diffusion::latent_ops::interpolate(&m.data, [count, 1, h, w], lh, lw, "bilinear").map_err(internal)?;
    let planes = diffusion::latent_ops::repeat_to_batch(&resized, [count, 1, lh, lw], batch);
    Ok(planes.chunks_exact(lh * lw).flat_map(|p| std::iter::repeat_n(p, channels).flatten().copied()).collect())
}

/// What the images of a batch share: the sigmas, and where sampling starts.
pub(crate) struct Plan {
    pub(crate) sigmas: Vec<f32>,
    /// The batch's latent at the sampler's scale; `None` when empty.
    pub(crate) latent: Option<Vec<f32>>,
    /// The batch's noise mask, resized to the latent.
    pub(crate) mask: Option<Vec<f32>>,
    pub(crate) differential: Option<f32>,
}

impl Plan {
    pub(crate) fn new(sigmas: Vec<f32>, latent: &Latent, tensor: &LatentTensor, settings: &ModelSettings) -> EngineResult<Self> {
        let &[batch, channels, lh, lw] = tensor.shape.as_slice() else {
            return Err(unsupported(format!("latent shape {:?}", tensor.shape)));
        };
        let values = match tensor.data.downcast_ref::<HostLatent>() {
            Some(h) if h.data.len() == batch * channels * lh * lw => Some(h.data.clone()),
            Some(h) => return Err(EngineError::InvalidInput(format!("a latent of {} values for shape {:?}", h.data.len(), tensor.shape))),
            None if tensor.data.is_none() => None,
            None => return Err(unsupported("a latent this engine didn't make")),
        };
        let mask = latent.noise_mask.as_ref().map(|m| denoise_mask(m, tensor.format, (batch, channels, lh, lw))).transpose()?;
        Ok(Plan { sigmas, latent: values, mask, differential: settings.differential })
    }

    /// The noise of the batch's images one after another: SwarmKSampler's, or zeros without `add_noise`.
    pub(crate) fn noise(&self, req: &SampleRequest, batch: usize, (channels, lh, lw): (usize, usize, usize)) -> Vec<f32> {
        if !req.add_noise {
            return vec![0.0; batch * channels * lh * lw];
        }
        (0..batch).flat_map(|i| noise::swarm_noise(req.noise_seed, req.variation, i as u64, channels, lh, lw)).collect()
    }
}

/// The sampling of a batch of `batch` images, all together.
pub(crate) fn sampling(req: &SampleRequest, settings: &ModelSettings, plan: &Plan, batch: usize) -> EngineResult<Sampling> {
    Ok(Sampling {
        sampler: req.sampler.clone(),
        model_sampling: settings.model_sampling,
        sigmas: plan.sigmas.clone(),
        cfg: req.cfg,
        seed: req.noise_seed,
        batch_index: 0,
        batch_size: batch,
        images: batch,
        tweaks: settings.tweaks,
        latent: plan.latent.clone(),
        inpaint: plan.mask.as_ref().map(|m| Inpaint { mask: m.clone(), differential: plan.differential }),
    })
}

/// Which image of a step over images `first..first + images` of `batch` SwarmKSampler's `previews` shows, if any.
fn preview_image(mode: PreviewMode, (first, images): (usize, usize), batch: usize, step: usize) -> Option<usize> {
    let shown = match mode {
        PreviewMode::None => return None,
        PreviewMode::One => 0,
        PreviewMode::Second => 1 % batch,
        // Iterate goes through the images a step at a time
        PreviewMode::Iterate => first + step % images,
        PreviewMode::Default | PreviewMode::Animate => first,
    };
    (first..first + images).contains(&shown).then(|| shown - first)
}

/// Sends a step's progress within the whole batch, and its preview. False once cancelled.
pub(crate) fn report(mode: PreviewMode, progress: &mut dyn ProgressSink, batch: usize, step: Step, image: impl FnOnce(&[f32]) -> (Vec<u8>, usize, usize)) -> bool {
    progress.progress((step.first * step.total + step.index * step.images) as u32, (batch * step.total) as u32);
    if let Some(i) = preview_image(mode, (step.first, step.images), batch, step.index) {
        let per = step.denoised.len() / step.images.max(1);
        if let Some(x0) = step.denoised.get(i * per..(i + 1) * per) {
            let (rgb, h, w) = image(x0);
            progress.preview(PreviewImage::Rgb(ImageBatch::from_u8(1, h as u32, w as u32, 3, rgb)));
        }
    }
    !progress.interrupted()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn refuses_ignored_sampler_inputs() {
        let mut req = SampleRequest {
            model: ModelHandle::new(None, Some("primary".into()), Opaque::none()),
            model_negative: Some(ModelHandle::new(None, Some("secondary".into()), Opaque::none())),
            positive: Conditioning::default(), negative: Conditioning::default(),
            latent: Latent::single(LatentTensor { format: LatentFormat::Image16Ch, shape: vec![1, 16, 8, 8], data: Opaque::none() }, PixelInfo::image(64, 64, 1)),
            noise_seed: 1, add_noise: true, steps: 1, start_at_step: 0, end_at_step: 1, return_with_leftover_noise: false,
            denoise: 1., cfg: 1., sampler: "euler".into(), scheduler: "simple".into(), variation: None,
            sigma_min: None, sigma_max: None, rho: 7., previews: PreviewMode::None, tile_size: None,
        };
        assert!(matches!(check_sample(&req), Err(EngineError::Unsupported(_))));
        req.model_negative = None;
        check_sample(&req).unwrap();
        req.sigma_min = Some(0.1);
        assert!(matches!(check_sample(&req), Err(EngineError::InvalidInput(_))));
        req.sigma_max = Some(1.);
        assert!(matches!(check_sample(&req), Err(EngineError::Unsupported(_))));
        req.scheduler = "karras".into();
        check_sample(&req).unwrap();
        req.rho = 0.;
        assert!(matches!(check_sample(&req), Err(EngineError::InvalidInput(_))));
    }

    #[test]
    fn preview_modes_pick_images_like_swarm() {
        // (first, images) of the run, the batch, the step
        assert_eq!(preview_image(PreviewMode::None, (0, 1), 1, 0), None);
        assert_eq!(preview_image(PreviewMode::One, (0, 2), 2, 0), Some(0));
        assert_eq!(preview_image(PreviewMode::Second, (0, 2), 2, 0), Some(1));
        assert_eq!(preview_image(PreviewMode::Second, (0, 1), 1, 0), Some(0));
        // a run of the second half of the batch
        assert_eq!(preview_image(PreviewMode::One, (2, 2), 4, 0), None);
        assert_eq!(preview_image(PreviewMode::Default, (2, 2), 4, 0), Some(0));
        assert_eq!(preview_image(PreviewMode::Iterate, (0, 3), 3, 4), Some(1));
    }

    #[test]
    fn noise_masks_resize_to_every_channel_and_image() {
        let mask = Mask { count: 1, height: 2, width: 2, data: Arc::new(vec![0.0, 1.0, 0.0, 1.0]) };
        let m = denoise_mask(&mask, LatentFormat::Image16Ch, (2, 3, 2, 4)).unwrap();
        assert_eq!(m.len(), 2 * 3 * 2 * 4);
        // torch's bilinear, align_corners=False: [0, 0.25, 0.75, 1] across
        assert!(m.chunks_exact(4).all(|row| row == [0.0, 0.25, 0.75, 1.0]), "{m:?}");
        let two = Mask { count: 2, height: 1, width: 1, data: Arc::new(vec![0.0, 1.0]) };
        assert_eq!(denoise_mask(&two, LatentFormat::Flux2, (3, 1, 1, 1)).unwrap(), [0.0, 1.0, 0.0]);
        assert!(matches!(denoise_mask(&two, LatentFormat::Image16Ch, (2, 1, 1, 1)), Err(EngineError::Unsupported(_))));
    }
}
