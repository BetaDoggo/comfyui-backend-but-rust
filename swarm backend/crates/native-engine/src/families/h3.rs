//! MiniMax H3 and MiniMax-H3-Image: video, audio and pictures.

use std::path::Path;
use std::sync::Arc;

use diffusion::h3;
use diffusion::h3vae;
use diffusion::h3window;
use diffusion::pipeline::{Cond, H3Conds, H3Request};
use diffusion::preview;
use diffusion::samplers::{self, ModelSampling};
use diffusion::vision::PromptImage;
use swarm_engine_api::*;

use crate::conds::{conds, DeferredCond};
use crate::detect::{has_h3_encoder, is_h3_vae, Family};
use crate::pixels::{first_rgb, rgb_frames};
use crate::sampling::{report, sampling, schedule, Plan};
use crate::settings::ModelSettings;
use crate::{internal, noise, unsupported, HostLatent, NativeEngine};

/// MiniMax-H3-Image's `MiniMaxH3ImageModelSampling`: the sigma grid its heads were distilled on, from the file.
pub(crate) fn h3_image_sampling(path: &Path) -> EngineResult<ModelSampling> {
    let st = diffusion::st::SafeTensors::open(path).map_err(internal)?;
    let grid: Vec<f32> = h3::image_sigmas(&st).map_err(|e| unsupported(e.to_string()))?.iter().map(|g| *g as f32).collect();
    Ok(ModelSampling::Grid(samplers::SigmaGrid::new(&grid).map_err(internal)?))
}

/// The reference pictures and keyframes of a MiniMax H3 prompt for a target of shape `sh`.
fn h3_conds(cond: &DeferredCond, meta: &CondMeta, family: Family, sh: &h3::Shape) -> EngineResult<H3Conds> {
    let mut out = H3Conds::default();
    if !cond.images.is_empty() {
        // SwarmTextEncodeAdvanced's images: shown to the text encoder as they are, with no reference latents
        if cond.minimax.is_some() {
            return Err(unsupported("Prompt Images and MiniMax H3 references at once"));
        }
        if family != Family::H3 {
            return Err(unsupported("Prompt Images on MiniMax-H3-Image (it takes MiniMaxH3ImageConditioning's pictures)"));
        }
        out.label = "<Picture {}>: ".into();
        out.pictures = cond.images.iter().map(|img| diffusion::pipeline::H3Picture { vision: img.clone(), latent: None }).collect();
    }
    if let Some(r) = &cond.minimax {
        if !r.audios.is_empty() || r.videos.iter().any(|(_, track)| track.is_some()) {
            return Err(unsupported("reference audio and reference video soundtracks on MiniMax H3 (pictures and silent videos only)"));
        }
        if r.ref_image_size != "match" && r.ref_image_size != "max" {
            return Err(unsupported(format!("MiniMax H3 ref_image_size {:?}", r.ref_image_size)));
        }
        let vae = match &r.vae {
            Some(v) => {
                let file = v.source.as_ref().ok_or_else(|| unsupported("the pixel-space VAE for MiniMax H3 reference pictures"))?;
                if !has_h3_encoder(file) {
                    return Err(unsupported(format!("{} for MiniMax H3 reference pictures (it takes an H3 VAE)", file.name)));
                }
                Some(file.path.clone())
            }
            None => None,
        };
        let images: Vec<PromptImage> = r.images.iter().filter(|b| b.count > 0).map(first_rgb).collect();
        (out.label, out.pictures) = match (family, r.style) {
            (Family::H3, MiniMaxRefStyle::Video) => {
                ("<Picture {}>: ".into(), diffusion::pipeline::ref2va_pictures(&images, (r.width as usize, r.height as usize), r.ref_image_size == "max", vae.is_some()))
            }
            (Family::H3Image, MiniMaxRefStyle::Image) => ("Picture {}: ".into(), diffusion::pipeline::image_pictures(&images, vae.is_some())),
            (Family::H3Image, _) => return Err(unsupported("MiniMax H3 video references on MiniMax-H3-Image: set the model's class to MiniMax H3 Image in SwarmUI")),
            _ => return Err(unsupported("MiniMaxH3ImageConditioning's pictures on the MiniMax H3 video model")),
        };
        // the videos are cut to the clip's length, as SwarmUI's node gives it
        let clip = diffusion::pipeline::h3_clip_frames(r.length.max(1) as usize);
        for (frames, _) in r.videos.iter().filter(|(b, _)| b.count > 0) {
            let v = diffusion::pipeline::ref2va_video(&rgb_frames(frames), clip, vae.is_some()).map_err(|e| unsupported(format!("{e:#}")))?;
            out.videos.push(v);
        }
        out.vae = vae;
    }
    // the clip's frames on the 17k + 5 grid, or one for a still
    let frames = if sh.t == 1 { 1 } else { (sh.t.max(2) - 2) / 5 * 17 + 5 };
    for k in &meta.minimax_keyframes {
        if family != Family::H3 {
            return Err(unsupported("keyframes on MiniMax-H3-Image"));
        }
        let LatentSamples::Single(t) = &k.latent.samples else { return Err(unsupported("an audio/video keyframe latent")) };
        if t.shape != [1, 24, 1, sh.h, sh.w] {
            return Err(unsupported(format!("a keyframe latent of shape {:?} for a {}x{} clip", t.shape, sh.w * 16, sh.h * 16)));
        }
        if k.frame_index as usize >= frames {
            return Err(unsupported(format!("a keyframe at frame {} of a {frames} frame clip", k.frame_index)));
        }
        let z = t.data.downcast_ref::<HostLatent>().ok_or_else(|| unsupported("a keyframe latent this engine didn't encode"))?;
        out.keyframes.push((k.frame_index as usize, z.data.clone()));
    }
    Ok(out)
}

/// The conditioning entries of a MiniMax H3 or MiniMax-H3-Image request on a `(lh, lw)` latent of shape `sh`: the
/// positive's, each with its pictures and keyframes, and the negative's when the sampling reads them, which take
/// neither. Returns the text encoder they share.
fn h3_entries<'a>(req: &'a SampleRequest, family: Family, sh: &h3::Shape, (lh, lw): (usize, usize), uses_negative: bool)
    -> EngineResult<(&'a DeferredCond, Vec<Cond>, Vec<H3Conds>, Vec<Cond>)> {
    let positive = conds(&req.positive, family, (lh, lw))?;
    let negative = if uses_negative { conds(&req.negative, family, (lh, lw))? } else { Vec::new() };
    // process_conds resizes masks against the packed audio/video latent's one dimension, which fails
    if family == Family::H3 && positive.iter().chain(&negative).any(|(_, m, _)| m.mask.is_some()) {
        return Err(unsupported("regional prompts (ConditioningSetMask) on MiniMax H3: ComfyUI can't fit a mask to its joint audio/video latent"));
    }
    let first = positive[0].0;
    for (cond, ..) in positive.iter().chain(&negative) {
        if cond.text_encoder != first.text_encoder {
            return Err(unsupported("MiniMax H3 conditioning entries from different text encoders"));
        }
        if !cond.loras.is_empty() {
            return Err(unsupported("LoRAs on MiniMax H3's text encoder"));
        }
    }
    if negative.iter().any(|(cond, ..)| cond.minimax.is_some() || !cond.images.is_empty()) {
        return Err(unsupported("pictures on the negative prompt of MiniMax H3"));
    }
    let mut pictures = Vec::with_capacity(positive.len());
    for (cond, meta, _) in &positive {
        pictures.push(h3_conds(cond, meta, family, sh)?);
    }
    let positive = positive.into_iter().map(|(.., c)| c).collect();
    Ok((first, positive, pictures, negative.into_iter().map(|(.., c)| c).collect()))
}

/// Refuses what H3's sampling can't combine with several conditioning entries or with pictures and keyframes.
fn h3_combinations(windows: Option<&h3window::ContextWindows>, sparse: bool, sh: &h3::Shape, positive: &[Cond], pictures: &[H3Conds], negative: &[Cond])
    -> EngineResult<()> {
    let windowed = windows.filter(|w| w.applies(sh));
    if windowed.is_some_and(|w| w.split_conds) && (positive.len() > 1 || negative.len() > 1) {
        return Err(unsupported("split_conds_to_windows with several conditioning entries (<alternate>, <fromto>, timestep ranges) on MiniMax H3"));
    }
    let conditioned = pictures.iter().any(|c| !c.keyframes.is_empty() || c.pictures.iter().any(|p| p.latent.is_some()));
    if conditioned && (windowed.is_some() || sparse) {
        return Err(unsupported("MiniMax H3 keyframes and reference pictures with context windows or sparse attention"));
    }
    Ok(())
}

/// RGB f32 `[3, frames, h, w]` in 0..1 to an image batch of `frames` images.
fn clip_images(clip: &h3vae::Clip, frames: usize) -> ImageBatch {
    let (h, w) = (clip.h, clip.w);
    let mut rgb = vec![0u8; frames * h * w * 3];
    for c in 0..3 {
        for f in 0..frames {
            for i in 0..h * w {
                rgb[(f * h * w + i) * 3 + c] = (clip.data[((c * clip.t + f) * h) * w + i] * 255.0).round() as u8;
            }
        }
    }
    ImageBatch::from_u8(frames as u32, h as u32, w as u32, 3, rgb)
}

impl NativeEngine {
    /// A text-to-video clip: returns the video and audio latents.
    pub(crate) fn sample_h3(&self, req: &SampleRequest, settings: &ModelSettings, progress: &mut dyn ProgressSink) -> EngineResult<Latent> {
        let mode = self.preview_mode(req);
        let file = req.model.source.as_ref().ok_or_else(|| unsupported("a model without a source file"))?;
        let LatentSamples::AudioVideo { video, audio } = &req.latent.samples else {
            return Err(unsupported("MiniMax H3 needs its joint audio/video latent"));
        };
        let (&[1, 24, t, lh, lw], &[1, 32, 2, audio_t]) = (video.shape.as_slice(), audio.shape.as_slice()) else {
            return Err(unsupported(format!("MiniMax H3 latents of shape {:?} and {:?}", video.shape, audio.shape)));
        };
        if t < 1 || lh % 2 != 0 || lw % 2 != 0 {
            return Err(unsupported("MiniMax H3 needs at least 1 video frame and a width and height in multiples of 32"));
        }
        if req.negative.entries.iter().any(|e| !e.meta.minimax_keyframes.is_empty()) {
            return Err(unsupported("keyframes on the negative prompt of MiniMax H3"));
        }
        let partial = req.start_at_step != 0 || req.end_at_step < req.steps || !req.add_noise || req.denoise != 1.0;
        if partial || req.latent.noise_mask.is_some() || req.latent.audio_noise_mask.is_some() || !video.data.is_none() || !audio.data.is_none() {
            return Err(unsupported("init videos, refiners and noise masks on MiniMax H3"));
        }
        if h3::hyperflow_config(&file.path).is_some() {
            if !h3::hyperflow_sampler_ok(&req.sampler) {
                return Err(unsupported(format!("the {} sampler on HyperFlow H3 Flash (only euler and res_multistep)", req.sampler)));
            }
            if !settings.loras.is_empty() {
                return Err(unsupported("LoRAs on HyperFlow H3 Flash (its layers are pruned and factorized)"));
            }
        }
        let shape = h3::Shape { t, h: lh, w: lw, audio_t };
        let sigmas = schedule(req, settings, (lh, lw))?.ok_or_else(|| EngineError::InvalidInput("no steps to sample".into()))?;
        let plan = Plan { sigmas, latent: None, mask: None, differential: None };
        let sampling = sampling(req, settings, &plan, 1)?;
        let (cond, positive, conds, negative) = h3_entries(req, Family::H3, &shape, (lh, lw), sampling.uses_negative())?;
        let refuses_conds = settings.sparse.as_ref().is_some_and(|sp| !sp.takes_conditions());
        h3_combinations(settings.windows.as_ref(), refuses_conds, &shape, &positive, &conds, &negative)?;
        let ModelSampling::Flow { shift } = settings.model_sampling else { unreachable!("H3 is a flow model") };
        let mut gen = self.gen();
        gen.ensure_h3(&file.path).map_err(internal)?;
        gen.ensure_h3_te(&cond.text_encoder).map_err(internal)?;
        gen.set_int8_attention(settings.int8_attention);
        gen.set_loras(&settings.loras).map_err(internal)?;
        let mut noise = noise::h3_noise(req.noise_seed, req.variation, (24, t, lh, lw), shape.audio_len());
        if let Some(w) = &settings.windows {
            // the sampler's seed, as ComfyUI's sampler wrapper reads it
            w.freenoise(&mut noise, &shape, req.noise_seed);
        }
        let r = H3Request {
            positive,
            negative,
            shape,
            sampling,
            shifts: (shift, settings.audio_shift),
            noise,
            sparse: settings.sparse.clone(),
            windows: settings.windows.clone(),
            conds,
            seed: req.noise_seed,
        };
        let (mut latent, stats) = gen
            .sample_h3(&r, |step| report(mode, progress, 1, step, |x0| (preview::h3(x0, t, lh, lw), lh, lw)), None)
            .map_err(internal)?;
        tracing::info!("h3: text {:.0} ms, sampling {:.0} ms", stats.text_ms, stats.sample_ms);
        // the pixel head's frames ride with the video latent, for its decode
        let dwd = gen.take_h3_dwd_pixels().map(|clip| clip_images(&clip, clip.t));
        drop(gen);
        let audio_data = latent.split_off(shape.video_len());
        Ok(req.latent.with_samples(LatentSamples::AudioVideo {
            video: LatentTensor { format: video.format, shape: video.shape.clone(), data: Opaque::new(HostLatent { data: latent, dwd }) },
            audio: LatentTensor { format: audio.format, shape: audio.shape.clone(), data: Opaque::new(HostLatent::new(audio_data)) },
        }))
    }

    /// A MiniMax-H3-Image picture from `MiniMaxH3ImageConditioning`'s or `SwarmEmptyMiniMaxH3ImageLatent`'s latent.
    pub(crate) fn sample_h3_image(&self, req: &SampleRequest, settings: &ModelSettings, progress: &mut dyn ProgressSink) -> EngineResult<Latent> {
        let mode = self.preview_mode(req);
        let file = req.model.source.as_ref().ok_or_else(|| unsupported("a model without a source file"))?;
        let latent = &req.latent;
        let LatentSamples::Single(tensor) = &latent.samples else {
            return Err(unsupported("MiniMax-H3-Image with an audio/video latent: set the model's class to MiniMax H3 Image in SwarmUI"));
        };
        let &[1, 24, 1, lh, lw] = tensor.shape.as_slice() else {
            if let [b, 24, 1, _, _] = tensor.shape.as_slice() {
                return Err(unsupported(format!("batches of {b} on MiniMax-H3-Image (use Images instead of Batch Size)")));
            }
            return Err(unsupported(format!("MiniMax-H3-Image latents of shape {:?} (it takes SwarmEmptyMiniMaxH3ImageLatent's or MiniMaxH3ImageConditioning's)", tensor.shape)));
        };
        if lh % 2 != 0 || lw % 2 != 0 {
            return Err(unsupported("MiniMax-H3-Image needs a width and height in multiples of 32"));
        }
        let partial = req.start_at_step != 0 || req.end_at_step < req.steps || !req.add_noise || req.denoise != 1.0;
        if partial || latent.noise_mask.is_some() || !tensor.data.is_none() {
            return Err(unsupported("init images, refiners and noise masks on MiniMax-H3-Image"));
        }
        if !settings.loras.is_empty() {
            return Err(unsupported("LoRAs on MiniMax-H3-Image (not supported yet)"));
        }
        let shape = h3::Shape::image(lw * 16, lh * 16);
        let sigmas = schedule(req, settings, (lh, lw))?.ok_or_else(|| EngineError::InvalidInput("no steps to sample".into()))?;
        let plan = Plan { sigmas, latent: None, mask: None, differential: None };
        let sampling = sampling(req, settings, &plan, 1)?;
        // regional masks resize to the [1, 24, 1, h, w] latent and cover every channel, as the core's mix takes them
        let (cond, positive, conds, negative) = h3_entries(req, Family::H3Image, &shape, (lh, lw), sampling.uses_negative())?;
        let mut gen = self.gen();
        gen.ensure_h3(&file.path).map_err(internal)?;
        gen.ensure_h3_te(&cond.text_encoder).map_err(internal)?;
        gen.set_int8_attention(settings.int8_attention);
        gen.set_loras(&settings.loras).map_err(internal)?;
        let noise = plan.noise(req, 1, (24, lh, lw));
        let r = H3Request { positive, negative, shape, sampling, shifts: (h3::SHIFT_VIDEO, h3::SHIFT_AUDIO), noise, sparse: None, windows: None, conds, seed: req.noise_seed };
        let (out, stats) = gen
            .sample_h3(&r, |step| report(mode, progress, 1, step, |x0| (preview::h3(x0, 1, lh, lw), lh, lw)), None)
            .map_err(internal)?;
        tracing::info!("h3 image: text {:.0} ms, sampling {:.0} ms", stats.text_ms, stats.sample_ms);
        let video = LatentTensor { format: tensor.format, shape: tensor.shape.clone(), data: Opaque::new(HostLatent::new(out)) };
        Ok(latent.with_samples(LatentSamples::Single(video)))
    }

    /// One picture through an H3 VAE's encoder (keyframes), cropped to multiples of 16 about its centre as
    /// `vae_encode_crop_pixels` does.
    pub(crate) fn encode_h3(&self, file: &ModelFile, pixels: &ImageBatch) -> EngineResult<Latent> {
        if !has_h3_encoder(file) {
            return Err(unsupported(format!("VAE encoding with {} (it has no encoder)", file.name)));
        }
        if pixels.count != 1 {
            return Err(unsupported("encoding more than one frame with MiniMax H3's VAE (only single pictures)"));
        }
        let img = first_rgb(pixels);
        let (w, h) = (img.width / 16 * 16, img.height / 16 * 16);
        if w == 0 || h == 0 {
            return Err(EngineError::InvalidInput(format!("a {}x{} picture for MiniMax H3's VAE", img.width, img.height)));
        }
        let (x0, y0) = ((img.width % 16) / 2, (img.height % 16) / 2);
        let mut rgb = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            rgb.extend_from_slice(&img.rgb[((y0 + y) * img.width + x0) * 3..][..w * 3]);
        }
        let z = self.gen().encode_h3(&file.path, &PromptImage { width: w, height: h, rgb }).map_err(internal)?;
        let tensor = LatentTensor { format: LatentFormat::MiniMaxH3Video, shape: vec![1, 24, 1, h / 16, w / 16], data: Opaque::new(HostLatent::new(z)) };
        Ok(Latent::single(tensor, PixelInfo::image(w as u32, h as u32, 1)))
    }

    pub(crate) fn decode_h3(&self, req: &VaeDecodeRequest, t: &LatentTensor) -> EngineResult<ImageBatch> {
        if req.tiling.as_ref().is_some_and(|v| v.tile_size != 256 || v.overlap != 64) {
            return Err(unsupported("VAE tile sizes other than 256 / 64 on MiniMax H3"));
        }
        let &[1, 24, lt, lh, lw] = t.shape.as_slice() else {
            return Err(unsupported(format!("latent shape {:?}", t.shape)));
        };
        let latent = t.data.downcast_ref::<HostLatent>().ok_or_else(|| unsupported("decoding a latent this engine didn't sample"))?;
        let file = req.vae.source.as_ref().ok_or_else(|| unsupported("the pixel-space VAE"))?;
        if !is_h3_vae(file) {
            return Err(unsupported("this VAE on a MiniMax H3 latent"));
        }
        // one latent is a still (single image mode); otherwise the clip's length on the 17k + 5 grid
        let frames = if lt == 1 { 1 } else { (lt.max(2) - 2) / 5 * 17 + 5 };
        let shape = h3::Shape { t: lt, h: lh, w: lw, audio_t: 0 };
        let clip = self.gen().decode_h3(&file.path, &latent.data, shape, frames).map_err(internal)?;
        Ok(clip_images(&clip, frames))
    }

    pub(crate) fn decode_h3_dwd(&self, latent: &Latent) -> EngineResult<ImageBatch> {
        let video = match &latent.samples {
            LatentSamples::AudioVideo { video, .. } => video,
            LatentSamples::Single(t) if t.format == LatentFormat::MiniMaxH3Video => t,
            _ => return Err(unsupported("DWD Decode of a latent other than MiniMax H3's (only pi-H3's DWD adapters have a pixel head)")),
        };
        let data = video.data.downcast_ref::<HostLatent>().ok_or_else(|| unsupported("DWD Decode of a latent this engine didn't sample"))?;
        data.dwd.clone().ok_or_else(|| {
            EngineError::InvalidInput("no DWD frames for this latent: connect the output of a sampler whose model has a pi-H3 DWD adapter".into())
        })
    }

    pub(crate) fn decode_h3_audio(&self, req: &VaeDecodeAudioRequest) -> EngineResult<AudioData> {
        let t = match &req.latent.samples {
            LatentSamples::AudioVideo { audio, .. } => audio,
            LatentSamples::Single(t) if t.format == LatentFormat::MiniMaxH3Audio => t,
            _ => return Err(unsupported("audio latents of other models")),
        };
        let &[1, 32, 2, audio_t] = t.shape.as_slice() else {
            return Err(unsupported(format!("audio latent shape {:?}", t.shape)));
        };
        let latent = t.data.downcast_ref::<HostLatent>().ok_or_else(|| unsupported("decoding a latent this engine didn't sample"))?;
        let file = req.vae.source.as_ref().ok_or_else(|| unsupported("audio without an audio VAE"))?;
        let mut wave = self.gen().decode_h3_audio(&file.path, &latent.data, audio_t).map_err(internal)?;
        let right = wave.split_off(wave.len() / 2);
        Ok(AudioData { sample_rate: 32000, channels: vec![Arc::new(wave), Arc::new(right)] })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prompts::prompt_pieces;
    use diffusion::pipeline::{Prompt, Region};

    #[test]
    fn h3_takes_stepped_prompts_and_refuses_what_it_cant_combine() {
        let pieces = prompt_pieces(&ParsedPrompt::parse("a lake <alternate:at dawn, at dusk>"), 4, Family::H3).unwrap();
        assert_eq!(pieces.len(), 4);
        assert!(prompt_pieces(&ParsedPrompt::parse("a lake<break>pines"), 4, Family::H3).unwrap_err().contains("token tags"));
        let shape = h3::Shape { t: 32, h: 4, w: 4, audio_t: 40 };
        let mut w = h3window::ContextWindows::from_frames(56, 22, h3window::Fuse::Pyramid, true).unwrap();
        assert!(w.applies(&shape));
        let one = vec![Cond::plain(Prompt::text("a lake"))];
        let two = vec![one[0].clone(), Cond { region: Region { start_percent: 0.5, end_percent: 1.0, mask: None }, ..one[0].clone() }];
        let (plain, plain2) = (vec![H3Conds::default()], vec![H3Conds::default(); 2]);
        // windows run every entry, as ComfyUI's handler mixes them per window
        assert!(h3_combinations(Some(&w), false, &shape, &two, &plain2, &one).is_ok());
        // split_conds_to_windows picks an entry per window, which only matters with several
        w.split_conds = true;
        assert!(h3_combinations(Some(&w), false, &shape, &two, &plain2, &one).is_err());
        assert!(h3_combinations(Some(&w), false, &shape, &one, &plain, &two).is_err());
        assert!(h3_combinations(Some(&w), false, &shape, &one, &plain, &one).is_ok());
        // short clips sample without windows
        assert!(h3_combinations(Some(&w), false, &h3::Shape { t: 7, ..shape }, &two, &plain2, &one).is_ok());
        let keyframe = vec![H3Conds { keyframes: vec![(0, vec![0.0; 24 * 16])], ..H3Conds::default() }];
        assert!(h3_combinations(Some(&w), false, &shape, &one, &keyframe, &one).is_err());
        assert!(h3_combinations(None, true, &shape, &one, &keyframe, &one).is_err());
        assert!(h3_combinations(None, false, &shape, &one, &keyframe, &one).is_ok());
    }
}
