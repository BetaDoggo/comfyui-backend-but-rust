//! LTX 2.5: video with sound.

use std::cell::RefCell;
use std::sync::Arc;

use diffusion::ltx::{self, Shape};
use diffusion::pipeline::{Cond, LtxRequest};
use diffusion::preview;
use swarm_engine_api::*;

use crate::conds::conds;
use crate::detect::{is_ltx_vae, Family};
use crate::pixels::rgb_frames;
use crate::sampling::{report, sampling, schedule, Plan};
use crate::settings::ModelSettings;
use crate::{internal, noise, unsupported, HostLatent, NativeEngine};

/// A stream's values, `None` while it's empty.
fn values(t: &LatentTensor) -> EngineResult<Option<&[f32]>> {
    match t.data.downcast_ref::<HostLatent>() {
        Some(h) if h.data.len() == t.shape.iter().product::<usize>() => Ok(Some(&h.data)),
        Some(h) => Err(EngineError::InvalidInput(format!("a latent of {} values for shape {:?}", h.data.len(), t.shape))),
        None if t.data.is_none() => Ok(None),
        None => Err(unsupported("a latent this engine didn't make")),
    }
}

/// The share of each latent frame that is denoised: a mask's pictures are its frames, or one is for them all.
fn per_frame(mask: Option<&Mask>, t: usize) -> EngineResult<Vec<f32>> {
    let Some(m) = mask else { return Ok(vec![1.0; t]) };
    let plane = (m.width * m.height) as usize;
    if plane == 0 || m.data.len() != plane * m.count as usize || (m.count != 1 && m.count as usize != t) {
        return Err(unsupported(format!("a noise mask of {} pictures on a clip of {t} latent frames", m.count)));
    }
    let frames = m.data.chunks_exact(plane).map(|p| p.iter().all(|v| *v == p[0]).then_some(p[0])).collect::<Option<Vec<_>>>();
    let frames = frames.ok_or_else(|| unsupported("a mask over part of a frame or of the sound on LTX 2.5 (it keeps or changes whole frames, and all of the sound)"))?;
    Ok((0..t).map(|i| frames[i % frames.len()]).collect())
}

/// The clip's frames a second, which its conditioning carries. ComfyUI takes 25 without `LTXVConditioning`.
fn frame_rate(c: &Conditioning) -> EngineResult<f64> {
    let mut rates = c.entries.iter().map(|e| e.meta.frame_rate.unwrap_or(25.0));
    let first = rates.next().unwrap_or(25.0);
    if rates.any(|r| r != first) || !(first > 0.0 && first.is_finite()) {
        return Err(EngineError::InvalidInput("LTX 2.5 needs one frame rate above 0".into()));
    }
    Ok(first)
}

impl NativeEngine {
    pub(crate) fn sample_ltx(&self, req: &SampleRequest, settings: &ModelSettings, progress: &mut dyn ProgressSink) -> EngineResult<Latent> {
        let mode = self.preview_mode(req);
        let file = req.model.source.as_ref().ok_or_else(|| unsupported("a model without a source file"))?;
        let LatentSamples::AudioVideo { video, audio } = &req.latent.samples else {
            return Err(unsupported("LTX 2.5 without its sound: join the video latent with LTXVEmptyLatentAudio's (LTXVConcatAVLatent)"));
        };
        let (&[1, ltx::VIDEO_C, t, lh, lw], &[1, ltx::AUDIO_C, audio_t, ltx::AUDIO_F]) = (video.shape.as_slice(), audio.shape.as_slice()) else {
            return Err(unsupported(format!("LTX 2.5 latents of shape {:?} and {:?} (one clip at a time)", video.shape, audio.shape)));
        };
        if t == 0 || lh == 0 || lw == 0 || audio_t == 0 {
            return Err(EngineError::InvalidInput("an empty clip".into()));
        }
        let shape = Shape { t, h: lh, w: lw, audio: audio_t, fps: frame_rate(&req.positive)? };
        let n = shape.video_len() + shape.audio_len();
        let latent = match (values(video)?, values(audio)?) {
            (None, None) => None,
            (v, a) => Some([v.map_or_else(|| vec![0.0; shape.video_len()], <[f32]>::to_vec), a.map_or_else(|| vec![0.0; shape.audio_len()], <[f32]>::to_vec)].concat()),
        };
        let masked = req.latent.noise_mask.is_some() || req.latent.audio_noise_mask.is_some();
        let (frames, sound) = (per_frame(req.latent.noise_mask.as_ref(), t)?, per_frame(req.latent.audio_noise_mask.as_ref(), 1)?);
        let mask = (masked && frames.iter().chain(&sound).any(|m| *m != 1.0)).then(|| {
            (0..n).map(|i| if i < shape.video_len() { frames[i / (lh * lw) % t] } else { sound[0] }).collect::<Vec<f32>>()
        });
        let Some(sigmas) = schedule(req, settings, (lh, lw))? else { return Ok(req.latent.clone()) };
        // what a mask keeps of an empty latent is its zeros
        let latent = latent.or_else(|| mask.is_some().then(|| vec![0.0; n]));
        let plan = Plan { sigmas, latent, mask, differential: settings.differential };
        let sampling = sampling(req, settings, &plan, 1)?;
        let positive = conds(&req.positive, Family::Ltx, (lh, lw))?;
        let negative = if sampling.uses_negative() { conds(&req.negative, Family::Ltx, (lh, lw))? } else { Vec::new() };
        let te = positive[0].0.text_encoder.clone();
        for (cond, _, _) in positive.iter().chain(&negative) {
            if cond.encoder != Family::Ltx {
                return Err(unsupported("a prompt from another model's text encoder: choose ltxv, and LTX 2.5's Gemma file, in the CLIP loader"));
            }
            if cond.text_encoder != te {
                return Err(unsupported("LTX 2.5 conditioning entries from different text encoders"));
            }
            if !cond.loras.is_empty() {
                return Err(unsupported("LoRAs on LTX 2.5's text encoder"));
            }
        }
        let prompts = |side: Vec<(_, _, Cond)>| side.into_iter().map(|(.., c)| c).collect::<Vec<Cond>>();
        let noise = if req.add_noise { noise::h3_noise(req.noise_seed, req.variation, (ltx::VIDEO_C, t, lh, lw), shape.audio_len()) } else { vec![0.0; n] };
        let r = LtxRequest { positive: prompts(positive), negative: prompts(negative), shape, sampling, noise, te };
        let mut gen = self.gen();
        progress.stage("load_model", 0, 0);
        gen.ensure_ltx(&file.path).map_err(internal)?;
        gen.set_int8_attention(settings.int8_attention);
        gen.set_loras(&settings.loras).map_err(internal)?;
        let sink = RefCell::new(progress);
        let (mut out, stats) = gen
            .sample_ltx(&r, |step| report(mode, &mut **sink.borrow_mut(), 1, step, |x0| (preview::ltx(x0, t, lh, lw), lh, lw)))
            .map_err(internal)?;
        drop(gen);
        tracing::info!("ltx 2.5: text {:.0} ms, sampling {:.0} ms", stats.text_ms, stats.sample_ms);
        let sound = out.split_off(shape.video_len());
        Ok(req.latent.with_samples(LatentSamples::AudioVideo {
            video: LatentTensor { data: Opaque::new(HostLatent::new(out)), ..video.clone() },
            audio: LatentTensor { data: Opaque::new(HostLatent::new(sound)), ..audio.clone() },
        }))
    }

    /// Any tiling asked for is left out: the decoder runs a frame at a time without seams, in the memory of a few.
    pub(crate) fn decode_ltx(&self, req: &VaeDecodeRequest, t: &LatentTensor, progress: &mut dyn ProgressSink) -> EngineResult<ImageBatch> {
        let &[1, ltx::VIDEO_C, lt, lh, lw] = t.shape.as_slice() else {
            return Err(unsupported(format!("latent shape {:?}", t.shape)));
        };
        if !req.vae.patches.is_empty() {
            return Err(unsupported("Seamless Tileable"));
        }
        let file = ltx_vae(&req.vae)?;
        let z = values(t)?.ok_or_else(|| unsupported("decoding an empty latent"))?;
        let frames = self.gen().decode_ltx(&file.path, z, (lt, lh, lw), |i, n| {
            progress.progress(i as u32, n as u32);
            !progress.interrupted()
        }).map_err(internal)?;
        Ok(ImageBatch::from_u8(frames.len() as u32, lh as u32 * 32, lw as u32 * 32, 3, frames.concat()))
    }

    pub(crate) fn decode_ltx_audio(&self, req: &VaeDecodeAudioRequest, t: &LatentTensor) -> EngineResult<AudioData> {
        let &[1, ltx::AUDIO_C, _, ltx::AUDIO_F] = t.shape.as_slice() else {
            return Err(unsupported(format!("audio latent shape {:?}", t.shape)));
        };
        let z = values(t)?.ok_or_else(|| unsupported("decoding an empty latent"))?;
        let sound = self.gen().decode_ltx_audio(&ltx_vae(&req.vae)?.path, z).map_err(internal)?;
        Ok(AudioData { sample_rate: ltx::AUDIO_RATE, channels: sound.map(Arc::new).into() })
    }

    /// A clip's pictures to latents: as many of them as make 8n + 1, as ComfyUI cuts them.
    pub(crate) fn encode_ltx(&self, file: &ModelFile, pixels: &ImageBatch) -> EngineResult<Latent> {
        let (w, h) = (pixels.width as usize, pixels.height as usize);
        if pixels.count == 0 || w % 32 != 0 || h % 32 != 0 || w * h == 0 {
            return Err(EngineError::InvalidInput(format!("LTX 2.5's VAE takes a width and height in multiples of 32, not {w}x{h}")));
        }
        let count = (pixels.count as usize - 1) / 8 * 8 + 1;
        let frames: Vec<_> = rgb_frames(pixels).take(count).collect();
        let views: Vec<&[f32]> = frames.iter().map(|f| f.rgb.as_slice()).collect();
        let z = self.gen().encode_ltx(&file.path, &views, w, h).map_err(internal)?;
        let tensor = LatentTensor { format: LatentFormat::LtxvVideo, shape: vec![1, ltx::VIDEO_C, (count - 1) / 8 + 1, h / 32, w / 32], data: Opaque::new(HostLatent::new(z)) };
        Ok(Latent::single(tensor, PixelInfo { frames: count as u32, ..PixelInfo::image(pixels.width, pixels.height, 1) }))
    }
}

fn ltx_vae(vae: &VaeHandle) -> EngineResult<&ModelFile> {
    let file = vae.source.as_ref().ok_or_else(|| unsupported("the pixel-space VAE"))?;
    if !is_ltx_vae(file) {
        return Err(unsupported("this VAE on an LTX 2.5 latent"));
    }
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masks_are_read_a_frame_at_a_time() {
        let mask = |count, width, data: Vec<f32>| Mask { count, height: 1, width, data: Arc::new(data) };
        assert_eq!(per_frame(None, 2).unwrap(), [1.0, 1.0]);
        assert_eq!(per_frame(Some(&mask(1, 2, vec![0.5, 0.5])), 3).unwrap(), [0.5; 3]);
        assert_eq!(per_frame(Some(&mask(2, 1, vec![0.0, 1.0])), 2).unwrap(), [0.0, 1.0]);
        assert!(matches!(per_frame(Some(&mask(1, 2, vec![0.0, 1.0])), 3), Err(EngineError::Unsupported(_))));
        assert!(matches!(per_frame(Some(&mask(2, 1, vec![0.0, 1.0])), 3), Err(EngineError::Unsupported(_))));
    }

    #[test]
    fn a_clip_has_one_frame_rate() {
        let entry = |rate| Conditioning::single(Opaque::none(), CondMeta { frame_rate: rate, ..CondMeta::default() });
        assert_eq!(frame_rate(&entry(None)).unwrap(), 25.0);
        assert_eq!(frame_rate(&entry(Some(24.0))).unwrap(), 24.0);
        assert!(frame_rate(&entry(Some(0.0))).is_err());
        let mut two = entry(Some(24.0));
        two.entries.extend(entry(Some(25.0)).entries);
        assert!(frame_rate(&two).is_err());
    }
}
