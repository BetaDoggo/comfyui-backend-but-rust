//! Steppe's latent upscalers and translators, and AyVAE, which has nodes of its own beside the ordinary VAE's.

use diffusion::ayvae::{Effort, TileSize, CELL};
use diffusion::pipeline::{Cancelled, SteppeLatents};
use diffusion::steppe::{Info, Settings, Space, AY};
use swarm_engine_api::*;

use crate::detect::{is_ayvae, metadata};
use crate::latent::raw_values;
use crate::pixels::frames_f32;
use crate::{internal, unsupported, HostLatent, NativeEngine};

/// The Steppe name of a latent's space. SD 1.x's and SDXL's latents look alike, so 4 channels fit either's model.
fn in_space(format: LatentFormat, space: &Space) -> bool {
    match format {
        LatentFormat::AyVae => space.name == "ayvae_v1",
        LatentFormat::Flux2 => space.name == "flux_2",
        LatentFormat::Image16Ch => space.name == "wan_2_1",
        LatentFormat::QwenImage21 => space.name == "qwen_image_2_1",
        LatentFormat::MingImage => space.name == "ming_image",
        LatentFormat::MiniMaxH3Video => space.name == "h3_image",
        LatentFormat::Image4Ch => matches!(space.name, "sd_1_5" | "sdxl"),
        _ => false,
    }
}

/// The space's name in messages, for a latent of `format`.
fn display(format: LatentFormat) -> String {
    match format {
        LatentFormat::AyVae => "AyVAE".into(),
        LatentFormat::Flux2 => "FLUX.2".into(),
        LatentFormat::Image16Ch => "Wan 2.1 VAE (Krea 2, Anima)".into(),
        LatentFormat::QwenImage21 => "Qwen Image 2.1".into(),
        LatentFormat::MingImage => "Ming-Image".into(),
        LatentFormat::MiniMaxH3Video => "MiniMax H3".into(),
        LatentFormat::Image4Ch => "SD 1.x or SDXL".into(),
        f => format!("{f:?}"),
    }
}

/// A run's `(done, of)` to the progress bar, which can stop it.
fn report(progress: &mut dyn ProgressSink) -> impl FnMut(usize, usize) -> anyhow::Result<()> + '_ {
    |done, total| {
        progress.progress(done as u32, total as u32);
        if progress.interrupted() { Err(Cancelled.into()) } else { Ok(()) }
    }
}

fn tiles(size: Option<u32>) -> TileSize {
    size.map(|s| s as usize)
}

pub(crate) fn measure_hff(images: &ImageBatch) -> EngineResult<f64> {
    let frames = (0..images.count).map(|i| images.frame_f32(i));
    diffusion::steppe::hff(frames, images.height as usize, images.width as usize, images.channels as usize)
        .map_err(|e| EngineError::InvalidInput(format!("Steppe Measure HFF: {e:#}")))
}

pub(crate) fn check_ayvae(vae: &ModelFile) -> EngineResult<()> {
    if is_ayvae(vae) {
        Ok(())
    } else {
        Err(EngineError::InvalidInput(format!("{} isn't an AyVAE file", vae.name)))
    }
}

/// A picture's opacity [count][h][w] from a mask (1 is transparent), resized to the pictures and repeated over them, as
/// the node does.
fn mask_opacity(m: &Mask, count: usize, h: usize, w: usize) -> EngineResult<Vec<f32>> {
    let (n, mh, mw) = (m.count as usize, m.height as usize, m.width as usize);
    if n == 0 || m.data.len() != n * mh * mw {
        return Err(EngineError::InvalidInput(format!("a mask of {} values for {n}x{mh}x{mw}", m.data.len())));
    }
    let resized;
    let data: &[f32] = if (mh, mw) == (h, w) {
        &m.data
    } else {
        resized = diffusion::latent_ops::interpolate(&m.data, [n, 1, mh, mw], h, w, "bilinear").map_err(internal)?;
        &resized
    };
    Ok((0..count).flat_map(|i| &data[(i % n) * h * w..][..h * w]).map(|v| (1.0 - v).clamp(0.0, 1.0)).collect())
}

/// The middle `ch` x `cw` of each picture [h][w][c].
fn crop(data: Vec<f32>, (h, w, c): (usize, usize, usize), (ch, cw): (usize, usize)) -> Vec<f32> {
    if (h, w) == (ch, cw) {
        return data;
    }
    let (top, left) = ((h - ch) / 2, (w - cw) / 2);
    data.chunks_exact(h * w * c).flat_map(|p| (0..ch).flat_map(move |y| p[((top + y) * w + left) * c..][..cw * c].iter().copied())).collect()
}

impl NativeEngine {
    /// What a Steppe file is, refused if this engine or the node can't run it.
    pub(crate) fn check_steppe(&self, model: &ModelFile, translator: bool) -> EngineResult<Info> {
        let meta = metadata(model);
        if !diffusion::steppe::is_steppe(&meta) {
            return Err(EngineError::InvalidInput(format!("{} isn't a Steppe model", model.name)));
        }
        let info = Info::read(&meta).map_err(internal)?;
        if info.source.is_some() != translator {
            return Err(EngineError::InvalidInput(if translator {
                format!("{} is a Steppe upscaler: load it with Load Steppe Upscaler", model.name)
            } else {
                format!("{} is a Steppe translator: load it with Load Steppe Translator", model.name)
            }));
        }
        Ok(info)
    }

    pub(crate) fn run_steppe(&self, req: &SteppeRequest, progress: &mut dyn ProgressSink) -> EngineResult<Latent> {
        let info = self.check_steppe(&req.model, req.task == SteppeTask::Translate)?;
        let (input, output) = (info.input(), info.target);
        let (mut data, [count, c, mut h, mut w], format) = raw_values(&req.latent)?;
        if !in_space(format, input) || c != input.channels {
            let what = if req.task == SteppeTask::Translate { "translates" } else { "upscales" };
            return Err(EngineError::InvalidInput(format!(
                "{} {what} {} latents ({} channels), not this {} latent of {c} channels", info.name, input.display, input.channels, display(format)
            )));
        }
        let repeats = match req.task {
            SteppeTask::Translate => 1,
            // the models that run here know no clips, so `temporal` has nothing to do, as in Steppe's node
            SteppeTask::Upscale { spatial: true, repeats, .. } => repeats.max(1),
            SteppeTask::Upscale { spatial: false, .. } if output.name == "ayvae_v1" => {
                return Err(EngineError::InvalidInput(format!("{} only upscales spatially: turn spatial on", info.name)));
            }
            SteppeTask::Upscale { spatial: false, .. } => return Ok(req.latent.clone()),
        };
        let s = &req.settings;
        let set = Settings {
            hff: s.hff.map(|v| v as f32),
            negative_hff: s.negative_hff.map(|v| v as f32),
            guidance: s.guidance as f32,
            steps: s.steps.map(|v| v as usize),
            shift: s.shift.map(|v| v as f32),
            noise_scale: s.noise_scale.map(|v| v as f32),
            seed: s.seed,
        };
        let mut gen = self.gen();
        gen.ensure_steppe(&req.model.path, req.ayvae.as_ref().map(|f| f.path.as_path())).map_err(internal)?;
        let mut channels = c;
        let mut tick = report(progress);
        for r in 0..repeats as usize {
            let out = gen
                .run_steppe(&SteppeLatents { data: &data, count, h, w }, &set, |done, total| tick(r * total + done, repeats as usize * total))
                .map_err(internal)?;
            (data, channels, h, w) = (out.data, out.channels, out.h, out.w);
        }
        // AyVAE's and FLUX.2's latents have one scale here and in ComfyUI
        let format = if output.name == "ayvae_v1" { LatentFormat::AyVae } else { LatentFormat::Flux2 };
        let tensor = LatentTensor { format, shape: vec![count, channels, h, w], data: Opaque::new(HostLatent::new(data)) };
        let cell = (output.compression * output.patch) as u32;
        let latent = Latent::single(tensor, PixelInfo::image(w as u32 * cell, h as u32 * cell, count as u32));
        // the noise mask goes, being the old latent's
        Ok(Latent { batch_index: req.latent.batch_index.clone(), ..latent })
    }

    pub(crate) fn encode_ayvae(&self, req: &AyVaeEncodeRequest, progress: &mut dyn ProgressSink) -> EngineResult<Latent> {
        check_ayvae(&req.vae)?;
        let img = &req.images;
        let (count, h, w, c) = (img.count as usize, img.height as usize, img.width as usize, img.channels as usize);
        let (ch, cw) = (h / CELL * CELL, w / CELL * CELL);
        if ch == 0 || cw == 0 || count == 0 {
            return Err(EngineError::InvalidInput(format!("AyVAE Encode: the image must be at least 8x8 pixels, not {w}x{h}")));
        }
        if c < 3 {
            return Err(unsupported("AyVAE Encode of a greyscale image"));
        }
        let alpha = match &req.mask {
            _ if !req.alpha => None,
            Some(m) => Some(mask_opacity(m, count, h, w)?),
            None => img.has_alpha().then(|| img.alpha()),
        };
        // opaque pictures have no code of their own: zeros
        let alpha = alpha.map(|a| crop(a, (h, w, 1), (ch, cw))).filter(|a| a.iter().any(|v| *v < 1.0));
        let pixels = crop(frames_f32(img), (h, w, c), (ch, cw));
        let mut gen = self.gen();
        gen.ensure_ayvae(&req.vae.path).map_err(internal)?;
        let data = gen.encode_ayvae(&pixels, c, ch, cw, alpha.as_deref(), tiles(req.tile_size), report(progress)).map_err(internal)?;
        let tensor = LatentTensor { format: LatentFormat::AyVae, shape: vec![count, AY, ch / CELL, cw / CELL], data: Opaque::new(HostLatent::new(data)) };
        Ok(Latent::single(tensor, PixelInfo::image(cw as u32, ch as u32, img.count)))
    }

    pub(crate) fn decode_ayvae(&self, req: &AyVaeDecodeRequest, progress: &mut dyn ProgressSink) -> EngineResult<ImageBatch> {
        check_ayvae(&req.vae)?;
        let effort = Effort::parse(&req.effort).ok_or_else(|| EngineError::InvalidInput(format!("AyVAE Decode effort {}", req.effort)))?;
        let (data, [count, c, h, w], format) = raw_values(&req.latent)?;
        if format != LatentFormat::AyVae || c != AY {
            return Err(EngineError::InvalidInput(format!(
                "AyVAE Decode expects a {AY} channel AyVAE latent, not this {} latent of {c} channels: use VAE Decode, or translate it first", display(format)
            )));
        }
        let mut gen = self.gen();
        gen.ensure_ayvae(&req.vae.path).map_err(internal)?;
        let px = gen.decode_ayvae(&SteppeLatents { data: &data, count, h, w }, effort, req.alpha, tiles(req.tile_size), report(progress)).map_err(internal)?;
        Ok(ImageBatch::from_f32(count as u32, (h * CELL) as u32, (w * CELL) as u32, if req.alpha { 4 } else { 3 }, px))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn masks_become_opacity() {
        let m = Mask { count: 1, height: 1, width: 2, data: Arc::new(vec![0.0, 1.0]) };
        assert_eq!(mask_opacity(&m, 2, 1, 2).unwrap(), [1.0, 0.0, 1.0, 0.0]);
        // torch's bilinear with align_corners off: samples at -0.25, 0.25, 0.75, 1.25
        assert_eq!(mask_opacity(&m, 1, 1, 4).unwrap(), [1.0, 0.75, 0.25, 0.0]);
    }

    #[test]
    fn crops_the_middle() {
        // 3x3 of one channel to 2x2 starts at (3 - 2) / 2 = 0; 4x4 to 2x2 at 1
        assert_eq!(crop((0..9).map(|v| v as f32).collect(), (3, 3, 1), (2, 2)), [0.0, 1.0, 3.0, 4.0]);
        assert_eq!(crop((0..16).map(|v| v as f32).collect(), (4, 4, 1), (2, 2)), [5.0, 6.0, 9.0, 10.0]);
    }

    #[test]
    fn latents_match_their_own_space_only() {
        let space = |n| diffusion::steppe::space_named(n).unwrap();
        assert!(in_space(LatentFormat::Image16Ch, space("wan_2_1")));
        // the same 16 channels, another VAE
        assert!(!in_space(LatentFormat::MingImage, space("wan_2_1")));
        assert!(!in_space(LatentFormat::Image16Ch, space("flux_1")));
        assert!(!in_space(LatentFormat::EngineDefined, space("ayvae_v1")));
    }
}
