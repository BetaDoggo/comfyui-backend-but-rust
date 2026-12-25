//! MOSS Image, and the Flux 2 VAE's encoder.

use diffusion::tiled::Tiles;
use diffusion::pipeline::{Cond, MossRequest, Prompt, RefRead, SnapRefMossRequest};
use diffusion::snapref_moss as srm;
use diffusion::preview;
use swarm_engine_api::*;

use crate::conds::{check_text_encoder_loras, conds, DeferredCond};
use crate::detect::{is_flux2_vae, Family};
use crate::pixels::rgb_f32;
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
        let snapref = settings.snapref_moss.as_deref().map(|p| snapref_moss(&mut gen, p)).transpose()?;
        let tard = settings.moss_tard.as_ref().map_or_else(Default::default, |p| diffusion::moss_tard::Options {
            table: p.table.as_ref().map(|file| file.path.clone()),
            strength: p.strength,
            blend: p.blend,
            match_by: p.match_by,
            match_at: p.match_at,
            match_bare: p.match_bare,
            strip: p.strip,
            threshold: p.threshold,
        });
        if settings.moss_tard.is_some() && tard.table.is_none() && !gen.moss_has_engrams() {
            return Err(unsupported("MOSS-TARD loader needs a checkpoint with embedded engrams or an engrams_override file"));
        }
        let r = MossRequest {
            positive,
            negative,
            width: lw * 16,
            height: lh * 16,
            sampling,
            noise: plan.noise(req, batch, (diffusion::moss::CH, lh, lw)),
            snapref,
            tard,
            skip_layers: settings.skip_layers.as_ref().map(|(blocks, start, end)| diffusion::pipeline::SkipLayers {
                blocks: blocks.clone(),
                sigma_start: settings.model_sampling.percent_to_sigma(*start),
                sigma_end: settings.model_sampling.percent_to_sigma(*end),
            }),
        };
        let (latent, stats) = gen
            .sample_moss(&r, |step| report(mode, progress, batch, step, |x0| (preview::flux2(x0, lh, lw), lh * 2, lw * 2)), None)
            .map_err(internal)?;
        tracing::info!("moss: {batch} image(s): text {:.0} ms, sampling {:.0} ms", stats.text_ms, stats.sample_ms);
        Ok(latent)
    }

    /// MOSS Image's Flux 2 VAE on `pixels`. Alpha is dropped, as ComfyUI's VAEEncode does.
    pub(crate) fn encode_flux2(&self, file: &ModelFile, pixels: &ImageBatch, tiles: Option<Tiles>) -> EngineResult<Latent> {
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
            let r = gen.encode_moss(&rgb, w, h, tiles).map_err(internal)?;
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

/// The SnapRef Moss node's settings as its `_apply` settles them: each picture's slot and weight, and the reads.
fn moss_readings(p: &SnapRefMossPatch) -> EngineResult<(Option<srm::Reading>, Option<srm::Reading>, srm::Branch)> {
    let pictures: Vec<(usize, f64)> = (1..=p.references.len()).zip(p.references.iter().map(|(_, _, w)| *w)).collect();
    // the description alone says whether the file is v4's style arm and has the group branch
    let what = srm::contents(&p.adapter.path).map_err(|e| EngineError::InvalidInput(e.to_string()))?;
    srm::readings(p.mode.as_deref().unwrap_or("Auto"), p.style_share, p.mix_roles.as_deref(), p.multi_character, p.character_strength, p.style_strength,
        p.strength, &pictures, what.style, what.multi).map_err(|e| EngineError::InvalidInput(e.to_string()))
}

/// The SnapRef Moss node's pictures, prepared as it prepares them (`_prepare`): each as Load Image's IMAGE and MASK
/// make it, fitted to at most 0.5 megapixels; a picture the character read takes has its foreground found, from the
/// mask or isnetis; and each is VAE-encoded once.
fn snapref_moss(gen: &mut diffusion::pipeline::Generator, p: &SnapRefMossPatch) -> EngineResult<SnapRefMossRequest> {
    let vae = p.vae.source.as_ref().ok_or_else(|| unsupported("SnapRef Moss with the pixel-space VAE"))?;
    if !is_flux2_vae(vae) {
        return Err(unsupported("SnapRef Moss with a VAE other than MOSS Image's (Flux 2)"));
    }
    if p.references.len() > srm::MAX_REFERENCES {
        return Err(EngineError::InvalidInput(format!("SnapRef Moss takes at most {} pictures", srm::MAX_REFERENCES)));
    }
    if !(0.0..=1.0).contains(&p.fidelity) || p.strength < 0.0 {
        return Err(EngineError::InvalidInput("SnapRef Moss: fidelity is 0 to 1 and strength at least 0".into()));
    }
    let (character, style, branch) = moss_readings(p)?;
    let background = srm::Background::parse(&p.background).map_err(|e| EngineError::InvalidInput(e.to_string()))?;
    gen.ensure_flux2_vae(&vae.path).map_err(internal)?;
    let mut matte = diffusion::isnetis::Matte::new(p.matte.as_ref().map(|m| m.path.clone()));
    let (mut references, mut keep): (Vec<_>, Vec<Option<Vec<u32>>>) = (Vec::new(), Vec::new());
    for (n, (img, mask, weight)) in p.references.iter().enumerate() {
        let slot = n + 1;
        // only a picture the character read takes has its background seen to; a style read takes the whole picture
        let as_character = character.as_ref().is_some_and(|c| c.pictures.iter().any(|(i, _)| *i == slot));
        let (w, h) = (img.width as usize, img.height as usize);
        let mut px = srm::image_to_u8(&rgb_f32(img));
        let first = mask.as_ref().map(|m| (&m.data[..(m.width * m.height) as usize], m.width as usize, m.height as usize));
        let (alpha, note) = srm::alpha_from_mask(first, w, h);
        if let Some(note) = note {
            tracing::warn!("SnapRef Moss: image_{slot}: {note}");
        }
        if let Some(a) = &alpha {
            srm::whiten_transparent(&mut px, a);
        }
        let background = if as_character { background } else { srm::Background::Keep };
        if alpha.is_none() && background == srm::Background::Remove && p.matte.is_none() {
            return Err(EngineError::InvalidInput(format!("SnapRef Moss: background 'remove' needs a foreground mask: image_{slot} has no mask or transparency, and isnetis.onnx isn't in the models' background_removal folder")));
        }
        let (latent, pic) = gen.snapref_moss_picture(&px, w, h, alpha.as_deref(), background, &mut matte).map_err(internal)?;
        let total = (pic.width / 16) * (pic.height / 16);
        tracing::info!("SnapRef Moss: picture {slot} {}x{}, keys {}/{total} ({}), weight {weight}", pic.width, pic.height,
            pic.keep.as_ref().map_or(total, |k| k.len()), pic.source);
        references.push(latent);
        keep.push(pic.keep);
    }
    // the character read takes the foreground it found, the style read every key
    let foreground = |r: &srm::Reading| r.pictures.iter().map(|&(i, w)| (i - 1, keep[i - 1].clone(), w)).collect();
    let whole = |r: &srm::Reading| r.pictures.iter().map(|&(i, w)| (i - 1, None, w)).collect();
    let mut reads = Vec::new();
    if let Some(c) = character {
        reads.push(RefRead { branch, pictures: foreground(&c), strength: c.strength });
    }
    if let Some(s) = style {
        reads.push(RefRead { branch: srm::Branch::Whole, pictures: whole(&s), strength: s.strength });
    }
    Ok(SnapRefMossRequest { adapter: p.adapter.path.clone(), references, reads, uncond_share: (1.0 - p.fidelity) as f32 })
}

