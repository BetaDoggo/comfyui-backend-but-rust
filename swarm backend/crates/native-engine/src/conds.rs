//! Conditioning entries: the deferred prompt each one holds, their regions, and what they refuse.

use std::path::PathBuf;

use diffusion::lora::Lora;
use diffusion::pipeline::{Cond, FluxArch, Prompt, QwenTemplate, Reference, Region};
use diffusion::vision::PromptImage;
use swarm_engine_api::*;

use crate::detect::Family;
use crate::prompts::Piece;
use crate::{internal, unsupported, HostLatent};

/// The prompt to encode, or why this conditioning can't be used. Only checked when a prompt is
/// really needed: at CFG 1 the negative is never read.
pub(crate) struct DeferredCond {
    pub(crate) text_encoder: PathBuf,
    /// FLUX.1's CLIP-L, beside the T5 in `text_encoder`.
    pub(crate) clip_l: Option<PathBuf>,
    /// SD 3: the files of its CLIP-L, CLIP-G and T5-XXL, as many as there are.
    pub(crate) sd3: [Option<PathBuf>; 3],
    /// The family its text encoder was loaded for.
    pub(crate) encoder: Family,
    /// The prompt's pieces over sampling progress (one, unless it has `<alternate>` or `<fromto>`).
    pub(crate) prompt: Result<Vec<Piece>, String>,
    /// Krea 2, Qwen-Image, Qwen Image 2.1 and MiniMax H3: prompt images for the vision tower.
    pub(crate) images: Vec<PromptImage>,
    /// Qwen-Image: the turns around the prompt, and the number each of `images` goes by in them.
    pub(crate) template: QwenTemplate,
    pub(crate) numbers: Vec<usize>,
    /// `LoraLoader`'s clip half.
    pub(crate) loras: Vec<Lora>,
    /// MiniMax H3: reference pictures, sized and encoded when the model they're for samples.
    pub(crate) minimax: Option<MiniMaxReferences>,
    /// SD 1.x and SDXL: `CLIPSetLastLayer`'s layer.
    pub(crate) clip_layer: Option<i32>,
    /// SDXL: the size conditioning `CLIPTextEncodeSDXL` or `SwarmTextEncodeAdvanced` set; `None` takes the latent's.
    pub(crate) sdxl_size: Option<SdxlSize>,
    /// SwarmTextEncodeAdvanced's prompt, which it tokenizes leaf by leaf (`combine_leaves(per_leaf=True)`).
    pub(crate) leaves: bool,
}

/// Refuses what only some of the FLUX models take: guidance, and a prompt for another model's text encoder, whose template
/// differs even where the file is the same.
fn check_flux(cond: &DeferredCond, m: &CondMeta, family: Family) -> EngineResult<()> {
    if m.guidance.is_some() && !family.guidance() {
        return Err(unsupported("Flux Guidance Scale on this model (only FLUX.1 dev, Kontext, FLUX.2 dev and Chroma take it)"));
    }
    // schnell's encoders are FLUX.1's
    let of = |f| if f == Family::Flux(FluxArch::Schnell) { Family::Flux(FluxArch::Flux1) } else { f };
    let (encoder, family) = (of(cond.encoder), of(family));
    if encoder != family && [encoder, family].iter().any(|f| matches!(f, Family::Flux(_) | Family::QwenImage)) {
        return Err(unsupported("a prompt from another model's text encoder: choose this model's type, and its file, in the CLIP loader"));
    }
    Ok(())
}

/// The one plain prompt of a conditioning: anything regional or image-based is refused, except
/// that Krea 2 reads reference latents with [`reference_latents`].
pub(crate) fn single_prompt(c: &Conditioning, family: Family) -> EngineResult<(&DeferredCond, Prompt)> {
    let [e] = c.entries.as_slice() else {
        return Err(unsupported("regional prompts (more than one conditioning entry)"));
    };
    let m = &e.meta;
    let plain = m.start_percent == 0.0
        && m.end_percent == 1.0
        && m.mask.is_none()
        && (family.references() || m.reference_latents.is_empty())
        && m.reference_images.is_empty()
        && m.gligen.is_empty()
        && m.inpaint.is_none()
        && m.embedding_ops.is_empty()
        && m.unclip.is_empty()
        && m.controls.is_empty();
    if !plain {
        return Err(unsupported("conditioning features (regions, references, ControlNet, style models, ...)"));
    }
    let cond = e.embedding.downcast_ref::<DeferredCond>().ok_or_else(|| unsupported("conditioning from another text encoder"))?;
    check_flux(cond, m, family)?;
    let chunks = match cond.prompt.clone().map_err(unsupported)?.as_slice() {
        [p] if p.start_percent == 0.0 && p.end_percent == 1.0 => p.chunks.clone(),
        _ => return Err(unsupported("<alternate> and <fromto> prompts on this model")),
    };
    Ok((cond, Prompt { chunks, leaves: cond.leaves, scale: if m.zeroed { 0.0 } else { m.multiplier as f32 } }))
}

/// A side's conditioning entries, for the families that mix several as ComfyUI's `calc_cond_batch` does: SwarmUI's
/// `<alternate>` and `<fromto>` steps, `ConditioningSetTimestepRange` and regional prompts (`ConditioningSetMask`). Each
/// comes with its text encoder's conditioning and its metadata; masks are resized to the `(lh, lw)` latent.
pub(crate) fn conds(c: &Conditioning, family: Family, (lh, lw): (usize, usize)) -> EngineResult<Vec<(&DeferredCond, &CondMeta, Cond)>> {
    if c.entries.is_empty() {
        return Err(unsupported("a conditioning without entries"));
    }
    let mut out = Vec::new();
    for e in &c.entries {
        let m = &e.meta;
        let plain = (family.references() || m.reference_latents.is_empty())
            && (family == Family::SenseNova || m.reference_images.is_empty())
            && m.gligen.is_empty()
            && m.inpaint.is_none()
            && m.embedding_ops.is_empty()
            && m.unclip.is_empty()
            && m.controls.is_empty();
        if !plain {
            return Err(unsupported("conditioning features (references, ControlNet, style models, GLIGEN, ...)"));
        }
        let cond = e.embedding.downcast_ref::<DeferredCond>().ok_or_else(|| unsupported("conditioning from another text encoder"))?;
        check_flux(cond, m, family)?;
        let pieces = cond.prompt.clone().map_err(unsupported)?;
        let mask = m.mask.as_ref().map(|cm| region_mask(cm, lh, lw)).transpose()?;
        let scale = if m.zeroed { 0.0 } else { m.multiplier as f32 };
        // ConditioningSetTimestepRange sets the range of every entry it gets, a stepped prompt's too
        let ranged = m.start_percent != 0.0 || m.end_percent != 1.0;
        for p in pieces {
            let (start_percent, end_percent) = if ranged { (m.start_percent, m.end_percent) } else { (p.start_percent, p.end_percent) };
            let region = Region { start_percent, end_percent, mask: mask.clone() };
            out.push((cond, m, Cond { prompt: Prompt { chunks: p.chunks, leaves: cond.leaves, scale }, region }));
        }
    }
    Ok(out)
}

/// `ConditioningSetMask`'s mask at the latent's size, times its strength: `resolve_areas_and_cond_masks_multidim`
/// resizes it bilinearly (no corner alignment, no antialiasing) as sampling begins, and `get_area_and_mult` scales it.
fn region_mask(cm: &CondMask, lh: usize, lw: usize) -> EngineResult<Vec<f32>> {
    if cm.set_area_to_bounds {
        return Err(unsupported("ConditioningSetMask's mask bounds area"));
    }
    if cm.mask.count != 1 {
        return Err(unsupported(format!("a batch of {} region masks", cm.mask.count)));
    }
    let shape = [1, 1, cm.mask.height as usize, cm.mask.width as usize];
    let mask = diffusion::latent_ops::common_upscale(&cm.mask.data, shape, lw, lh, "bilinear", false).map_err(internal)?;
    let strength = cm.strength as f32;
    Ok(mask.into_iter().map(|v| v * strength).collect())
}

/// One conditioning entry's reference latents (`ReferenceLatent` appends to every entry), in `family`'s latent.
pub(crate) fn entry_references(m: &CondMeta, family: Family) -> EngineResult<Vec<Reference>> {
    let mut out = Vec::with_capacity(m.reference_latents.len());
    for l in &m.reference_latents {
        let LatentSamples::Single(t) = &l.samples else {
            return Err(unsupported("audio/video reference latents"));
        };
        let &[1, channels, height, width] = t.shape.as_slice() else {
            return Err(unsupported(format!("reference latent of shape {:?}", t.shape)));
        };
        if channels != family.latent().0 || (t.format == LatentFormat::Flux1) != family.flux1_latent() {
            return Err(unsupported(format!("a {:?} reference latent of shape {:?} on this model", t.format, t.shape)));
        }
        let latent = t.data.downcast_ref::<HostLatent>().ok_or_else(|| unsupported("a reference latent this engine didn't encode"))?;
        out.push(Reference { latent: latent.data.clone(), height, width });
    }
    Ok(out)
}

/// The positive and negative prompts share one baked text encoder.
pub(crate) fn check_text_encoder_loras(positive: &DeferredCond, negative: &DeferredCond) -> EngineResult<()> {
    if positive.loras != negative.loras {
        return Err(unsupported("different LoRAs on the positive and negative text encoders"));
    }
    Ok(())
}
