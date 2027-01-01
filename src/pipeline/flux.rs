//! Black Forest Labs' FLUX.1 (Kontext and schnell too), FLUX.2 (klein and dev) and FLUX.3, Chroma, made from FLUX.1, and Z-Image and Stable Diffusion 3, which share their parts: the
//! diffusion model, FLUX.1's text encoders and VAE, and the prompts encoded through them. The Qwen3, Qwen3-VL and Mistral
//! text encoders are the generator's shared one, and FLUX.2's VAE is the generator's too.

use super::krea::{chunk_weights, ChunkWeights};
use super::{crop, distinct, nothing_for, regions, remember, run_batches, scale_rows, shared_te_loras, touch, upload, PLAIN};
use super::{Cond, Dump, Env, FamilyState, Generator, Kind, Prompt, Reference, Sampling, SharedTe, Side, Stats, Step, CONTEXTS};
use crate::clip::Clip;
use crate::cuda::{self, memcpy_d2d, DevBuf, Stream};
use crate::flux::{self, RefMethod};
use crate::te::{self, PadAt};
use crate::tiled::{Passes, Tiles};
use crate::tokenizer::{self, ClipTokenizer, T5Tokenizer};
use crate::vision::{self, PromptImage};
use crate::{families, flux3, formats, lora, ming, offload, sd3, sdvae, st, t5};
use anyhow::{bail, ensure, Context, Result};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// Text rows budgeted when planning before the prompts are known.
const TEXT: usize = 512;
/// FLUX.2 klein's shortest conditioning.
const KLEIN_TOKENS: usize = 512;
/// The rows FLUX.2 dev's prompts have at least: ComfyUI puts zeros before shorter ones (`Flux2.extra_conds`).
const FLUX2_ROWS: usize = 512;
/// FLUX.3's prompts are padded to a multiple of this.
const FLUX3_TOKENS: usize = 80;

const TEMPLATE: &str = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n";
const KLEIN_TEMPLATE: &str = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
const MISTRAL_TEMPLATE: &str = "[SYSTEM_PROMPT]You are an AI that reasons about image descriptions. You give structured responses focusing on object relationships, object\nattribution and actions without speculation.[/SYSTEM_PROMPT][INST]{}[/INST]";
const PICTURE: &str = "<|vision_start|><|image_pad|><|vision_end|>";
const KLEIN_TAPS: [usize; 3] = [9, 18, 27];
const FLUX3_TAPS: [usize; 8] = [4, 8, 12, 16, 20, 24, 28, 32];

/// The models that run through [`Generator::ensure_flux`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FluxArch {
    ZImage,
    Flux1,
    /// FLUX.1 schnell: no guidance, and a schedule without a shift
    Schnell,
    /// Chroma: T5-XXL alone, its prompts unpadded, and real CFG
    Chroma,
    Klein,
    Flux2Dev,
    Flux3,
    /// Stable Diffusion 3.5 Medium and 3 Medium: FLUX.1's text encoders and CLIP-G, each optional, and a latent like FLUX.1's
    /// at another scale
    Sd3,
}

impl FluxArch {
    /// The architecture of a diffusion model, from its tensors' shapes; `Ok(None)` for another family's, and an error for a
    /// variant that doesn't run.
    pub fn detect(shape: impl Fn(&str) -> Option<Vec<usize>>) -> Result<Option<FluxArch>> {
        if ming::is_zimage(|k| shape(k)?.first().copied()) {
            return Ok(Some(FluxArch::ZImage));
        }
        if flux3::is_flux3(|k| shape(k).is_some()) {
            return Ok(Some(FluxArch::Flux3));
        }
        if sd3::Config::detect(&shape)?.is_some() {
            return Ok(Some(FluxArch::Sd3));
        }
        let Some(c) = flux::Config::detect(&shape)? else { return Ok(None) };
        if c.guide.is_some() {
            return Ok(Some(FluxArch::Chroma));
        }
        if !c.flux2 {
            return Ok(Some(if c.guidance { FluxArch::Flux1 } else { FluxArch::Schnell }));
        }
        // each reads three states of its text encoder
        if c.guidance && c.context == 3 * te::MISTRAL3.d {
            return Ok(Some(FluxArch::Flux2Dev));
        }
        if c.guidance || c.context != 3 * te::QWEN3_4B.d && c.context != 3 * te::QWEN3_8B.d {
            return Err(lora::Unsupported(format!("a FLUX.2 model that reads {} wide prompts (FLUX.2 dev and klein run here)", c.context)).into());
        }
        Ok(Some(FluxArch::Klein))
    }

    pub fn defaults(self) -> &'static families::Defaults {
        match self {
            FluxArch::ZImage => &families::ZIMAGE,
            FluxArch::Flux1 => &families::FLUX1,
            FluxArch::Schnell => &families::SCHNELL,
            FluxArch::Chroma => &families::CHROMA,
            FluxArch::Klein => &families::FLUX2,
            FluxArch::Flux2Dev => &families::FLUX2_DEV,
            FluxArch::Flux3 => &families::FLUX3,
            FluxArch::Sd3 => &families::SD3,
        }
    }

    /// Latent channels and how many pixels a latent pixel is across.
    pub fn latent(self) -> (usize, usize) {
        if self.flux2_vae() { (flux3::CH, 16) } else { (sdvae::FLUX_Z, 8) }
    }

    /// Whether it decodes with FLUX.2's VAE rather than FLUX.1's.
    pub fn flux2_vae(self) -> bool {
        matches!(self, FluxArch::Klein | FluxArch::Flux2Dev | FluxArch::Flux3)
    }

    /// Reads `FluxGuidance`.
    pub fn takes_guidance(self) -> bool {
        matches!(self, FluxArch::Flux1 | FluxArch::Flux2Dev | FluxArch::Chroma)
    }

    pub fn takes_references(self) -> bool {
        !matches!(self, FluxArch::ZImage | FluxArch::Chroma | FluxArch::Sd3)
    }

    /// Reads CLIP-L beside T5-XXL.
    pub fn clip_l(self) -> bool {
        matches!(self, FluxArch::Flux1 | FluxArch::Schnell)
    }

    /// Reads T5-XXL.
    pub fn t5(self) -> bool {
        self.clip_l() || matches!(self, FluxArch::Chroma | FluxArch::Sd3)
    }
}

/// One conditioning entry and what its nodes gave it.
#[derive(Clone)]
pub struct FluxEntry {
    pub cond: Cond,
    /// `FluxGuidance`; only FLUX.1 dev, Kontext, FLUX.2 dev ([`flux::GUIDANCE`] without it) and Chroma (0) read it.
    pub guidance: Option<f32>,
    /// Reference latents (`ReferenceLatent`) at model scale.
    pub references: Vec<Reference>,
    /// `FluxKontextMultiReferenceLatentMethod`; the model's own without.
    pub method: Option<RefMethod>,
    /// Pictures the text encoder sees before the prompt, on FLUX.3.
    pub pictures: Vec<PromptImage>,
}

impl FluxEntry {
    pub fn plain(prompt: Prompt) -> Self {
        FluxEntry { cond: Cond::plain(prompt), guidance: None, references: Vec::new(), method: None, pictures: Vec::new() }
    }
}

pub struct FluxRequest {
    /// The positive conditioning entries, mixed as ComfyUI's `calc_cond_batch` mixes them.
    pub positive: Vec<FluxEntry>,
    /// Only encoded when the sampling uses it.
    pub negative: Vec<FluxEntry>,
    pub width: usize,
    pub height: usize,
    /// Its `images` are sampled together.
    pub sampling: Sampling,
    /// The images' noise, one after another.
    pub noise: Vec<f32>,
}

enum Dit {
    ZImage(ming::Dit),
    Flux(flux::Dit),
    Flux3(flux3::Dit),
    Sd3(sd3::Dit),
}

impl Dit {
    fn blocks(&mut self) -> &mut offload::WeightSet {
        match self {
            Dit::ZImage(d) => &mut d.blocks,
            Dit::Flux(d) => &mut d.blocks,
            Dit::Flux3(d) => &mut d.blocks,
            Dit::Sd3(d) => &mut d.blocks,
        }
    }

    fn set_attention(&mut self, int8: bool, variant: i32) {
        match self {
            Dit::ZImage(d) => (d.int8_attn, d.attn_variant) = (int8, variant),
            Dit::Flux(d) => (d.int8_attn, d.attn_variant) = (int8, variant),
            Dit::Flux3(d) => (d.int8_attn, d.attn_variant) = (int8, variant),
            Dit::Sd3(d) => (d.int8_attn, d.attn_variant) = (int8, variant),
        }
    }

    /// One image's activations in a step, `extra` being the tokens of its text and references.
    fn step_need(&self, width: usize, height: usize, extra: usize) -> usize {
        let l = (height / 16) * (width / 16) + extra;
        match self {
            Dit::ZImage(_) => ming::step_activation_bytes(l),
            Dit::Flux(d) => flux::step_activation_bytes(&d.c, l),
            Dit::Flux3(d) => flux3::step_activation_bytes(d.f, l),
            Dit::Sd3(d) => sd3::step_activation_bytes(&d.c, l),
        }
    }
}

struct Model {
    path: PathBuf,
    arch: FluxArch,
    dit: Dit,
    st: Arc<st::SafeTensors>,
    lora: lora::State,
}

/// A prompt as its encoders see it. FLUX.3 also embeds the references with it.
#[derive(Clone, PartialEq)]
struct Key {
    prompt: Prompt,
    pictures: Vec<PromptImage>,
    references: Vec<Reference>,
}

enum Encoded {
    ZImage(ming::Context),
    Flux(flux::Context),
    Flux3(flux3::Context),
    Sd3(sd3::Context),
}

impl Encoded {
    /// Text and reference rows.
    fn rows(&self) -> usize {
        match self {
            Encoded::ZImage(c) => c.len,
            Encoded::Flux(c) => c.len,
            Encoded::Flux3(c) => c.refs + c.text,
            Encoded::Sd3(c) => c.len,
        }
    }
}

/// FLUX.1's text encoders, or Chroma's T5 alone. T5 reads its file as it runs, and CLIP-L, small, is loaded for each prompt.
struct Encoders {
    paths: (PathBuf, Option<PathBuf>),
    t5: t5::T5,
    clip: Option<st::SafeTensors>,
    /// What LoRAs make of CLIP-L's file, once there have been any
    clip_patched: Option<st::SafeTensors>,
    clip_lora: lora::State,
    t5_tokenizer: T5Tokenizer,
    clip_tokenizer: ClipTokenizer,
}

#[derive(Default)]
pub(super) struct Flux {
    model: Option<Model>,
    te: Option<Encoders>,
    sd3_te: Option<super::sd3::Encoders>,
    /// FLUX.1's
    vae: Option<(PathBuf, sdvae::Vae)>,
    /// Latest encoded prompts, most recent last.
    contexts: Vec<(Key, Encoded)>,
}

impl FamilyState for Flux {
    fn set_loras(&mut self, loras: &[lora::Lora], st: &Stream) -> Result<()> {
        let Some(m) = &mut self.model else { return nothing_for(loras, "diffusion model") };
        let (arch, stores) = match &mut m.dit {
            Dit::ZImage(d) => (lora::Arch::ZImage, d.stores()),
            Dit::Flux(d) => (lora::Arch::Flux, d.stores()),
            Dit::Flux3(d) => (lora::Arch::Flux3, d.stores()),
            Dit::Sd3(d) => (lora::Arch::Sd3, d.stores()),
        };
        if lora::apply(arch, &m.st, "", stores, &mut m.lora, loras, st)? {
            match &mut m.dit {
                Dit::ZImage(d) => d.clear_mods(),
                Dit::Flux(d) => d.clear_mods(),
                Dit::Flux3(d) => d.clear_mods(),
                Dit::Sd3(d) => d.clear_mods(),
            }
            // the prompts have been through the model's own layers
            self.clear_prompts();
        }
        Ok(())
    }

    fn set_text_encoder_loras(&mut self, shared: Option<&mut SharedTe>, loras: &[lora::Lora], st: &Stream) -> Result<()> {
        if shared.is_none() {
            if let Some(te) = &mut self.te {
                if te.apply_loras(loras, st)? {
                    self.clear_prompts();
                }
                return Ok(());
            }
            if let Some(te) = &mut self.sd3_te {
                if te.apply_loras(loras, st)? {
                    self.clear_prompts();
                }
                return Ok(());
            }
        }
        if shared_te_loras(shared, loras, st)? {
            self.clear_prompts();
        }
        Ok(())
    }

    fn clear_prompts(&mut self) {
        self.contexts.clear();
    }

    fn set_int8_attention(&mut self, on: bool) {
        if let Some(m) = &mut self.model {
            match &mut m.dit {
                Dit::ZImage(d) => d.int8_attn = on,
                Dit::Flux(d) => d.int8_attn = on,
                Dit::Flux3(d) => d.int8_attn = on,
                Dit::Sd3(d) => d.int8_attn = on,
            }
        }
    }

    fn blocks(&mut self) -> Option<(&mut offload::WeightSet, &st::SafeTensors)> {
        self.model.as_mut().map(|m| (m.dit.blocks(), &*m.st))
    }

    fn idle(&mut self) -> Result<()> {
        if let Some(m) = &mut self.model {
            m.dit.blocks().set_resident(0, 1, &m.st)?;
        }
        Ok(())
    }
}

/// `text` as ComfyUI's tokenizers without weights read it.
fn literal(text: &str) -> Result<String> {
    if tokenizer::names_embedding(text) {
        return Err(lora::Unsupported("textual inversion embeddings in prompts".into()).into());
    }
    Ok(tokenizer::unescape(text))
}

/// A chunk's tokens by `encode`, for the Qwen or Mistral encoder of `arch`, how many pad tokens follow them, and its tokens' weights. With `leaves`,
/// as SwarmTextEncodeAdvanced builds them: each segment tokenized apart, in the template of an empty prompt, which is already
/// padded.
fn qwen_tokens(encode: impl Fn(&str) -> Result<Vec<u32>>, arch: FluxArch, segments: &[(String, f32)], leaves: bool, pictures: usize) -> Result<(Vec<u32>, usize, Vec<f32>)> {
    // Mistral's prompts start with a token of their own
    let (template, start, pad) = match arch {
        FluxArch::Klein => (KLEIN_TEMPLATE, None, tokenizer::QWEN_PAD),
        FluxArch::Flux2Dev => (MISTRAL_TEMPLATE, Some(tokenizer::MISTRAL_START), tokenizer::MISTRAL_PAD),
        _ => (TEMPLATE, None, tokenizer::QWEN_PAD),
    };
    let pads = |n: usize| match arch {
        FluxArch::Klein => KLEIN_TOKENS.saturating_sub(n),
        FluxArch::Flux3 => n.next_multiple_of(FLUX3_TOKENS) - n,
        _ => 0,
    };
    let seen = PICTURE.repeat(pictures);
    if !leaves {
        if segments.iter().any(|(_, w)| *w != 1.0) {
            bail!("prompt weights on a prompt tokenized as one text");
        }
        let text = literal(&segments.iter().map(|(t, _)| t.as_str()).collect::<String>())?;
        // Qwen3-VL's tokenizer takes a prompt that has its own turns as it is
        let text = if arch == FluxArch::Flux3 && text.starts_with("<|im_start|>") { text } else { template.replacen("{}", &(seen + &text), 1) };
        let ids: Vec<u32> = start.into_iter().chain(encode(&text)?).collect();
        let (n, weights) = (pads(ids.len()), vec![1.0; ids.len()]);
        return Ok((ids, n, weights));
    }
    let (head, tail) = template.split_once("{}").unwrap();
    let mut ids: Vec<u32> = start.into_iter().chain(encode(&(head.to_string() + &seen))?).collect();
    let tail = encode(tail)?;
    let n = pads(ids.len() + tail.len());
    let mut weights = vec![1.0; ids.len()];
    for (text, weight) in segments {
        ids.extend(encode(&literal(text)?)?.into_iter().filter(|&t| t != pad));
        weights.resize(ids.len(), *weight);
    }
    ids.extend(tail);
    weights.resize(ids.len(), 1.0);
    Ok((ids, n, weights))
}

/// `t5xxl`'s tokens of a chunk with their weights, ended and padded to `min`.
pub(super) fn t5_tokens(tok: &T5Tokenizer, segments: &[(String, f32)], min: usize) -> Result<Vec<(u32, f32)>> {
    let mut out = Vec::new();
    for (text, weight) in segments.iter().filter(|(t, _)| !t.is_empty()) {
        if tokenizer::names_embedding(text) {
            return Err(lora::Unsupported("textual inversion embeddings in prompts".into()).into());
        }
        out.extend(tok.encode(text)?.into_iter().map(|t| (t, *weight)));
    }
    out.push((tokenizer::T5_END, 1.0));
    out.resize(out.len().max(min), (t5::PAD, 1.0));
    Ok(out)
}

/// T5's rows of a chunk, f32 [rows, 4096], weighted as `encode_token_weights` does: a weighted row moves away from, or
/// towards, the empty prompt's. That one is pads alone, after an end token when it `ends`.
pub(super) fn t5_rows(t5: &t5::T5, chunk: &[(u32, f32)], ends: bool, st: &Stream) -> Result<DevBuf> {
    let ids: Vec<u32> = chunk.iter().map(|t| t.0).collect();
    let hidden = t5.encode(&ids, st)?;
    if chunk.iter().any(|t| t.1 != 1.0) {
        let mut empty = vec![t5::PAD; ids.len()];
        if ends {
            empty[0] = tokenizer::T5_END;
        }
        let empty = t5.encode(&empty, st)?;
        let read = |b: &DevBuf| -> Result<Vec<f32>> {
            let mut v = vec![0u8; b.size()];
            b.download(0, &mut v, st)?;
            Ok(v.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
        };
        let (mut z, e) = (read(&hidden)?, read(&empty)?);
        for (i, &(_, w)) in chunk.iter().enumerate().filter(|(_, t)| t.1 != 1.0) {
            let r = i * t5::D..(i + 1) * t5::D;
            z[r.clone()].iter_mut().zip(&e[r]).for_each(|(v, e)| *v = (*v - e) * w + e);
        }
        hidden.upload(0, &st::f32_bytes(&z), st)?;
    }
    Ok(hidden)
}

impl Encoders {
    /// Make the encoders run with `loras`. Returns true if that changes either.
    fn apply_loras(&mut self, loras: &[lora::Lora], st: &Stream) -> Result<bool> {
        let t5 = self.t5.apply_loras(loras, (self.clip.is_some(), false), st)?;
        let Some(clip) = &self.clip else { return Ok(t5) };
        let patched = &mut self.clip_patched;
        let l = crate::clip::with_loras(clip, flux::POOLED, true, &mut self.clip_lora, loras, st, |file| {
            *patched = Some(file);
            Ok(())
        })?;
        Ok(t5 || l)
    }

    /// The chunks' T5 rows, f32 [rows, 4096], and CLIP-L's pooled output of the first.
    fn encode(&self, prompt: &Prompt, st: &Stream) -> Result<(DevBuf, usize, Option<Vec<f32>>)> {
        ensure!(!prompt.chunks.is_empty(), "a prompt without chunks");
        let chunks = prompt.chunks.iter().map(|s| t5_tokens(&self.t5_tokenizer, s, if self.clip.is_some() { t5::MIN_TOKENS } else { 1 })).collect::<Result<Vec<_>>>()?;
        let rows: usize = chunks.iter().map(Vec::len).sum();
        let out = DevBuf::alloc_async(rows * t5::D * 4, st)?;
        let mut at = 0;
        for chunk in &chunks {
            // Chroma's empty prompt is pads alone
            let hidden = t5_rows(&self.t5, chunk, self.clip.is_some(), st)?;
            memcpy_d2d(out.at(at * t5::D * 4), hidden.ptr(), chunk.len() * t5::D * 4, st)?;
            at += chunk.len();
        }
        scale_rows(&out, t5::D, &vec![prompt.scale; rows], st)?;
        let Some(clip) = &self.clip else { return Ok((out, rows, None)) };
        let first: Vec<u32> = tokenizer::clip_chunks(&self.clip_tokenizer, &prompt.chunks[0], tokenizer::CLIP_END)?[0].iter().map(|t| t.0).collect();
        let pooled = Clip::load(self.clip_patched.as_ref().unwrap_or(clip), flux::POOLED, st)?.pooled(&first, st)?;
        Ok((out, rows, Some(pooled.iter().map(|v| v * prompt.scale).collect())))
    }
}

/// Encode `key`'s chunks with the shared Qwen or Mistral encoder: f32 [rows, width], joined.
fn qwen_encode(te: &mut SharedTe, arch: FluxArch, key: &Key, env: &Env, dit_bytes: usize, mut dump: Option<&mut Dump>) -> Result<(DevBuf, usize, usize)> {
    let st = &env.st;
    let (d, vl, mistral) = (te.enc.spec.d, te.enc.spec.is_vl(), te.enc.spec.is_mistral());
    let (taps, at, vision): (&[usize], PadAt, bool) = match arch {
        FluxArch::Klein => (&KLEIN_TAPS, PadAt::After, false),
        FluxArch::Flux2Dev => (te::MISTRAL3.taps, PadAt::After, false),
        FluxArch::Flux3 => (&FLUX3_TAPS, PadAt::One, true),
        _ => (te::QWEN3_4B.taps, PadAt::After, false),
    };
    if vl != vision || mistral != (arch == FluxArch::Flux2Dev) || !matches!(arch, FluxArch::Klein | FluxArch::Flux2Dev) && d != te::QWEN3_4B.d {
        bail!("{} needs {}, and this text encoder is a {}", arch.defaults().name, match arch {
            FluxArch::Flux3 => "the Qwen3-VL 4B",
            FluxArch::Klein => "a Qwen3 (4B, or 8B for klein 9B)",
            FluxArch::Flux2Dev => "the Mistral Small 3",
            _ => "the Qwen3 4B",
        }, match (d == te::QWEN3_4B.d, vl) {
            _ if mistral => "Mistral Small 3",
            (true, true) => "Qwen3-VL 4B",
            (true, false) => "Qwen3 4B",
            (false, true) => "Qwen3-VL 8B",
            (false, false) => "Qwen3 8B",
        });
    }
    ensure!(!key.prompt.chunks.is_empty(), "a prompt without chunks");
    let embeds = te.vision_embeds(&key.pictures, env, dump.as_deref_mut())?;
    let pictures: Vec<&vision::Embeds> = embeds.iter().map(|e| &**e).collect();
    // the pinned cache is worth more to the blocks, which stream on every evaluation
    te.enc.ws.leave_ram_for(dit_bytes);
    let width = taps.len() * d;
    let mut parts = Vec::new();
    for (i, segments) in key.prompt.chunks.iter().enumerate() {
        let (ids, pads, weights) = qwen_tokens(|t| te.enc.tokens(t), arch, segments, key.prompt.leaves, pictures.len())?;
        let (rows, len) = te.enc.encode_padded(&ids, &pictures, taps, (pads, at), st)?;
        let ChunkWeights { rows: weighted, whole, .. } = chunk_weights(segments, &weights, len - pads);
        let mut factors = vec![whole * key.prompt.scale; len];
        weighted.iter().for_each(|&(r, w)| factors[r] *= w);
        scale_rows(&rows, width, &factors, st)?;
        if let (0, Some(d)) = (i, dump.as_deref_mut()) {
            let ids: Vec<u32> = ids.iter().copied().chain(std::iter::repeat_n(tokenizer::QWEN_PAD, pads)).collect();
            d.insert("ids".into(), ("I64".into(), vec![ids.len()], ids.iter().flat_map(|&t| (t as i64).to_le_bytes()).collect()));
        }
        parts.push((rows, len));
    }
    if env.comfy {
        // the staging buffers, up to 2 GB for Mistral, go back before the diffusion model takes its own
        st.sync()?;
        te.enc.ws.replan(offload::Plan { resident: 0, slots: 0 })?;
    }
    let total: usize = parts.iter().map(|p| p.1).sum();
    if arch == FluxArch::Flux2Dev && total < FLUX2_ROWS {
        // they count in the text's RoPE positions
        let n = FLUX2_ROWS - total;
        let zeros = DevBuf::alloc_async(n * width * 4, st)?;
        zeros.upload(0, &vec![0; n * width * 4], st)?;
        parts.insert(0, (zeros, n));
    }
    if let [_] = parts[..] {
        let (rows, len) = parts.remove(0);
        return Ok((rows, len, width));
    }
    let len = parts.iter().map(|p| p.1).sum();
    let all = DevBuf::alloc_async(len * width * 4, st)?;
    let mut at = 0;
    for (rows, n) in &parts {
        memcpy_d2d(all.at(at * width * 4), rows.ptr(), n * width * 4, st)?;
        at += n;
    }
    Ok((all, len, width))
}

impl Flux {
    /// Move the context of `key` to the end of the cache, encoding it if needed, and keep at most `keep` contexts.
    fn context(&mut self, te: Option<&mut SharedTe>, env: &Env, key: &Key, keep: usize, mut dump: Option<&mut Dump>) -> Result<()> {
        if touch(&mut self.contexts, |(k, _)| k == key) {
            return Ok(());
        }
        let st = &env.st;
        let m = self.model.as_mut().context("no diffusion model loaded")?;
        let t0 = Instant::now();
        let (cond, rows, width, pooled) = if let Dit::Sd3(_) = &m.dit {
            let te = self.sd3_te.as_ref().context("no SD 3 text encoder loaded")?;
            env.make_room(m.dit.blocks(), &m.st, super::sd3::ROOM)?;
            let (cond, rows, pooled) = te.encode(&key.prompt, st)?;
            (cond, rows, sd3::CONTEXT, Some(pooled))
        } else if let Dit::Flux(flux::Dit { c: flux::Config { flux2: false, .. }, .. }) = &m.dit {
            let te = self.te.as_ref().context("no T5-XXL text encoder loaded")?;
            let (cond, rows, pooled) = te.encode(&key.prompt, st)?;
            ensure!(pooled.is_some() == m.arch.clip_l(), "the text encoders of another model");
            (cond, rows, t5::D, pooled)
        } else {
            let te = te.context("no text encoder loaded")?;
            let bytes = m.dit.blocks().layouts.iter().map(|l| l.size).sum();
            let (cond, rows, width) = qwen_encode(te, m.arch, key, env, bytes, dump.as_deref_mut())?;
            (cond, rows, width, None)
        };
        let ctx = match &mut m.dit {
            Dit::ZImage(d) => Encoded::ZImage(d.encode_zimage(&cond, rows, st)?),
            Dit::Flux(d) => {
                ensure!(width == d.c.context, "this text encoder gives {width} wide prompts, and the diffusion model reads {}", d.c.context);
                Encoded::Flux(d.encode_context(&cond, rows, pooled.as_deref(), st)?)
            }
            Dit::Flux3(d) => {
                let refs: Vec<(&[f32], usize, usize)> = key.references.iter().map(|r| (&r.latent[..], r.height, r.width)).collect();
                Encoded::Flux3(d.encode_context(&cond, rows, &refs, st)?)
            }
            Dit::Sd3(d) => Encoded::Sd3(d.encode_context(&cond, rows, pooled.as_deref().unwrap_or_default(), st)?),
        };
        st.sync()?;
        eprintln!("text: {rows} tokens in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
        if let Some(d) = dump {
            let mut b = vec![0u8; rows * width * 4];
            cond.download(0, &mut b, st)?;
            d.insert("cond".into(), ("F32".into(), vec![rows, width], b));
            if let Some(p) = pooled {
                d.insert("pooled".into(), ("F32".into(), vec![p.len()], st::f32_bytes(&p).to_vec()));
            }
        }
        remember(&mut self.contexts, (key.clone(), ctx), keep);
        Ok(())
    }
}

impl super::Family {
    fn flux(&mut self) -> Option<&mut Flux> {
        match self {
            super::Family::Flux(f) => Some(f),
            _ => None,
        }
    }
}

/// A file's [`FluxArch`], or why it isn't one.
fn arch_of(st: &st::SafeTensors, path: &Path) -> Result<FluxArch> {
    FluxArch::detect(|k| st.info(k).ok().map(|i| i.shape.clone())).with_context(|| path.display().to_string())?
        .with_context(|| format!("{} is not a FLUX, Z-Image or SD 3 diffusion model", path.display()))
}

impl Generator {
    /// Load a FLUX, Z-Image or SD 3 diffusion model unless `path` is loaded. FLUX.1's text encoders are
    /// [`Generator::ensure_flux_te`]'s, SD 3's [`Generator::ensure_sd3_te`]'s, and their VAE, Z-Image's too, [`Generator::ensure_flux_vae`]'s; the others' are
    /// [`Generator::ensure_te`]'s and [`Generator::ensure_flux2_vae`]'s.
    pub fn ensure_flux(&mut self, path: &Path) -> Result<FluxArch> {
        self.enter(Kind::Flux)?;
        let env = &self.env;
        let f = self.family.flux().context("FLUX not entered")?;
        if let Some(m) = f.model.as_ref().filter(|m| m.path == path) {
            return Ok(m.arch);
        }
        env.st.sync()?;
        f.clear_prompts();
        f.model = None;
        let t0 = Instant::now();
        let mut dst = st::SafeTensors::open(path)?;
        let arch = arch_of(&dst, path)?;
        if arch.t5() {
            // it reads T5 and CLIP: another model's encoder would only hold RAM
            self.te = None;
        } else {
            f.te = None;
        }
        if arch == FluxArch::Sd3 {
            f.te = None;
        } else {
            f.sd3_te = None;
        }
        let vae = if arch.flux2_vae() {
            crate::flux2vae::Vae::activation_bytes(env.max_height / 16, env.max_width / 16)
        } else {
            sdvae::Vae::activation_bytes(env.max_height / 8, env.max_width / 8)
        };
        let l = (env.max_height / 16) * (env.max_width / 16) + TEXT;
        let (mut dit, dst) = match arch {
            FluxArch::ZImage => {
                formats::at(path, ming::prepare(&mut dst, &env.st))?;
                let need = ming::globals_layout(&dst)?.size + ming::step_activation_bytes(l).max(vae);
                let mut d = ming::Dit::load(&dst, cuda::device_free()?.saturating_sub(env.reserve + need), env.slots, env.threads, &env.st)?;
                d.override_attn = env.override_attn;
                (Dit::ZImage(d), Arc::new(dst))
            }
            FluxArch::Flux3 => {
                formats::at(path, flux3::prepare(&mut dst, &env.st))?;
                let dst = Arc::new(dst);
                (Dit::Flux3(flux3::Dit::load(&dst, env.threads, &env.st)?), dst)
            }
            FluxArch::Sd3 => {
                formats::at(path, sd3::prepare(&mut dst, &env.st))?;
                let dst = Arc::new(dst);
                (Dit::Sd3(sd3::Dit::load(&dst, env.threads, &env.st)?), dst)
            }
            _ => {
                formats::at(path, flux::prepare(&mut dst, &env.st))?;
                let dst = Arc::new(dst);
                (Dit::Flux(flux::Dit::load(&dst, env.threads, &env.st)?), dst)
            }
        };
        dit.set_attention(env.int8_attn, env.attn_variant);
        eprintln!("{} ready in {:.1}s", arch.defaults().name, t0.elapsed().as_secs_f64());
        f.model = Some(Model { path: path.to_path_buf(), arch, dit, st: dst, lora: lora::State::default() });
        Ok(arch)
    }

    /// Load FLUX.1's text encoders, T5-XXL from `t5` and CLIP-L from `clip`, unless they are loaded. Both can be one file, a
    /// checkpoint's own. Chroma takes T5-XXL alone.
    pub fn ensure_flux_te(&mut self, t5: &Path, clip: Option<&Path>) -> Result<()> {
        self.enter(Kind::Flux)?;
        let env = &self.env;
        let f = self.family.flux().context("FLUX not entered")?;
        if f.te.as_ref().is_some_and(|t| t.paths.0 == t5 && t.paths.1.as_deref() == clip) {
            return Ok(());
        }
        env.st.sync()?;
        f.clear_prompts();
        (f.te, f.sd3_te) = (None, None);
        self.te = None;
        let t0 = Instant::now();
        let encoder = formats::at(t5, t5::T5::load(st::SafeTensors::open(t5)?, &env.st))?;
        let l = clip.map(st::SafeTensors::open).transpose()?;
        if let (Some(path), Some(l)) = (clip, &l) {
            ensure!(crate::clip::has_clip_l(l), "{} has no CLIP-L text encoder", path.display());
        }
        f.te = Some(Encoders { paths: (t5.to_path_buf(), clip.map(Path::to_path_buf)), t5: encoder, clip: l, clip_patched: None, clip_lora: lora::State::default(), t5_tokenizer: T5Tokenizer::new()?,
            clip_tokenizer: ClipTokenizer::new()? });
        eprintln!("text encoders ready in {:.1}s", t0.elapsed().as_secs_f64());
        Ok(())
    }

    /// Load SD 3's text encoders, any of CLIP-L, CLIP-G and T5-XXL, from their `paths` in that order, unless they are loaded.
    /// One checkpoint can be the file of several.
    pub fn ensure_sd3_te(&mut self, paths: [Option<&Path>; 3]) -> Result<()> {
        self.enter(Kind::Flux)?;
        let env = &self.env;
        let f = self.family.flux().context("FLUX not entered")?;
        if f.sd3_te.as_ref().is_some_and(|t| t.are(paths)) {
            return Ok(());
        }
        env.st.sync()?;
        f.clear_prompts();
        (f.te, f.sd3_te) = (None, None);
        self.te = None;
        let t0 = Instant::now();
        let te = super::sd3::Encoders::load(paths, &env.st)?;
        eprintln!("text encoders ({}) ready in {:.1}s", te.names(), t0.elapsed().as_secs_f64());
        f.sd3_te = Some(te);
        Ok(())
    }

    /// Load FLUX.1's VAE, or SD 3's, from its own file or a checkpoint, unless `path` is loaded.
    pub fn ensure_flux_vae(&mut self, path: &Path) -> Result<()> {
        self.enter(Kind::Flux)?;
        let st = &self.env.st;
        let f = self.family.flux().context("FLUX not entered")?;
        if f.vae.as_ref().is_some_and(|(p, _)| p == path) {
            return Ok(());
        }
        f.vae = None;
        let t0 = Instant::now();
        // the format's shift and scale are applied outside
        let v = sdvae::Vae::load(path, 1.0, st)?;
        ensure!(v.z == sdvae::FLUX_Z, "{}: an SD VAE, not FLUX.1's", path.display());
        f.vae = Some((path.to_path_buf(), v));
        eprintln!("VAE ready in {:.1}s", t0.elapsed().as_secs_f64());
        Ok(())
    }

    /// FLUX, Z-Image and SD 3 latents, sampled as ComfyUI's KSampler does. SD 3's go in and come out at FLUX.1's scale, as
    /// [`Generator::decode_flux`] and [`Generator::encode_flux`] have them: its VAE's layers are FLUX.1's, so nothing in a VAE file
    /// tells which scale it is for. Steps report SD 3's own.
    pub fn sample_flux(&mut self, r: &FluxRequest, mut progress: impl FnMut(Step) -> bool, mut dump: Option<&mut Dump>) -> Result<(Vec<f32>, Stats)> {
        let env = &self.env;
        env.check_size(r.width, r.height)?;
        let f = self.family.flux().context("no diffusion model loaded")?;
        let arch = f.model.as_ref().context("no diffusion model loaded")?.arch;
        let (ch, scale) = arch.latent();
        let (lh, lw) = (r.height / scale, r.width / scale);
        let images = r.sampling.images;
        let n = images * ch * lh * lw;
        if r.noise.len() != n {
            bail!("noise has {} values, expected {n}", r.noise.len());
        }
        let guided = r.sampling.uses_negative();
        if r.positive.is_empty() || (guided && r.negative.is_empty()) {
            bail!("a prompt without conditioning entries");
        }
        let sides: [&[FluxEntry]; 2] = [&r.positive, if guided { &r.negative } else { &[] }];
        let name = arch.defaults().name;
        for e in sides.iter().copied().flatten() {
            if !e.references.is_empty() && !arch.takes_references() {
                return Err(lora::Unsupported(format!("reference images on {name}")).into());
            }
            if !e.pictures.is_empty() && arch != FluxArch::Flux3 {
                return Err(lora::Unsupported(format!("pictures for {name}'s text encoder")).into());
            }
            if arch == FluxArch::Flux3 && e.method.is_some_and(|m| m != RefMethod::Index) {
                return Err(lora::Unsupported("reference latent methods on FLUX.3".into()).into());
            }
            for x in &e.references {
                ensure!(x.latent.len() == ch * x.height * x.width, "a reference latent of {} values for {ch}x{}x{}", x.latent.len(), x.height, x.width);
            }
        }
        let mut stats = Stats::default();
        let t0 = Instant::now();
        let key = |e: &FluxEntry| Key {
            prompt: e.cond.prompt.clone(),
            pictures: e.pictures.clone(),
            references: if arch == FluxArch::Flux3 { e.references.clone() } else { Vec::new() },
        };
        let keys: [Vec<Key>; 2] = sides.map(|s| s.iter().map(key).collect());
        let all: Vec<&Key> = keys.iter().flatten().collect();
        let keep = CONTEXTS.max(distinct(&all));
        while f.contexts.len() > keep {
            f.contexts.remove(0);
        }
        for (i, k) in all.iter().enumerate() {
            f.context(self.te.as_mut(), env, k, keep, if i == 0 { dump.as_deref_mut() } else { None })?;
        }
        stats.text_ms = t0.elapsed().as_secs_f64() * 1e3;

        // one sequence for each entry with its own context or references
        let st = &env.st;
        let m = f.model.as_mut().unwrap();
        let contexts = &f.contexts;
        struct Sequence<'a> {
            ctx: &'a Encoded,
            refs: Option<flux::Refs>,
            /// The places of its tokens; SD 3's are rows to add to them
            rope: DevBuf,
        }
        let own_method = if matches!(arch, FluxArch::Klein | FluxArch::Flux2Dev) { RefMethod::Index } else { RefMethod::Offset };
        let mut made: Vec<(&Key, &[Reference], RefMethod)> = Vec::new();
        let mut seqs: Vec<Sequence> = Vec::new();
        let mut which: [Vec<usize>; 2] = Default::default();
        for s in 0..2 {
            for (e, k) in sides[s].iter().zip(&keys[s]) {
                let id = (k, &e.references[..], e.method.unwrap_or(own_method));
                if let Some(at) = made.iter().position(|x| *x == id) {
                    which[s].push(at);
                    continue;
                }
                let ctx = contexts.iter().find(|(c, _)| c == k).map(|(_, c)| c).unwrap();
                let (refs, rope) = match (&m.dit, ctx) {
                    (Dit::ZImage(d), Encoded::ZImage(c)) => (None, d.rope(c.len, lh / ming::PATCH, lw / ming::PATCH, st)?),
                    (Dit::Flux(d), Encoded::Flux(c)) => {
                        let list: Vec<(&[f32], usize, usize)> = e.references.iter().map(|x| (&x.latent[..], x.height, x.width)).collect();
                        let refs = if list.is_empty() { None } else { Some(d.encode_refs(&list, (lh, lw), id.2, st)?) };
                        let rope = d.rope(c.len, (lh, lw), refs.as_ref(), st)?;
                        (refs, rope)
                    }
                    (Dit::Flux3(d), Encoded::Flux3(c)) => (None, d.rope((lh, lw), c, st)?),
                    (Dit::Sd3(d), Encoded::Sd3(_)) => (None, d.places((lh, lw), st)?),
                    _ => bail!("a prompt encoded for another model"),
                };
                which[s].push(seqs.len());
                made.push(id);
                seqs.push(Sequence { ctx, refs, rope });
            }
        }
        let extra = seqs.iter().map(|s| s.ctx.rows() + s.refs.as_ref().map_or(0, |r| r.rows)).max().unwrap_or(0);
        let step = m.dit.step_need(r.width, r.height, extra);
        let together = env.batch_fit(m.dit.blocks(), images, 0, step)?;
        env.plan(m.dit.blocks(), &m.st, together * step)?;

        let copied0 = m.dit.blocks().copied_bytes;
        let rescaled = (arch == FluxArch::Sd3 && r.sampling.latent.is_some()).then(|| {
            let latent = r.sampling.latent.as_ref().map(|v| v.iter().map(|v| (v / sdvae::FLUX_SCALE + sdvae::FLUX_SHIFT - sdvae::SD3_SHIFT) * sdvae::SD3_SCALE).collect());
            Sampling { latent, ..r.sampling.clone() }
        });
        let sampling = rescaled.as_ref().unwrap_or(&r.sampling);
        let sigmas = &r.sampling.sigmas;
        let mut model = |x: &DevBuf, out: &DevBuf, sigma: f32, side: Side, eval: usize, k: usize| -> Result<()> {
            let s = side.negative as usize;
            let Some(q) = which[s].get(side.entry).map(|&u| &seqs[u]) else {
                bail!("no prompt encoded for entry {} of the {} side", side.entry, if side.negative { "negative" } else { "positive" });
            };
            let guidance = sides[s][side.entry].guidance.unwrap_or(if arch == FluxArch::Chroma { 0.0 } else { flux::GUIDANCE });
            if eval > 0 && !side.negative {
                env.relieve(m.dit.blocks(), &m.st, k * step)?;
            }
            let mut probes: Vec<(String, Vec<u8>)> = Vec::new();
            {
                let mut probe = |name: &str, b: &DevBuf, bytes: usize| {
                    if eval == 0 && side == Side::POSITIVE && matches!(name, "x_embedder" | "input" | "layer0" | "layer29" | "double0" | "double18" | "single0" | "block0" | "final") {
                        let mut v = vec![0u8; bytes];
                        b.download(0, &mut v, st).unwrap();
                        probes.push((format!("dit_{name}"), v));
                    }
                };
                let probe_ref: Option<&mut dyn FnMut(&str, &DevBuf, usize)> = if dump.is_some() { Some(&mut probe) } else { None };
                match (&mut m.dit, q.ctx) {
                    (Dit::ZImage(d), Encoded::ZImage(c)) => d.predict(x, k, lh, lw, c, &q.rope, sigma, out, st, probe_ref)?,
                    (Dit::Flux(d), Encoded::Flux(c)) => d.predict(x, k, (lh, lw), c, q.refs.as_ref(), &q.rope, sigma, guidance, out, st, probe_ref)?,
                    (Dit::Flux3(d), Encoded::Flux3(c)) => d.predict(x, k, (lh, lw), c, &q.rope, sigma, next_sigma(sigmas, sigma), out, st, probe_ref)?,
                    (Dit::Sd3(d), Encoded::Sd3(c)) => d.predict(x, k, (lh, lw), c, &q.rope, sigma, out, st, probe_ref)?,
                    _ => bail!("a prompt encoded for another model"),
                }
            }
            if let Some(dm) = dump.as_deref_mut() {
                for (name, v) in probes {
                    dm.insert(name, ("BF16".into(), vec![v.len() / 2], v));
                }
                if eval == 0 && side == Side::POSITIVE {
                    let mut v = vec![0u8; k * ch * lh * lw * 4];
                    out.download(0, &mut v, st)?;
                    dm.insert("denoised0".into(), ("F32".into(), vec![k, ch, lh, lw], v));
                }
            }
            Ok(())
        };
        let of = |s: &[FluxEntry]| regions(&s.iter().map(|e| e.cond.clone()).collect::<Vec<_>>());
        let negative = if guided { of(sides[1]) } else { PLAIN.to_vec() };
        let mut latent = run_batches(sampling, &r.noise, [&of(sides[0]), &negative], together, st, &mut stats, &mut model, &mut progress)?;
        stats.streamed_gb = (m.dit.blocks().copied_bytes - copied0) as f64 / 1e9;
        eprintln!("{:.2} GB streamed over PCIe", stats.streamed_gb);
        if let Some(dm) = dump {
            dm.insert("samples".into(), ("F32".into(), vec![ch, lh, lw], st::f32_bytes(&latent[..ch * lh * lw]).to_vec()));
        }
        if arch == FluxArch::Sd3 {
            latent.iter_mut().for_each(|v| *v = (*v / sdvae::SD3_SCALE + sdvae::SD3_SHIFT - sdvae::FLUX_SHIFT) * sdvae::FLUX_SCALE);
        }
        Ok((latent, stats))
    }

    /// Decode a host FLUX.1 or Z-Image latent ([16, H/8, W/8] f32, at the sampler's scale) to RGB8 pixels.
    pub fn decode_flux(&mut self, latent: &[f32], width: usize, height: usize, tiles: Option<Tiles>) -> Result<Vec<u8>> {
        let (lh, lw) = (height / 8, width / 8);
        if latent.len() != sdvae::FLUX_Z * lh * lw {
            bail!("latent has {} values, expected {}", latent.len(), sdvae::FLUX_Z * lh * lw);
        }
        let raw: Vec<f32> = latent.iter().map(|v| v / sdvae::FLUX_SCALE + sdvae::FLUX_SHIFT).collect();
        self.vae_decode(tiles, Passes::Three, (&raw, sdvae::FLUX_Z, lh, lw), (8, 3), sdvae::Vae::activation_bytes,
            |g, z, h, w| g.family.flux().and_then(|f| f.vae.as_ref()).context("no VAE loaded")?.1.decode(&upload(z, &g.env.st)?, h, w, &g.env.st))
    }

    /// Encode RGB f32 [height, width, 3], 0 to 1, into a FLUX.1 latent at the sampler's scale. Pixels past a multiple of 8 are
    /// cropped evenly from each side, as ComfyUI's VAE does.
    pub fn encode_flux(&mut self, rgb: &[f32], width: usize, height: usize, tiles: Option<Tiles>) -> Result<Reference> {
        let (cropped, cw, h) = crop(rgb, width, height, 3, 8)?;
        if !self.family.flux().and_then(|f| f.vae.as_ref()).context("no VAE loaded")?.1.has_encoder() {
            bail!("this VAE has no encoder");
        }
        let t0 = Instant::now();
        let mut latent = self.vae_encode(tiles, Passes::Three, (&cropped, 3, h, cw), (8, sdvae::FLUX_Z), sdvae::Vae::activation_bytes,
            |g, px, h, w| g.family.flux().and_then(|f| f.vae.as_ref()).context("no VAE loaded")?.1.encode(px, h, w, &g.env.st))?;
        latent.iter_mut().for_each(|v| *v = (*v - sdvae::FLUX_SHIFT) * sdvae::FLUX_SCALE);
        eprintln!("VAE encode {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
        Ok(Reference { latent, height: h / 8, width: cw / 8 })
    }
}

/// The time a step from `sigma` jumps to, which a FLUX.3 flow map reads: the value after the schedule's closest.
fn next_sigma(sigmas: &[f32], sigma: f32) -> f32 {
    let at = (0..sigmas.len()).min_by(|&a, &b| (sigmas[a] - sigma).abs().total_cmp(&(sigmas[b] - sigma).abs())).unwrap_or(0);
    sigmas.get(at + 1).or(sigmas.last()).copied().unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompts_are_padded_as_comfy_pads_them() {
        let tok = tokenizer::Tokenizer::new().unwrap();
        let one = |t: &str| vec![(t.to_string(), 1.0)];
        let (ids, pads, _) = qwen_tokens(|t| tok.encode(t), FluxArch::Klein, &one("a lake"), false, 0).unwrap();
        assert_eq!(ids.len() + pads, 512);
        // Swarm puts its leaves in an empty prompt that is already padded
        let (swarm, pads, _) = qwen_tokens(|t| tok.encode(t), FluxArch::Klein, &one("a lake"), true, 0).unwrap();
        assert_eq!((&swarm, swarm.len() + pads), (&ids, 512 + 2));
        let (ids, pads, _) = qwen_tokens(|t| tok.encode(t), FluxArch::ZImage, &one("a lake"), false, 0).unwrap();
        assert_eq!(pads, 0);
        let (seen, pads, _) = qwen_tokens(|t| tok.encode(t), FluxArch::Flux3, &one("a lake"), false, 2).unwrap();
        assert_eq!((seen.len(), (seen.len() + pads) % 80), (ids.len() + 6, 0));
        assert_eq!(seen.iter().filter(|&&t| t == te::IMAGE_PAD).count(), 2);
    }

    /// ComfyUI's tokens, by stand-in ids: a start token, no end or pads, and Swarm's leaves without the pad token.
    #[test]
    fn mistral_prompts_start_with_a_token_and_end_with_none() {
        let encode = |t: &str| -> Result<Vec<u32>> { Ok(t.split_inclusive(']').map(|w| if w.contains("[INST]") { 3 } else if w == "<pad>" { 11 } else { 100 + w.len() as u32 }).collect()) };
        let one = [("a lake".to_string(), 1.0)];
        let (ids, pads, _) = qwen_tokens(encode, FluxArch::Flux2Dev, &one, false, 0).unwrap();
        assert_eq!((ids[0], pads), (tokenizer::MISTRAL_START, 0));
        let leaves = [("a lake".to_string(), 1.5), ("<pad>".to_string(), 1.0)];
        let (ids, _, weights) = qwen_tokens(encode, FluxArch::Flux2Dev, &leaves, true, 0).unwrap();
        assert!(ids[0] == tokenizer::MISTRAL_START && !ids.contains(&tokenizer::MISTRAL_PAD));
        assert_eq!(weights.iter().filter(|&&w| w == 1.5).count(), 1);
    }

    #[test]
    fn flux2_variants_differ_in_their_text_encoder() {
        let detect = |guided: bool, context: usize| FluxArch::detect(|k| match k {
            "double_blocks.0.img_attn.norm.key_norm.scale" => Some(vec![128]),
            "img_in.weight" => Some(vec![6144, 128]),
            "txt_in.weight" => Some(vec![6144, context]),
            "guidance_in.in_layer.weight" if guided => Some(vec![6144, 256]),
            "double_blocks.0.img_attn.qkv.weight" | "single_blocks.0.linear1.weight" | "double_stream_modulation_img.lin.weight" => Some(vec![1]),
            _ => None,
        });
        assert_eq!(detect(true, 15360).unwrap(), Some(FluxArch::Flux2Dev));
        assert_eq!(detect(false, 12288).unwrap(), Some(FluxArch::Klein));
        assert!(detect(false, 15360).is_err() && detect(true, 7680).is_err());
        assert!(FluxArch::Flux2Dev.takes_guidance() && FluxArch::Flux2Dev.takes_references() && FluxArch::Flux2Dev.flux2_vae());
    }

    #[test]
    fn leaf_weights_stay_on_their_tokens() {
        let tok = tokenizer::Tokenizer::new().unwrap();
        let segments = [("a ".to_string(), 1.0), ("lake".to_string(), 1.5)];
        let (ids, _, weights) = qwen_tokens(|t| tok.encode(t), FluxArch::ZImage, &segments, true, 0).unwrap();
        let at: Vec<usize> = (0..ids.len()).filter(|&i| weights[i] == 1.5).collect();
        assert_eq!(at.iter().map(|&i| ids[i]).collect::<Vec<_>>(), tok.encode("lake").unwrap());
    }

    #[test]
    fn t5_prompts_end_and_pad() {
        let tok = T5Tokenizer::new().unwrap();
        let t = t5_tokens(&tok, &[("a".to_string(), 1.0), ("lake".to_string(), 1.2)], t5::MIN_TOKENS).unwrap();
        let end = t.iter().position(|x| x.0 == tokenizer::T5_END).unwrap();
        assert_eq!((t.len(), t[end - 1].1, t[end + 1]), (256, 1.2, (t5::PAD, 1.0)));
        // Chroma's end, and no more
        let short = t5_tokens(&tok, &[("a".to_string(), 1.0), ("lake".to_string(), 1.2)], 1).unwrap();
        assert_eq!(short[..], t[..=end]);
    }

    #[test]
    fn a_flow_map_reads_the_next_sigma() {
        let s = [1.0, 0.75, 0.5, 0.0];
        assert_eq!((next_sigma(&s, 1.0), next_sigma(&s, 0.52), next_sigma(&s, 0.0)), (0.75, 0.0, 0.0));
    }
}
