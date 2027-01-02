//! Loaded models and one generation, used by the CLI and the server.
//!
//! One model family is loaded at a time. [`Family`] holds it: the diffusion model, the encoders and decoders only that
//! family uses, and the prompts it has encoded. Each family's file keeps its caches next to whatever invalidates them,
//! and [`FamilyState`] is what the generator does without knowing which family is loaded. Adding a family means a file
//! here, a [`Kind`] and a [`Family`] variant; the compiler points at every match that needs the new arm.
//!
//! Two parts outlive a family: the Qwen3-VL text encoder with its vision tower ([`SharedTe`]), which Krea 2 and
//! Qwen Image 2.1 share, and the 16-channel VAE, which Krea 2 and Anima share.

mod anima;
pub mod feedback;
mod flux;
mod h3;
mod ideogram;
mod input;
mod krea;
mod limits;
mod ltx;
mod magi2;
mod ming;
mod moss;
mod nemotron;
mod beers;
mod dreamlite2;
mod wegen2;
mod qwen21;
mod qwenimage;
mod relayvsr;
mod steppe;
mod sd;
mod sd3;
mod seedvr;
mod sensenova;
mod text;
mod tokens;

pub use anima::{AnimaRequest, RefrainPictures, RefrainRequest, SnapRefRequest, StyleRequest};
pub use flux::{FluxArch, FluxEntry, FluxRequest};
pub use h3::{adapt_canvas, h3_clip_frames, h3_presentation, image_pictures, ref2va_pictures, ref2va_size, ref2va_video, resize as h3_resize, size_short_edge, H3Audio, H3Conds, H3Picture, H3Request, H3Stage, H3Video, ReferenceVideo, VideoFrames};
pub use ideogram::IdeogramRequest;
pub use input::{Prompt, Reference};
pub use krea::{KreaEntry, KreaRequest};
pub use ltx::{ltx_sampling, LtxRequest};
pub use magi2::{Magi2Clip, Magi2Request};
pub use ming::MingRequest;
pub use moss::{MossRequest, RefRead, SnapRefMossRequest};
pub use nemotron::NemotronRequest;
pub use beers::{BeersRequest, Probe as BeersProbe};
pub use dreamlite2::{DreamLite2Picture, DreamLite2Request, Probe as DreamLite2Probe};
pub use wegen2::WegenRequest;
pub use qwen21::Qwen21Request;
pub use qwenimage::{picture as qwen_picture, QwenImageEntry, QwenImageRequest, QwenPicture, QwenTemplate};
pub use relayvsr::{Frames as RelayVsrFrames, RelayVsrRequest};
pub use steppe::{Latents as SteppeLatents, SteppeOutput};
pub use sd::{is_sd, SdRequest, SizeCond};
pub use sd3::sd3_encoders;
pub use seedvr::SeedVrRequest;
pub use sensenova::SenseNovaRequest;
pub use text::{TextReply, TextRequest};
pub use tokens::{h3_tokens, moss_tokens};
pub use crate::samplers::Inpaint;

use crate::cuda::{self, DevBuf, Event, Stream};
use crate::tiled::{self, Passes, Tiles};
use crate::samplers::{self, CfgTweaks, Eval, ModelSampling, Uncond};
use crate::vision::{self, PromptImage};
use crate::{ffi, lora, offload, st, te, vae};
use anyhow::{bail, Context, Result};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const MB: usize = 1 << 20;

pub struct LoadOptions {
    pub dit: PathBuf,
    pub te: PathBuf,
    pub vae: PathBuf,
    /// Size the initial residency plan is made for (it is re-planned per request).
    pub max_width: usize,
    pub max_height: usize,
    pub reserve_vram_mb: usize,
    pub resident_blocks: Option<usize>,
    pub slots: usize,
    pub threads: usize,
    pub attn_variant: i32,
    pub int8_attn: bool,
    /// Quantize bf16 Anima and MOSS Image blocks to int8 ConvRot as they load, for speed (the default on the CLI and server);
    /// otherwise they run in bf16.
    pub int8_weights: bool,
    /// Int8 attention on every block of a checkpoint that marks which blocks take it (Ming-Image), not only on those.
    pub override_attention: bool,
    /// Faster paths whose images aren't byte-identical to the default ones (`--lossy`): Anima's int8 cross-attention
    /// skips the prompt's zero padding, MOSS Image's int8 blocks take a fast SiTU activation, WeGen2's attention and
    /// shared experts are int8, and the Qwen3-VL vision tower's attention runs in bf16 flash attention.
    pub lossy: bool,
    /// None enables scaled fp16 products only on Turing (sm_75). Explicit overrides come from
    /// `--fp16-shortcuts` and `--no-fp16-shortcuts`. Rounding can change the output.
    pub fp16_shortcuts: Option<bool>,
    /// `--prune-refs`: MiniMax H3 drops a reference video's tokens that change by less than this many standard
    /// deviations of its latent from their last kept copy (0 keeps every token; see [`crate::h3::prune_mask`]).
    pub prune_refs: f32,
    /// `--ref-kv-refresh`: MiniMax H3 computes the keyframes' and references' keys and values every this many
    /// evaluations of a prompt side and reuses them in between (0 or 1 computes them every time; see
    /// [`crate::h3::Dit::begin_ref_kv`]).
    pub ref_kv_refresh: usize,
    /// `--h3-compact` and `--no-h3-compact`: MiniMax H3's NVFP4 video model without native FP4 shares its buffers to use
    /// less VRAM. None does so for long clips only (see [`crate::h3::Dit::set_compact`]).
    pub h3_compact: Option<bool>,
    /// `Some(headroom MB)`: ComfyUI's DynamicVRAM memory management ([`crate::comfy_memory`]), the default, keeping
    /// that much VRAM free (ComfyUI's `--reserve-vram`, 256 MB by default). `slots` is then its cast buffer count, and
    /// `resident_blocks` is refused. `None` is the legacy planner (`--legacy-offload`).
    pub comfy_memory: Option<usize>,
}

/// `SkipLayerGuidanceDiTSimple`: the negative prompt's evaluations leave these blocks out (each passes its input on
/// unchanged) while the sigma is from `sigma_end` to `sigma_start`, both included; the positive's run every block.
#[derive(Clone, Debug, PartialEq)]
pub struct SkipLayers {
    pub blocks: Vec<usize>,
    /// The node's `start_percent` and `end_percent` as sigmas (`percent_to_sigma`).
    pub sigma_start: f32,
    pub sigma_end: f32,
}

impl SkipLayers {
    /// Whether the evaluation at `sigma` skips, compared in float64 as the node compares `sigma[0].item()`.
    pub fn applies(&self, sigma: f32) -> bool {
        let s = sigma as f64;
        s >= self.sigma_end as f64 && s <= self.sigma_start as f64
    }
}

/// What the families share in a request: a sampler, its sigmas and the guidance.
#[derive(Clone, Debug)]
pub struct Sampling {
    /// A name from [`samplers::SAMPLERS`].
    pub sampler: String,
    pub model_sampling: ModelSampling,
    /// From [`samplers::sigmas`]; one step fewer than values.
    pub sigmas: Vec<f32>,
    pub cfg: f64,
    /// Seed of the sampler's own noise (ComfyUI's `noise_seed`).
    pub seed: u64,
    /// The first image's place in its batch: the sampler noise is one tensor for the whole batch.
    pub batch_index: usize,
    pub batch_size: usize,
    /// Images sampled from `batch_index`, together through the model. The noise, `latent` and the mask hold them one
    /// after another.
    pub images: usize,
    pub tweaks: CfgTweaks,
    /// The latent sampling starts from, at the sampler's scale (after `process_latent_in`); `None` is an empty latent.
    /// With `sigmas` starting below the model's highest this is img2img.
    pub latent: Option<Vec<f32>>,
    pub inpaint: Option<Inpaint>,
}

/// When and where a conditioning entry applies: ComfyUI's `start_percent` / `end_percent` (SwarmUI's `<alternate>` and
/// `<fromto>` steps, `ConditioningSetTimestepRange`) and `ConditioningSetMask` (`<region>`, `<object>`).
#[derive(Clone, Debug, PartialEq)]
pub struct Region {
    pub start_percent: f64,
    pub end_percent: f64,
    /// `mask * mask_strength` at the latent's resolution, `[lh * lw]`, the same for every image and channel; `None`
    /// is everywhere at strength 1.
    pub mask: Option<Vec<f32>>,
}

/// The whole image for the whole run.
pub const EVERYWHERE: Region = Region { start_percent: 0.0, end_percent: 1.0, mask: None };
/// One entry, everywhere: what a plain prompt is.
pub const PLAIN: &[Region] = &[EVERYWHERE];

impl Region {
    /// `get_area_and_mult`'s timestep test: active while `timestep_end <= sigma <= timestep_start`.
    pub fn active(&self, ms: ModelSampling, sigma: f32) -> bool {
        sigma <= ms.percent_to_sigma(self.start_percent) && sigma >= ms.percent_to_sigma(self.end_percent)
    }

    pub fn is_everywhere(&self) -> bool {
        *self == EVERYWHERE
    }
}

/// One conditioning entry: a prompt and where it applies. A side of a request is a list of these, combined as
/// ComfyUI's `calc_cond_batch` does: each active entry is a model evaluation, weighted by its mask.
#[derive(Clone, Debug, PartialEq)]
pub struct Cond {
    pub prompt: Prompt,
    pub region: Region,
}

impl Cond {
    pub fn plain(prompt: Prompt) -> Self {
        Cond { prompt, region: EVERYWHERE }
    }
}

/// The regions of a side's entries, for [`run_batches`].
pub fn regions(conds: &[Cond]) -> Vec<Region> {
    conds.iter().map(|c| c.region.clone()).collect()
}

/// Which prediction a model evaluation computes: the positive or the negative side, and which of that side's entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Side {
    pub negative: bool,
    pub entry: usize,
}

impl Side {
    pub const POSITIVE: Side = Side { negative: false, entry: 0 };
    pub const NEGATIVE: Side = Side { negative: true, entry: 0 };
}

/// One step of a run: `denoised` is the latest prediction of its images, one after another.
pub struct Step<'a> {
    pub index: usize,
    pub total: usize,
    /// The run's first image in the batch, and how many it samples together.
    pub first: usize,
    pub images: usize,
    pub denoised: &'a [f32],
}

/// Multiply the rows of an f32 [rows, width] buffer, each by its factor.
fn scale_rows(b: &DevBuf, width: usize, factors: &[f32], st: &Stream) -> Result<()> {
    if factors.iter().all(|f| *f == 1.0) {
        return Ok(());
    }
    let mut bytes = vec![0u8; factors.len() * width * 4];
    b.download(0, &mut bytes, st)?;
    for (row, f) in bytes.chunks_exact_mut(width * 4).zip(factors) {
        for v in row.chunks_exact_mut(4) {
            v.copy_from_slice(&(f32::from_le_bytes([v[0], v[1], v[2], v[3]]) * f).to_le_bytes());
        }
    }
    b.upload(0, &bytes, st)
}

impl Sampling {
    /// One image at `cfg` with the given sampler and scheduler.
    pub fn new(sampler: &str, scheduler: &str, model_sampling: ModelSampling, steps: usize, cfg: f64, seed: u64, latent: (usize, usize)) -> Result<Self> {
        let sigmas = samplers::sigmas(model_sampling, sampler, scheduler, steps, latent, None)?;
        Ok(Sampling {
            sampler: sampler.to_string(),
            model_sampling,
            sigmas,
            cfg,
            seed,
            batch_index: 0,
            batch_size: 1,
            images: 1,
            tweaks: CfgTweaks::default(),
            latent: None,
            inpaint: None,
        })
    }

    /// True when the negative prompt has to be encoded.
    pub fn uses_negative(&self) -> bool {
        (self.cfg - 1.0).abs() > 1e-6 || samplers::forces_uncond(&self.sampler)
    }
}

#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub text_ms: f64,
    pub sample_ms: f64,
    pub vae_ms: f64,
    pub total_ms: f64,
    pub streamed_gb: f64,
}

/// Debug tensors: name -> (safetensors dtype, shape, bytes)
pub type Dump = BTreeMap<String, (String, Vec<usize>, Vec<u8>)>;

/// Returned (through `anyhow`) when the progress callback asks to stop.
#[derive(Debug)]
pub struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("cancelled")
    }
}

impl std::error::Error for Cancelled {}

/// One run of a sampler. `model(x, out, sigma, negative, evaluation)` writes a denoised latent, and
/// is called twice per evaluation under CFG, always positive first.
fn run_sampler(s: &Sampling, noise: &[f32], regions: [&[Region]; 2], st: &Stream, stats: &mut Stats,
    model: &mut dyn FnMut(&DevBuf, &DevBuf, f32, Side, usize) -> Result<()>, progress: &mut dyn FnMut(Step) -> bool) -> Result<Vec<f32>> {
    let threads = unsafe { ffi::gpu_randn_threads() };
    if threads <= 0 {
        bail!("could not read the GPU's core count");
    }
    let n = noise.len();
    if s.images == 0 || n % s.images != 0 {
        bail!("{n} noise values don't split into {} images", s.images);
    }
    let per = n / s.images;
    for side in regions {
        if side.is_empty() {
            bail!("a prompt without conditioning entries");
        }
        if let Some(m) = side.iter().find_map(|r| r.mask.as_ref().filter(|m| m.is_empty() || per % m.len() != 0)) {
            bail!("a {} value region mask doesn't fit a {per} value latent", m.len());
        }
    }
    if s.latent.as_ref().is_some_and(|l| l.len() != n) || s.inpaint.as_ref().is_some_and(|i| i.mask.len() != n) {
        bail!("the latent or mask doesn't match the noise's {n} values");
    }
    let zeros;
    let latent = match &s.latent {
        Some(l) => l.as_slice(),
        None => {
            zeros = vec![0f32; n];
            &zeros
        }
    };
    let (x, den, und) = (DevBuf::alloc_async(n * 4, st)?, DevBuf::alloc_async(n * 4, st)?, DevBuf::alloc_async(n * 4, st)?);
    // an entry's prediction, when a side mixes several
    let mut part: Option<DevBuf> = None;
    let (e0, e1) = (Event::timing()?, Event::timing()?);
    let cfg = s.cfg as f32;
    let guided = (s.cfg - 1.0).abs() > 1e-6;
    let mut evals = 0;
    let mut sample_ms = 0.0;
    let latest = RefCell::new(Vec::new());
    let mut eval = |v: &[f32], sigma: f32, mode: Uncond| -> Result<Eval> {
        e0.record(st)?;
        // KSamplerX0Inpaint: the model sees the kept region noised to this sigma
        let mask = s.inpaint.as_ref().map(|i| i.mask_at(s.model_sampling, &s.sigmas, sigma));
        let masked: Vec<f32>;
        let v = match &mask {
            Some(m) => {
                masked = Inpaint::input(s.model_sampling, m, v, sigma, noise, latent);
                &masked
            }
            None => v,
        };
        x.upload(0, &st::f32_bytes(v), st)?;
        side_prediction(regions[0], false, &x, &den, &mut part, sigma, s.model_sampling, n, evals, st, model)?;
        let negative = guided || mode == Uncond::Force;
        if negative {
            side_prediction(regions[1], true, &x, &und, &mut part, sigma, s.model_sampling, n, evals, st, model)?;
            if !s.tweaks.any() {
                let (p, c) = ([und.ptr() as ffi::P, den.ptr() as ffi::P], [1.0 - cfg, cfg]);
                ffi::k!(gpu_lincomb(den.ptr(), n as i64, 2, p.as_ptr(), c.as_ptr(), ffi::s(st)))?;
            }
        }
        let read = |b: &DevBuf| -> Result<Vec<f32>> {
            let mut bytes = vec![0u8; n * 4];
            b.download(0, &mut bytes, st)?;
            Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
        };
        let (denoised, uncond) = if s.tweaks.any() {
            // the tweaks measure each image apart, as ComfyUI's do over the batch
            let raw = if negative { Some(read(&und)?) } else { None };
            let cond = read(&den)?;
            let (mut d, mut u) = (Vec::with_capacity(n), Vec::with_capacity(n));
            for i in 0..s.images {
                let r = i * per..(i + 1) * per;
                let (di, ui) = s.tweaks.guide(&v[r.clone()], &cond[r.clone()], raw.as_ref().map(|u| u[r].to_vec()), cfg, sigma);
                d.extend(di);
                u.extend(ui);
            }
            (d, (negative && mode != Uncond::Skip).then_some(u))
        } else {
            (read(&den)?, if negative && mode != Uncond::Skip { Some(read(&und)?) } else { None })
        };
        // and its prediction there is the latent; the uncond a sampler reads stays the model's (post-CFG hooks)
        let denoised = match &mask {
            Some(m) => Inpaint::prediction(m, &denoised, latent),
            None => denoised,
        };
        latest.borrow_mut().clone_from(&denoised);
        e1.record(st)?;
        e1.sync()?;
        let ms = e1.elapsed_ms(&e0)? as f64;
        sample_ms += ms;
        evals += 1;
        eprintln!("evaluation {evals} sigma {sigma:.4}: {ms:.0} ms");
        Ok(Eval { denoised, uncond })
    };
    let (first, images) = (s.batch_index, s.images);
    let mut step = |index: usize, total: usize| {
        if progress(Step { index, total, first, images, denoised: &latest.borrow() }) { Ok(()) } else { Err(Cancelled.into()) }
    };
    let batch = samplers::Batch { index: s.batch_index, size: s.batch_size, images: s.images, threads: threads as usize };
    let out = samplers::sample(&s.sampler, s.model_sampling, &s.sigmas, noise, s.latent.as_deref(), s.seed, batch, &mut eval, &mut step)?;
    stats.sample_ms += sample_ms;
    eprintln!("sampling {:.2}s ({:.0} ms/evaluation)", sample_ms / 1e3, sample_ms / evals.max(1) as f64);
    if crate::comfy_memory::enabled() {
        // the sampler node is done
        crate::comfy_memory::log_residency();
        crate::comfy_memory::node_done()?;
    }
    Ok(out)
}

/// One side's prediction into `out`, as ComfyUI's `calc_cond_batch`: every entry active at `sigma` is evaluated, and
/// the predictions are summed, each times its mask, over the summed masks (plus 1e-37). One active entry over the whole
/// image is its prediction as it is, which is what that division gives.
#[allow(clippy::too_many_arguments)]
fn side_prediction(regions: &[Region], negative: bool, x: &DevBuf, out: &DevBuf, part: &mut Option<DevBuf>, sigma: f32, ms: ModelSampling,
    n: usize, eval: usize, st: &Stream, model: &mut dyn FnMut(&DevBuf, &DevBuf, f32, Side, usize) -> Result<()>) -> Result<()> {
    let active: Vec<usize> = (0..regions.len()).filter(|&i| regions[i].active(ms, sigma)).collect();
    if let [entry] = active[..] {
        if regions[entry].mask.is_none() {
            feedback::update("sample", 0, 0)?;
            return model(x, out, sigma, Side { negative, entry }, eval);
        }
    }
    if part.is_none() {
        *part = Some(DevBuf::alloc_async(n * 4, st)?);
    }
    let buf = part.as_ref().unwrap();
    let mut sum = vec![0f32; n];
    let mut count = vec![1e-37f32; n];
    let mut bytes = vec![0u8; n * 4];
    for entry in active {
        feedback::update("sample", 0, 0)?;
        model(x, buf, sigma, Side { negative, entry }, eval)?;
        buf.download(0, &mut bytes, st)?;
        let prediction = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        accumulate(&mut sum, &mut count, prediction, regions[entry].mask.as_deref());
    }
    let mixed: Vec<f32> = sum.iter().zip(&count).map(|(s, c)| s / c).collect();
    out.upload(0, &st::f32_bytes(&mixed), st)
}

/// `out_conds += output * mult; out_counts += mult` for one entry. The latent is [image][channel][plane] and the mask
/// one plane.
fn accumulate(sum: &mut [f32], count: &mut [f32], prediction: impl Iterator<Item = f32>, mask: Option<&[f32]>) {
    match mask {
        None => sum.iter_mut().zip(count).zip(prediction).for_each(|((s, c), p)| {
            *s += p;
            *c += 1.0;
        }),
        Some(m) => sum.iter_mut().zip(count).zip(prediction).zip(m.iter().cycle()).for_each(|(((s, c), p), w)| {
            *s += p * w;
            *c += w;
        }),
    }
}

/// The images of `s` sampled in runs of at most `chunk`, each run's images together through the model, as
/// `run_sampler` does one run. `model` gets the run's image count last. `dpm_adaptive` picks its steps per run.
fn run_batches(s: &Sampling, noise: &[f32], regions: [&[Region]; 2], chunk: usize, st: &Stream, stats: &mut Stats,
    model: &mut dyn FnMut(&DevBuf, &DevBuf, f32, Side, usize, usize) -> Result<()>, progress: &mut dyn FnMut(Step) -> bool) -> Result<Vec<f32>> {
    if s.images == 0 || noise.len() % s.images != 0 {
        bail!("{} noise values don't split into {} images", noise.len(), s.images);
    }
    let per = noise.len() / s.images;
    let chunk = chunk.clamp(1, s.images);
    let mut out = Vec::with_capacity(noise.len());
    for start in (0..s.images).step_by(chunk) {
        let k = chunk.min(s.images - start);
        let r = start * per..(start + k) * per;
        let run = Sampling {
            batch_index: s.batch_index + start,
            images: k,
            latent: s.latent.as_ref().map(|l| l[r.clone()].to_vec()),
            inpaint: s.inpaint.as_ref().map(|i| Inpaint { mask: i.mask[r.clone()].to_vec(), differential: i.differential }),
            ..s.clone()
        };
        if k < s.images {
            eprintln!("sampling images {} to {} of {} together", start + 1, start + k, s.images);
        }
        out.extend(run_sampler(&run, &noise[r], regions, st, stats, &mut |x, o, sigma, side, eval| model(x, o, sigma, side, eval, k), progress)?);
    }
    Ok(out)
}

/// Token ids and per-token factors, one pair per `<break>` chunk.
type TokenKey = Vec<(Vec<u32>, Vec<f32>)>;

/// Encoded prompts kept in VRAM per family.
const CONTEXTS: usize = 4;
/// The most prompt images SwarmUI sends.
const VISION_CACHE: usize = 10;

/// How many different values `items` holds.
fn distinct<T: PartialEq>(items: &[T]) -> usize {
    (0..items.len()).filter(|&i| !items[..i].contains(&items[i])).count()
}

/// Move the entry matching `hit` to the end of an LRU list (most recent last); false when there is none.
fn touch<T>(cache: &mut Vec<T>, hit: impl Fn(&T) -> bool) -> bool {
    match cache.iter().position(hit) {
        Some(i) => {
            let e = cache.remove(i);
            cache.push(e);
            true
        }
        None => false,
    }
}

/// Add to an LRU list, dropping the oldest past `cap`.
fn remember<T>(cache: &mut Vec<T>, entry: T, cap: usize) {
    cache.push(entry);
    if cache.len() > cap {
        cache.remove(0);
    }
}

/// Crop interleaved f32 pixels to a multiple of `multiple` on each side, evenly from both edges, as ComfyUI's VAE does.
/// Returns the pixels and their width and height.
fn crop(pixels: &[f32], width: usize, height: usize, channels: usize, multiple: usize) -> Result<(Vec<f32>, usize, usize)> {
    if pixels.len() != width * height * channels {
        bail!("image has {} values, expected {}", pixels.len(), width * height * channels);
    }
    let (cw, ch) = (width / multiple * multiple, height / multiple * multiple);
    if cw == 0 || ch == 0 {
        bail!("{width}x{height} is too small to encode");
    }
    let (x0, y0) = ((width - cw) / 2, (height - ch) / 2);
    let mut out = Vec::with_capacity(cw * ch * channels);
    for y in y0..y0 + ch {
        out.extend_from_slice(&pixels[(y * width + x0) * channels..][..cw * channels]);
    }
    Ok((out, cw, ch))
}

/// Upload a host f32 latent.
fn upload(latent: &[f32], st: &Stream) -> Result<DevBuf> {
    let d = DevBuf::alloc_async(latent.len() * 4, st)?;
    d.upload(0, &st::f32_bytes(latent), st)?;
    Ok(d)
}

/// Refuses `what` on a GPU below sm_80, whose build leaves its kernels out (`HAS_SM80` in csrc/common.cuh). A family
/// that needs them calls it before it loads, so the user doesn't wait for a model that can't run.
fn needs_sm80(what: &str) -> Result<()> {
    if cuda::device_cc()? < 80 {
        return Err(lora::Unsupported(format!("{what} on this GPU: its kernels need an RTX 30-series or newer (sm_80)")).into());
    }
    Ok(())
}

/// Fails unless `loras` is empty: there is nothing loaded to bake them into.
fn nothing_for(loras: &[lora::Lora], what: &str) -> Result<()> {
    if !loras.is_empty() {
        bail!("no {what} loaded");
    }
    Ok(())
}

/// The stream and the memory settings every family plans with.
struct Env {
    st: Stream,
    max_width: usize,
    max_height: usize,
    reserve: usize,
    resident_blocks: Option<usize>,
    slots: usize,
    threads: usize,
    attn_variant: i32,
    int8_attn: bool,
    int8_weights: bool,
    /// Anima's bf16 blocks to NVFP4 as they load, a test option ([`Generator::set_anima_fp4_weights`])
    fp4_weights: bool,
    override_attn: bool,
    lossy: bool,
    fp16_shortcuts: bool,
    prune_refs: f32,
    ref_kv_refresh: usize,
    h3_compact: Option<bool>,
    /// Re-plan DiT block residency from live free VRAM (--legacy-offload, unless --resident-blocks is forced).
    dynamic: bool,
    /// ComfyUI's memory management decides residency as it runs (the default; off with `--legacy-offload`).
    comfy: bool,
}

impl Env {
    fn check_size(&self, width: usize, height: usize) -> Result<()> {
        self.check_size_of(width, height, 16)
    }

    /// Sides positive multiples of `multiple`.
    fn check_size_of(&self, width: usize, height: usize, multiple: usize) -> Result<()> {
        limits::check_size(width, height, multiple)
    }

    /// Re-plan which DiT blocks live in VRAM from the memory free right now (other applications
    /// included), keeping `need` bytes for activations plus the reserve. Blocks are promoted from or
    /// demoted to pinned RAM; nothing is reloaded from disk. The stream is synchronized first.
    fn rebalance(&self, blocks: &mut offload::WeightSet, dst: &st::SafeTensors, need: usize, demote_only: bool) -> Result<()> {
        let (st, reserve) = (&self.st, self.reserve);
        st.sync()?;
        cuda::trim_pool()?;
        let free = cuda::device_free()?;
        let owned = blocks.vram_bytes();
        let avail = free.saturating_add(owned).saturating_sub(need).saturating_sub(reserve);
        let mut p = offload::plan(&blocks.layouts, avail, self.slots);
        if std::env::var_os("DEBUG_VRAM").is_some() {
            let (cf, _) = cuda::mem_info()?;
            eprintln!("rebalance: free {} MB (cuda {} MB), owned {} MB, need {} MB, avail {} MB -> {} resident",
                free / MB, cf / MB, owned / MB, need / MB, avail / MB, p.resident);
        }
        let n = blocks.len();
        let block = blocks.layouts.iter().map(|l| l.size).max().unwrap_or(0);
        if p.resident < n && avail < block.saturating_mul(p.slots) {
            // Not even full streaming fits (other applications hold the memory). Keep going with the
            // smallest footprint like ComfyUI does; the driver pages to system memory and it gets slower.
            p = offload::Plan { resident: 0, slots: 1 };
            eprintln!("warning: VRAM oversubscribed (free {} MB, activations {} MB, reserve {} MB); streaming every block through one slot, expect slowdowns", free / MB, need / MB, reserve / MB);
        }
        if demote_only && p.resident >= blocks.resident() {
            return Ok(());
        }
        let want_slots = if p.resident < n { p.slots } else { 0 };
        if p.resident != blocks.resident() || want_slots != blocks.slot_count() {
            blocks.set_resident(p.resident, p.slots, dst)?;
        }
        Ok(())
    }

    /// How many images fit through the diffusion model together, at `per_image` bytes of activations each next to
    /// `fixed` bytes, with the blocks streamed through the fewest slots when residency is dynamic. At least 1 and at
    /// most `batch`.
    fn batch_fit(&self, blocks: &offload::WeightSet, batch: usize, fixed: usize, per_image: usize) -> Result<usize> {
        if batch <= 1 {
            return Ok(1);
        }
        if self.comfy {
            // ComfyUI never splits a latent batch: what doesn't fit pushes weights out, then runs out of memory
            return Ok(batch);
        }
        let fixed = fixed.saturating_add(blocks.patch_scratch());
        self.st.sync()?;
        cuda::trim_pool()?;
        let free = cuda::device_free()?;
        let room = if self.dynamic {
            let block = blocks.layouts.iter().map(|l| l.size).max().unwrap_or(0);
            free.saturating_add(blocks.vram_bytes()).saturating_sub(self.reserve)
                .saturating_sub(fixed).saturating_sub(block.saturating_mul(self.slots))
        } else {
            free.saturating_sub(self.reserve).saturating_sub(fixed)
        };
        let fit = (room / per_image.max(1)).clamp(1, batch);
        if fit < batch {
            eprintln!("{fit} of {batch} images fit through the model at once ({} MB each, {} MB free)", per_image / MB, room / MB);
        }
        Ok(fit)
    }

    /// Before a request: re-plan residency for its activations, when residency is dynamic.
    fn plan(&self, blocks: &mut offload::WeightSet, dst: &st::SafeTensors, need: usize) -> Result<()> {
        if self.comfy {
            // the sampler loads its model: ComfyUI's load_models_gpu, with no estimate
            return blocks.prioritize();
        }
        if self.dynamic {
            self.rebalance(blocks, dst, need.saturating_add(blocks.patch_scratch()), false)?;
        }
        Ok(())
    }

    /// Mid-run: another application took VRAM, so demote blocks before the driver starts paging to
    /// shared system memory (which would be far slower than streaming). `step` is one step's activations.
    fn relieve(&self, blocks: &mut offload::WeightSet, dst: &st::SafeTensors, step: usize) -> Result<()> {
        if self.dynamic && cuda::device_free()? < self.reserve / 2 {
            eprintln!("VRAM pressure: free {} MB < {} MB", cuda::device_free()? / MB, self.reserve / 2 / MB);
            // NVML clamps free at 0 when oversubscribed, hiding the real shortfall: ask for an
            // extra reserve each time so blocks keep moving out until pressure clears
            self.rebalance(blocks, dst, step.saturating_add(self.reserve).saturating_add(blocks.patch_scratch()), true)?;
        }
        Ok(())
    }

    /// Before an encoder or decoder: demote blocks if `need` bytes don't fit next to the reserve.
    fn make_room(&self, blocks: &mut offload::WeightSet, dst: &st::SafeTensors, need: usize) -> Result<()> {
        if self.dynamic && cuda::device_free()? < need.saturating_add(self.reserve) {
            self.rebalance(blocks, dst, need, true)?;
        }
        Ok(())
    }
}

/// Krea 2's and Qwen Image 2.1's text encoder, with the vision tower from the same file.
struct SharedTe {
    path: PathBuf,
    enc: te::TextEncoder,
    /// Loaded by the first prompt image.
    vision: Option<vision::Vision>,
    /// Latest images, most recent last, encoded with [`Self::loras`] baked in.
    vision_cache: Vec<(PromptImage, Arc<vision::Embeds>)>,
    /// The text encoder LoRAs baked in, which the vision tower gets too when it loads.
    loras: Vec<lora::Lora>,
}

impl SharedTe {
    /// Bake `loras` into the encoder and, when it's loaded, its vision tower; true when the weights changed. Images
    /// encoded before a vision tower change are dropped.
    fn apply_loras(&mut self, loras: &[lora::Lora], st: &Stream) -> Result<bool> {
        let mut changed = self.enc.apply_loras(loras, st)?;
        if let Some(v) = &mut self.vision {
            if v.apply_loras(loras, self.enc.lora_comfy(), st)? {
                self.vision_cache.clear();
                changed = true;
            }
        }
        self.loras = loras.to_vec();
        Ok(changed)
    }

    /// The vision tower's tokens for `images`, through the cache.
    fn vision_embeds(&mut self, images: &[PromptImage], env: &Env, mut dump: Option<&mut Dump>) -> Result<Vec<Arc<vision::Embeds>>> {
        let st = &env.st;
        let mut out = Vec::with_capacity(images.len());
        for img in images {
            if touch(&mut self.vision_cache, |(k, _)| k == img) {
                out.push(self.vision_cache.last().unwrap().1.clone());
                continue;
            }
            if self.vision.is_none() {
                let t0 = Instant::now();
                let mut v = vision::Vision::load(st::SafeTensors::open(&self.path)?, env.threads, st)?;
                v.flash = env.lossy;
                v.apply_loras(&self.loras, self.enc.lora_comfy(), st)?;
                self.vision = Some(v);
                eprintln!("vision tower ready in {:.1}s", t0.elapsed().as_secs_f64());
            }
            let t0 = Instant::now();
            let mut probes: Vec<(String, Vec<u8>)> = Vec::new();
            let mut probe = |name: &str, b: &DevBuf, bytes: usize| {
                let mut v = vec![0u8; bytes];
                b.download(0, &mut v, st).unwrap();
                probes.push((name.to_string(), v));
            };
            let probe_ref: Option<&mut dyn FnMut(&str, &DevBuf, usize)> = if dump.is_some() { Some(&mut probe) } else { None };
            let e = Arc::new(self.vision.as_mut().unwrap().encode(img, st, probe_ref)?);
            eprintln!("vision: {}x{}, {} tokens in {:.0} ms", img.width, img.height, e.tokens, t0.elapsed().as_secs_f64() * 1e3);
            if let Some(d) = dump.as_deref_mut() {
                for (name, v) in probes {
                    d.entry(name).or_insert(("F32".into(), vec![v.len() / 4], v));
                }
            }
            out.push(e.clone());
            remember(&mut self.vision_cache, (img.clone(), e), VISION_CACHE);
        }
        Ok(out)
    }
}

/// Bake text encoder LoRAs into the shared text encoder; true when the weights changed.
fn shared_te_loras(te: Option<&mut SharedTe>, loras: &[lora::Lora], st: &Stream) -> Result<bool> {
    match te {
        Some(t) => t.apply_loras(loras, st),
        None => nothing_for(loras, "text encoder").map(|_| false),
    }
}

/// A model family, as [`Generator::enter`] switches between them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Krea,
    Anima,
    Moss,
    Qwen21,
    QwenImage,
    Ming,
    H3,
    Sd,
    SenseNova,
    Nemotron,
    Beers,
    DreamLite2,
    Wegen,
    Ideogram,
    Flux,
    Magi2,
    Ltx,
}

impl Kind {
    /// Krea 2, Qwen Image 2.1, Ideogram 4.6, and FLUX.2, FLUX.3 and Z-Image share [`SharedTe`].
    fn uses_shared_te(self) -> bool {
        matches!(self, Kind::Krea | Kind::Qwen21 | Kind::Ideogram | Kind::Flux)
    }
}

/// What the generator does to whichever family is loaded. Every cache a family keeps is invalidated
/// here or in its own `ensure_*` methods, next to the cache.
trait FamilyState {
    /// Bake `loras` into the diffusion model, in place of any others, and drop what was computed through the old weights.
    fn set_loras(&mut self, loras: &[lora::Lora], st: &Stream) -> Result<()>;
    /// The same for the text encoder. Krea 2 and Qwen Image 2.1 bake into `shared`; the others into their own.
    fn set_text_encoder_loras(&mut self, shared: Option<&mut SharedTe>, loras: &[lora::Lora], st: &Stream) -> Result<()>;
    /// Drop every encoded prompt.
    fn clear_prompts(&mut self);
    fn set_int8_attention(&mut self, on: bool);
    /// The diffusion model's streamed blocks and their file, to make room in VRAM.
    fn blocks(&mut self) -> Option<(&mut offload::WeightSet, &st::SafeTensors)>;
    /// Give the diffusion model's VRAM back while nothing runs; the next request takes it again.
    fn idle(&mut self) -> Result<()>;
}

/// The loaded family. Its parts are each optional: a family's VAE or text encoder can load before its diffusion model.
enum Family {
    None,
    Krea(krea::Krea),
    Anima(anima::Anima),
    Moss(moss::Moss),
    Qwen21(qwen21::Qwen21),
    QwenImage(qwenimage::QwenImage),
    Ming(ming::Ming),
    H3(h3::H3),
    Sd(sd::Sd),
    SenseNova(sensenova::SenseNova),
    Nemotron(nemotron::Nemotron),
    Beers(beers::Beers),
    DreamLite2(dreamlite2::DreamLite2),
    Wegen(wegen2::Wegen),
    Ideogram(ideogram::Ideogram),
    Flux(flux::Flux),
    Magi2(magi2::Magi2),
    Ltx(ltx::Ltx),
}

impl Family {
    fn new(kind: Kind) -> Self {
        match kind {
            Kind::Krea => Family::Krea(Default::default()),
            Kind::Anima => Family::Anima(Default::default()),
            Kind::Moss => Family::Moss(Default::default()),
            Kind::Qwen21 => Family::Qwen21(Default::default()),
            Kind::QwenImage => Family::QwenImage(Default::default()),
            Kind::Ming => Family::Ming(Default::default()),
            Kind::H3 => Family::H3(Default::default()),
            Kind::Sd => Family::Sd(Default::default()),
            Kind::SenseNova => Family::SenseNova(Default::default()),
            Kind::Nemotron => Family::Nemotron(Default::default()),
            Kind::Beers => Family::Beers(Default::default()),
            Kind::DreamLite2 => Family::DreamLite2(Default::default()),
            Kind::Wegen => Family::Wegen(Default::default()),
            Kind::Ideogram => Family::Ideogram(Default::default()),
            Kind::Flux => Family::Flux(Default::default()),
            Kind::Magi2 => Family::Magi2(Default::default()),
            Kind::Ltx => Family::Ltx(Default::default()),
        }
    }

    fn kind(&self) -> Option<Kind> {
        Some(match self {
            Family::None => return None,
            Family::Krea(_) => Kind::Krea,
            Family::Anima(_) => Kind::Anima,
            Family::Moss(_) => Kind::Moss,
            Family::Qwen21(_) => Kind::Qwen21,
            Family::QwenImage(_) => Kind::QwenImage,
            Family::Ming(_) => Kind::Ming,
            Family::H3(_) => Kind::H3,
            Family::Sd(_) => Kind::Sd,
            Family::SenseNova(_) => Kind::SenseNova,
            Family::Nemotron(_) => Kind::Nemotron,
            Family::Beers(_) => Kind::Beers,
            Family::DreamLite2(_) => Kind::DreamLite2,
            Family::Wegen(_) => Kind::Wegen,
            Family::Ideogram(_) => Kind::Ideogram,
            Family::Flux(_) => Kind::Flux,
            Family::Magi2(_) => Kind::Magi2,
            Family::Ltx(_) => Kind::Ltx,
        })
    }

    fn state(&mut self) -> Option<&mut dyn FamilyState> {
        Some(match self {
            Family::None => return None,
            Family::Krea(f) => f,
            Family::Anima(f) => f,
            Family::Moss(f) => f,
            Family::Qwen21(f) => f,
            Family::QwenImage(f) => f,
            Family::Ming(f) => f,
            Family::H3(f) => f,
            Family::Sd(f) => f,
            Family::SenseNova(f) => f,
            Family::Nemotron(f) => f,
            Family::Beers(f) => f,
            Family::DreamLite2(f) => f,
            Family::Wegen(f) => f,
            Family::Ideogram(f) => f,
            Family::Flux(f) => f,
            Family::Magi2(f) => f,
            Family::Ltx(f) => f,
        })
    }
}

pub struct Generator {
    env: Env,
    te: Option<SharedTe>,
    /// MOSS Image's text encoder, writing text beside another family; MOSS Image keeps its own (see [`text`]).
    te35: Option<moss::Te>,
    vae: Option<(PathBuf, vae::Vae)>,
    /// The Flux 2 VAE, which MOSS Image, Ideogram 4.6, FLUX.2 and FLUX.3 share.
    flux2_vae: Option<(PathBuf, crate::flux2vae::Vae)>,
    family: Family,
    /// SeedVR2, which restores any family's pictures: kept beside the family (see [`seedvr`]).
    seedvr: Option<seedvr::Model>,
    seedvr_vae: Option<(PathBuf, crate::seedvr_vae::Vae)>,
    /// RelayVSR, which upscales any family's video, kept beside it the same way (see [`relayvsr`]).
    relayvsr: Option<relayvsr::Model>,
    relayvsr_vae: Option<(PathBuf, crate::relayvsr::Flash)>,
    /// A Steppe upscaler or translator and AyVAE, beside the family the same way (see [`steppe`]).
    steppe: Option<steppe::Model>,
    ayvae: Option<(PathBuf, crate::ayvae::AyVae)>,
}

impl Generator {
    /// Start the GPU runtime with no models loaded; the `ensure_*` methods load them.
    pub fn new(o: &LoadOptions) -> Result<Self> {
        let reserve = limits::reserve_bytes(o.reserve_vram_mb)?;
        let headroom = o.comfy_memory.map(limits::reserve_bytes).transpose()?;
        if headroom.is_some() && o.resident_blocks.is_some() {
            bail!("--resident-blocks needs --legacy-offload: the default ComfyUI memory management decides residency as it runs");
        }
        cuda::init(0)?;
        ffi::ok(unsafe { ffi::gpu_blas_init(64 * MB) }, "cublasLt init")?;
        let fp16_shortcuts = cuda::configure_fp16_shortcuts(o.fp16_shortcuts)?;
        let st = Stream::new()?;
        let (_, total) = cuda::mem_info()?;
        eprintln!("GPU memory: {} MB free (device-wide) / {} MB total", cuda::device_free()? / MB, total / MB);
        if let Some(bytes) = headroom {
            crate::comfy_memory::enable(bytes, o.slots)?;
        }
        let env = Env {
            st,
            max_width: o.max_width,
            max_height: o.max_height,
            reserve,
            resident_blocks: o.resident_blocks,
            slots: o.slots,
            threads: o.threads,
            attn_variant: o.attn_variant,
            int8_attn: o.int8_attn,
            int8_weights: o.int8_weights,
            fp4_weights: false,
            override_attn: o.override_attention,
            lossy: o.lossy,
            fp16_shortcuts,
            prune_refs: o.prune_refs,
            ref_kv_refresh: o.ref_kv_refresh,
            h3_compact: o.h3_compact,
            dynamic: o.resident_blocks.is_none() && o.comfy_memory.is_none(),
            comfy: o.comfy_memory.is_some(),
        };
        Ok(Generator { env, te: None, te35: None, vae: None, flux2_vae: None, family: Family::None, seedvr: None, seedvr_vae: None, relayvsr: None, relayvsr_vae: None, steppe: None, ayvae: None })
    }

    /// The stream the models run on.
    pub fn stream(&self) -> &Stream {
        &self.env.st
    }

    /// Make `kind` the loaded family. Any other is dropped first, and the shared text encoder with it unless
    /// `kind` uses it.
    fn enter(&mut self, kind: Kind) -> Result<()> {
        if self.family.kind() == Some(kind) {
            return Ok(());
        }
        self.env.st.sync()?;
        self.family = Family::None;
        if !kind.uses_shared_te() {
            self.te = None;
        }
        if kind != Kind::Moss {
            self.te35 = None;
        }
        self.family = Family::new(kind);
        cuda::trim_pool()
    }

    /// Load the 16-channel VAE (Krea 2, Anima and Qwen-Image) unless `path` is already loaded.
    pub fn ensure_vae(&mut self, path: &Path) -> Result<()> {
        if self.vae.as_ref().is_some_and(|(p, _)| p == path) {
            return Ok(());
        }
        self.vae = None;
        let t0 = Instant::now();
        self.vae = Some((path.to_path_buf(), vae::Vae::load(path, &self.env.st)?));
        eprintln!("VAE ready in {:.1}s", t0.elapsed().as_secs_f64());
        Ok(())
    }

    /// Load the Krea 2 / Qwen Image 2.1 text encoder unless `path` is already loaded (streamed from pinned RAM).
    pub fn ensure_te(&mut self, path: &Path) -> Result<()> {
        if self.te.as_ref().is_some_and(|t| t.path == path) {
            return Ok(());
        }
        self.te = None;
        self.te35 = None;
        if self.family.kind().is_some_and(Kind::uses_shared_te) {
            self.family.state().unwrap().clear_prompts();
        }
        let t0 = Instant::now();
        let enc = te::TextEncoder::load(path, 0, self.env.threads, &self.env.st)?;
        self.te = Some(SharedTe { path: path.to_path_buf(), enc, vision: None, vision_cache: Vec::new(), loras: Vec::new() });
        eprintln!("text encoder ready in {:.1}s", t0.elapsed().as_secs_f64());
        Ok(())
    }

    /// Bake `loras` into the loaded diffusion model, in place of any others.
    /// Each family drops cached values that depend on the changed weights.
    pub fn set_loras(&mut self, loras: &[lora::Lora]) -> Result<()> {
        let result = match self.family.state() {
            Some(f) => f.set_loras(loras, &self.env.st),
            None => nothing_for(loras, "diffusion model"),
        };
        if result.is_err() {
            // A failed write may have invalidated contexts in another store too.
            self.unload()?;
        }
        result
    }

    /// Bake `loras` into the loaded text encoder, in place of any others, at their clip strengths.
    /// A strength of 0 skips a LoRA, as ComfyUI's loader does. Encoded prompts are then dropped.
    pub fn set_text_encoder_loras(&mut self, loras: &[lora::Lora]) -> Result<()> {
        let loras: Vec<_> = loras.iter().filter(|l| l.strength != 0.0).cloned().collect();
        let result = match self.family.state() {
            Some(f) => f.set_text_encoder_loras(self.te.as_mut(), &loras, &self.env.st),
            None => shared_te_loras(self.te.as_mut(), &loras, &self.env.st).map(|_| ()),
        };
        if result.is_err() {
            // A failed write may have invalidated contexts in another store too.
            self.unload()?;
        }
        result
    }

    /// Choose the DiT attention: INT8 (fastest) or bf16 FlashAttention. Takes effect on the next step.
    pub fn set_int8_attention(&mut self, on: bool) {
        self.env.int8_attn = on;
        if let Some(f) = self.family.state() {
            f.set_int8_attention(on);
        }
        self.seedvr_int8_attention(on);
        self.relayvsr_int8_attention(on);
    }

    /// Drop every model and give their VRAM and pinned RAM back. `ensure_*` loads them again. The models go even when
    /// the stream reports an error, so a failed job can't leave one behind with half-updated caches.
    pub fn unload(&mut self) -> Result<()> {
        let synced = self.env.st.sync();
        self.family = Family::None;
        self.te = None;
        self.te35 = None;
        self.vae = None;
        self.flux2_vae = None;
        self.seedvr = None;
        self.seedvr_vae = None;
        self.relayvsr = None;
        self.relayvsr_vae = None;
        self.steppe = None;
        self.ayvae = None;
        synced?;
        cuda::trim_pool()
    }

    /// Nothing is running: other applications get the VRAM, and the next generation takes its blocks
    /// back from RAM. Models keep their place, LoRAs and prompts. Forced residency is left alone, and under
    /// ComfyUI's memory management (the default) weights stay in VRAM, as ComfyUI leaves them, until something else
    /// needs the room.
    pub fn idle(&mut self) -> Result<()> {
        self.env.st.sync()?;
        if self.env.dynamic {
            if let Some(f) = self.family.state() {
                f.idle()?;
            }
            self.seedvr_idle()?;
            self.relayvsr_idle()?;
            self.steppe_idle()?;
        }
        if self.env.comfy {
            crate::comfy_memory::node_done()?;
        }
        cuda::trim_pool()
    }

    /// Move the loaded models' weights out of VRAM into RAM now, keeping the models, LoRAs and prompts loaded: the
    /// next generation copies them back instead of reading the files again. Under ComfyUI's memory management every
    /// streamed unit goes (diffusion model, text encoders, vision towers); under `--legacy-offload` the diffusion
    /// model's blocks do, as after five idle minutes, unless `--resident-blocks` fixes them in VRAM. Small weights
    /// outside the streamed units, the VAE and encoded prompts stay in VRAM.
    pub fn release_vram(&mut self) -> Result<()> {
        self.env.st.sync()?;
        let before = cuda::device_free()?;
        let forced = !self.env.comfy && !self.env.dynamic;
        if !forced {
            if let Some(f) = self.family.state() {
                f.idle()?;
            }
            if !self.env.comfy {
                self.seedvr_idle()?;
                self.relayvsr_idle()?;
                self.steppe_idle()?;
            }
        }
        if self.env.comfy {
            crate::comfy_memory::release_all()?;
        }
        cuda::trim_pool()?;
        let after = cuda::device_free()?;
        eprintln!("released {} MB of VRAM to RAM ({} MB free){}", after.saturating_sub(before) / MB, after / MB,
            if forced { "; --resident-blocks keeps the diffusion blocks in VRAM" } else { "" });
        Ok(())
    }

    /// Before an encoder or decoder runs: demote the loaded diffusion model's blocks until `need` bytes fit.
    fn make_room(&mut self, need: usize) -> Result<()> {
        if let Family::Sd(f) = &mut self.family {
            return f.make_room(need, true, &self.env);
        }
        if let Some((blocks, dst)) = self.family.state().and_then(|f| f.blocks()) {
            self.env.make_room(blocks, dst, need)?;
        }
        Ok(())
    }

    /// A picture through a VAE: in the tiles asked for, else whole, or in tiles when that runs out of VRAM, as ComfyUI
    /// does. `run` takes the tiles.
    fn whole_or_tiled<T>(&mut self, what: &str, tiles: Option<Tiles>, scale: usize, passes: Passes,
        mut run: impl FnMut(&mut Self, Option<Tiles>) -> Result<T>) -> Result<T> {
        let t0 = Instant::now();
        let say = |tiles: Option<Tiles>| if let Some(t) = tiles {
            eprintln!("{what} in tiles of {} overlapping by {}: {:.0} ms", t.size, t.overlap, t0.elapsed().as_secs_f64() * 1e3);
        };
        let mut done = run(self, tiles);
        if tiles.is_none() {
            // ComfyUI's defaults: 64 latent pixels overlapping by 16, or 256 pixels by 64 on a video VAE, which grow
            // while they fit
            let (mut size, least) = if passes == Passes::Three { (64 * scale, 256) } else { (1024, 256) };
            while size >= least && done.as_ref().is_err_and(cuda::is_out_of_memory) {
                // what the failed try left in the pool may be too scattered for a tile
                self.env.st.sync()?;
                cuda::trim_pool()?;
                eprintln!("{what} whole or in larger tiles ran out of VRAM: trying tiles of {size} pixels");
                let t = Tiles { size, overlap: size / 4 };
                done = run(self, Some(t));
                if done.is_ok() {
                    say(Some(t));
                }
                size /= 2;
            }
        } else if done.is_ok() {
            say(tiles);
        }
        done
    }

    /// VAE-encode RGB f32 [height, width, 3], 0 to 1, into a 16-channel reference latent. Pixels past a multiple
    /// of 8 are cropped evenly from each side, as ComfyUI's VAE does.
    pub fn encode_image(&mut self, rgb: &[f32], width: usize, height: usize, tiles: Option<Tiles>) -> Result<Reference> {
        let (cropped, cw, ch) = crop(rgb, width, height, 3, 8)?;
        let t0 = Instant::now();
        let latent = self.vae_encode(tiles, Passes::One, (&cropped, 3, ch, cw), (8, crate::dit::CH), vae::Vae::activation_bytes,
            |g, px, h, w| g.vae.as_ref().context("no VAE loaded")?.1.encode(px, h, w, &g.env.st))?;
        eprintln!("VAE encode {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
        Ok(Reference { latent, height: ch / 8, width: cw / 8 })
    }

    /// Decode a host latent from [`Generator::sample_krea`] or [`Generator::sample_anima`] to RGB8 pixels.
    pub fn decode_latent(&mut self, latent: &[f32], width: usize, height: usize, tiles: Option<Tiles>) -> Result<Vec<u8>> {
        let (lh, lw) = (height / 8, width / 8);
        if latent.len() != crate::dit::CH * lh * lw {
            bail!("latent has {} values, expected {}", latent.len(), crate::dit::CH * lh * lw);
        }
        self.vae_decode(tiles, Passes::One, (latent, crate::dit::CH, lh, lw), (8, 3), vae::Vae::activation_bytes,
            |g, z, h, w| g.vae.as_ref().context("no VAE loaded")?.1.decode(&upload(z, &g.env.st)?, h, w, &g.env.st))
    }

    /// Decode `(latent, channels, rows, columns)` with `run`, a VAE of `(scale, picture channels)` whose activations take
    /// `need(rows, columns)`.
    fn vae_decode(&mut self, tiles: Option<Tiles>, passes: Passes, (latent, ch, lh, lw): (&[f32], usize, usize, usize), (scale, out): (usize, usize),
        need: fn(usize, usize) -> usize, run: impl Fn(&mut Self, &[f32], usize, usize) -> Result<Vec<u8>>) -> Result<Vec<u8>> {
        self.whole_or_tiled("VAE decode", tiles, scale, passes, |g, tiles| match tiles {
            None => {
                // the decoder's activations may need memory freed since the request started
                g.make_room(need(lh, lw))?;
                run(g, latent, lh, lw)
            }
            Some(t) => {
                g.make_room(need(lh.min(t.size / scale), lw.min(t.size / scale)))?;
                tiled::decode(latent, ch, lh, lw, scale, out, t, passes, &mut |z, h, w| run(g, z, h, w))
            }
        })
    }

    /// Encode the `(pixels, channels, height, width)` picture with `run`, a VAE of `(scale, latent channels)` whose
    /// activations take `need(latent rows, latent columns)`.
    fn vae_encode(&mut self, tiles: Option<Tiles>, passes: Passes, (px, ch, h, w): (&[f32], usize, usize, usize), (scale, out): (usize, usize),
        need: fn(usize, usize) -> usize, run: impl Fn(&mut Self, &[f32], usize, usize) -> Result<Vec<f32>>) -> Result<Vec<f32>> {
        self.whole_or_tiled("VAE encode", tiles, scale, passes, |g, tiles| match tiles {
            None => {
                g.make_room(need(h / scale, w / scale))?;
                run(g, px, h, w)
            }
            Some(t) => {
                g.make_room(need(h.min(t.size) / scale, w.min(t.size) / scale))?;
                tiled::encode(px, ch, h, w, scale, out, t, passes, &mut |p, h, w| run(g, p, h, w))
            }
        })
    }
}

pub fn encode_png(w: usize, h: usize, rgb: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, w as u32, h as u32);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        enc.write_header()?.write_image_data(rgb)?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entries_mix_by_mask_as_calc_cond_batch_does() {
        // two images of two channels on a 2x1 plane; a global entry at strength 0.25 and a region on the left pixel
        let n = 2 * 2 * 2;
        let (mut sum, mut count) = (vec![0f32; n], vec![1e-37f32; n]);
        accumulate(&mut sum, &mut count, std::iter::repeat(1.0).take(n), Some(&[0.25, 0.25]));
        accumulate(&mut sum, &mut count, std::iter::repeat(5.0).take(n), Some(&[1.0, 0.0]));
        let mixed: Vec<f32> = sum.iter().zip(&count).map(|(s, c)| s / c).collect();
        // left: (0.25 * 1 + 5) / 1.25, right: the global prediction alone
        assert_eq!(mixed, [4.2, 1.0].repeat(4));
        // one unmasked entry is its prediction exactly
        let (mut sum, mut count) = (vec![0f32; 3], vec![1e-37f32; 3]);
        accumulate(&mut sum, &mut count, [0.1f32, -3.5, 7.25].into_iter(), None);
        assert_eq!(sum.iter().zip(&count).map(|(s, c)| s / c).collect::<Vec<_>>(), [0.1, -3.5, 7.25]);
    }

    #[test]
    fn distinct_counts_each_value_once() {
        // an <alternate> prompt's entries repeat their keys
        assert_eq!(distinct(&["a", "b", "a", "b", "c"]), 3);
        assert_eq!(distinct::<u8>(&[]), 0);
    }

    #[test]
    fn regions_are_active_on_comfy_timestep_bounds() {
        let ms = ModelSampling::Flow { shift: 1.0 };
        let first = Region { start_percent: -0.001, end_percent: 0.501, mask: None };
        let second = Region { start_percent: 0.499, end_percent: 1.0, mask: None };
        assert!(first.active(ms, 1.0) && !second.active(ms, 1.0));
        // both near the boundary, as Swarm's widened ranges overlap
        assert!(first.active(ms, 0.5) && second.active(ms, 0.5));
        assert!(!first.active(ms, 0.2) && second.active(ms, 0.2));
    }
}
