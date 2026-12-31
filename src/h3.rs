//! MiniMax H3: one transformer over packed [text ; audio ; video] tokens. Video latents have 24
//! channels at /16 with a 2x2 patch, audio 32 channels at 40 Hz in two stereo rows. Blocks hold w6a8
//! weights, decoded to int8 just before each GEMM so VRAM holds the packed form, and modulation is
//! per segment from a small basis of the time curve. bf16 activations like ComfyUI.

use crate::cuda::{DevBuf, Event, PinnedBuf, Stream};
use crate::ffi::{k, null, off, s, DT_BF16, DT_F32, PM, PRO_ADALN, PRO_LN_MOD, PRO_PLAIN, PRO_RMS, PRO_SWIGLU};
use crate::offload::{plan, Layout, Plan, Store, WeightSet};
use crate::st::{f32_bytes, Dt, SafeTensors};
use anyhow::{bail, Context, Result};
use half::bf16;
use std::sync::Arc;

const F: usize = 5376;
const H: usize = 56;
const HD: usize = 128;
const INNER: usize = H * HD; // 7168
const QKV: usize = 3 * INNER;
const FFN: usize = 14336;
pub const TXT: usize = 5120;
const PATCH: usize = 4 * VCH;
const G: i32 = 32;
const EPS: f32 = 1e-5;
const ROPE_PAIRS: usize = 48;
const REFINER: usize = 2;
const MODS: usize = 18 * F; // 3 modalities x 6 vectors
pub use crate::families::H3_SHIFT_VIDEO as SHIFT_VIDEO;
pub const SHIFT_AUDIO: f64 = 3.0;
const FRAME_RESCALE: f64 = 5.0 / 3.0;
/// `VISUAL_COND_TIMESTEP`: keyframe and reference rows run at this time or later, and are mixed with this much of
/// themselves and the rest noise
const COND_T: f32 = 0.999;
/// `AUDIO_COND_TIMESTEP`: reference audio rows run at this time, with no noise
const AUDIO_COND_T: f32 = 1.0;
const MODULES: [(&str, &str); 4] = [("qkv", "attn.qkv_proj"), ("o", "attn.out_proj"), ("up", "mlp.fc1"), ("d", "mlp.fc2")];

/// True if `has` finds the keys of a MiniMax H3 diffusion model.
pub fn is_h3(has: impl Fn(&str) -> bool) -> bool {
    has("video_patch_proj.weight") && has("audio_patch_proj.weight")
}

/// The prefix of a MiniMax H3 file's keys: none, or the `model.diffusion_model.` of a single-file checkpoint such as
/// tela's NVFP4 release.
pub fn key_prefix(has: impl Fn(&str) -> bool) -> Option<&'static str> {
    ["", "model.diffusion_model."].into_iter().find(|p| has(&format!("{p}video_patch_proj.weight")) && has(&format!("{p}audio_patch_proj.weight")))
}

/// True for tela's SVDQuant NVFP4 MiniMax H3 (`sfumato-ai/MiniMax-H3-NVFP4`): NVFP4 block linears with SmoothQuant
/// scales and rank-32 bf16 pairs.
pub fn is_nvfp4(has: impl Fn(&str) -> bool) -> bool {
    key_prefix(&has).is_some_and(|p| has(&format!("{p}blocks.0.attn.qkv_proj.smooth_scale")))
}

/// Ready a MiniMax H3 file for [`Dit::load`]: drop a single-file prefix from its keys, and for tela's NVFP4 release add
/// in RAM what the kernels read in another arrangement than the file's (the file itself is only read): each linear's
/// block scales by tiles of 128 columns, its global scale once per row, and `lora_down` with SmoothQuant's scales folded
/// in, as tela folds them as it loads, so the pair reads the unsmoothed input.
pub fn prepare(st: &mut SafeTensors) -> Result<()> {
    if let Some(p) = key_prefix(|k| st.has(k)).filter(|p| !p.is_empty()) {
        st.tensors = std::mem::take(&mut st.tensors).into_iter().map(|(k, v)| (k.strip_prefix(p).map_or_else(|| k.clone(), str::to_string), v)).collect();
    }
    if !st.has("blocks.0.attn.qkv_proj.smooth_scale") {
        return Ok(());
    }
    for (k, v) in [("format", "nvfp4"), ("block_size", "16"), ("scale_dtype", "F8_E4M3"), ("hadamard", "none"), ("self_contained", "true")] {
        if st.metadata.get(k).map(String::as_str) != Some(v) {
            bail!("NVFP4 MiniMax H3: metadata {k} is {:?}; this reads tela's release, with {v}", st.metadata.get(k));
        }
    }
    let mut add = Vec::new();
    for i in 0..n_blocks(st) {
        for (_, module) in MODULES {
            let x = format!("blocks.{i}.{module}");
            let shape = |sfx: &str, dt: Dt| -> Result<Vec<usize>> {
                let t = st.info(&format!("{x}.{sfx}"))?;
                if t.dtype != dt {
                    bail!("{x}.{sfx}: {:?}, not {dt:?}", t.dtype);
                }
                Ok(t.shape.clone())
            };
            let w = shape("weight", Dt::U8)?;
            let (n, k) = (w[0], w[1] * 2);
            let r = shape("lora_up", Dt::BF16)?[1];
            let ok = shape("weight_scale", Dt::F8)? == [n, k / 16]
                && shape("weight_scale_2", Dt::F32)? == [1]
                && shape("smooth_scale", Dt::BF16)? == [k]
                && shape("lora_up", Dt::BF16)? == [n, r]
                && shape("lora_down", Dt::BF16)? == [r, k];
            if !ok || n % 128 != 0 || k % 256 != 0 || r % RANK_ALIGN != 0 {
                bail!("{x}: an NVFP4 linear of {n}x{k} with rank {r} in shapes these kernels don't take");
            }
            add.push((format!("{x}.weight_scale_tiles"), Dt::F8, vec![k / 128, n, 8]));
            add.push((format!("{x}.weight_scale_rows"), Dt::F32, vec![n]));
            add.push((format!("{x}.lora_down_folded"), Dt::BF16, vec![r, k]));
        }
    }
    st.add_memory(add, |st, name, out| {
        if let Some(x) = name.strip_suffix(".weight_scale_tiles") {
            // [n][k/16] -> [k/128][n][8]: a tile's eight scales stay together
            let (src, shape) = (st.bytes(&format!("{x}.weight_scale"))?, &st.info(&format!("{x}.weight_scale"))?.shape);
            let (n, kb) = (shape[0], shape[1]);
            for row in 0..n {
                for t in 0..kb / 8 {
                    out[(t * n + row) * 8..][..8].copy_from_slice(&src[row * kb + t * 8..][..8]);
                }
            }
        } else if let Some(x) = name.strip_suffix(".weight_scale_rows") {
            let s2 = st.f32_vec(&format!("{x}.weight_scale_2"), false)?[0];
            out.chunks_exact_mut(4).for_each(|c| c.copy_from_slice(&s2.to_le_bytes()));
        } else if let Some(x) = name.strip_suffix(".lora_down_folded") {
            let (sm, dn) = (st.f32_vec(&format!("{x}.smooth_scale"), false)?, st.f32_vec(&format!("{x}.lora_down"), false)?);
            for (j, (o, d)) in out.chunks_exact_mut(2).zip(&dn).enumerate() {
                o.copy_from_slice(&bf16::from_f32(d / sm[j % sm.len()]).to_le_bytes());
            }
        }
        Ok(())
    })
}

/// True for MiniMax-H3-Image: the H3 transformer without its audio stream, denoising one latent frame.
pub fn is_h3_image(has: impl Fn(&str) -> bool) -> bool {
    has("video_patch_proj.weight") && has("condition_proj.weight") && !has("audio_patch_proj.weight")
}

/// Hold the blocks of a MiniMax H3 file in int8 ConvRot and its token refiner in floats, when they are in a format without
/// kernels of its own here. W6A8, int8 ConvRot, both NVFP4 releases and HyperFlow's low-rank layers run as stored.
pub fn other_formats(st: &mut SafeTensors, s0: &Stream) -> Result<()> {
    let q = "blocks.0.attn.qkv_proj";
    if is_hyperflow(|k| st.has(k)) || st.has(&format!("{q}.smooth_scale")) || !(is_h3(|k| st.has(k)) || is_h3_image(|k| st.has(k))) {
        return Ok(());
    }
    // files that leave the configuration out are the W6A8 release's
    let format = crate::formats::name_of(st, &format!("{q}.weight"))?;
    let native = match format.as_deref() {
        Some("w6a8_int8") => true,
        Some("nvfp4") => is_h3_image(|k| st.has(k)),
        None => st.has(&format!("{q}.weight_s_rel")),
        _ => false,
    };
    if native {
        return Ok(());
    }
    let names = crate::formats::layers(st, "blocks.", &MODULES.map(|(_, m)| m));
    crate::formats::int8_model(st, "minimax h3", &names, s0)
}

mod shape;
pub use shape::{align_frames, audio_latent_t, checked_align_frames, video_latent_t, Shape};
pub(crate) use shape::{ACH, FRAME_PER_TOKEN, VCH};

/// `time_shift_sigma` from the video schedule to the audio one.
pub fn audio_sigma(sigma: f32, (from, to): (f32, f32)) -> f32 {
    let base = sigma / (from + sigma * (1.0 - from));
    to * base / (1.0 + (to - 1.0) * base)
}

/// `_axis_from_sqrt_area`
fn axis(dim: usize, sqrt_area: f64) -> Vec<f64> {
    let ratio = dim as f64 / sqrt_area;
    let n = dim / 2;
    (0..n).map(|i| (i as f64 * (ratio / n as f64) + (1.0 - ratio) / 2.0) * 32.0).collect()
}

/// `_frame_grid`: the (h, w) of a latent frame's 2x2 patches, for latent sides padded to even.
fn frame_grid(h: usize, w: usize) -> Vec<[f64; 2]> {
    let (lh, lw) = (h.div_ceil(2) * 2, w.div_ceil(2) * 2);
    let area = ((lh * lw) as f64).sqrt();
    let (ys, xs) = (axis(lh, area), axis(lw, area));
    ys.iter().flat_map(|y| xs.iter().map(move |x| [*y, *x])).collect()
}

/// What a prompt packs beside its text and the targets: keyframes, then references, as `PackedLayout` lays them out in
/// [text | keyframes | references | audio | video].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Extra {
    /// each keyframe's pixel frame in the clip and its latent frames, at the target's size
    pub keyframes: Vec<(usize, usize)>,
    /// each reference picture's latent height and width
    pub refs: Vec<(usize, usize)>,
    /// each reference video, packed after the pictures
    pub videos: Vec<RefVideo>,
    /// each reference audio's latents, packed after the videos
    pub audios: Vec<usize>,
}

/// A reference video's latent frames, height and width, and the audio latents of its soundtrack (0 without one), which
/// pack before it at the same time; with `keep` (`--prune-refs`), only the tokens it marks, of `t * h/2 * w/2` in
/// frame order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RefVideo {
    pub t: usize,
    pub h: usize,
    pub w: usize,
    pub audio_t: usize,
    pub keep: Option<Arc<Vec<bool>>>,
}

impl RefVideo {
    /// Its video tokens in the sequence.
    fn tokens(&self) -> usize {
        match &self.keep {
            Some(k) => k.iter().filter(|&&b| b).count(),
            None => self.t * self.h.div_ceil(2) * self.w.div_ceil(2),
        }
    }

    /// `_ref_t_span`: the time it takes, its soundtrack's if that is longer.
    fn span(&self) -> f64 {
        video_span(self.t).max(self.audio_t as f64)
    }
}

/// A keyframe's or reference's latent, for [`Dit::cond_rows`].
pub enum CondLatent<'a> {
    /// `[24, t, h, w]`, with only the tokens `keep` marks where it is given (a pruned reference video)
    Video { z: &'a [f32], t: usize, h: usize, w: usize, keep: Option<&'a [bool]> },
    /// `[32, 2, t]`
    Audio { z: &'a [f32], t: usize },
}

/// `_ref_t_span` of a reference video of `t` latent frames: the time its frames take.
fn video_span(t: usize) -> f64 {
    (0..t).map(|f| FRAME_RESCALE * FRAME_PER_TOKEN[f % 5] as f64).sum()
}

/// The RoPE frequency RIFLEx slows by default: H3's longest supported clip, 345 frames, spans about 575 time steps, and
/// frequency 8's period (628 steps) is the one closest to that, as RIFLEx picks its intrinsic frequency. tela uses it.
pub const RIFLEX_K: usize = 8;

/// RIFLEx (Zhao et al., arXiv 2502.15894): the time axis's frequencies with frequency `k` slowed so that one period
/// covers the target's `t` latent frames over 0.9, as its reference code sets `freqs[k - 1] = 0.9 * 2 * pi / L_test`.
/// Only ever slowed: below 0.9 of that frequency's period (about 339 frames for frequency 8) nothing changes.
pub fn riflex_freqs(inv: &[f32], k: usize, t: usize) -> Result<Vec<f32>> {
    let mut f = inv.to_vec();
    let n = f.len();
    let slot = f.get_mut(k).with_context(|| format!("RIFLEx frequency {k}: H3's RoPE has frequencies 0 to {}", n - 1))?;
    let slow = (0.9 * 2.0 * std::f64::consts::PI / video_span(t).max(1.0)) as f32;
    if slow < *slot {
        *slot = slow;
    }
    Ok(f)
}

impl Extra {
    /// Its rows in the sequence, for a target of shape `sh`.
    pub fn rows(&self, sh: &Shape) -> usize {
        let frame = sh.h.div_ceil(2) * sh.w.div_ceil(2);
        self.keyframes.iter().map(|k| k.1 * frame).sum::<usize>()
            + self.refs.iter().map(|(h, w)| h.div_ceil(2) * w.div_ceil(2)).sum::<usize>()
            + self.videos.iter().map(|v| 2 * v.audio_t + v.tokens()).sum::<usize>()
            + self.audios.iter().map(|t| 2 * t).sum::<usize>()
    }

    pub fn is_empty(&self) -> bool {
        self.keyframes.is_empty() && self.refs.is_empty() && self.videos.is_empty() && self.audios.is_empty()
    }

    /// Its rows in runs of one kind, as they pack: how many, and whether they are audio.
    fn runs(&self, sh: &Shape) -> Vec<(usize, bool)> {
        let frame = sh.h.div_ceil(2) * sh.w.div_ceil(2);
        let pictures = self.keyframes.iter().map(|k| k.1 * frame).chain(self.refs.iter().map(|(h, w)| h.div_ceil(2) * w.div_ceil(2))).map(|n| (n, false));
        let videos = self.videos.iter().flat_map(|v| [(2 * v.audio_t, true), (v.tokens(), false)]);
        let mut runs: Vec<(usize, bool)> = Vec::new();
        for (n, audio) in pictures.chain(videos).chain(self.audios.iter().map(|t| (2 * t, true))).filter(|r| r.0 > 0) {
            match runs.last_mut() {
                Some(last) if last.1 == audio => last.0 += n,
                _ => runs.push((n, audio)),
            }
        }
        runs
    }
}

/// `_audio_grid`: `t` latents from `cursor` for each stereo channel, at the outer columns of `frame`'s grid.
fn audio_rows(cursor: f64, t: usize, frame: &[[f64; 2]]) -> impl Iterator<Item = [f64; 3]> {
    [frame[0][1], frame[frame.len() - 1][1]].into_iter().flat_map(move |w| (0..t).map(move |i| [cursor + i as f64, 0.0, w]))
}

/// `_video_t_grid`: the time of each of `n` latent frames from `origin`.
fn frame_times(n: usize, origin: f64) -> impl Iterator<Item = f64> {
    (0..n).scan(origin, |t, f| {
        let at = *t;
        *t += FRAME_RESCALE * FRAME_PER_TOKEN[f % 5] as f64;
        Some(at)
    })
}

/// `PackedLayout.position_ids`: (t, h, w) of each token.
pub fn positions(text: usize, sh: &Shape, extra: &Extra) -> Vec<[f64; 3]> {
    let frame = frame_grid(sh.h, sh.w);
    let mut p = Vec::with_capacity(text + extra.rows(sh) + 2 * sh.audio_t + sh.video_rows());
    p.extend((0..text).map(|i| [i as f64, 0.0, 0.0]));
    // a reference picture takes one time step ahead of the targets, a video the time of its frames or its soundtrack,
    // audio one step per latent
    let mut origin = (text + extra.refs.len()) as f64;
    let spans = extra.videos.iter().map(|v| v.span()).chain(extra.audios.iter().map(|&t| t as f64));
    let cursor = spans.fold(origin, |c, s| c + s);
    for &(index, t) in &extra.keyframes {
        for at in frame_times(t, cursor + FRAME_RESCALE * index as f64) {
            p.extend(frame.iter().map(|[y, x]| [at, *y, *x]));
        }
    }
    for (i, &(h, w)) in extra.refs.iter().enumerate() {
        p.extend(frame_grid(h, w).iter().map(|[y, x]| [(text + i) as f64, *y, *x]));
    }
    // each on its own grid, its frames from where the one before ends, its soundtrack before them
    for v in &extra.videos {
        let grid = frame_grid(v.h, v.w);
        p.extend(audio_rows(origin, v.audio_t, &grid));
        for (f, at) in frame_times(v.t, origin).enumerate() {
            let kept = |j: usize| v.keep.as_ref().is_none_or(|k| k[f * grid.len() + j]);
            p.extend(grid.iter().enumerate().filter(|(j, _)| kept(*j)).map(|(_, [y, x])| [at, *y, *x]));
        }
        origin += v.span();
    }
    for &t in &extra.audios {
        p.extend(audio_rows(origin, t, &frame));
        origin += t as f64;
    }
    p.extend(audio_rows(cursor, sh.audio_t, &frame));
    for at in frame_times(sh.t, cursor) {
        p.extend(frame.iter().map(|[y, x]| [at, *y, *x]));
    }
    p
}

/// `--prune-refs`: which tokens of a reference video's latent `[24, t, h, w]` (h, w even) to keep. Every token of the
/// first latent frame stays; after that a token (its 24 x 2 x 2 values) is dropped while its mean absolute change from
/// the last kept copy of it is under `tau` times the latent's standard deviation, so still parts of the video are read
/// once. In frame order, as the tokens pack.
pub fn prune_mask(z: &[f32], t: usize, h: usize, w: usize, tau: f32) -> Vec<bool> {
    let rows = patchify(z, t, h, w);
    let n = (h / 2) * (w / 2);
    let mean = z.iter().map(|&v| v as f64).sum::<f64>() / z.len().max(1) as f64;
    let sd = (z.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / z.len().max(1) as f64).sqrt() as f32;
    let limit = tau * sd;
    let mut keep = vec![true; t * n];
    // the token's last kept row
    let mut last: Vec<usize> = (0..n).collect();
    for f in 1..t {
        for (j, at) in last.iter_mut().enumerate() {
            let i = f * n + j;
            let (a, b) = (&rows[i * PATCH..][..PATCH], &rows[*at * PATCH..][..PATCH]);
            let change = a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f32>() / PATCH as f32;
            if change < limit {
                keep[i] = false;
            } else {
                *at = i;
            }
        }
    }
    keep
}

/// Rows of a latent `[24, t, h, w]` (h, w even), as `patchify_video` makes them: `[t * h/2 * w/2, (c, 2, 2)]`.
fn patchify(v: &[f32], t: usize, h: usize, w: usize) -> Vec<f32> {
    let (th, tw) = (h / 2, w / 2);
    let mut rows = vec![0f32; t * th * tw * PATCH];
    for f in 0..t {
        for y in 0..th {
            for xx in 0..tw {
                let r = &mut rows[(((f * th) + y) * tw + xx) * PATCH..][..PATCH];
                for c in 0..VCH {
                    for p in 0..2 {
                        for q in 0..2 {
                            r[c * 4 + p * 2 + q] = v[((c * t + f) * h + y * 2 + p) * w + xx * 2 + q];
                        }
                    }
                }
            }
        }
    }
    rows
}

/// Rows of audio latents `[32, 2, t]`, each channel's in turn, times `scale`: `pack_audio`.
fn pack_audio(z: &[f32], t: usize, scale: f32) -> Vec<f32> {
    let mut rows = vec![0f32; 2 * t * ACH];
    for ch in 0..2 {
        for i in 0..t {
            for c in 0..ACH {
                rows[(ch * t + i) * ACH + c] = z[(c * 2 + ch) * t + i] * scale;
            }
        }
    }
    rows
}

/// How one prompt packs: per token of its text 1, or 0 for the vision tokens, which take the video modality (empty for
/// all text); and the embedded keyframe and reference rows of [`Dit::cond_rows`], with what they are.
#[derive(Clone, Copy, Default)]
pub struct Pack<'a> {
    pub tags: &'a [u8],
    pub cond: Option<(&'a DevBuf, &'a Extra)>,
    /// keep the DWD features of this evaluation: the last step's positive one, as ComfyUI-piFlow decodes it
    pub dwd: bool,
}

/// RoPE table [rows][48][(cos, sin)], in bf16 steps as ComfyUI's rotation table is. The time axis turns at `inv_t`,
/// height and width at `inv`.
pub fn rope_table(pos: &[[f64; 3]], inv_t: &[f32], inv: &[f32]) -> Vec<f32> {
    let mut t = Vec::with_capacity(pos.len() * ROPE_PAIRS * 2);
    for p in pos {
        for (axis, a) in p.iter().enumerate() {
            for f in if axis == 0 { inv_t } else { inv } {
                let ang = *a as f32 * *f;
                t.push(bf16::from_f32(ang.cos()).to_f32());
                t.push(bf16::from_f32(ang.sin()).to_f32());
            }
        }
    }
    t
}

fn row_bytes(st: &SafeTensors, name: &str) -> Result<Vec<u8>> {
    Ok(f32_bytes(&st.f32_vec(name, false)?))
}

/// True for HyperFlow H3 Flash in ComfyUI's single file, as `ComfyUI-HyperFlow-Flash` reads it: H3 conditioned on the
/// step's endpoint as well as its time.
pub fn is_hyperflow(has: impl Fn(&str) -> bool) -> bool {
    has("endpoint_time_embedder.proj_in.weight")
}

/// True if HyperFlow H3 Flash can sample with `sampler`. Its time embedding reads where each step ends, taken as the
/// schedule's next sigma (as HyperFlow's ComfyUI node takes it), so a sampler must evaluate only at the schedule's
/// sigmas and land on the next one: euler and res_multistep do; ancestral, SDE and midpoint samplers don't.
pub fn hyperflow_sampler_ok(sampler: &str) -> bool {
    matches!(sampler, "euler" | "res_multistep" | "res_multistep_cfg_pp")
}

/// What a HyperFlow H3 Flash file says of itself, if `path` is one: its `hyperflow` metadata
/// (`quantization.method`, `num_layers`, `dropped_blocks`, `variant` `fl2va` or `ref2va`).
pub fn hyperflow_config(path: &std::path::Path) -> Option<serde_json::Value> {
    hyperflow_comfy_config(&comfy_metadata(path)?)
}

/// True if `path` is a shard of HyperFlow's diffusers release, which isn't read here: its `config.json` is beside it.
pub fn is_hyperflow_diffusers(path: &std::path::Path) -> bool {
    let config = path.parent().map(|d| d.join("config.json"));
    let c = config.and_then(|c| std::fs::read(c).ok()).and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok());
    c.is_some_and(|c| c["_class_name"] == "HyperFlowH3FlashTransformer3DModel")
}

/// The refusal for [`is_hyperflow_diffusers`].
pub const HYPERFLOW_DIFFUSERS: &str = "HyperFlow H3 Flash's diffusers folders aren't read here; use ComfyUI's single file \
    from `fl2va_int8_convrot_comfyui/` or `ref2va_int8_convrot_comfyui/` in its repository";

/// The `__metadata__` of a safetensors file, read from its header alone.
fn comfy_metadata(path: &std::path::Path) -> Option<std::collections::HashMap<String, String>> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).ok()?;
    let mut n = [0u8; 8];
    f.read_exact(&mut n).ok()?;
    let n = u64::from_le_bytes(n);
    if n > 64 << 20 {
        return None;
    }
    let mut h = vec![0u8; n as usize];
    f.read_exact(&mut h).ok()?;
    let v: serde_json::Value = serde_json::from_slice(&h).ok()?;
    serde_json::from_value(v.get("__metadata__")?.clone()).ok()
}

/// ComfyUI-HyperFlow-Flash's `hyperflow` metadata, in the terms of HyperFlow's diffusers `config.json`.
fn hyperflow_comfy_config(meta: &std::collections::HashMap<String, String>) -> Option<serde_json::Value> {
    let m: serde_json::Value = serde_json::from_str(meta.get("hyperflow")?).ok()?;
    let blocks = m["blocks"].as_u64()?;
    let dropped = m["dropped_blocks"].as_array().cloned().unwrap_or_default();
    Some(serde_json::json!({
        "_class_name": "HyperFlowH3FlashTransformer3DModel",
        "layout": "comfyui",
        "format": m["format"],
        "variant": m["variant"],
        "quantization": { "method": m["weights"], "group": m["convrot_groupsize"] },
        "num_layers": blocks + dropped.len() as u64,
        "dropped_blocks": dropped,
    }))
}

/// The layout version of ComfyUI-HyperFlow-Flash's files that this reads.
const HYPERFLOW_COMFY_FORMAT: u64 = 1;

/// True if `quant` is ComfyUI's int8 ConvRot with 256-wide groups, which these kernels run.
fn is_convrot256(st: &SafeTensors, quant: &str) -> bool {
    let q = st.bytes(quant).ok().and_then(|b| serde_json::from_slice::<serde_json::Value>(b).ok());
    q.is_some_and(|q| q["format"] == "int8_tensorwise" && q["convrot"] == true && q["convrot_groupsize"] == 256)
}

/// How one linear of a block is stored.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Lin {
    /// ComfyUI's w6a8, decoded to int8 before its GEMM
    W6,
    /// HyperFlow's int8 ConvRot: W8A8 behind the same 256-wide Hadamard rotation
    Int8,
    /// HyperFlow's factorized `up(down(x))`, both bf16
    LowRank,
    /// tela's SVDQuant NVFP4: `fp4(x / smooth) . fp4(w) + (x . down') . up`, the rank-32 pair bf16, W4A4
    Nvfp4,
    /// ComfyUI H3-Image: packed NVFP4 weights with bf16 activations, no low-rank pair.
    ImageFp4,
}

/// Where each linear's low-rank pairs start among a block's six (q, k, v, o, up, d).
const RANK_SLOT: [usize; 4] = [0, 3, 4, 5];
/// The first output row of each of [`MODULES`] among a block's, and how many there are.
const INT8_ROW: [usize; 4] = [0, QKV, QKV + F, QKV + F + 2 * FFN];
const INT8_ROWS: usize = QKV + 2 * F + 2 * FFN;
/// Unless `--h3-compact` or `--no-h3-compact` decides, above this many tokens an evaluation without native FP4 shares its buffers and halves the MLP, to fit long clips.
const COMPACT_ROWS: usize = 16384;
/// Low-rank ranks are zero-padded to this, so every stride is 16-byte aligned.
const RANK_ALIGN: usize = 8;

#[derive(Clone, Copy, Debug)]
struct Unit {
    lins: [Lin; 4],
    /// padded rank of each low-rank pair, 0 for the others
    ranks: [usize; 6],
}

impl Unit {
    /// Columns of the widest low-rank middle: q, k and v's together, or one other pair's.
    fn mid_width(&self) -> usize {
        (self.ranks[0] + self.ranks[1] + self.ranks[2]).max(self.ranks[3]).max(self.ranks[4]).max(self.ranks[5])
    }
}

/// Linear `m` of a block as low-rank pairs, one per part (`<part>.down.weight`, `<part>.up.weight`).
fn low_rank_layout(st: &SafeTensors, l: &mut Layout, u: &mut Unit, m: usize, parts: &[String]) -> Result<()> {
    u.lins[m] = Lin::LowRank;
    // ranks padded with zeros to multiples of 8 for aligned GEMMs; q, k and v share one down GEMM
    let mut downs = Vec::new();
    for (j, x) in parts.iter().enumerate() {
        let slot = RANK_SLOT[m] + j;
        let (down, up) = (format!("{x}.down.weight"), format!("{x}.up.weight"));
        let (di, ui) = (st.info(&down)?, st.info(&up)?);
        if di.dtype != Dt::BF16 || ui.dtype != Dt::BF16 {
            bail!("{down}: low-rank pairs must be bf16");
        }
        let r = di.shape[0].next_multiple_of(RANK_ALIGN);
        u.ranks[slot] = r;
        downs.push((down, r, di.shape[1]));
        l.padded(st, &format!("up{slot}"), &[(up, ui.shape[0], r)])?;
    }
    l.padded(st, &format!("dn{}", RANK_SLOT[m]), &downs)
}

/// The parts of each linear when ComfyUI's HyperFlow file stores it low-rank: q, k and v stay apart there.
const HFC_LOW_RANK: [&[&str]; 4] = [&["attn.q_proj", "attn.k_proj", "attn.v_proj"], &["attn.out_proj"], &["mlp.fc1"], &["mlp.fc2"]];

/// A block of HyperFlow's ComfyUI file: each linear int8 ConvRot under ComfyUI's names (q, k and v joined, the SwiGLU
/// input already `[gate; value]`), or low-rank pairs.
/// A block of tela's NVFP4 file, after [`prepare`]: each linear's codes, block scales by tiles, global scale per row,
/// SmoothQuant scales, and its rank-32 pair with the smoothing folded into `down`.
fn nvfp4_block_layout(st: &SafeTensors, i: usize, replaced: [bool; 4]) -> Result<(Layout, Unit)> {
    let n = |x: &str| format!("blocks.{i}.{x}");
    let mut l = Layout::new();
    let mut u = Unit { lins: [Lin::Nvfp4; 4], ranks: [0; 6] };
    for (m, (key, module)) in MODULES.iter().enumerate() {
        let x = n(module);
        let slot = RANK_SLOT[m];
        u.ranks[slot] = st.info(&format!("{x}.lora_up"))?.shape[1];
        if replaced[m] {
            continue;
        }
        for (to, from) in [(format!("w_{key}"), "weight"), (format!("sf_{key}"), "weight_scale_tiles"), (format!("ws_{key}"), "weight_scale_rows"),
            (format!("sm_{key}"), "smooth_scale"), (format!("dn{slot}"), "lora_down_folded"), (format!("up{slot}"), "lora_up")]
        {
            l.raw(st, &to, &[format!("{x}.{from}")])?;
        }
    }
    l.bf16(st, "n1", &[n("norm1.weight")])?;
    l.bf16(st, "n2", &[n("norm2.weight")])?;
    l.f32(st, "qn", &n("attn.q_norm.weight"), 0.0)?;
    l.f32(st, "kn", &n("attn.k_norm.weight"), 0.0)?;
    Ok((l, u))
}

fn hfc_block_layout(st: &SafeTensors, i: usize) -> Result<(Layout, Unit)> {
    let n = |x: &str| format!("blocks.{i}.{x}");
    let mut l = Layout::new();
    let mut u = Unit { lins: [Lin::Int8; 4], ranks: [0; 6] };
    for (m, ((key, module), parts)) in MODULES.iter().zip(HFC_LOW_RANK).enumerate() {
        let w = n(&format!("{module}.weight"));
        if st.has(&w) {
            if st.info(&w)?.dtype != Dt::I8 || !is_convrot256(st, &n(&format!("{module}.comfy_quant"))) {
                bail!("{w}: HyperFlow H3 Flash's dense linears must be int8 ConvRot with 256-wide groups");
            }
            l.raw(st, &format!("w_{key}"), &[w])?;
            l.raw(st, &format!("c_{key}"), &[n(&format!("{module}.weight_scale"))])?;
        } else if parts.iter().all(|x| st.has(&n(&format!("{x}.down.weight")))) {
            low_rank_layout(st, &mut l, &mut u, m, &parts.iter().map(|x| n(x)).collect::<Vec<_>>())?;
        } else {
            bail!("{}: neither int8 ConvRot nor low-rank", n(module));
        }
    }
    l.bf16(st, "n1", &[n("norm1.weight")])?;
    l.bf16(st, "n2", &[n("norm2.weight")])?;
    l.f32(st, "qn", &n("attn.q_norm.weight"), 0.0)?;
    l.f32(st, "kn", &n("attn.k_norm.weight"), 0.0)?;
    Ok((l, u))
}

/// The small tensors of HyperFlow's ComfyUI file: H3's names, with float32 patch projections and heads.
fn hfc_globals_layout(st: &SafeTensors, blocks: usize) -> Result<Layout> {
    let mut g = Layout::new();
    for (key, name) in [("vid_w", "video_patch_proj.weight"), ("vid_b", "video_patch_proj.bias"), ("aud_w", "audio_patch_proj.weight"), ("aud_b", "audio_patch_proj.bias"),
        ("ao_w", "final_layer.audio_out.weight"), ("ao_b", "final_layer.audio_out.bias"), ("vo_w", "final_layer.video_out.weight"), ("vo_b", "final_layer.video_out.bias")]
    {
        if st.info(name)?.dtype != Dt::F32 {
            bail!("{name}: expected float32");
        }
        g.raw(st, key, &[name.to_string()])?;
    }
    g.bf16(st, "cond_w", &["condition_proj.weight".to_string()])?;
    g.bf16(st, "cond_b", &["condition_proj.bias".to_string()])?;
    g.bf16(st, "fn", &["final_layer.norm.weight".to_string()])?;
    g.f32(st, "rn", "token_refiner.final_norm.weight", 0.0)?;
    g.bytes("fa_w", row_bytes(st, "final_layer.adaln_proj.linear.weight")?);
    g.bytes("fa_b", row_bytes(st, "final_layer.adaln_proj.linear.bias")?);
    for i in 0..blocks {
        g.bytes(&format!("a{i}_w"), row_bytes(st, &format!("blocks.{i}.adaln_proj.linear.weight"))?);
        g.bytes(&format!("a{i}_b"), row_bytes(st, &format!("blocks.{i}.adaln_proj.linear.bias"))?);
    }
    Ok(g)
}

/// Diffusers' `Timesteps(256, flip_sin_to_cos=True)` then `TimestepEmbedding`, in float32 on the host.
struct TimeMlp {
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
}

const FREQ: usize = 256;

impl TimeMlp {
    /// `p`'s two linears, `proj_in` and `proj_out` in ComfyUI's `TimeEmbedder`.
    fn load(st: &SafeTensors, p: &str) -> Result<Self> {
        let v = |x: &str| st.f32_vec(&format!("{p}.{x}"), false);
        let m = TimeMlp { w1: v("proj_in.weight")?, b1: v("proj_in.bias")?, w2: v("proj_out.weight")?, b2: v("proj_out.bias")? };
        if m.w1.len() != m.b1.len() * FREQ || m.w2.len() != m.b2.len() * m.b1.len() {
            bail!("{p}: unexpected shapes");
        }
        Ok(m)
    }

    fn at(&self, t: f32) -> Vec<f32> {
        let half = FREQ / 2;
        let emb: Vec<f32> = (0..FREQ)
            .map(|j| {
                let f = (-(10000f32).ln() * (j % half) as f32 / half as f32).exp();
                if j < half { (t * f).cos() } else { (t * f).sin() }
            })
            .collect();
        let hid: Vec<f32> = self.b1.iter().enumerate().map(|(o, b)| silu(b + dot(&self.w1[o * FREQ..][..FREQ], &emb))).collect();
        let k = hid.len();
        self.b2.iter().enumerate().map(|(o, b)| b + dot(&self.w2[o * k..][..k], &hid)).collect()
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// HyperFlow's two-time conditioning: `temb(t, r) = emb_t(t) + gate * (emb_r(r) - emb_t(t))`.
struct Hyper {
    gate: f32,
    te: TimeMlp,
    ee: TimeMlp,
    /// by the bits of (t, r): a schedule repeats its pairs every run, and CFG asks twice per step
    cache: std::collections::HashMap<(u32, u32), Vec<f32>>,
}

impl Hyper {
    /// What the AdaLN projections read: `silu(temb)`, rounded to their bf16. ComfyUI's model also rounds `temb` to bf16
    /// before the SiLU.
    fn adaln_input(&mut self, t: f32, r: f32) -> Vec<f32> {
        let (te, ee, gate) = (&self.te, &self.ee, self.gate);
        let rnd = |v: f32| bf16::from_f32(v).to_f32();
        self.cache
            .entry((t.to_bits(), r.to_bits()))
            .or_insert_with(|| {
                let (a, b) = (te.at(t), ee.at(r));
                a.iter().zip(&b).map(|(a, b)| a + gate * (b - a)).map(|e| rnd(silu(rnd(e)))).collect()
            })
            .clone()
    }
}

/// One up projection of a low-rank pair: it reads `rank` middle columns from `col`, and writes rows `first..first + rows`
/// of `w` to `out`, `ldo` apart.
struct Up {
    col: usize,
    rank: usize,
    w: PM,
    first: usize,
    rows: usize,
    out: PM,
    ldo: usize,
    /// add to `out` rather than write it
    acc: bool,
}

/// `x · downᵀ` into `width` middle columns, then each up projection: diffusers' two bf16 linears.
#[allow(clippy::too_many_arguments)]
fn low_rank(x: PM, ldx: usize, k: usize, down: PM, width: usize, ups: &[Up], mid: PM, l: usize, st: &Stream) -> Result<()> {
    let wd = width as i64;
    k!(gpu_gemm(x, ldx as i64, down, k as i64, mid, wd, null(), l as i64, wd, k as i64, 1, DT_BF16, DT_BF16, 1.0, 0.0, s(st)))?;
    for u in ups {
        k!(gpu_gemm(off(mid, u.col * 2), wd, off(u.w, u.first * u.rank * 2), u.rank as i64, u.out, u.ldo as i64, null(), l as i64, u.rows as i64, u.rank as i64, 1, DT_BF16,
            DT_BF16, 1.0, if u.acc { 1.0 } else { 0.0 }, s(st)))?;
    }
    Ok(())
}

pub fn block_layout(st: &SafeTensors, i: usize) -> Result<Layout> {
    let n = |x: &str| format!("blocks.{i}.{x}");
    let mut l = Layout::new();
    for (key, m) in MODULES {
        l.raw(st, &format!("w_{key}"), &[n(&format!("{m}.weight"))])?;
        l.raw(st, &format!("r_{key}"), &[n(&format!("{m}.weight_s_rel"))])?;
        l.raw(st, &format!("c_{key}"), &[n(&format!("{m}.weight_s_channel"))])?;
    }
    l.bf16(st, "n1", &[n("norm1.weight")])?;
    l.bf16(st, "n2", &[n("norm2.weight")])?;
    l.f32(st, "qn", &n("attn.q_norm.weight"), 0.0)?;
    l.f32(st, "kn", &n("attn.k_norm.weight"), 0.0)?;
    Ok(l)
}

fn refiner_layout(st: &SafeTensors, i: usize) -> Result<Layout> {
    let n = |x: &str| format!("token_refiner.blocks.{i}.{x}");
    let mut l = Layout::new();
    for (key, m) in MODULES {
        l.raw(st, &format!("w_{key}"), &[n(&format!("{m}.weight"))])?;
        l.raw(st, &format!("s_{key}"), &[n(&format!("{m}.weight_scale"))])?;
    }
    l.f32(st, "n1", &n("norm1.weight"), 0.0)?;
    l.f32(st, "n2", &n("norm2.weight"), 0.0)?;
    l.f32(st, "qn", &n("attn.q_norm.weight"), 0.0)?;
    l.f32(st, "kn", &n("attn.k_norm.weight"), 0.0)?;
    Ok(l)
}

/// A MiniMax H3 video or image block, with either ConvRot int8 or ComfyUI's NVFP4 weights.
fn quant_block_layout(st: &SafeTensors, i: usize, image_fp4: bool) -> Result<Layout> {
    let n = |x: &str| format!("blocks.{i}.{x}");
    let mut l = Layout::new();
    for ((key, m), (rows, cols)) in MODULES.into_iter().zip([(QKV, F), (F, INNER), (2 * FFN, F), (F, FFN)]) {
        let w = n(&format!("{m}.weight"));
        let scale = n(&format!("{m}.weight_scale"));
        let (wi, si) = (st.info(&w)?, st.info(&scale)?);
        if image_fp4 {
            let quant: serde_json::Value = serde_json::from_slice(st.bytes(&n(&format!("{m}.comfy_quant")))?)?;
            let scale2 = n(&format!("{m}.weight_scale_2"));
            let global = st.info(&scale2)?;
            anyhow::ensure!(wi.dtype == Dt::U8 && wi.shape == [rows, cols / 2] && si.dtype == Dt::F8
                && si.shape == [rows, cols / 16] && global.dtype == Dt::F32 && global.numel() == 1
                && quant["format"] == "nvfp4" && !quant["convrot"].as_bool().unwrap_or(false),
                "{w}: expected {rows}x{cols} NVFP4 with tiled E4M3 scales and one f32 tensor scale");
            l.raw(st, &format!("w_{key}"), &[w])?;
            l.raw(st, &format!("s_{key}"), &[scale])?;
            l.raw(st, &format!("c_{key}"), &[scale2])?;
            continue;
        }
        if wi.dtype != Dt::I8 || wi.shape != [rows, cols] || si.dtype != Dt::F32 || si.numel() != rows
            || !is_convrot256(st, &n(&format!("{m}.comfy_quant"))) {
            bail!("{w}: expected {rows}x{cols} int8 ConvRot with groups of 256 and one float32 scale per row");
        }
        l.raw(st, &format!("w_{key}"), &[w])?;
        l.raw(st, &format!("c_{key}"), &[scale])?;
    }
    l.bf16(st, "n1", &[n("norm1.weight")])?;
    l.bf16(st, "n2", &[n("norm2.weight")])?;
    l.f32(st, "qn", &n("attn.q_norm.weight"), 0.0)?;
    l.f32(st, "kn", &n("attn.k_norm.weight"), 0.0)?;
    Ok(l)
}

/// The int8 ConvRot releases' token refiner is plain bf16, under ComfyUI's names.
fn bf16_refiner_layout(st: &SafeTensors, i: usize) -> Result<Layout> {
    let n = |x: &str| format!("token_refiner.blocks.{i}.{x}");
    let mut l = Layout::new();
    for (key, m) in MODULES {
        l.bf16(st, &format!("w_{key}"), &[n(&format!("{m}.weight"))])?;
    }
    l.f32(st, "n1", &n("norm1.weight"), 0.0)?;
    l.f32(st, "n2", &n("norm2.weight"), 0.0)?;
    l.f32(st, "qn", &n("attn.q_norm.weight"), 0.0)?;
    l.f32(st, "kn", &n("attn.k_norm.weight"), 0.0)?;
    Ok(l)
}

/// MiniMax-H3-Image's small tensors. Its video head is a PDD bank, kept on the host in [`Pdd`].
fn image_globals_layout(st: &SafeTensors, blocks: usize) -> Result<Layout> {
    let mut g = Layout::new();
    for (key, name) in [("vid_w", "video_patch_proj.weight"), ("vid_b", "video_patch_proj.bias")] {
        if st.info(name)?.dtype != Dt::F32 {
            bail!("{name}: expected float32");
        }
        g.raw(st, key, &[name.to_string()])?;
    }
    g.bf16(st, "cond_w", &["condition_proj.weight".to_string()])?;
    g.bf16(st, "cond_b", &["condition_proj.bias".to_string()])?;
    g.bf16(st, "fn", &["final_layer.norm.weight".to_string()])?;
    g.f32(st, "rn", "token_refiner.final_norm.weight", 0.0)?;
    g.bytes("fa_w", row_bytes(st, "final_layer.adaln_proj.linear.weight")?);
    g.bytes("fa_b", row_bytes(st, "final_layer.adaln_proj.linear.bias")?);
    for i in 0..blocks {
        g.bytes(&format!("a{i}_w"), row_bytes(st, &format!("blocks.{i}.adaln_proj.linear.weight"))?);
        g.bytes(&format!("a{i}_b"), row_bytes(st, &format!("blocks.{i}.adaln_proj.linear.bias"))?);
    }
    Ok(g)
}

/// The sigma grid MiniMax-H3-Image's PDD heads were distilled on, from 1 down to 0, from the file's metadata.
pub fn image_sigmas(st: &SafeTensors) -> Result<Vec<f64>> {
    let cfg: serde_json::Value = serde_json::from_str(st.metadata.get("config").context("MiniMax-H3-Image: no config in the file's metadata")?)?;
    let grid: Vec<f64> = cfg["transformer"]["pdd_sigmas"].as_array().context("MiniMax-H3-Image: no pdd_sigmas in its config")?.iter().filter_map(|v| v.as_f64()).collect();
    let steps = cfg["transformer"]["pdd_steps"].as_u64().unwrap_or(1) as usize;
    if grid.len() != steps + 1 || steps < 2 || grid.windows(2).any(|p| p[0] <= p[1]) || grid[0] != 1.0 || grid[steps] != 0.0 {
        bail!("MiniMax-H3-Image: {steps} PDD heads don't fit the grid {grid:?}");
    }
    Ok(grid)
}

/// A bank of PDD output heads, each distilled for one interval of `grid`. Row block 0 is a full head and the later
/// blocks are offsets from it; a step from `grid[start]` to `grid[stop]` takes the dt-weighted mean of the heads it
/// spans (`_pdd_head`).
struct Pdd {
    /// sigmas from 1 down to 0, one more than the heads
    grid: Vec<f64>,
    /// [heads][PATCH][F] and [heads][PATCH], float32
    w: Vec<f32>,
    b: Vec<f32>,
    /// the last combined head on the device, weight then bias, by its (start, stop)
    head: Option<((usize, usize), DevBuf)>,
}

impl Pdd {
    fn heads(&self) -> usize {
        self.grid.len() - 1
    }

    /// The grid intervals a step from `sigma` to `next` spans, as `MiniMaxH3FinalLayer.forward` finds them.
    fn span(&self, sigma: f32, next: f32) -> (usize, usize) {
        let n = self.heads();
        let near = |s: f32| (0..=n).min_by(|&a, &b| (self.grid[a] - s as f64).abs().total_cmp(&(self.grid[b] - s as f64).abs())).unwrap_or(0);
        let start = near(sigma).min(n - 1);
        (start, near(next).max(start + 1))
    }

    /// The head of the step over `start..stop`: [PATCH][F] weight then [PATCH] bias.
    fn combine(&self, (start, stop): (usize, usize)) -> Vec<f32> {
        let dt: Vec<f64> = (start..stop).map(|k| self.grid[k] - self.grid[k + 1]).collect();
        let sum: f64 = dt.iter().sum();
        let wts: Vec<f32> = dt.iter().map(|d| *d as f32 / sum as f32).collect();
        let (wn, bn) = (PATCH * F, PATCH);
        let mut out = Vec::with_capacity(wn + bn);
        out.extend_from_slice(&self.w[..wn]);
        out.extend_from_slice(&self.b[..bn]);
        for k in start.max(1)..stop {
            let c = wts[k - start];
            for (o, v) in out[..wn].iter_mut().zip(&self.w[k * wn..][..wn]) {
                *o += c * v;
            }
            for (o, v) in out[wn..].iter_mut().zip(&self.b[k * bn..][..bn]) {
                *o += c * v;
            }
        }
        out
    }
}

/// The small tensors of the w6a8 checkpoint, with those a LakonLab adapter replaces taken from `ad`. A replaced video
/// head is float32, like HyperFlow's; returns whether it is.
/// `float_base`: the checkpoint has a floating-point head (NVFP4 or int8 ConvRot).
fn globals_layout(st: &SafeTensors, blocks: usize, ad: Option<&SafeTensors>, float_base: bool) -> Result<(Layout, bool)> {
    let mut g = Layout::new();
    let from = |name: &str| ad.filter(|a| a.has(name));
    let float = float_base || from("final_layer.video_out.weight").is_some();
    let video: &[(&str, &str)] = if float {
        &[("vo_b", "final_layer.video_out.bias"), ("vo_w", "final_layer.video_out.weight")]
    } else {
        &[("vo_b", "final_layer.video_out.bias"), ("vo_w", "final_layer.video_out.weight"), ("vo_r", "final_layer.video_out.weight_s_rel"), ("vo_c", "final_layer.video_out.weight_s_channel")]
    };
    let heads = [("vid_w", "video_patch_proj.weight"), ("vid_b", "video_patch_proj.bias"), ("aud_w", "audio_patch_proj.weight"), ("aud_b", "audio_patch_proj.bias"),
        ("ao_w", "final_layer.audio_out.weight"), ("ao_b", "final_layer.audio_out.bias")];
    for &(key, name) in heads.iter().chain(video) {
        match from(name) {
            Some(a) => g.bytes(key, row_bytes(a, name)?),
            // Preserve the full precision of tela's f32 heads and biases. Layout::f32
            // rounds through bf16, which is only needed here for the ConvRot base.
            None if float_base && st.has("blocks.0.attn.qkv_proj.smooth_scale") => g.bytes(key, row_bytes(st, name)?),
            None if float_base => g.f32(st, key, name, 0.0)?,
            None => g.raw(st, key, &[name.to_string()])?,
        }
    }
    g.bf16(st, "cond_w", &["condition_proj.weight".to_string()])?;
    g.bf16(st, "cond_b", &["condition_proj.bias".to_string()])?;
    match from("final_layer.norm.weight") {
        Some(a) => g.bytes("fn", a.bf16_bytes("final_layer.norm.weight")?),
        None => g.bf16(st, "fn", &["final_layer.norm.weight".to_string()])?,
    }
    g.f32(st, "rn", "token_refiner.final_norm.weight", 0.0)?;
    let rows = |name: &str| match from(name) {
        Some(a) => row_bytes(a, name),
        None => row_bytes(st, name),
    };
    g.bytes("fa_w", rows("final_layer.adaln_proj.linear.weight")?);
    g.bytes("fa_b", rows("final_layer.adaln_proj.linear.bias")?);
    for i in 0..blocks {
        g.bytes(&format!("a{i}_w"), rows(&format!("blocks.{i}.adaln_proj.linear.weight"))?);
        g.bytes(&format!("a{i}_b"), rows(&format!("blocks.{i}.adaln_proj.linear.bias"))?);
    }
    Ok((g, float))
}

/// A pi-H3 DWD adapter's output norm before its pixel head: `linear(silu(t_emb))` to (scale, shift).
struct DwdNorm {
    w: Vec<f32>,
    b: Vec<f32>,
}

/// Every tensor of a LakonLab adapter must be one this engine applies: LoRA pairs and int8 ConvRot replacements of the
/// blocks' linears (through the LoRA path), the small tensors of [`globals_layout`], and the DWD head.
fn check_adapter(ad: &SafeTensors, blocks: usize) -> Result<()> {
    let block = |k: &str| k.strip_prefix("blocks.").and_then(|r| r.split_once('.')).filter(|(i, _)| i.parse::<usize>().is_ok_and(|i| i < blocks)).map(|(_, r)| r.to_string());
    let small = |k: &str| {
        block(k).is_some_and(|r| r == "adaln_proj.linear.weight" || r == "adaln_proj.linear.bias")
            || ["final_layer.adaln_proj.linear.weight", "final_layer.adaln_proj.linear.bias", "final_layer.norm.weight", "final_layer.video_out.weight",
                "final_layer.video_out.bias", "final_layer.audio_out.weight", "final_layer.audio_out.bias", "dwd_norm_out.linear.weight", "dwd_norm_out.linear.bias"]
                .contains(&k)
    };
    let linear = |k: &str| {
        block(k).is_some_and(|r| {
            let m = [".lora_A.weight", ".lora_B.weight", ".weight_scale", ".comfy_quant", ".weight"].iter().find_map(|s| r.strip_suffix(s));
            m.is_some_and(|m| MODULES.iter().any(|(_, name)| *name == m))
        })
    };
    let other: Vec<&String> = ad.tensors.keys().filter(|k| !k.starts_with("dwd_pixel_refiner.") && !small(k) && !linear(k)).collect();
    if let Some(k) = other.first() {
        bail!("this LakonLab adapter has {} tensors that MiniMax H3 doesn't take here, such as {k}", other.len());
    }
    Ok(())
}

pub fn n_blocks(st: &SafeTensors) -> usize {
    (0..).take_while(|i| st.has(&format!("blocks.{i}.attn.qkv_proj.weight"))).count()
}

mod sparse;
pub use sparse::{SparseAttn, SparseMethod, SparseSinks};

/// Spark-H3's ridge on the queries' second moment, its `rope_sol_key_ridge_epsilon`.
const SPARK_RIDGE: f32 = 1e-3;

/// Spark-H3's `power_of_two_child_budgets` at fanout 16: a node of `blocks` 64-row blocks splits into the largest
/// power of two up to 16 children, the budgets halved with the larger half first. csrc/spark_attn.cu's level kernel
/// splits the same way.
fn spark_child_budgets(blocks: usize) -> Vec<usize> {
    let mut count = 1;
    while count * 2 <= blocks.min(16) {
        count *= 2;
    }
    let mut b = vec![blocks];
    while b.len() < count {
        b = b.iter().flat_map(|&x| [x.div_ceil(2), x / 2]).collect();
    }
    b
}

/// The reblock tree's levels over `leaves` blocks: every level's nodes as (first block, blocks) pairs, and where each
/// level starts among them, as Spark-H3's `tree_frontiers` makes them. A tree of one block has no level.
fn spark_levels(leaves: usize) -> (Vec<i32>, Vec<i32>) {
    let (mut pairs, mut at) = (Vec::new(), vec![0i32]);
    let mut frontier = vec![(0usize, leaves)];
    while frontier.iter().any(|&(_, b)| b > 1) {
        for &(first, blocks) in &frontier {
            pairs.extend([first as i32, blocks as i32]);
        }
        at.push((pairs.len() / 2) as i32);
        frontier = frontier
            .iter()
            .flat_map(|&(first, blocks)| {
                let budgets = if blocks > 1 { spark_child_budgets(blocks) } else { vec![1] };
                let mut o = first;
                budgets.into_iter().map(move |b| {
                    o += b;
                    (o - b, b)
                })
            })
            .collect();
    }
    (pairs, at)
}

/// Skilling's 3-D Hilbert distance of a cell of a cube `bits` wide, as Spark-H3's `hilbert_distances_3d`.
fn hilbert_distance(c: [usize; 3], bits: u32) -> u64 {
    let mut v = c.map(|x| x as u64);
    let mut q = 1u64 << (bits - 1);
    while q > 1 {
        let mask = q - 1;
        for axis in 0..3 {
            if v[axis] & q != 0 {
                v[0] ^= mask;
            } else {
                let e = (v[0] ^ v[axis]) & mask;
                v[0] ^= e;
                v[axis] ^= e;
            }
        }
        q >>= 1;
    }
    v[1] ^= v[0];
    v[2] ^= v[1];
    let mut e = 0;
    q = 1 << (bits - 1);
    while q > 1 {
        if v[2] & q != 0 {
            e ^= q - 1;
        }
        q >>= 1;
    }
    let v = v.map(|x| x ^ e);
    let mut d = 0u64;
    for bit in (0..bits).rev() {
        for x in v {
            d = (d << 1) | ((x >> bit) & 1);
        }
    }
    d
}

/// Spark-H3's `hilbert_midpoint_sample_indices`: `count` of the video's rows (frames, then height, then width), evenly
/// spaced along its 3-D Hilbert order.
fn hilbert_midpoints((frames, height, width): (usize, usize, usize), count: usize) -> Vec<i32> {
    let n = frames * height * width;
    let bits = (usize::BITS - (frames.max(height).max(width) - 1).leading_zeros()).max(1);
    let mut order: Vec<(u64, usize)> =
        (0..n).map(|i| (hilbert_distance([i / (height * width), i / width % height, i % width], bits), i)).collect();
    order.sort_unstable();
    let count = count.clamp(1, n);
    (0..count).map(|c| order[((((c as f64 + 0.5) * n as f64) / count as f64).floor() as usize).min(n - 1)].1 as i32).collect()
}

/// The heads one Sol³ call routes at a time: as many as keep its scratch near 512 MB.
fn sol3_heads(l: usize, int8: bool) -> usize {
    let per = unsafe { crate::ffi::gpu_sol3_workspace(l as i32, 1, 1, int8 as i32) }.max(1) as usize;
    ((512usize << 20) / per).clamp(1, H)
}

/// Sol³'s workspace bytes for `l` tokens.
fn sol3_bytes(l: usize, int8: bool) -> i64 {
    unsafe { crate::ffi::gpu_sol3_workspace(l as i32, H as i32, sol3_heads(l, int8) as i32, int8 as i32) }
}

impl SparseAttn {
    /// Key blocks `_topk_count` keeps besides the sinks, as comfy-kitchen counts them.
    fn topk_count(ratio: f64, n: usize) -> usize {
        if n <= 1 {
            return 0;
        }
        let k = (ratio * n as f64).round_ties_even() as i64;
        k.max(1).min(n as i64 - 1) as usize
    }

    /// Workspace bytes for a sequence of `l` tokens, Sol³'s exact rows in int8 when `int8`.
    fn bytes(&self, l: usize, int8: bool) -> usize {
        if let SparseMethod::Sol3 { .. } = self.method {
            return sol3_bytes(l, int8).max(0) as usize;
        }
        if let SparseMethod::Spark { .. } = self.method {
            // the Sol workspace, which the reblock's scratch fits in, the attention's own buffers and the order
            let ws = unsafe { crate::ffi::gpu_sol_attn_workspace(l as i32, H as i32, 0) }.max(0) as usize;
            return ws + unsafe { crate::ffi::gpu_spark_aux_bytes(l as i32, H as i32) }.max(0) as usize + H * l * 4;
        }
        let ws = unsafe { crate::ffi::gpu_sol_attn_workspace(l as i32, H as i32, self.extra_tokens as i32) }.max(0) as usize;
        ws + match self.method {
            SparseMethod::TopK { .. } => (unsafe { crate::ffi::gpu_sol_topk_workspace(l as i32, H as i32) }) as usize + H * l.div_ceil(64) * 4,
            _ => 0,
        }
    }

    /// Whether keyframes and reference pictures can run with it: Sol³ keeps them in its protected prefix, Spark in the
    /// exact rows before the video, as its "target-video" scope does.
    pub fn takes_conditions(&self) -> bool {
        matches!(self.method, SparseMethod::Sol3 { .. } | SparseMethod::Spark { .. })
    }

    /// Sol³'s `dense_steps` as the window over this schedule. MagoNodes' patch runs sparse once the timestep is at or
    /// below `sigmas[dense_steps]`, and never when `dense_steps` reaches the last step.
    /// Spark's `warmup` is the share of the schedule's steps that stays dense, rounded up, as its node counts it.
    pub fn for_schedule(mut self, sigmas: &[f32]) -> Self {
        let dense = match self.method {
            SparseMethod::Sol3 { dense_steps, .. } => Some(dense_steps),
            SparseMethod::Spark { warmup, .. } => Some((sigmas.len().saturating_sub(1) as f64 * warmup).ceil() as usize),
            _ => None,
        };
        if let Some(dense_steps) = dense {
            self.sigma_start = if dense_steps == 0 {
                f32::INFINITY
            } else if dense_steps + 1 < sigmas.len() {
                sigmas[dense_steps]
            } else {
                f32::NEG_INFINITY
            };
            self.sigma_end = f32::NEG_INFINITY;
        }
        self
    }

    /// Whether block `pos` of the model (by position), checkpoint block `id`, runs dense.
    fn dense_block(&self, pos: usize, id: usize) -> bool {
        match self.method {
            SparseMethod::Sol3 { dense_first_blocks, .. } => pos < dense_first_blocks,
            _ => self.dense_blocks.contains(&id),
        }
    }
}

// One tile of decoded image weights. Scales cover complete groups of 128 output columns.
const IMAGE_FP4_TILE: usize = 64 << 20;

fn image_fp4_linear(x: PM, w: PM, scales: PM, scale2: PM, out: PM, scratch: &DevBuf, rows: usize,
    n: usize, k: usize, st: &Stream) -> Result<()> {
    let cols = scratch.size() / (2 * k) / 128 * 128;
    anyhow::ensure!(cols > 0 && n % 128 == 0 && k % 64 == 0, "H3-Image NVFP4 tile for {n} by {k}");
    for c in (0..n).step_by(cols) {
        let width = (n - c).min(cols);
        k!(gpu_h3_image_gemm(x, off(w, c * (k / 2)), off(scales, c * (k / 16)), scale2, off(out, c * 2), scratch.ptr(),
            rows as i32, width as i32, k as i32, n as i32, s(st)))?;
    }
    Ok(())
}

pub fn step_activation_bytes(l: usize) -> usize {
    l * (F * 2 + INNER * 2 + 2 * FFN * 2 + FFN + 1024) + 4 * 28672 * F / 3 + (128 << 20)
}

/// A sparse call's buffers: the Sol-Attn workspace, top-k's thresholds and their scratch, and Spark's.
struct SparseWork {
    ws: DevBuf,
    thr: Option<DevBuf>,
    scratch: Option<DevBuf>,
    spark: Option<SparkWork>,
}

/// Spark's attention buffers, and with the reblock, each head's order of the video's rows and how many heads it orders
/// at a time in the workspace.
struct SparkWork {
    aux: DevBuf,
    perm: Option<DevBuf>,
    heads: usize,
}

/// What Spark's reblock needs of a video grid: its Hilbert samples and its tree's levels.
struct SparkPlan {
    grid: (usize, usize, usize),
    samples: DevBuf,
    n: usize,
    levels: DevBuf,
    level_at: Vec<i32>,
}

pub struct Dit {
    globals: DevBuf,
    gl: Layout,
    pub blocks: WeightSet,
    /// how each block's linears are stored
    units: Vec<Unit>,
    refiner: WeightSet,
    table: Vec<f32>,
    inv_freq: Vec<f32>,
    /// width of what the AdaLN projections read: the curve basis, or HyperFlow's time embedding
    tdim: usize,
    hyper: Option<Hyper>,
    /// columns of the low-rank middle buffer
    mid_width: usize,
    pub int8_attn: bool,
    pub attn_variant: i32,
    /// block-sparse self-attention, when set
    pub sparse: Option<SparseAttn>,
    /// sequence lengths whose sparse or dense choice was logged
    sparse_logged: Vec<(usize, bool)>,
    /// Spark's reblock plan for the last video grid
    spark_plan: Option<SparkPlan>,
    /// each block's index in the checkpoint
    block_ids: Vec<usize>,
    /// video, audio
    pub shifts: (f32, f32),
    /// MiniMax-H3-Image's PDD head bank: set for the image model, which has no audio stream
    pdd: Option<Pdd>,
    /// the token refiner is plain bf16
    dense_refiner: bool,
    /// the video head is float32: HyperFlow's, or a LakonLab adapter's
    float_video_head: bool,
    /// a pi-H3 DWD adapter's output norm, and the features its last step kept for the pixel head
    dwd: Option<DwdNorm>,
    dwd_features: Option<(DevBuf, (usize, usize, usize))>,
    /// `--ref-kv-refresh`: the conditioning rows' keys and values are computed every this many evaluations of a prompt
    /// side and reused in between; 0 or 1 computes them every time
    ref_kv_refresh: usize,
    /// `--h3-compact`; None shares the buffers above [`COMPACT_ROWS`] tokens
    compact: Option<bool>,
    /// each side's cache, by its conditioning rows' buffer
    ref_kv: Vec<(usize, RefKv)>,
    /// tela's SVDQuant NVFP4 release: every block linear is [`Lin::Nvfp4`]
    nvfp4: bool,
    /// Decode the packed operands in tiles on devices without native FP4.
    tiled_fp4: bool,
    /// LoRAs on the NVFP4 linears, run beside them as tela's `:branch` runs them: per block, per linear
    branches: Vec<[Option<Branch>; 4]>,
    /// a LakonLab adapter's int8 ConvRot replacements of NVFP4 linears, run in their place: per block, per linear
    replaced: Vec<[Option<Replaced>; 4]>,
    /// the int8 row scales of the NVFP4 linears with their pairs, as gpu_h3_fp4_int8 finds them: [`INT8_ROWS`] a block, and
    /// which linears have theirs. Dropped with the branches they were found for
    int8_scales: Option<(DevBuf, Vec<[bool; 4]>)>,
    pub prof: crate::prof::Prof,
}

/// An NVFP4 linear's int8 ConvRot replacement: the weight `[n, k]` in page-locked memory, copied up as it runs, and its
/// row scales on the device.
struct Replaced {
    w: crate::cuda::PinnedBuf,
    scale: DevBuf,
}

/// On NVFP4 the w6 decoder's scratch is unused. Give it to fc1 and share a smaller slot
/// between the other replacements. Each slot's next copy can run during the other one's GEMM.
struct ReplacementSlot<'a> {
    dst: &'a DevBuf,
    pending: Vec<&'a PinnedBuf>,
    ready: Event,
    free: Event,
}

impl<'a> ReplacementSlot<'a> {
    fn new(dst: &'a DevBuf) -> Result<Self> {
        Ok(Self { dst, pending: Vec::new(), ready: Event::new()?, free: Event::new()? })
    }

    fn prefetch(&self, compute: &Stream, copy: &Stream) -> Result<()> {
        if let Some(w) = self.pending.last() {
            anyhow::ensure!(w.size() <= self.dst.size(), "H3 replacement exceeds its staging slot");
            // First use waits for cudaMallocAsync. Later uses wait for the previous GEMM.
            self.free.record(compute)?;
            copy.wait(&self.free)?;
            self.dst.upload_pinned(0, w, 0, w.size(), copy)?;
            self.ready.record(copy)?;
        }
        Ok(())
    }
}

struct ReplacementCopies<'a> {
    slots: [ReplacementSlot<'a>; 2],
    copy: Stream,
}

impl<'a> ReplacementCopies<'a> {
    fn new(blocks: &'a [[Option<Replaced>; 4]], large: &'a DevBuf, small: &'a DevBuf, st: &Stream) -> Result<Self> {
        let mut copies = Self { slots: [ReplacementSlot::new(large)?, ReplacementSlot::new(small)?], copy: Stream::new()? };
        // Pop in block and projection order, including adapters that skip some linears.
        for block in blocks.iter().rev() {
            for (m, r) in block.iter().enumerate().rev() {
                if let Some(r) = r {
                    copies.slots[usize::from(m != 2)].pending.push(&r.w);
                }
            }
        }
        for slot in &copies.slots {
            slot.prefetch(st, &copies.copy)?;
        }
        Ok(copies)
    }

    fn use_weight(&mut self, m: usize, w: &PinnedBuf, st: &Stream, gemm: impl FnOnce(crate::ffi::P) -> Result<()>) -> Result<()> {
        let slot = &mut self.slots[usize::from(m != 2)];
        anyhow::ensure!(slot.pending.last().is_some_and(|next| std::ptr::eq(*next, w)), "H3 replacement out of order");
        st.wait(&slot.ready)?;
        gemm(slot.dst.ptr())?;
        slot.pending.pop();
        slot.prefetch(st, &self.copy)
    }
}

impl Drop for ReplacementCopies<'_> {
    fn drop(&mut self) {
        // Normally every copy has a matching wait on the compute stream, which also frees
        // the scratch. An early return can leave a prefetched weight with no consumer.
        if self.slots.iter().any(|slot| !slot.pending.is_empty()) {
            let _ = self.copy.sync();
        }
    }
}

/// The LoRAs on one NVFP4 linear, `x . downᵀ . upᵀ` added to its output: every LoRA's pair side by side, `rank` columns
/// in all, each one's strength and alpha folded into its columns of `up`.
struct Branch {
    down: DevBuf,
    up: DevBuf,
    rank: usize,
}

/// One prompt side's conditioning rows' keys and values after RoPE, block after block: `[blocks][rows][k | v]` bf16 in
/// page-locked memory.
struct RefKv {
    buf: crate::cuda::PinnedBuf,
    rows: usize,
    evals: usize,
}

/// Bytes of one row's keys and values in one block.
const KV_ROW: usize = 2 * INNER * 2;

impl Dit {
    /// Reads the small tensors. The blocks take no VRAM until [`Self::reserve`], and are read from the
    /// file as they are used.
    pub fn load(st: &Arc<SafeTensors>, threads: usize, s0: &Stream) -> Result<Self> {
        let (gl, layouts, units, ref_layouts, table, inv_freq, tdim, hyper, block_ids);
        let (mut pdd, mut dense_refiner) = (None, false);
        let int8_video = is_h3(|k| st.has(k)) && st.has("blocks.0.attn.qkv_proj.comfy_quant")
            && !st.has("blocks.0.attn.qkv_proj.weight_s_rel") && !st.has("blocks.0.attn.qkv_proj.smooth_scale");
        if is_hyperflow(|k| st.has(k)) {
            dense_refiner = true;
            let cfg = hyperflow_comfy_config(&st.metadata).context("HyperFlow H3 Flash: no `hyperflow` metadata in the file")?;
            if cfg["format"].as_u64().is_none_or(|f| f > HYPERFLOW_COMFY_FORMAT) {
                bail!("HyperFlow H3 Flash: layout {} of ComfyUI-HyperFlow-Flash's files; this reads up to {HYPERFLOW_COMFY_FORMAT}", cfg["format"]);
            }
            let q = &cfg["quantization"];
            if q["method"] != "int8_convrot" || q["group"] != 256 {
                bail!("HyperFlow H3 Flash: only the int8 ConvRot release (group 256) runs here, not {q}");
            }
            // dropped blocks are left out and the rest renumbered, as ComfyUI counts them
            let n = (0..).take_while(|i| st.has(&format!("blocks.{i}.norm1.weight"))).count();
            let blocks = cfg["num_layers"].as_u64().unwrap_or(0) as usize - cfg["dropped_blocks"].as_array().map_or(0, |a| a.len());
            if n != blocks {
                bail!("HyperFlow H3 Flash: {n} blocks in the file, {blocks} in its metadata");
            }
            let gate = *st.f32_vec("hyperflow_gate", false)?.first().context("HyperFlow H3 Flash: an empty hyperflow_gate")?;
            let (te, ee) = (TimeMlp::load(st, "time_embedder")?, TimeMlp::load(st, "endpoint_time_embedder")?);
            tdim = te.b2.len();
            if ee.b2.len() != tdim {
                bail!("HyperFlow H3 Flash: the two time embedders differ in width");
            }
            hyper = Some(Hyper { gate, te, ee, cache: Default::default() });
            gl = hfc_globals_layout(st, n)?;
            block_ids = (0..n).collect();
            (layouts, units) = (0..n).map(|i| hfc_block_layout(st, i)).collect::<Result<Vec<_>>>()?.into_iter().unzip();
            ref_layouts = (0..REFINER).map(|i| bf16_refiner_layout(st, i)).collect::<Result<Vec<_>>>()?;
            table = Vec::new();
            inv_freq = st.f32_vec("rope.inv_freq", false)?;
        } else if st.has("blocks.0.attn.qkv_proj.smooth_scale") {
            let n = n_blocks(st);
            block_ids = (0..n).collect();
            // The NVFP4 release can store the patch projections and heads in bf16.
            // Pack them as f32 just as when installing or removing an adapter.
            gl = globals_layout(st, n, None, true)?.0;
            (layouts, units) = (0..n).map(|i| nvfp4_block_layout(st, i, [false; 4])).collect::<Result<Vec<_>>>()?.into_iter().unzip();
            ref_layouts = (0..REFINER).map(|i| bf16_refiner_layout(st, i)).collect::<Result<Vec<_>>>()?;
            dense_refiner = true;
            table = st.f32_vec("adaln_t_table", false)?;
            inv_freq = st.f32_vec("rope.inv_freq", false)?;
            tdim = 8;
            hyper = None;
        } else if is_h3_image(|k| st.has(k)) || int8_video {
            dense_refiner = true;
            let n = n_blocks(st);
            block_ids = (0..n).collect();
            if is_h3_image(|k| st.has(k)) {
                let grid = image_sigmas(st)?;
                let steps = grid.len() - 1;
                let (w, b) = (st.f32_vec("final_layer.video_out.weight", false)?, st.f32_vec("final_layer.video_out.bias", false)?);
                if w.len() != steps * PATCH * F || b.len() != steps * PATCH {
                    bail!("MiniMax-H3-Image: {steps} PDD heads don't fit the head's {} values", w.len());
                }
                pdd = Some(Pdd { grid, w, b, head: None });
                gl = image_globals_layout(st, n)?;
            } else {
                gl = globals_layout(st, n, None, true)?.0;
            }
            let image_fp4 = pdd.is_some() && st.info("blocks.0.attn.qkv_proj.weight")?.dtype == Dt::U8;
            layouts = (0..n).map(|i| quant_block_layout(st, i, image_fp4)).collect::<Result<Vec<_>>>()?;
            let lin = if image_fp4 { Lin::ImageFp4 } else { Lin::Int8 };
            units = vec![Unit { lins: [lin; 4], ranks: [0; 6] }; n];
            ref_layouts = (0..REFINER).map(|i| bf16_refiner_layout(st, i)).collect::<Result<Vec<_>>>()?;
            table = st.f32_vec("adaln_t_table", false)?;
            inv_freq = st.f32_vec("rope.inv_freq", false)?;
            tdim = 8;
            hyper = None;
        } else {
            let n = n_blocks(st);
            block_ids = (0..n).collect();
            gl = globals_layout(st, n, None, false)?.0;
            layouts = (0..n).map(|i| block_layout(st, i)).collect::<Result<Vec<_>>>()?;
            units = vec![Unit { lins: [Lin::W6; 4], ranks: [0; 6] }; n];
            ref_layouts = (0..REFINER).map(|i| refiner_layout(st, i)).collect::<Result<Vec<_>>>()?;
            table = st.f32_vec("adaln_t_table", false)?;
            inv_freq = st.f32_vec("rope.inv_freq", false)?;
            tdim = 8;
            hyper = None;
        }
        let mut host = vec![0u8; gl.size];
        gl.pack(st, &mut host)?;
        let globals = DevBuf::alloc(gl.size)?;
        globals.upload(0, &host, s0)?;
        s0.sync()?;
        let mid_width = units.iter().map(Unit::mid_width).max().unwrap_or(0);
        let nvfp4 = units.iter().any(|u| u.lins.contains(&Lin::Nvfp4));
        let tiled_fp4 = nvfp4 && unsafe { crate::ffi::gpu_fp4_gemm_supported() } != 1;
        if tiled_fp4 {
            eprintln!("MiniMax H3 NVFP4: no native FP4 on this GPU, so its linears run in tiled fp16 (pi-H3's in int8 on Turing with fp16 shortcuts)");
        }
        let float_video_head = hyper.is_some() || nvfp4 || int8_video;
        let mut blocks = WeightSet::lazy("h3 blocks", st.clone(), layouts, Plan { resident: 0, slots: 0 }, threads)?;
        if pdd.is_some() || tiled_fp4 {
            blocks.keep_staged_blocks();
        }
        let mut refiner = WeightSet::lazy("h3 refiner", st.clone(), ref_layouts, Plan { resident: 0, slots: 0 }, threads)?;
        refiner.once_per_prompt();
        if (pdd.is_some() || tiled_fp4) && crate::cuda::pinned_remaining().is_some() {
            refiner.leave_ram_for(blocks.layouts.iter().map(|l| l.size).sum());
        }
        Ok(Dit { globals, gl, blocks, units, refiner, table, inv_freq, tdim, hyper, mid_width, int8_attn: true, attn_variant: 0,
            sparse: None, sparse_logged: Vec::new(), spark_plan: None, block_ids, shifts: (SHIFT_VIDEO as f32, SHIFT_AUDIO as f32), float_video_head, pdd, dense_refiner,
            dwd: None, dwd_features: None, ref_kv_refresh: 0, compact: None, ref_kv: Vec::new(), nvfp4, tiled_fp4, branches: Vec::new(), replaced: Vec::new(), int8_scales: None, prof: crate::prof::Prof::new() })
    }

    /// Apply a LakonLab adapter's small tensors (`ad`) over the w6a8 checkpoint `st`, or take them back out (`None`). Its
    /// LoRA pairs and replaced linears go through the LoRA path.
    pub fn set_adapter(&mut self, st: &SafeTensors, ad: Option<&SafeTensors>, s0: &Stream) -> Result<()> {
        if self.hyper.is_some() || self.pdd.is_some() {
            bail!("LakonLab adapters on HyperFlow H3 Flash or MiniMax-H3-Image (pi-H3's are for MiniMax H3)");
        }
        let n = self.blocks.len();
        if let Some(a) = ad {
            check_adapter(a, n)?;
        }
        let (gl, float) = globals_layout(st, n, ad, self.dense_refiner)?;
        let mut host = vec![0u8; gl.size];
        gl.pack(st, &mut host)?;
        let globals = DevBuf::alloc(gl.size)?;
        globals.upload(0, &host, s0)?;
        s0.sync()?;
        (self.globals, self.gl, self.float_video_head) = (globals, gl, float);
        self.dwd = match ad.filter(|a| a.has("dwd_norm_out.linear.weight")) {
            Some(a) => {
                let (w, b) = (a.f32_vec("dwd_norm_out.linear.weight", false)?, a.f32_vec("dwd_norm_out.linear.bias", false)?);
                if w.len() != 2 * F * self.tdim || b.len() != 2 * F {
                    bail!("a DWD output norm of {} values, not MiniMax H3's", w.len());
                }
                // the head runs only after sampling: refuse one it can't run now, not after the whole clip
                crate::h3dwd::check(a, F)?;
                Some(DwdNorm { w, b })
            }
            None => {
                if ad.is_some_and(|a| a.tensors.keys().any(|k| k.starts_with("dwd_pixel_refiner."))) {
                    bail!("a DWD pixel head without its output norm (dwd_norm_out), so it has no features to decode");
                }
                None
            }
        };
        self.dwd_features = None;
        Ok(())
    }

    /// A pi-H3 DWD adapter is applied: the last step's positive evaluation keeps features for its pixel head.
    pub fn has_dwd(&self) -> bool {
        self.dwd.is_some()
    }

    /// The DWD features the last [`Pack::dwd`] evaluation kept, bf16 `[t * th * tw, 5376]`, with its token grid.
    pub fn take_dwd_features(&mut self) -> Option<(DevBuf, (usize, usize, usize))> {
        self.dwd_features.take()
    }

    /// MiniMax-H3-Image, which samples one image without audio.
    pub fn is_image(&self) -> bool {
        self.pdd.is_some()
    }

    /// The sigmas MiniMax-H3-Image's heads were distilled on, from 1 down to 0.
    pub fn pdd_sigmas(&self) -> Option<Vec<f32>> {
        self.pdd.as_ref().map(|p| p.grid.iter().map(|g| *g as f32).collect())
    }

    /// The PDD head of a step from `sigma` to `next` on the device: [PATCH][F] weight then [PATCH] bias.
    fn pdd_head(&mut self, sigma: f32, next: f32, st: &Stream) -> Result<Option<PM>> {
        let Some(p) = &mut self.pdd else { return Ok(None) };
        let span = p.span(sigma, next);
        if p.head.as_ref().is_none_or(|(s, _)| *s != span) {
            let v = p.combine(span);
            let d = DevBuf::alloc(v.len() * 4)?;
            d.upload(0, &f32_bytes(&v), st)?;
            p.head = Some((span, d));
        }
        Ok(p.head.as_ref().map(|(_, d)| d.ptr()))
    }

    /// HyperFlow H3 Flash, which reads the step's endpoint.
    pub fn is_hyperflow(&self) -> bool {
        self.hyper.is_some()
    }

    fn image_fp4(&self) -> bool {
        self.units.first().is_some_and(|u| u.lins[0] == Lin::ImageFp4)
    }

    fn decode_bytes(&self) -> usize {
        if self.image_fp4() { IMAGE_FP4_TILE } else if self.is_image() { 0 } else { 2 * FFN * F }
    }

    /// Rough activation footprint of one evaluation (bytes) for `l` tokens.
    pub fn step_activation_bytes(&self, l: usize) -> usize {
        step_activation_bytes(l) - 2 * FFN * F + self.decode_bytes()
            + if self.image_fp4() { l * (FFN - INNER) * 2 } else { 0 }
            + self.attn_workspace(l).saturating_sub(l * FFN)
            + if self.hyper.is_some() || self.nvfp4 { l * (FFN - INNER + self.mid_width.max(self.branch_rank())) * 2 } else { 0 }
            + if self.nvfp4 { FFN / 16 * l.next_multiple_of(128) } else { 0 }
            + self.sparse.as_ref().filter(|sp| l >= sp.min_tokens).map_or(0, |sp| sp.bytes(l, self.int8_attn))
    }

    /// Give the blocks `budget` bytes of VRAM (what they hold now counts).
    pub fn reserve(&mut self, budget: usize, slots: usize) -> Result<()> {
        let p = plan(&self.blocks.layouts, budget, slots);
        self.blocks.replan(p)
    }

    pub fn blocks_vram(&self) -> usize {
        self.blocks.vram_bytes()
    }

    /// Take the blocks out of VRAM, for the decoders. Bakes survive; the next pass reads them back.
    pub fn park(&mut self) -> Result<()> {
        self.blocks.replan(Plan { resident: 0, slots: 0 })
    }

    fn g(&self, key: &str) -> PM {
        self.globals.at(self.gl.off(key))
    }

    /// Everywhere this model keeps LoRA-patchable weights.
    pub fn stores(&mut self) -> Vec<Store<'_>> {
        vec![Store::Set(&mut self.blocks), Store::Set(&mut self.refiner)]
    }

    /// `condition_proj` and the token refiner depend on the prompt alone, so they run once per prompt.
    pub fn encode_context(&mut self, cond: &DevBuf, len: usize, st: &Stream) -> Result<DevBuf> {
        self.refiner.replan(Plan { resident: 0, slots: 1 })?;
        let (l, m, fi) = (len, len as i32, F as i64);
        let c16 = DevBuf::alloc_async(l * TXT * 2, st)?;
        k!(gpu_f32_to_bf16(cond.ptr(), c16.ptr(), (l * TXT) as i64, s(st)))?;
        let x = DevBuf::alloc_async(l * F * 2, st)?;
        k!(gpu_gemm(c16.ptr(), TXT as i64, self.g("cond_w"), TXT as i64, x.ptr(), fi, self.g("cond_b"), l as i64, fi, TXT as i64, 1, DT_BF16, DT_BF16, 1.0, 0.0, s(st)))?;
        let a8 = DevBuf::alloc_async(l * FFN, st)?;
        let asc = DevBuf::alloc_async(l * 4, st)?;
        let qkv = DevBuf::alloc_async(l * QKV * 2, st)?;
        let attn = DevBuf::alloc_async(l * INNER * 2, st)?;
        let y = DevBuf::alloc_async(l * F * 2, st)?;
        let hid = DevBuf::alloc_async(l * 2 * FFN * 2, st)?;
        let (xp, q) = (x.ptr(), qkv.ptr());
        let dense = self.dense_refiner;
        let (h16, h16b) = if dense { (Some(DevBuf::alloc_async(l * F * 2, st)?), Some(DevBuf::alloc_async(l * FFN * 2, st)?)) } else { (None, None) };
        for b in 0..REFINER {
            let base = self.refiner.acquire(b, st)?;
            let lay = self.refiner.layouts[b].clone();
            let wp = |key: &str| off(base, lay.off(key));
            if let (Some(h), Some(hb)) = (&h16, &h16b) {
                let gemm = |a: PM, k: usize, w: &str, out: PM, n: usize| -> Result<()> {
                    k!(gpu_gemm(a, k as i64, wp(w), k as i64, out, n as i64, null(), l as i64, n as i64, k as i64, 1, DT_BF16, DT_BF16, 1.0, 0.0, s(st)))
                };
                k!(gpu_prologue_rows(DT_BF16, PRO_RMS, xp, fi, null(), 0, 0, wp("n1"), EPS, null(), null(), h.ptr(), fi, m, F as i32, s(st)))?;
                gemm(h.ptr(), F, "w_qkv", q, QKV)?;
                k!(gpu_qk_norm_rope(DT_BF16, HD as i32, q, QKV as i64, 0, INNER as i32, H as i32, H as i32, wp("qn"), wp("kn"), EPS, null(), 0, m, s(st)))?;
                k!(gpu_attn_small(DT_BF16, q, QKV as i64, off(q, INNER * 2), off(q, 2 * INNER * 2), QKV as i64, H as i32, H as i32, HD as i32, m, m, attn.ptr(), INNER as i64,
                    1.0 / (HD as f32).sqrt(), 0, s(st)))?;
                gemm(attn.ptr(), INNER, "w_o", y.ptr(), F)?;
                k!(gpu_add_gated_bf16(xp, fi, y.ptr(), fi, null(), m, F as i32, s(st)))?;
                k!(gpu_prologue_rows(DT_BF16, PRO_RMS, xp, fi, null(), 0, 0, wp("n2"), EPS, null(), null(), h.ptr(), fi, m, F as i32, s(st)))?;
                gemm(h.ptr(), F, "w_up", hid.ptr(), 2 * FFN)?;
                k!(gpu_prologue_rows(DT_BF16, PRO_SWIGLU, hid.ptr(), (2 * FFN) as i64, null(), 0, FFN as i64, null(), 0.0, null(), null(), hb.ptr(), FFN as i64, m,
                    FFN as i32, s(st)))?;
                gemm(hb.ptr(), FFN, "w_d", y.ptr(), F)?;
                k!(gpu_add_gated_bf16(xp, fi, y.ptr(), fi, null(), m, F as i32, s(st)))?;
                self.refiner.release(b, st)?;
                continue;
            }
            k!(gpu_quant_rows(DT_BF16, PRO_RMS, xp, fi, null(), 0, 0, wp("n1"), EPS, null(), null(), a8.ptr(), asc.ptr(), m, F as i32, 1, s(st)))?;
            k!(gpu_int8_gemm(a8.ptr(), wp("w_qkv"), asc.ptr(), wp("s_qkv"), null(), q, l as i64, QKV as i64, fi, DT_BF16, s(st)))?;
            k!(gpu_qk_norm_rope(DT_BF16, HD as i32, q, QKV as i64, 0, INNER as i32, H as i32, H as i32, wp("qn"), wp("kn"), EPS, null(), 0, m, s(st)))?;
            k!(gpu_attn_small(DT_BF16, q, QKV as i64, off(q, INNER * 2), off(q, 2 * INNER * 2), QKV as i64, H as i32, H as i32, HD as i32, m, m, attn.ptr(), INNER as i64,
                1.0 / (HD as f32).sqrt(), 0, s(st)))?;
            k!(gpu_quant_rows(DT_BF16, PRO_PLAIN, attn.ptr(), INNER as i64, null(), 0, 0, null(), 0.0, null(), null(), a8.ptr(), asc.ptr(), m, INNER as i32, 1, s(st)))?;
            k!(gpu_int8_gemm(a8.ptr(), wp("w_o"), asc.ptr(), wp("s_o"), null(), y.ptr(), l as i64, fi, INNER as i64, DT_BF16, s(st)))?;
            k!(gpu_add_gated_bf16(xp, fi, y.ptr(), fi, null(), m, F as i32, s(st)))?;
            k!(gpu_quant_rows(DT_BF16, PRO_RMS, xp, fi, null(), 0, 0, wp("n2"), EPS, null(), null(), a8.ptr(), asc.ptr(), m, F as i32, 1, s(st)))?;
            k!(gpu_int8_gemm(a8.ptr(), wp("w_up"), asc.ptr(), wp("s_up"), null(), hid.ptr(), l as i64, (2 * FFN) as i64, fi, DT_BF16, s(st)))?;
            k!(gpu_quant_rows(DT_BF16, PRO_SWIGLU, hid.ptr(), (2 * FFN) as i64, null(), 0, FFN as i64, null(), 0.0, null(), null(), a8.ptr(), asc.ptr(), m, FFN as i32, 1, s(st)))?;
            k!(gpu_int8_gemm(a8.ptr(), wp("w_d"), asc.ptr(), wp("s_d"), null(), y.ptr(), l as i64, fi, FFN as i64, DT_BF16, s(st)))?;
            k!(gpu_add_gated_bf16(xp, fi, y.ptr(), fi, null(), m, F as i32, s(st)))?;
            self.refiner.release(b, st)?;
        }
        let out = DevBuf::alloc_async(l * F * 2, st)?;
        k!(gpu_prologue_rows(DT_BF16, PRO_RMS, xp, fi, null(), 0, 0, self.g("rn"), 1e-5, null(), null(), out.ptr(), fi, m, F as i32, s(st)))?;
        st.sync()?;
        self.refiner.replan(Plan { resident: 0, slots: 0 })?;
        self.refiner.evict();
        Ok(out)
    }

    /// The embedded rows of keyframe and reference latents, in the order they pack, bf16 `[rows, F]`:
    /// `_cond_video_rows`, which mixes each latent's rows with noise from the sampler's `seed`, the same for every one,
    /// and `_cond_audio_rows`, which takes them as they are.
    pub fn cond_rows(&self, latents: &[CondLatent], seed: u64, st: &Stream) -> Result<DevBuf> {
        // runs of one kind
        let mut runs: Vec<(bool, Vec<f32>)> = Vec::new();
        for z in latents {
            let (audio, rows) = match *z {
                CondLatent::Video { z, t, h, w, keep } => {
                    anyhow::ensure!(h % 2 == 0 && w % 2 == 0 && z.len() == VCH * t * h * w, "a condition latent of {t}x{h}x{w}");
                    let mut r = patchify(z, t, h, w);
                    let noise = crate::sampling::torch_randn(seed, r.len());
                    let (a, b) = (COND_T, (1.0 - COND_T as f64) as f32);
                    r.iter_mut().zip(&noise).for_each(|(x, n)| *x = a * *x + b * n);
                    // the kept rows with the noise they have unpruned
                    if let Some(keep) = keep {
                        anyhow::ensure!(keep.len() * PATCH == r.len(), "a keep mask of {} for {} tokens", keep.len(), r.len() / PATCH);
                        r = r.chunks_exact(PATCH).zip(keep).filter(|(_, &k)| k).flat_map(|(row, _)| row.iter().copied()).collect();
                    }
                    (false, r)
                }
                CondLatent::Audio { z, t } => {
                    anyhow::ensure!(!self.is_image() && z.len() == 2 * ACH * t, "an audio condition latent of {} values for {t} latents", z.len());
                    (true, pack_audio(z, t, 1.0))
                }
            };
            match runs.last_mut() {
                Some(last) if last.0 == audio => last.1.extend(rows),
                _ => runs.push((audio, rows)),
            }
        }
        let width = |audio: bool| if audio { ACH } else { PATCH };
        let n: usize = runs.iter().map(|(a, r)| r.len() / width(*a)).sum();
        let out = DevBuf::alloc_async(n * F * 2, st)?;
        let mut at = 0;
        for (audio, rows) in &runs {
            let (k, w, b) = if *audio { (ACH, "aud_w", "aud_b") } else { (PATCH, "vid_w", "vid_b") };
            let m = rows.len() / k;
            let up = DevBuf::alloc_async(rows.len() * 4, st)?;
            up.upload(0, &f32_bytes(rows), st)?;
            let f = DevBuf::alloc_async(m * F * 4, st)?;
            k!(gpu_gemm(up.ptr(), k as i64, self.g(w), k as i64, f.ptr(), F as i64, self.g(b), m as i64, F as i64, k as i64, 1, DT_F32, DT_F32, 1.0, 0.0, s(st)))?;
            k!(gpu_f32_to_bf16(f.ptr(), off(out.ptr(), at * F * 2), (m * F) as i64, s(st)))?;
            at += m;
        }
        st.sync()?;
        Ok(out)
    }

    /// The rotation table of a layout; `riflex` is RIFLEx's frequency, for the target's length.
    pub fn rope(&self, text: usize, sh: &Shape, extra: &Extra, riflex: Option<usize>, st: &Stream) -> Result<DevBuf> {
        let inv_t = match riflex {
            Some(k) => riflex_freqs(&self.inv_freq, k, sh.t)?,
            None => self.inv_freq.clone(),
        };
        let t = rope_table(&positions(text, sh, extra), &inv_t, &self.inv_freq);
        let d = DevBuf::alloc_async(t.len() * 4, st)?;
        d.upload(0, &f32_bytes(&t), st)?;
        Ok(d)
    }

    /// The curve table at `t`, as the adaln projections read it.
    fn curve(&self, t: f32) -> [f32; 8] {
        let rows = self.table.len() / 8;
        let pos = t.clamp(0.0, 1.0) * (rows - 1) as f32;
        let i = (pos.floor() as usize).min(rows - 2);
        let w = pos - i as f32;
        std::array::from_fn(|j| self.table[i * 8 + j] + w * (self.table[(i + 1) * 8 + j] - self.table[i * 8 + j]))
    }

    /// Start a sampling run that reuses the conditioning rows' keys and values for `refresh - 1` evaluations of each
    /// side after one that computes them (`--ref-kv-refresh`); 0 or 1 computes them every time. Drops the last run's
    /// caches, after `st` has finished with them.
    pub fn begin_ref_kv(&mut self, refresh: usize, st: &Stream) -> Result<()> {
        st.sync()?;
        self.ref_kv.clear();
        self.ref_kv_refresh = refresh;
        Ok(())
    }

    /// Whether an evaluation can share its buffers: NVFP4 video without native FP4, int8 attention and nothing sparse.
    fn can_compact(&self) -> bool {
        self.tiled_fp4 && self.int8_attn && self.sparse.is_none()
    }

    /// Always share the evaluations' buffers (`--h3-compact`), never (`--no-h3-compact`), or by the clip's length. Set the
    /// attention first: forcing it on is refused where it can't be done. MiniMax-H3-Image, a model of its own, ignores it.
    pub fn set_compact(&mut self, compact: Option<bool>) -> Result<()> {
        if compact == Some(true) && !self.is_image() && !self.can_compact() {
            return Err(crate::lora::Unsupported("--h3-compact on this MiniMax H3 run: it needs the NVFP4 checkpoint, a GPU without native FP4, int8 attention and no sparse attention".into()).into());
        }
        self.compact = compact;
        Ok(())
    }

    /// True for tela's NVFP4 release.
    pub fn is_nvfp4(&self) -> bool {
        self.nvfp4
    }

    /// The widest LoRA branch.
    fn branch_rank(&self) -> usize {
        // The fused output tile reads both the base and adapter intermediates.
        self.branches.iter().flatten().flatten().map(|b| if b.rank == 64 { 96 } else { b.rank }).max().unwrap_or(0)
    }

    /// Run `pairs` beside the NVFP4 linears, in place of any before: [`crate::lora::branch_pairs`]' LoRA pairs on
    /// `blocks.<i>.<module>.weight`.
    pub fn set_branches(&mut self, pairs: &[crate::lora::BranchPair], replaced: &[crate::lora::Replacement], st: &Stream) -> Result<()> {
        self.update_branches(pairs, replaced, st).map(|_| ())
    }

    /// Return whether a change of replacement slots rebuilt the base blocks.
    pub(crate) fn update_branches(&mut self, pairs: &[crate::lora::BranchPair], replaced: &[crate::lora::Replacement], st: &Stream) -> Result<bool> {
        st.sync()?;
        let mut branches = Vec::new();
        let mut replacements: Vec<[Option<Replaced>; 4]> = Vec::new();
        let nb = self.blocks.len();
        // each linear's output width and input width
        let dims = [(QKV, F), (F, INNER), (2 * FFN, F), (F, FFN)];
        let linear = |tensor: &str| -> Result<(usize, usize)> {
            let rest = tensor.strip_prefix("blocks.").and_then(|r| r.split_once('.'));
            let found = rest.and_then(|(i, m)| Some((i.parse::<usize>().ok()?, MODULES.iter().position(|(_, x)| format!("{x}.weight") == m)?)));
            found.filter(|(i, _)| *i < nb).with_context(|| format!("a LoRA on {tensor}, which isn't an NVFP4 linear"))
        };
        if !replaced.is_empty() {
            replacements = (0..nb).map(|_| Default::default()).collect();
            let mut files: Vec<(std::path::PathBuf, SafeTensors)> = Vec::new();
            for r in replaced {
                let (i, m) = linear(&r.tensor)?;
                let (n, k) = dims[m];
                if !files.iter().any(|(p, _)| *p == r.file) {
                    files.push((r.file.clone(), SafeTensors::open(&r.file)?));
                }
                let f = &files.iter().find(|(p, _)| *p == r.file).unwrap().1;
                let (wi, scale) = (f.info(&r.weight)?, f.f32_vec(&r.scale, false)?);
                if wi.dtype != Dt::I8 || wi.shape != [n, k] || scale.len() != n {
                    bail!("{}: a replacement of {:?} {:?} for a {n}x{k} linear", r.weight, wi.dtype, wi.shape);
                }
                let mut w = crate::cuda::PinnedBuf::alloc(n * k)?;
                w.as_mut_slice().copy_from_slice(f.bytes(&r.weight)?);
                let sc = DevBuf::alloc(n * 4)?;
                sc.upload(0, &f32_bytes(&scale), st)?;
                replacements[i][m] = Some(Replaced { w, scale: sc });
            }
        }
        // per block and linear: the pairs on it
        let count = if pairs.is_empty() { 0 } else { nb };
        let mut by: Vec<[Vec<&crate::lora::BranchPair>; 4]> = (0..count).map(|_| Default::default()).collect();
        for p in pairs {
            let (i, m) = linear(&p.tensor)?;
            by[i][m].push(p);
        }
        for linears in by {
            let mut out: [Option<Branch>; 4] = Default::default();
            for (m, ps) in linears.into_iter().enumerate().filter(|(_, ps)| !ps.is_empty()) {
                let (n, k) = dims[m];
                let rank: usize = ps.iter().map(|p| p.rank).sum::<usize>().next_multiple_of(RANK_ALIGN);
                let (mut down, mut up) = (vec![0f32; rank * k], vec![0f32; n * rank]);
                let mut col = 0;
                for p in ps {
                    let (first, rows) = p.rows.unwrap_or((0, n));
                    if p.down.len() != p.rank * k || p.up.len() != rows * p.rank || first + rows > n {
                        bail!("a LoRA branch on {} of rank {} doesn't fit its {n}x{k} weight", p.tensor, p.rank);
                    }
                    down[col * k..][..p.rank * k].copy_from_slice(&p.down);
                    for row in 0..rows {
                        for j in 0..p.rank {
                            up[(first + row) * rank + col + j] = p.scale * p.up[row * p.rank + j];
                        }
                    }
                    col += p.rank;
                }
                let dev = |v: &[f32]| -> Result<DevBuf> {
                    let d = DevBuf::alloc(v.len() * 2)?;
                    d.upload(0, &crate::st::bf16_bytes(v), st)?;
                    Ok(d)
                };
                out[m] = Some(Branch { down: dev(&down)?, up: dev(&up)?, rank });
            }
            branches.push(out);
        }
        st.sync()?;
        let mask = |block: &[Option<Replaced>; 4]| block.each_ref().map(Option::is_some);
        let changed = replacements.iter().map(mask).ne(self.replaced.iter().map(mask));
        if changed {
            // Recreate the lazy readers and residency map together. Removing an adapter restores
            // the original layout, including its low-rank pair and smoothing scales.
            let file = self.blocks.lazy_file()?;
            let layouts = (0..nb).map(|i| {
                let skip = replacements.get(i).map_or([false; 4], mask);
                Ok(nvfp4_block_layout(&file, i, skip)?.0)
            }).collect::<Result<Vec<_>>>()?;
            self.blocks.quiesce()?;
            self.blocks = WeightSet::lazy("h3 blocks", file, layouts, Plan { resident: 0, slots: 0 }, 1)?;
            if self.tiled_fp4 {
                self.blocks.keep_staged_blocks();
            }
        }
        self.replaced = replacements;
        self.branches = branches;
        self.int8_scales = None;
        Ok(changed)
    }

    /// Bytes `--ref-kv-refresh` holds in page-locked memory for `rows` conditioning rows of one prompt side.
    pub fn ref_kv_bytes(&self, rows: usize) -> usize {
        self.blocks.len() * rows * KV_ROW
    }

    pub fn attn_workspace(&self, l: usize) -> usize {
        if self.int8_attn {
            unsafe { crate::ffi::gpu_int8_attn_workspace(1, H as i32, H as i32, l as i32, l as i32) as usize }
        } else {
            H * l * 4
        }
    }

    /// Block-sparse attention over the packed rows: text and audio (the first `al`, audio from `text`), then video.
    #[allow(clippy::too_many_arguments)]
    fn sparse_attention(&self, sp: &SparseAttn, q: PM, out: PM, ws: PM, sw: &SparseWork, l: usize, (text, al): (usize, usize), st: &Stream) -> Result<()> {
        let sc = 1.0 / (HD as f32).sqrt();
        let (kp, vp) = (off(q, INNER * 2), off(q, 2 * INNER * 2));
        if let SparseMethod::Sol3 { .. } = sp.method {
            // the exact rows in int8 with int8 attention, the default, and in bf16, as upstream, with flash
            let hc = sol3_heads(l, self.int8_attn) as i32;
            k!(gpu_sol3_attn(q, kp, vp, out, sw.ws.ptr(), l as i32, H as i32, hc, QKV as i64, HD as i64, INNER as i64, al as i32,
                self.int8_attn as i32, s(st)))?;
            // the prefix's queries attend everything densely, with this model's attention
            if al > 0 {
                self.attention_rows(q, out, ws, al, l, st)?;
            }
            return Ok(());
        }
        if let SparseMethod::Spark { keep, reweight, .. } = sp.method {
            let sk = sw.spark.as_ref().context("no Spark buffers")?;
            let video = l - al;
            let perm = match &sk.perm {
                None => std::ptr::null(),
                Some(perm) => {
                    let plan = self.spark_plan.as_ref().context("no Spark reblock plan")?;
                    anyhow::ensure!(plan.grid.0 * plan.grid.1 * plan.grid.2 == video, "Spark's reblock plan is for another video");
                    for h0 in (0..H).step_by(sk.heads) {
                        k!(gpu_spark_reblock(q, kp, QKV as i64, HD as i64, al as i32, video as i32, h0 as i32, sk.heads.min(H - h0) as i32,
                            plan.samples.ptr() as *const i32, plan.n as i32, plan.levels.ptr() as *const i32, plan.level_at.as_ptr(),
                            plan.level_at.len() as i32 - 1, SPARK_RIDGE, sw.ws.ptr(), perm.ptr() as *mut i32, s(st)))?;
                    }
                    perm.ptr() as *const i32
                }
            };
            // the video's full blocks are the candidates; keeping all of them routes every block exactly
            let topk = if keep >= 1.0 { -1 } else { SparseAttn::topk_count(keep, video / 64) as i32 };
            return k!(gpu_spark_attn(q, kp, vp, out, sw.ws.ptr(), sk.aux.ptr(), l as i32, H as i32, QKV as i64, HD as i64, al as i32,
                video as i32, topk, perm, reweight as i32, s(st)));
        }
        let prefix = al.div_ceil(64) as i32;
        let (sink, sink_q) = match sp.sinks {
            SparseSinks::Off => ((0, 0), (0, 0)),
            SparseSinks::ExactKv => ((0, prefix), (0, 0)),
            SparseSinks::ExactKvAndRows if al > text => ((0, prefix), ((text / 64) as i32, prefix)),
            SparseSinks::ExactKvAndRows => ((0, prefix), (0, prefix)),
        };
        let (tau, thr) = match sp.method {
            SparseMethod::Sol { tau } => (tau, null()),
            SparseMethod::TopK { ratio } => {
                let n = l.div_ceil(64);
                let sinks = (sink.1 - sink.0).max(0) as usize;
                let kk = SparseAttn::topk_count(ratio, n - sinks.min(n));
                let thr = sw.thr.as_ref().context("no top-k threshold buffer")?;
                k!(gpu_sol_topk_threshold(q, kp, QKV as i64, HD as i64, l as i32, H as i32, kk as i32, sc, sink.0, sink.1, thr.ptr(), sw.scratch.as_ref().unwrap().ptr(), s(st)))?;
                (1.3, thr.ptr() as crate::ffi::P)
            }
            SparseMethod::Sol3 { .. } | SparseMethod::Spark { .. } => unreachable!("Sol³ and Spark returned above"),
        };
        k!(gpu_sol_attn(q, kp, vp, out, sw.ws.ptr(), l as i32, H as i32, QKV as i64, HD as i64, tau, sc, thr, sink.0, sink.1, sink_q.0, sink_q.1, sp.extra_tokens as i32, s(st)))
    }

    /// The sparse settings and buffers for a call of `l` tokens at `sigma`, if it runs sparse.
    /// `grid` is the video's (frames, height, width) in tokens.
    fn sparse_work(&mut self, l: usize, sigma: f32, grid: (usize, usize, usize), st: &Stream) -> Result<Option<(SparseAttn, SparseWork)>> {
        let Some(sp) = self.sparse.clone() else { return Ok(None) };
        let reason = if sigma > sp.sigma_start || sigma < sp.sigma_end {
            Some(format!("sigma {sigma:.3} outside the start/end window"))
        } else if l < sp.min_tokens {
            Some(format!("{l} tokens < min_tokens {}", sp.min_tokens))
        } else {
            None
        };
        if sp.verbose && !self.sparse_logged.contains(&(l, reason.is_none())) {
            self.sparse_logged.push((l, reason.is_none()));
            match &reason {
                Some(r) => eprintln!("sparse attention: dense ({l} tokens): {r}"),
                None => eprintln!("sparse attention: {:?} over {l} tokens", sp.method),
            }
        }
        if reason.is_some() {
            return Ok(None);
        }
        if let SparseMethod::Sol3 { .. } = sp.method {
            let n = sol3_bytes(l, self.int8_attn);
            if n < 0 {
                bail!("Sol³ attention can't take {l} tokens");
            }
            return Ok(Some((sp, SparseWork { ws: DevBuf::alloc_async(n as usize, st)?, thr: None, scratch: None, spark: None })));
        }
        if let SparseMethod::Spark { reblock, .. } = sp.method {
            let video = grid.0 * grid.1 * grid.2;
            if video < 64 || video > l {
                bail!("Spark sparse attention needs a video of at least 64 tokens, not {video} of {l}");
            }
            let n = unsafe { crate::ffi::gpu_sol_attn_workspace(l as i32, H as i32, 0) };
            let aux = unsafe { crate::ffi::gpu_spark_aux_bytes(l as i32, H as i32) };
            if n < 0 || aux < 0 {
                bail!("Spark sparse attention can't take {l} tokens");
            }
            let mut ws = n as usize;
            let (perm, heads) = if reblock {
                // the reblock's scratch lives in the attention's workspace, as many heads at a time as fit
                let need = |hc: usize| unsafe { crate::ffi::gpu_spark_reblock_bytes(video as i32, hc as i32) }.max(0) as usize;
                let heads = (1..=H).rev().find(|&hc| need(hc) <= ws).unwrap_or(1);
                ws = ws.max(need(heads));
                if self.spark_plan.as_ref().is_none_or(|p| p.grid != grid) {
                    let samples = hilbert_midpoints(grid, video / 64);
                    let (levels, level_at) = spark_levels(video / 64);
                    let bytes = |v: &[i32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
                    let (sb, lb) = (DevBuf::alloc(samples.len() * 4)?, DevBuf::alloc(levels.len().max(2) * 4)?);
                    sb.upload(0, &bytes(&samples), st)?;
                    if !levels.is_empty() {
                        lb.upload(0, &bytes(&levels), st)?;
                    }
                    self.spark_plan = Some(SparkPlan { grid, samples: sb, n: samples.len(), levels: lb, level_at });
                }
                (Some(DevBuf::alloc_async(H * video * 4, st)?), heads)
            } else {
                (None, H)
            };
            let spark = SparkWork { aux: DevBuf::alloc_async(aux as usize, st)?, perm, heads };
            return Ok(Some((sp, SparseWork { ws: DevBuf::alloc_async(ws, st)?, thr: None, scratch: None, spark: Some(spark) })));
        }
        let n = unsafe { crate::ffi::gpu_sol_attn_workspace(l as i32, H as i32, sp.extra_tokens as i32) };
        if n < 0 {
            bail!("sparse attention can't take {l} tokens with {} extra tokens", sp.extra_tokens);
        }
        let ws = DevBuf::alloc_async(n as usize, st)?;
        let (thr, scratch) = match sp.method {
            SparseMethod::Sol { .. } | SparseMethod::Sol3 { .. } | SparseMethod::Spark { .. } => (None, None),
            SparseMethod::TopK { .. } => {
                if l.div_ceil(64) * 4 > 96 * 1024 {
                    bail!("top-k sparse attention over {l} tokens: more key blocks than its selection holds");
                }
                let scratch = unsafe { crate::ffi::gpu_sol_topk_workspace(l as i32, H as i32) } as usize;
                (Some(DevBuf::alloc_async(H * l.div_ceil(64) * 4, st)?), Some(DevBuf::alloc_async(scratch, st)?))
            }
        };
        Ok(Some((sp, SparseWork { ws, thr, scratch, spark: None })))
    }

    /// The first `lq` query rows against all `l` keys.
    fn attention_rows(&self, q: PM, out: PM, ws: PM, lq: usize, l: usize, st: &Stream) -> Result<()> {
        let (hi, hs, sc) = (H as i32, HD as i64, 1.0 / (HD as f32).sqrt());
        let (bs, rs, ob, or) = ((l * QKV) as i64, QKV as i64, (l * INNER) as i64, INNER as i64);
        let (kp, vp) = (off(q, INNER * 2), off(q, 2 * INNER * 2));
        let (lq, lk) = (lq as i32, l as i32);
        if self.int8_attn {
            k!(gpu_int8_attn(q, kp, vp, out, ws, 1, lq, lk, hi, hi, bs, rs, hs, bs, rs, hs, bs, rs, hs, ob, or, hs, sc, s(st)))
        } else {
            k!(gpu_flash_attn(q, kp, vp, out, ws, 1, lq, lk, hi, hi, bs, rs, hs, bs, rs, hs, bs, rs, hs, ob, or, hs, sc, self.attn_variant, s(st)))
        }
    }

    /// One model evaluation. `x` is the sampler's pack (video, then audio carried on the video
    /// schedule); writes the denoised pack to `den`. `sigma_next` is where this step ends, which only HyperFlow reads.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    pub fn predict(&mut self, x_in: &DevBuf, sh: &Shape, ctx: &DevBuf, text: usize, pack: Pack, rope: &DevBuf, sigma: f32, sigma_next: f32, den: &DevBuf, st: &Stream,
        mut probe: Option<&mut dyn FnMut(&str, &DevBuf, usize)>) -> Result<()> {
        anyhow::ensure!(pack.tags.is_empty() || pack.tags.len() == text, "{} token tags for {text} tokens", pack.tags.len());
        self.prof.mark("start", st)?;
        let t0 = std::time::Instant::now();
        let (vn, an) = (sh.video_len(), sh.audio_len());
        let mut raw = vec![0u8; (vn + an) * 4];
        x_in.download(0, &mut raw, st)?;
        let latents: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let (vx, ax) = latents.split_at(vn);

        let sigma_v = sigma.max(1e-6);
        let sigma_a = audio_sigma(sigma_v, self.shifts);
        let carry = sigma_a / sigma_v;
        let (th, tw) = (sh.h / 2, sh.w / 2);
        let vr = sh.t * th * tw;
        let ar = 2 * sh.audio_t;
        // [t, c, ...] -> rows of (c, y2, x2)
        let rows = patchify(vx, sh.t, sh.h, sh.w);
        let nc = pack.cond.map_or(0, |(_, e)| e.rows(sh));
        if nc > 0 && self.sparse.as_ref().is_some_and(|sp| !sp.takes_conditions()) {
            bail!("keyframes and references with sparse attention");
        }
        let arows = pack_audio(ax, sh.audio_t, carry);
        // --ref-kv-refresh: this side's cache of the conditioning rows' keys and values, and whether this evaluation
        // reuses it (and leaves the rows out) or computes and stores them
        let kv = match pack.cond.filter(|_| nc > 0 && self.ref_kv_refresh > 1) {
            None => None,
            Some((c, _)) => {
                if self.sparse.is_some() {
                    bail!("--ref-kv-refresh with sparse attention");
                }
                let key = c.ptr() as usize;
                let i = match self.ref_kv.iter().position(|(k, _)| *k == key) {
                    Some(i) => i,
                    None => {
                        let bytes = self.ref_kv_bytes(nc);
                        eprintln!("--ref-kv-refresh {}: {nc} conditioning rows' keys and values, {:.1} GB of page-locked memory", self.ref_kv_refresh,
                            bytes as f64 / 1e9);
                        self.ref_kv.push((key, RefKv { buf: crate::cuda::PinnedBuf::alloc(bytes)?, rows: nc, evals: 0 }));
                        self.ref_kv.len() - 1
                    }
                };
                let e = &self.ref_kv[i].1;
                anyhow::ensure!(e.rows == nc, "{nc} conditioning rows for a cache of {}", e.rows);
                let reuse = e.evals % self.ref_kv_refresh != 0;
                Some((i, reuse))
            }
        };
        // the conditioning rows a reusing evaluation leaves out: their keys and values follow the computed rows'
        let skip = if matches!(kv, Some((_, true))) { nc } else { 0 };

        self.prof.host("unpack", t0);
        // the audio rows start at a0, the video's at al; `l` rows are computed, and attention reads `lk` keys
        let a0 = text + nc - skip;
        let (al, l) = (a0 + ar, a0 + ar + vr);
        let lk = l + skip;
        let fi = F as i64;
        let (t_v, t_a) = (1.0 - sigma_v, 1.0 - sigma_a);
        // time rows: video, audio, the visual conditions' and, where there are any, the audio conditions'
        let runs = pack.cond.map_or_else(Vec::new, |(_, e)| e.runs(sh));
        let audio_cond = runs.iter().any(|r| r.1);
        let mut curve: Vec<f32> = match &mut self.hyper {
            None => [self.curve(t_v), self.curve(t_a), self.curve(t_v.max(COND_T))].concat(),
            // text follows video; audio's endpoint is on its own schedule, as its time is
            // keyframe and reference rows have no endpoint of their own: HyperFlow's node looks their time up among the
            // targets' and, not finding it, gives them r = t
            Some(h) => {
                let next = sigma_next.clamp(0.0, 1.0);
                let (r_v, t_c) = (1.0 - next, t_v.max(COND_T));
                let r_c = if t_c == t_v { r_v } else { t_c };
                [h.adaln_input(t_v, r_v), h.adaln_input(t_a, 1.0 - audio_sigma(next, self.shifts)), h.adaln_input(t_c, r_c)].concat()
            }
        };
        if audio_cond {
            let t_c = t_a.max(AUDIO_COND_T);
            let row = match &mut self.hyper {
                None => self.curve(t_c).to_vec(),
                Some(h) => h.adaln_input(t_c, t_c),
            };
            curve.extend(row);
        }
        let td = self.tdim;
        let trows = curve.len() / td;
        let cd = DevBuf::alloc_async(curve.len() * 4, st)?;
        cd.upload(0, &f32_bytes(&curve), st)?;

        // tokens
        let x = DevBuf::alloc_async(l * F * 2, st)?;
        // A long NVFP4 clip on a GPU without native FP4 keeps less at once: the attention output goes over the spent q, k and
        // v, the bf16 rows lie behind their quantized ones in the attention's workspace, and the MLP runs in two parts.
        // int8 attention copies q, k and v before it writes. In int8 the bytes are the same; tiled fp16 rounds differently
        // in two parts, as cuBLAS does for another row count.
        let compact = self.can_compact() && probe.is_none() && self.compact.unwrap_or(l > COMPACT_ROWS);
        let part = if compact { l.div_ceil(2).next_multiple_of(128) } else { l };
        // qkv, the gate-up rows and the f32 rows at either end are never live together; qkv holds the reused keys too
        let hid = DevBuf::alloc_async((part * 2 * FFN).max(lk * QKV) * 2, st)?;
        let (qkv, fbuf) = (&hid, &hid);
        let up = DevBuf::alloc_async((rows.len() + arows.len()) * 4, st)?;
        up.upload(0, &f32_bytes(&rows), st)?;
        up.upload(rows.len() * 4, &f32_bytes(&arows), st)?;
        k!(gpu_gemm(up.ptr(), PATCH as i64, self.g("vid_w"), PATCH as i64, fbuf.ptr(), fi, self.g("vid_b"), vr as i64, fi, PATCH as i64, 1, DT_F32, DT_F32, 1.0, 0.0, s(st)))?;
        k!(gpu_f32_to_bf16(fbuf.ptr(), off(x.ptr(), al * F * 2), (vr * F) as i64, s(st)))?;
        if ar > 0 {
            k!(gpu_gemm(off(up.ptr(), rows.len() * 4), ACH as i64, self.g("aud_w"), ACH as i64, fbuf.ptr(), fi, self.g("aud_b"), ar as i64, fi, ACH as i64, 1, DT_F32, DT_F32, 1.0, 0.0, s(st)))?;
            k!(gpu_f32_to_bf16(fbuf.ptr(), off(x.ptr(), a0 * F * 2), (ar * F) as i64, s(st)))?;
        }
        crate::cuda::memcpy_d2d(x.ptr(), ctx.ptr(), text * F * 2, st)?;
        if let Some((c, _)) = pack.cond.filter(|_| nc > 0 && skip == 0) {
            crate::cuda::memcpy_d2d(off(x.ptr(), text * F * 2), c.ptr(), nc * F * 2, st)?;
        }
        self.prof.mark("embed", st)?;

        // Attention consumes QKV after the input GEMM and finishes before the next quantization.
        let a8 = DevBuf::alloc_async((if compact { (l * 3 * INNER).max(part * 3 * FFN) + 256 } else { l * FFN }).max(self.attn_workspace(lk)), st)?;
        let ws = &a8;
        let asc = DevBuf::alloc_async(l * 4, st)?;
        // The attention output is dead by the time SwiGLU writes its low-rank input.
        let low_rank_input = self.hyper.is_some() || self.nvfp4 || self.image_fp4();
        let attn = DevBuf::alloc_async(if compact { 0 } else { l * (if low_rank_input { FFN } else { INNER }) * 2 }, st)?;
        // the bf16 rows a linear `width` wide reads, `rows` of them
        let input = |rows: usize, width: usize| if compact { off(a8.ptr(), (rows * width).next_multiple_of(256)) } else { attn.ptr() };
        let wdec = DevBuf::alloc_async(self.decode_bytes(), st)?;
        let sparse = self.sparse_work(l, sigma, (sh.t, th, tw), st)?;
        let modf = DevBuf::alloc_async(trows * MODS * 4, st)?;
        let modb = DevBuf::alloc_async(trows * MODS * 2, st)?;
        // HyperFlow's low-rank pairs and the NVFP4 linears' rank-32 ones and LoRA branches: the SwiGLU output in bf16,
        // and the rank-wide middle
        let (lrin, mid) = match low_rank_input {
            true => (Some(&attn), Some(DevBuf::alloc_async(l * self.mid_width.max(self.branch_rank()).max(8) * 2, st)?)),
            false => (None, None),
        };
        // the NVFP4 activations' block scales, by tiles of 128 columns over the rows rounded up to 128
        let sfa = DevBuf::alloc_async(if self.nvfp4 { FFN / 16 * l.next_multiple_of(128) } else { 0 }, st)?;
        if let Some(p) = probe.as_mut() {
            p("x_in", &x, l * F * 2);
        }
        let (xp, q) = (x.ptr(), qkv.ptr());
        // (first token, tokens, time row, modality): the text in runs of its tags, the conditions at their own time, then
        // the targets; the image model has no audio rows
        let mut segs: Vec<(usize, usize, usize, usize)> = Vec::new();
        let mut i = 0;
        while i < text {
            let tag = pack.tags.get(i).copied().unwrap_or(1);
            let run = pack.tags.get(i..).map_or(text - i, |t| t.iter().take_while(|&&g| g == tag).count());
            segs.push((i, run, 0, tag as usize));
            i += run;
        }
        let mut at = text;
        for &(n, audio) in runs.iter().filter(|_| skip == 0) {
            segs.push(if audio { (at, n, 3, 2) } else { (at, n, 2, 0) });
            at += n;
        }
        segs.extend([(a0, ar, 1, 2), (al, vr, 0, 0)].into_iter().filter(|s| s.1 > 0));
        // each row's first modulation vector in `modb`, for the residual GEMMs that run every segment at once
        let sel: Vec<i32> = segs.iter().flat_map(|seg| std::iter::repeat_n(((seg.2 * 3 + seg.3) * 6) as i32, seg.1)).collect();
        anyhow::ensure!(sel.len() == l, "segments of {} rows for {l} tokens", sel.len());
        // each segment's two folded norm weights; a reference picture splits the text into more runs
        let folded = DevBuf::alloc_async(segs.len().max(1) * 2 * F * 2, st)?;
        let sel_d = DevBuf::alloc_async(l * 4, st)?;
        sel_d.upload(0, &sel.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(), st)?;
        // x += gate * (a8 . w), the gate the segment's modulation vector `j`
        let residual = |w: PM, scale: PM, kk: usize, j: usize| -> Result<()> {
            if segs.len() > 1 {
                // one GEMM over every row, then the gates row by row, rounded as the residual epilogue rounds
                k!(gpu_int8_gemm(a8.ptr(), w, asc.ptr(), scale, null(), hid.ptr(), l as i64, fi, kk as i64, DT_BF16, s(st)))?;
                k!(gpu_add_gated_rows_bf16(xp, hid.ptr(), off(modb.ptr(), j * F * 2), sel_d.ptr(), l as i32, F as i32, s(st)))?;
            } else {
                for seg in &segs {
                    let xs = off(xp, seg.0 * F * 2);
                    let gate = off(modb.ptr(), ((seg.2 * 3 + seg.3) * 6 + j) * F * 2);
                    k!(gpu_int8_gemm_residual(off(a8.ptr(), seg.0 * kk), w, off(asc.ptr(), seg.0 * 4), scale, null(), gate, xs, xs, seg.1 as i64, fi, kk as i64, DT_BF16,
                        s(st)))?;
                }
            }
            Ok(())
        };
        let pdd_head = self.pdd_head(sigma, sigma_next, st)?;

        let extra = self.replaced.iter().flat_map(|block| block.iter().enumerate())
            .filter_map(|(m, r)| r.as_ref().filter(|_| m != 2).map(|r| r.w.size())).max().unwrap_or(0);
        // The tiled product uses wdec between replacements. A concurrent prefetch
        // of the next fc1 into the same slot would overwrite its operands.
        let spare = if extra > 0 && !self.tiled_fp4 { crate::comfy_memory::spare_async(extra, st)? } else { None };
        let mut copies = spare.as_ref().map(|small| ReplacementCopies::new(&self.replaced, &wdec, small, st)).transpose()?;
        // Turing's tensor cores multiply int8 at twice fp16's rate: pi-H3's NVFP4 linears run there as rotated int8.
        let turing_int8 = self.tiled_fp4 && self.dwd.is_some() && unsafe { crate::ffi::gpu_fp16_shortcuts_enabled() } == 1
            && crate::cuda::device_cc()? == 75;
        // taken for the evaluation: one that fails finds them again
        let mut int8_scales = match self.int8_scales.take() {
            None if turing_int8 => Some((DevBuf::alloc(self.blocks.len() * INT8_ROWS * 4)?, vec![[false; 4]; self.blocks.len()])),
            kept => kept,
        };
        if self.prof.on() && !self.replaced.is_empty() {
            eprintln!("[prof] H3 replacement copies: {}", if copies.is_some() { "overlapped" } else { "serial" });
            if self.tiled_fp4 {
                eprintln!("[prof] H3 NVFP4 linears: {}", if turing_int8 { "int8" } else { "tiled fp16" });
                eprintln!("[prof] H3 buffers: {}", if compact { "shared, MLP in two parts" } else { "separate" });
            }
        }

        for b in 0..self.blocks.len() {
            let u = self.units[b];
            k!(gpu_gemm(cd.ptr(), td as i64, self.g(&format!("a{b}_w")), td as i64, modf.ptr(), MODS as i64, self.g(&format!("a{b}_b")), trows as i64, MODS as i64, td as i64, 1,
                DT_F32, DT_F32, 1.0, 0.0, s(st)))?;
            k!(gpu_f32_to_bf16(modf.ptr(), modb.ptr(), (trows * MODS) as i64, s(st)))?;
            self.prof.mark("mod", st)?;
            let base = self.blocks.acquire(b, st)?;
            self.prof.mark("stream", st)?;
            let lay = self.blocks.layouts[b].clone();
            let wp = |key: &str| off(base, lay.off(key));
            let vecs = |seg: &(usize, usize, usize, usize), j: usize| off(modb.ptr(), ((seg.2 * 3 + seg.3) * 6 + j) * F * 2);
            let fold = |i: usize, j: usize| off(folded.ptr(), (i * 2 + j) * F * 2);
            let mid = mid.as_ref().map_or(null() as PM, |m| m.ptr());
            // the int8 weight of linear `m`: w6a8 decoded into `wdec`, or HyperFlow's as stored
            let weight = |m: usize, n: usize, kk: usize| -> Result<PM> {
                let key = MODULES[m].0;
                if u.lins[m] == Lin::W6 {
                    k!(gpu_w6_decode(wp(&format!("w_{key}")), wp(&format!("r_{key}")), wdec.ptr(), n as i64, kk as i32, G, s(st)))?;
                    Ok(wdec.ptr())
                } else {
                    Ok(wp(&format!("w_{key}")))
                }
            };
            let replaced = self.replaced.get(b);
            let pi_fp4 = |m: usize| self.nvfp4 && self.dwd.is_some() && replaced.is_none_or(|a| a[m].is_none());
            let branch = self.branches.get(b);
            // whether linear `m` takes its rows in rotated int8 rather than FP4, for gpu_h3_fp4_int8
            let as_int8 = |m: usize| turing_int8 && pi_fp4(m) && u.ranks[RANK_SLOT[m]] == 32;
            let block_scales = |m: usize, at: usize| if as_int8(m) { null() as PM } else { off(sfa.ptr(), at) };
            // Keep the bf16 activation for the low-rank pairs while quantizing the same rows, `r0..r1`, to the start of the
            // buffers.
            let modulate = |m: usize, j: usize, (r0, r1): (usize, usize)| -> Result<()> {
                let to = input(r1 - r0, F);
                for (i, seg) in segs.iter().enumerate() {
                    let (first, end) = (seg.0.max(r0), (seg.0 + seg.1).min(r1));
                    if first >= end {
                        continue;
                    }
                    let (xs, rows, (sc, sh)) = (off(xp, first * F * 2), (end - first) as i32, (fold(i, j), vecs(seg, 3 * j)));
                    let at = first - r0;
                    if pi_fp4(m) {
                        let smooth = wp(&format!("sm_{}", MODULES[m].0));
                        k!(gpu_h3_quant(PRO_ADALN, xs, sc, sh, EPS, smooth, off(to, at * F * 2),
                            off(a8.ptr(), if as_int8(m) { at * F } else { at * F / 2 }), block_scales(m, at * 8), off(asc.ptr(), at * 4),
                            rows, F as i32, (r1 - r0).next_multiple_of(128) as i32, s(st)))?;
                    } else if matches!(u.lins[m], Lin::LowRank | Lin::Nvfp4 | Lin::ImageFp4) {
                        k!(gpu_prologue_rows(DT_BF16, PRO_ADALN, xs, fi, null(), 0, 0, null(), EPS, sc, sh, off(to, at * F * 2), fi, rows, F as i32, s(st)))?;
                    } else {
                        k!(gpu_quant_rows(DT_BF16, PRO_ADALN, xs, fi, null(), 0, 0, null(), EPS, sc, sh, off(a8.ptr(), at * F), off(asc.ptr(), at * 4), rows, F as i32, 1, s(st)))?;
                    }
                }
                Ok(())
            };
            // x += gate * y, segment by segment, for a low-rank output in `y` of the rows `r0..r1`
            let add_gated = |y: PM, j: usize, (r0, r1): (usize, usize)| -> Result<()> {
                let (xp, sel, l) = (off(xp, r0 * F * 2), off(sel_d.ptr(), r0 * 4), r1 - r0);
                if self.nvfp4 && self.dwd.is_some() {
                    return k!(gpu_h3_gated(xp, y, off(modb.ptr(), j * F * 2), sel, l as i32, F as i32, s(st)));
                }
                for seg in &segs {
                    let (first, end) = (seg.0.max(r0), (seg.0 + seg.1).min(r1));
                    if first < end {
                        k!(gpu_add_gated_bf16(off(xp, (first - r0) * F * 2), fi, off(y, (first - r0) * F * 2), fi, vecs(seg, j), (end - first) as i32, F as i32, s(st)))?;
                    }
                }
                Ok(())
            };
            let (dn, up, r) = (|slot: usize| wp(&format!("dn{slot}")), |slot: usize| wp(&format!("up{slot}")), u.ranks);
            // an NVFP4 linear `m` of `l` bf16 rows `x` (`k` wide) into `n` columns of `out`: the smoothed rows in NVFP4 times the
            // weight, then the rank-32 pair, or a LakonLab adapter's int8 replacement in their place; and any LoRA branch added on
            let mut nvfp4 = |m: usize, x: PM, l: usize, k: usize, n: usize, out: PM, ldo: usize| -> Result<()> {
                let (key, slot, lpad) = (MODULES[m].0, RANK_SLOT[m], l.next_multiple_of(128));
                if u.lins[m] == Lin::ImageFp4 {
                    return image_fp4_linear(x, wp(&format!("w_{key}")), wp(&format!("s_{key}")), wp(&format!("c_{key}")),
                        out, &wdec, l, n, k, st);
                }
                let adapter = branch.and_then(|a| a[m].as_ref());
                if let Some(rp) = replaced.and_then(|a| a[m].as_ref()) {
                    // a LakonLab adapter's int8 ConvRot weight in its place, at full strength, W8A8 behind the rotation
                    anyhow::ensure!(ldo == n, "a replaced linear into a strided output");
                    k!(gpu_quant_rows(DT_BF16, PRO_PLAIN, x, k as i64, null(), 0, 0, null(), 0.0, null(), null(), a8.ptr(), asc.ptr(), l as i32, k as i32, 1, s(st)))?;
                    let gemm = |w| k!(gpu_int8_gemm(a8.ptr(), w, asc.ptr(), rp.scale.ptr(), null(), out, l as i64, n as i64, k as i64, DT_BF16, s(st)));
                    if let Some(c) = &mut copies {
                        c.use_weight(m, &rp.w, st, gemm)?;
                    } else {
                        wdec.upload_pinned(0, &rp.w, 0, n * k, st)?;
                        gemm(wdec.ptr())?;
                    }
                } else {
                    // Attention output is already bf16. The other pi-H3 prologues also wrote FP4.
                    if !pi_fp4(m) || m == 1 {
                        k!(gpu_quant_rows_fp4_smooth(x, k as i64, wp(&format!("sm_{key}")), a8.ptr(), block_scales(m, 0), asc.ptr(), l as i32, k as i32, lpad as i32, s(st)))?;
                    }
                    // the product takes in the rank-32 pair, and a rank-64 branch such as pi-H3's; int8 leaves other branches to the end
                    let fused = adapter.filter(|br| br.rank == 64);
                    if as_int8(m) {
                        anyhow::ensure!(ldo == n, "an int8 linear into a strided output");
                        let (scales, known) = int8_scales.as_mut().context("no int8 row scales")?;
                        k!(gpu_h3_fp4_int8(a8.ptr(), asc.ptr(), wp(&format!("w_{key}")), wp(&format!("sf_{key}")), wp(&format!("ws_{key}")),
                            wp(&format!("sm_{key}")), up(slot), dn(slot), fused.map_or(null(), |br| br.up.ptr()), fused.map_or(null(), |br| br.down.ptr()),
                            scales.at((b * INT8_ROWS + INT8_ROW[m]) * 4), known[b][m] as i32, out, l as i32, n as i32, k as i32,
                            wdec.ptr(), wdec.size(), s(st)))?;
                        known[b][m] = true;
                        if let Some(br) = adapter.filter(|br| br.rank != 64) {
                            low_rank(x, k, k, br.down.ptr(), br.rank, &[Up { col: 0, rank: br.rank, w: br.up.ptr(), first: 0, rows: n, out, ldo, acc: true }], mid, l, st)?;
                        }
                        return Ok(());
                    }
                    if !self.tiled_fp4 && pi_fp4(m) && r[slot] == 32 && ldo == n && (adapter.is_none() || fused.is_some()) {
                        // Preserve cuBLAS's original down-projection shapes. A single 96-wide
                        // product changes the reduction order. Both up projections share the FP4 tile.
                        let down = |w: PM, rank: i64, dst: PM| {
                            k!(gpu_gemm(x, k as i64, w, k as i64, dst, rank, null(), l as i64, rank, k as i64, 1,
                                DT_BF16, DT_BF16, 1.0, 0.0, s(st)))
                        };
                        down(dn(slot), 32, mid)?;
                        if let Some(br) = fused {
                            down(br.down.ptr(), 64, off(mid, l * 32 * 2))?;
                        }
                        return k!(gpu_h3_fp4_gemm(a8.ptr(), sfa.ptr(), asc.ptr(), wp(&format!("w_{key}")),
                            wp(&format!("sf_{key}")), wp(&format!("ws_{key}")), mid, up(slot),
                            fused.map_or(null(), |br| br.up.ptr()), out, l as i32, n as i32, k as i32, s(st)));
                    }
                    let (w, sf, ws) = (wp(&format!("w_{key}")), wp(&format!("sf_{key}")), wp(&format!("ws_{key}")));
                    if self.tiled_fp4 {
                        k!(gpu_h3_fp4_f16(a8.ptr(), sfa.ptr(), asc.ptr(), w, sf, ws, out, ldo as i32, l as i32, n as i32, k as i32,
                            wdec.ptr(), wdec.size(), s(st)))?;
                    } else {
                        k!(gpu_fp4_gemm(a8.ptr(), sfa.ptr(), asc.ptr(), w, sf, ws, null(), null(), null(), out,
                            ldo as i64, l as i64, n as i64, k as i64, s(st)))?;
                    }
                    let rk = r[slot];
                    low_rank(x, k, k, dn(slot), rk, &[Up { col: 0, rank: rk, w: up(slot), first: 0, rows: n, out, ldo, acc: true }], mid, l, st)?;
                }
                if let Some(br) = adapter {
                    low_rank(x, k, k, br.down.ptr(), br.rank, &[Up { col: 0, rank: br.rank, w: br.up.ptr(), first: 0, rows: n, out, ldo, acc: true }], mid, l, st)?;
                }
                Ok(())
            };
            for (i, seg) in segs.iter().enumerate() {
                k!(gpu_adaln_weight(wp("n1"), vecs(seg, 1), fold(i, 0), F as i32, s(st)))?;
                k!(gpu_adaln_weight(wp("n2"), vecs(seg, 4), fold(i, 1), F as i32, s(st)))?;
            }
            modulate(0, 0, (0, l))?;
            self.prof.mark("quant", st)?;
            if matches!(u.lins[0], Lin::Nvfp4 | Lin::ImageFp4) {
                nvfp4(0, input(l, F), l, F, QKV, q, QKV)?;
                self.prof.mark("fp4", st)?;
            } else if u.lins[0] == Lin::LowRank {
                let ups: Vec<Up> =
                    (0..3).map(|j| Up { col: r[..j].iter().sum(), rank: r[j], w: up(j), first: 0, rows: INNER, out: off(q, j * INNER * 2), ldo: QKV, acc: false }).collect();
                low_rank(attn.ptr(), F, F, dn(0), r[0] + r[1] + r[2], &ups, mid, l, st)?;
                self.prof.mark("lowrank", st)?;
            } else {
                let w = weight(0, QKV, F)?;
                self.prof.mark("w6", st)?;
                k!(gpu_int8_gemm(a8.ptr(), w, asc.ptr(), wp("c_qkv"), null(), q, l as i64, QKV as i64, fi, DT_BF16, s(st)))?;
                self.prof.mark("gemm", st)?;
            }
            // all rows at once, or with the conditions' left out, the text and then the rows after them, whose positions
            // in the table are `skip` rows on
            let parts: &[(usize, usize, usize)] = if skip > 0 { &[(0, text, 0), (text, l - text, text + skip)] } else { &[(0, l, 0)] };
            for &(first, rows, at) in parts.iter().filter(|p| p.1 > 0) {
                let table = off(rope.ptr(), at * ROPE_PAIRS * 8);
                if self.nvfp4 && self.dwd.is_some() {
                    k!(gpu_h3_qk_rope(off(q, first * QKV * 2), wp("qn"), wp("kn"), EPS, table, rows as i32, s(st)))?;
                    continue;
                }
                k!(gpu_rope_bf16(off(q, first * QKV * 2), QKV as i64, HD as i64, wp("qn"), EPS, table, rows as i32, H as i32, HD as i32, ROPE_PAIRS as i32, s(st)))?;
                k!(gpu_rope_bf16(off(q, (first * QKV + INNER) * 2), QKV as i64, HD as i64, wp("kn"), EPS, table, rows as i32, H as i32, HD as i32, ROPE_PAIRS as i32,
                    s(st)))?;
            }
            self.prof.mark("rope", st)?;
            if let Some((i, reuse)) = kv {
                let host = &self.ref_kv[i].1.buf;
                let at = b * nc * KV_ROW;
                if reuse {
                    qkv.upload_rows((l * QKV + INNER) * 2, QKV * 2, host, at, KV_ROW, nc, st)?;
                } else {
                    qkv.download_rows((text * QKV + INNER) * 2, QKV * 2, host, at, KV_ROW, nc, st)?;
                }
                self.prof.mark("ref kv", st)?;
            }
            match &sparse {
                Some((sp, sw)) if !sp.dense_block(b, self.block_ids[b]) => {
                    self.sparse_attention(sp, q, attn.ptr(), ws.ptr(), sw, l, (text, al), st)?;
                    self.prof.mark("sparse attn", st)?;
                }
                _ => {
                    self.attention_rows(q, if compact { q } else { attn.ptr() }, ws.ptr(), l, lk, st)?;
                    self.prof.mark("attn", st)?;
                }
            }
            if b == 0 {
                if let Some(p) = probe.as_mut() {
                    p("b0.out_proj.in", &attn, l * INNER * 2);
                    p("b0.q", qkv, l * QKV * 2);
                }
            }
            if matches!(u.lins[1], Lin::Nvfp4 | Lin::ImageFp4) {
                // q, k and v are spent, so their buffer takes the output
                let from = input(l, INNER);
                if compact {
                    crate::cuda::memcpy_d2d(from, q, l * INNER * 2, st)?;
                }
                nvfp4(1, from, l, INNER, F, hid.ptr(), F)?;
                add_gated(hid.ptr(), 2, (0, l))?;
                self.prof.mark("fp4", st)?;
            } else if u.lins[1] == Lin::LowRank {
                // q, k and v are spent, so their buffer takes the output
                low_rank(attn.ptr(), INNER, INNER, dn(3), r[3], &[Up { col: 0, rank: r[3], w: up(3), first: 0, rows: F, out: hid.ptr(), ldo: F, acc: false }], mid, l, st)?;
                add_gated(hid.ptr(), 2, (0, l))?;
                self.prof.mark("lowrank", st)?;
            } else {
                k!(gpu_quant_rows(DT_BF16, PRO_PLAIN, attn.ptr(), INNER as i64, null(), 0, 0, null(), 0.0, null(), null(), a8.ptr(), asc.ptr(), l as i32, INNER as i32, 1, s(st)))?;
                self.prof.mark("quant", st)?;
                let w = weight(1, F, INNER)?;
                self.prof.mark("w6", st)?;
                residual(w, wp("c_o"), INNER, 2)?;
            }
            self.prof.mark("gemm", st)?;
            let nvfp4_mlp = u.lins[2..].iter().all(|v| matches!(v, Lin::Nvfp4 | Lin::ImageFp4));
            if nvfp4_mlp {
                let lrin = lrin.is_some().then(|| input(part, FFN)).context("NVFP4 layers without their buffers")?;
                for r0 in (0..l).step_by(part) {
                    let (r1, rows) = ((r0 + part).min(l), part.min(l - r0));
                    modulate(2, 1, (r0, r1))?;
                    self.prof.mark("quant", st)?;
                    nvfp4(2, input(rows, F), rows, F, 2 * FFN, hid.ptr(), 2 * FFN)?;
                    if pi_fp4(3) {
                        k!(gpu_h3_quant(PRO_SWIGLU, hid.ptr(), null(), null(), 0.0, wp("sm_d"), lrin, a8.ptr(),
                            block_scales(3, 0), asc.ptr(), rows as i32, FFN as i32, rows.next_multiple_of(128) as i32, s(st)))?;
                    } else {
                        k!(gpu_prologue_rows(DT_BF16, PRO_SWIGLU, hid.ptr(), (2 * FFN) as i64, null(), 0, FFN as i64, null(), 0.0, null(), null(), lrin, FFN as i64, rows as i32,
                            FFN as i32, s(st)))?;
                    }
                    nvfp4(3, lrin, rows, FFN, F, hid.ptr(), F)?;
                    add_gated(hid.ptr(), 5, (r0, r1))?;
                    self.prof.mark("fp4", st)?;
                }
            } else {
                anyhow::ensure!(!compact && !u.lins[2..].iter().any(|v| matches!(v, Lin::Nvfp4 | Lin::ImageFp4)), "block {b} has one NVFP4 MLP linear");
                modulate(2, 1, (0, l))?;
                self.prof.mark("quant", st)?;
                if u.lins[2] == Lin::LowRank {
                    // the up rows are [gate; value], as the SwiGLU kernels read them
                    let half = |first: usize, out: PM| Up { col: 0, rank: r[4], w: up(4), first, rows: FFN, out, ldo: 2 * FFN, acc: false };
                    low_rank(attn.ptr(), F, F, dn(4), r[4], &[half(0, hid.ptr()), half(FFN, off(hid.ptr(), FFN * 2))], mid, l, st)?;
                    self.prof.mark("lowrank", st)?;
                } else {
                    let w = weight(2, 2 * FFN, F)?;
                    self.prof.mark("w6", st)?;
                    k!(gpu_int8_gemm(a8.ptr(), w, asc.ptr(), wp("c_up"), null(), hid.ptr(), l as i64, (2 * FFN) as i64, fi, DT_BF16, s(st)))?;
                    self.prof.mark("gemm", st)?;
                }
                if u.lins[3] == Lin::LowRank {
                    let lrin = lrin.as_ref().context("low-rank layers without their buffers")?;
                    k!(gpu_prologue_rows(DT_BF16, PRO_SWIGLU, hid.ptr(), (2 * FFN) as i64, null(), 0, FFN as i64, null(), 0.0, null(), null(), lrin.ptr(), FFN as i64, l as i32,
                        FFN as i32, s(st)))?;
                    low_rank(lrin.ptr(), FFN, FFN, dn(5), r[5], &[Up { col: 0, rank: r[5], w: up(5), first: 0, rows: F, out: hid.ptr(), ldo: F, acc: false }], mid, l, st)?;
                    add_gated(hid.ptr(), 5, (0, l))?;
                    self.prof.mark("lowrank", st)?;
                } else {
                    k!(gpu_quant_rows(DT_BF16, PRO_SWIGLU, hid.ptr(), (2 * FFN) as i64, null(), 0, FFN as i64, null(), 0.0, null(), null(), a8.ptr(), asc.ptr(), l as i32, FFN as i32, 1,
                        s(st)))?;
                    self.prof.mark("quant", st)?;
                    let w = weight(3, F, FFN)?;
                    self.prof.mark("w6", st)?;
                    residual(w, wp("c_d"), FFN, 5)?;
                }
            }
            self.prof.mark("gemm", st)?;
            self.blocks.release(b, st)?;
            if matches!(b, 0 | 1 | 49) {
                if let Some(p) = probe.as_mut() {
                    p(&format!("b{b}.out"), &x, l * F * 2);
                }
            }
        }
        self.int8_scales = int8_scales;

        // a DWD adapter's head reads the final hidden states of the video rows through its own affine-free LayerNorm,
        // modulated by `linear(silu(t_emb))` at the video's time
        if let (true, Some(dn)) = (pack.dwd, &self.dwd) {
            let c = self.curve(t_v).map(silu);
            let v: Vec<f32> = (0..2 * F).map(|o| bf16::from_f32(dn.b[o] + dot(&dn.w[o * td..][..td], &c)).to_f32()).collect();
            let mods = DevBuf::alloc_async(2 * F * 2, st)?;
            mods.upload(0, &crate::st::bf16_bytes(&v), st)?;
            let feat = DevBuf::alloc_async(vr * F * 2, st)?;
            k!(gpu_prologue_rows_b(DT_BF16, PRO_LN_MOD, off(xp, al * F * 2), fi, null(), null(), EPS, mods.ptr(), off(mods.ptr(), F * 2), feat.ptr(), fi, vr as i32, F as i32,
                s(st)))?;
            if let Some(p) = probe.as_mut() {
                p("dwd_features", &feat, vr * F * 2);
            }
            self.dwd_features = Some((feat, (sh.t, th, tw)));
        }
        // final layer: [2][shift | scale]
        let fm = DevBuf::alloc_async(2 * 2 * F * 4, st)?;
        k!(gpu_gemm(cd.ptr(), td as i64, self.g("fa_w"), td as i64, fm.ptr(), (2 * F) as i64, self.g("fa_b"), 2, (2 * F) as i64, td as i64, 1, DT_F32, DT_F32, 1.0, 0.0, s(st)))?;
        let fb = DevBuf::alloc_async(2 * 2 * F * 2, st)?;
        k!(gpu_f32_to_bf16(fm.ptr(), fb.ptr(), (4 * F) as i64, s(st)))?;
        let h16 = if compact { &a8 } else { &attn };
        for (row, first, n) in [(0usize, al, vr), (1, a0, ar)].into_iter().filter(|s| s.2 > 0) {
            let (shift, scale) = (off(fb.ptr(), row * 2 * F * 2), off(fb.ptr(), (row * 2 + 1) * F * 2));
            k!(gpu_adaln_weight(self.g("fn"), scale, folded.ptr(), F as i32, s(st)))?;
            k!(gpu_prologue_rows(DT_BF16, PRO_ADALN, off(xp, first * F * 2), fi, null(), 0, 0, null(), EPS, folded.ptr(), shift, off(h16.ptr(), first * F * 2), fi, n as i32, F as i32, s(st)))?;
        }
        k!(gpu_bf16_to_f32(off(h16.ptr(), a0 * F * 2), fbuf.ptr(), ((ar + vr) * F) as i64, s(st)))?;
        let vout = DevBuf::alloc_async((vr * PATCH + ar * ACH) * 4, st)?;
        if let Some(head) = pdd_head {
            k!(gpu_gemm(off(fbuf.ptr(), ar * F * 4), fi, head, fi, vout.ptr(), PATCH as i64, off(head, PATCH * F * 4), vr as i64, PATCH as i64, fi, 1, DT_F32, DT_F32, 1.0, 0.0,
                s(st)))?;
        } else if self.float_video_head {
            // HyperFlow and LakonLab adapters keep the video head in float32
            k!(gpu_gemm(off(fbuf.ptr(), ar * F * 4), fi, self.g("vo_w"), fi, vout.ptr(), PATCH as i64, self.g("vo_b"), vr as i64, PATCH as i64, fi, 1, DT_F32, DT_F32, 1.0, 0.0, s(st)))?;
        } else {
            k!(gpu_w6_decode(self.g("vo_w"), self.g("vo_r"), wdec.ptr(), PATCH as i64, F as i32, G, s(st)))?;
            k!(gpu_quant_rows(DT_F32, PRO_PLAIN, off(fbuf.ptr(), ar * F * 4), fi, null(), 0, 0, null(), 0.0, null(), null(), a8.ptr(), asc.ptr(), vr as i32, F as i32, 1, s(st)))?;
            k!(gpu_int8_gemm(a8.ptr(), wdec.ptr(), asc.ptr(), self.g("vo_c"), self.g("vo_b"), vout.ptr(), vr as i64, PATCH as i64, fi, DT_F32, s(st)))?;
        }
        if ar > 0 {
            k!(gpu_gemm(fbuf.ptr(), fi, self.g("ao_w"), fi, off(vout.ptr(), vr * PATCH * 4), ACH as i64, self.g("ao_b"), ar as i64, ACH as i64, fi, 1, DT_F32, DT_F32, 1.0, 0.0,
                s(st)))?;
        }

        self.prof.mark("head", st)?;
        let t0 = std::time::Instant::now();
        let mut raw = vec![0u8; (vr * PATCH + ar * ACH) * 4];
        vout.download(0, &mut raw, st)?;
        // A failed refresh must never make partially written blocks reusable.
        if let Some((i, _)) = kv {
            self.ref_kv[i].1.evals += 1;
        }
        let out: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        // velocity of each stream is the negative head output; x0 = x - sigma * velocity
        let mut d = vec![0f32; vn + an];
        for t in 0..sh.t {
            for y in 0..th {
                for xx in 0..tw {
                    let r = &out[(((t * th) + y) * tw + xx) * PATCH..][..PATCH];
                    for c in 0..VCH {
                        for p in 0..2 {
                            for q in 0..2 {
                                let i = ((c * sh.t + t) * sh.h + y * 2 + p) * sh.w + xx * 2 + q;
                                d[i] = vx[i] + sigma * r[c * 4 + p * 2 + q];
                            }
                        }
                    }
                }
            }
        }
        let scale = self.shifts.0 / self.shifts.1;
        let aout = &out[vr * PATCH..];
        for ch in 0..2 {
            for t in 0..sh.audio_t {
                for c in 0..ACH {
                    let i = (c * 2 + ch) * sh.audio_t + t;
                    let own = ax[i] * carry;
                    let v = (1.0 - scale) * own + (1.0 + (scale - 1.0) * sigma_a) * -aout[(ch * sh.audio_t + t) * ACH + c];
                    d[vn + i] = ax[i] - sigma * v;
                }
            }
        }
        self.prof.host("pack", t0);
        self.prof.report("step", st)?;
        den.upload(0, &f32_bytes(&d), st)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires H3_INT8_DIT pointing to a ComfyUI int8 ConvRot video checkpoint"]
    fn int8_video_layouts() -> Result<()> {
        let mut st = SafeTensors::open(std::path::Path::new(&std::env::var("H3_INT8_DIT")?))?;
        prepare(&mut st)?;
        assert!(is_h3(|k| st.has(k)));
        let n = n_blocks(&st);
        assert!(n > 0);
        let (gl, float) = globals_layout(&st, n, None, true)?;
        assert!(float);
        gl.pack(&st, &mut vec![0; gl.size])?;
        for i in 0..n {
            quant_block_layout(&st, i, false)?;
        }
        for i in 0..REFINER {
            bf16_refiner_layout(&st, i)?;
        }
        Ok(())
    }

    #[test]
    fn replacement_copies_follow_the_linears_and_reuse_both_slots() -> Result<()> {
        crate::cuda::init(0)?;
        let st = Stream::new()?;
        let mut blocks: Vec<[Option<Replaced>; 4]> = (0..5).map(|_| Default::default()).collect();
        let mut expected = Vec::new();
        for (b, m) in [(0, 1), (0, 2), (0, 3), (2, 0), (2, 2), (3, 2), (4, 1), (4, 2), (4, 3)] {
            let mut w = PinnedBuf::alloc(if m == 2 { 65536 } else { 16384 })?;
            w.as_mut_slice().fill((4 * b + m + 1) as u8);
            expected.extend_from_slice(w.as_mut_slice());
            blocks[b][m] = Some(Replaced { w, scale: DevBuf::alloc(4)? });
        }
        let large = DevBuf::alloc_async(65536, &st)?;
        let small = DevBuf::alloc_async(16384, &st)?;
        let out = DevBuf::alloc_async(expected.len(), &st)?;
        // Abandon a pass with both slots prefetched, then immediately reuse the buffers.
        drop(ReplacementCopies::new(&blocks, &large, &small, &st)?);
        let mut copies = ReplacementCopies::new(&blocks, &large, &small, &st)?;
        let mut at = 0;
        for block in &blocks {
            for (m, r) in block.iter().enumerate() {
                if let Some(r) = r {
                    copies.use_weight(m, &r.w, &st, |p| crate::cuda::memcpy_d2d(out.at(at), p, r.w.size(), &st))?;
                    at += r.w.size();
                }
            }
        }
        assert!(copies.slots.iter().all(|slot| slot.pending.is_empty()));
        drop(copies);
        let mut actual = vec![0; expected.len()];
        out.download(0, &mut actual, &st)?;
        assert!(actual == expected);
        Ok(())
    }

    #[test]
    fn riflex_only_slows_its_frequency_past_the_models_length() {
        let inv: Vec<f32> = (0..16).map(|j| 10000f32.powf(-(j as f32) / 16.0)).collect();
        // shorter clips keep every frequency; 345 frames (575 steps) is just past 0.9 of frequency 8's period
        for frames in [124, 241, 328] {
            assert_eq!(riflex_freqs(&inv, RIFLEX_K, video_latent_t(frames)).unwrap(), inv, "{frames} frames");
        }
        // a longer clip slows frequency 8 alone, so its period spans the clip over 0.9
        let t = video_latent_t(485);
        let f = riflex_freqs(&inv, RIFLEX_K, t).unwrap();
        let want = (0.9 * 2.0 * std::f64::consts::PI / video_span(t)) as f32;
        assert!(want < inv[RIFLEX_K]);
        for (j, (a, b)) in f.iter().zip(&inv).enumerate() {
            assert_eq!(*a, if j == RIFLEX_K { want } else { *b }, "frequency {j}");
        }
        assert!(riflex_freqs(&inv, 16, t).is_err());
    }

    #[test]
    fn audio_schedule_meets_the_video_one_at_the_ends() {
        let shifts = (SHIFT_VIDEO as f32, SHIFT_AUDIO as f32);
        assert!((audio_sigma(1.0, shifts) - 1.0).abs() < 1e-6);
        assert!(audio_sigma(0.5, shifts) < 0.5);
    }

    #[test]
    fn hyperflow_schedule_is_its_grid_shifted_like_video() {
        let ms = crate::samplers::ModelSampling::Flow { shift: SHIFT_VIDEO };
        let s = crate::samplers::hyperflow_sigmas(ms, 6).unwrap();
        let want = [1.0, 0.98271, 0.91463, 0.67479, 0.38518, 0.15911, 0.0];
        assert!(s.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-4), "{s:?}");
        assert!(crate::samplers::hyperflow_sigmas(ms, 5).is_err());
        assert!(crate::samplers::hyperflow_sigmas(crate::samplers::ModelSampling::Flux { shift: 1.0 }, 6).is_err());
    }

    #[test]
    fn image_steps_take_the_heads_their_interval_spans() {
        let grid = vec![1.0, 0.9675236940383911, 0.8875485062599182, 0.75, 0.5327739119529724, 0.23200887441635132, 0.0];
        let p = Pdd { grid: grid.clone(), w: Vec::new(), b: Vec::new(), head: None };
        // the stock schedule at 6 steps lands near each grid point
        let ms = crate::samplers::ModelSampling::Grid(crate::samplers::SigmaGrid::new(&grid.iter().map(|g| *g as f32).collect::<Vec<_>>()).unwrap());
        let s = crate::samplers::sigmas(ms, "euler", "simple", 6, (64, 64), None).unwrap();
        assert!(s.iter().zip(&grid).all(|(a, b)| (*a as f64 - b).abs() < 2e-3), "{s:?}");
        assert_eq!((0..6).map(|i| p.span(s[i], s[i + 1])).collect::<Vec<_>>(), (0..6).map(|i| (i, i + 1)).collect::<Vec<_>>());
        // three steps span two heads each; the last step's end clamps to the grid's end
        assert_eq!(p.span(1.0, 0.8875), (0, 2));
        assert_eq!(p.span(0.2320, 0.0), (5, 6));
    }

    #[test]
    fn time_embedding_is_cos_then_sin() {
        // one hidden unit reading emb[0] = cos(0) = 1 and one reading emb[128] = sin(0) = 0
        let mut w1 = vec![0f32; 2 * FREQ];
        w1[0] = 1.0;
        w1[FREQ + 128] = 1.0;
        let m = TimeMlp { w1, b1: vec![0.0; 2], w2: vec![1.0, 0.0, 0.0, 1.0], b2: vec![0.0; 2] };
        let out = m.at(0.0);
        assert!((out[0] - silu(1.0)).abs() < 1e-6 && out[1].abs() < 1e-6, "{out:?}");
    }

    #[test]
    fn positions_follow_the_packed_layout() {
        let sh = Shape::new(512, 512, 5);
        let p = positions(3, &sh, &Extra::default());
        assert_eq!(p.len(), 3 + 16 + 512);
        assert_eq!(p[2], [2.0, 0.0, 0.0]);
        assert_eq!(p[3][0], 3.0);
        assert_eq!(p[11][0], 3.0);
        assert!(p[3][2] < p[11][2]);
        // frame 1 starts one frame's rescale later
        assert!((p[19 + 256][0] - (3.0 + 5.0 / 3.0)).abs() < 1e-12);
    }

    #[test]
    fn conditions_pack_between_text_and_targets() {
        // PackedLayout(3, 2, 4, 4, 0, keyframes=[frame 4, one latent], refs=[an image of 2 x 6 latents])
        let sh = Shape { t: 2, h: 4, w: 4, audio_t: 0 };
        let extra = Extra { keyframes: vec![(4, 1)], refs: vec![(2, 6)], ..Extra::default() };
        let p = positions(3, &sh, &extra);
        assert_eq!(extra.rows(&sh), 4 + 3);
        assert_eq!(p.len(), 3 + 7 + 8);
        // the keyframe at the target's origin (after the reference's step) plus 4 frames, on the target's grid
        assert!((p[3][0] - (4.0 + 4.0 * 5.0 / 3.0)).abs() < 1e-12);
        assert_eq!(p[3][1..], p[10][1..]);
        // the reference at the text's end, on its own grid: 2 x 6 latents are 1 x 3 patches over sqrt(12)
        let r = 2.0 / 12f64.sqrt();
        assert_eq!(p[7][0], 3.0);
        assert!((p[7][1] - (1.0 - r) / 2.0 * 32.0).abs() < 1e-12);
        assert!((p[9][2] - p[7][2] - 2.0 * (6.0 / 12f64.sqrt() / 3.0) * 32.0).abs() < 1e-9);
        // the targets start one step after the text
        assert_eq!(p[10][0], 4.0);
    }

    #[test]
    fn reference_videos_take_their_frames_time() {
        // PackedLayout(3, 2, 4, 4, 0, refs=[an image of 2 x 2 latents, a video of 2 latent frames of 2 x 2])
        let sh = Shape { t: 2, h: 4, w: 4, audio_t: 0 };
        let extra = Extra { refs: vec![(2, 2)], videos: vec![RefVideo { t: 2, h: 2, w: 2, audio_t: 0, keep: None }], ..Extra::default() };
        let p = positions(3, &sh, &extra);
        assert_eq!(extra.rows(&sh), 1 + 2);
        assert_eq!(p.len(), 3 + 3 + 8);
        assert_eq!(p[3], [3.0, 0.0, 0.0]);
        // the video after the picture's step, its second latent a frame's rescale later
        assert_eq!(p[4], [4.0, 0.0, 0.0]);
        assert!((p[5][0] - (4.0 + 5.0 / 3.0)).abs() < 1e-12);
        // the targets after its 1 + 4 + ... frames: 5/3 + 20/3
        assert!((p[6][0] - (4.0 + 25.0 / 3.0)).abs() < 1e-12);
    }

    #[test]
    fn reference_audio_follows_the_packed_layout() {
        // PackedLayout(3, 2, 4, 4, 2, refs=[an image of 2 x 2 latents, a video of 2 latent frames of 2 x 4 with 10 audio
        // latents, audio of 3 latents])
        let sh = Shape { t: 2, h: 4, w: 4, audio_t: 2 };
        let video = RefVideo { t: 2, h: 2, w: 4, audio_t: 10, keep: None };
        let extra = Extra { refs: vec![(2, 2)], videos: vec![video.clone()], audios: vec![3], ..Extra::default() };
        assert_eq!(extra.rows(&sh), 1 + 20 + 2 * 2 + 6);
        assert_eq!(extra.runs(&sh), [(1, false), (20, true), (4, false), (6, true)]);
        let p = positions(3, &sh, &extra);
        assert_eq!(p.len(), 3 + 31 + 4 + 8);
        // the soundtrack from the picture's end, at the outer columns of the video's own grid
        let w = 4.0 / 8f64.sqrt();
        let (low, high) = ((1.0 - w) / 2.0 * 32.0, (1.0 - w) / 2.0 * 32.0 + w / 2.0 * 32.0);
        assert!(p[4][0] == 4.0 && p[4][1] == 0.0 && (p[4][2] - low).abs() < 1e-9, "{:?}", p[4]);
        assert!(p[14][0] == 4.0 && (p[14][2] - high).abs() < 1e-9 && p[23][0] == 13.0, "{:?}", p[14]);
        // its frames from the same time
        assert_eq!(p[24][0], 4.0);
        // the audio after the soundtrack, which is longer than the frames' 25/3, at the target's outer columns
        assert_eq!((p[28], p[31], p[33]), ([14.0, 0.0, 0.0], [14.0, 0.0, 16.0], [16.0, 0.0, 16.0]));
        // the targets after its 3 latents
        assert_eq!((p[34], p[36], p[38][0]), ([17.0, 0.0, 0.0], [17.0, 0.0, 16.0], 17.0));
        // a soundtrack shorter than the frames leaves the frames' time
        let extra = Extra { videos: vec![RefVideo { audio_t: 2, ..video }], ..Extra::default() };
        assert!((positions(3, &sh, &extra)[3 + 4 + 4][0] - (3.0 + 25.0 / 3.0)).abs() < 1e-12);
    }

    /// `--prune-refs`: the first frame stays, a still token drops until it drifts past the limit from its last kept
    /// copy, and the rows and positions follow the mask.
    #[test]
    fn pruned_reference_video() {
        // [24, 3, 2, 4]: two tokens a frame; token 0 still, token 1 moving by 1 a frame, plus a drift of 0.3 a frame on
        // token 0 that crosses tau * sd only on the third frame
        let (t, h, w) = (3, 2, 4);
        let mut z = vec![0f32; VCH * t * h * w];
        for c in 0..VCH {
            for f in 0..t {
                for y in 0..h {
                    for x in 0..w {
                        z[((c * t + f) * h + y) * w + x] = if x < 2 { 0.3 * f as f32 } else { f as f32 };
                    }
                }
            }
        }
        let sd = {
            let m = z.iter().sum::<f32>() / z.len() as f32;
            (z.iter().map(|v| (v - m).powi(2)).sum::<f32>() / z.len() as f32).sqrt()
        };
        let keep = prune_mask(&z, t, h, w, 0.5 / sd);
        assert_eq!(keep, [true, true, false, true, true, true]);
        let sh = Shape { t: 1, h: 2, w: 2, audio_t: 0 };
        let video = RefVideo { t, h, w, audio_t: 0, keep: Some(Arc::new(keep)) };
        let extra = Extra { videos: vec![video], ..Extra::default() };
        assert_eq!(extra.rows(&sh), 5);
        assert_eq!(extra.runs(&sh), [(5, false)]);
        let p = positions(0, &sh, &extra);
        // frame 1 keeps only token 1, at the second column of the grid
        assert_eq!(p.len(), 5 + 1);
        assert_eq!(p[2][2], p[1][2]);
        assert!(p[0][0] < p[2][0] && p[2][0] < p[3][0] && p[3][0] == p[4][0]);
    }

    /// `--ref-kv-refresh`'s reuse: the conditioning rows left out, the rest roped in two parts, and their keys and
    /// values put back after the computed rows through page-locked memory, attend as the whole layout does.
    #[test]
    fn spark_tree_levels_follow_the_power_of_two_budgets() {
        assert_eq!(spark_child_budgets(2), vec![1, 1]);
        assert_eq!(spark_child_budgets(3), vec![2, 1]);
        assert_eq!(spark_child_budgets(7), vec![2, 2, 2, 1]);
        let b = spark_child_budgets(582);
        assert_eq!(b.len(), 16);
        assert_eq!(b.iter().sum::<usize>(), 582);
        // halving in place interleaves the sizes: 37, 36, 37, 36, ...
        assert!(b.iter().max().unwrap() - b.iter().min().unwrap() <= 1);
        assert_eq!(&b[..4], &[37, 36, 37, 36]);
        // 3 blocks: (0, 3) splits into (0, 2) and (2, 1), and (0, 2) into two single blocks
        assert_eq!(spark_levels(3), (vec![0, 3, 0, 2, 2, 1], vec![0, 1, 3]));
        assert_eq!(spark_levels(1), (vec![], vec![0]));
        // every level covers every block once, in order
        let (pairs, at) = spark_levels(582);
        for w in at.windows(2) {
            let level = &pairs[w[0] as usize * 2..w[1] as usize * 2];
            let mut next = 0;
            for p in level.chunks(2) {
                assert_eq!(p[0], next);
                next += p[1];
            }
            assert_eq!(next, 582);
        }
    }

    #[test]
    fn hilbert_midpoints_are_distinct_rows() {
        assert_eq!(hilbert_distance([0, 0, 0], 1), 0);
        // the 2x2x2 cube's Hilbert distances are a permutation of 0..8
        let mut d: Vec<u64> = (0..8).map(|i| hilbert_distance([i >> 2, (i >> 1) & 1, i & 1], 1)).collect();
        d.sort();
        assert_eq!(d, (0..8).collect::<Vec<u64>>());
        let grid = (3, 10, 17);
        let s = hilbert_midpoints(grid, 510 / 64);
        assert_eq!(s.len(), 7);
        let mut u = s.clone();
        u.sort();
        u.dedup();
        assert_eq!(u.len(), s.len());
        assert!(s.iter().all(|&r| (0..510).contains(&r)));
    }

    /// Spark keeping every block attends like dense attention, the video after a prefix, with and without the reblock's
    /// order; with few blocks kept it stays near it. The reblock gives each head a permutation of the video's rows.
    #[test]
    fn spark_attention_follows_dense() {
        crate::cuda::init(0).unwrap();
        if crate::cuda::device_cc().unwrap() < 80 {
            eprintln!("skipped: Spark's kernels need sm_80");
            return;
        }
        let st = Stream::new().unwrap();
        let (h, hd, prefix) = (4usize, HD, 100usize);
        let grid = (2usize, 20usize, 17usize);
        let video = grid.0 * grid.1 * grid.2;
        let l = prefix + video;
        let (inner, qkv) = (h * hd, 3 * h * hd);
        let mut seed = 0x9e3779b9u32;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as f32 / u32::MAX as f32 * 2.0 - 1.0
        };
        // keys with some structure, so that routing has something to find
        let x: Vec<f32> = (0..l * qkv).map(|i| rnd() + if (i % qkv) / hd % 3 == 1 { ((i / qkv) as f32 * 0.05).sin() } else { 0.0 }).collect();
        let buf = DevBuf::alloc(l * qkv * 2).unwrap();
        buf.upload(0, &crate::st::bf16_bytes(&x), &st).unwrap();
        let q = buf.ptr();
        let (kp, vp) = (off(q, inner * 2), off(q, 2 * inner * 2));
        let download = |b: &DevBuf| -> Vec<f32> {
            let mut raw = vec![0u8; b.size()];
            b.download(0, &mut raw, &st).unwrap();
            raw.chunks_exact(2).map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect()
        };
        let dense = {
            let out = DevBuf::alloc(l * inner * 2).unwrap();
            let ws = DevBuf::alloc(h * l * 4).unwrap();
            let (hi, hs, sc, rs, bs) = (h as i32, hd as i64, 1.0 / (hd as f32).sqrt(), qkv as i64, (l * qkv) as i64);
            k!(gpu_flash_attn(q, kp, vp, out.ptr(), ws.ptr(), 1, l as i32, l as i32, hi, hi, bs, rs, hs, bs, rs, hs, bs, rs, hs, (l * inner) as i64, inner as i64, hs, sc, 0,
                s(&st)))
            .unwrap();
            download(&out)
        };
        let n = unsafe { crate::ffi::gpu_sol_attn_workspace(l as i32, h as i32, 0) } as usize;
        let ws = DevBuf::alloc(n.max(unsafe { crate::ffi::gpu_spark_reblock_bytes(video as i32, h as i32) } as usize)).unwrap();
        let aux = DevBuf::alloc(unsafe { crate::ffi::gpu_spark_aux_bytes(l as i32, h as i32) } as usize).unwrap();
        let perm = DevBuf::alloc(h * video * 4).unwrap();
        let samples = hilbert_midpoints(grid, video / 64);
        let (levels, level_at) = spark_levels(video / 64);
        let bytes = |v: &[i32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let (sb, lb) = (DevBuf::alloc(samples.len() * 4).unwrap(), DevBuf::alloc(levels.len().max(2) * 4).unwrap());
        sb.upload(0, &bytes(&samples), &st).unwrap();
        lb.upload(0, &bytes(&levels), &st).unwrap();
        k!(gpu_spark_reblock(q, kp, qkv as i64, hd as i64, prefix as i32, video as i32, 0, h as i32, sb.ptr() as *const i32, samples.len() as i32,
            lb.ptr() as *const i32, level_at.as_ptr(), level_at.len() as i32 - 1, SPARK_RIDGE, ws.ptr(), perm.ptr() as *mut i32, s(&st)))
        .unwrap();
        let mut raw = vec![0u8; perm.size()];
        perm.download(0, &mut raw, &st).unwrap();
        let order: Vec<i32> = raw.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        for head in order.chunks(video) {
            let mut sorted = head.to_vec();
            sorted.sort();
            assert_eq!(sorted, (0..video as i32).collect::<Vec<_>>(), "not a permutation");
        }
        assert_ne!(&order[..video], (0..video as i32).collect::<Vec<_>>().as_slice(), "the reblock left the order as it was");
        let spark = |topk: i32, p: *const i32| -> Vec<f32> {
            let out = DevBuf::alloc(l * inner * 2).unwrap();
            k!(gpu_spark_attn(q, kp, vp, out.ptr(), ws.ptr(), aux.ptr(), l as i32, h as i32, qkv as i64, hd as i64, prefix as i32, video as i32, topk, p, 1,
                s(&st)))
            .unwrap();
            download(&out)
        };
        let rel = |a: &[f32]| {
            let e: f32 = a.iter().zip(&dense).map(|(p, q)| (p - q).powi(2)).sum();
            (e / dense.iter().map(|v| v * v).sum::<f32>()).sqrt()
        };
        for (name, p) in [("video order", std::ptr::null()), ("reblocked", perm.ptr() as *const i32)] {
            let all = rel(&spark(-1, p));
            // int8 queries, keys and values, and u8 probabilities
            assert!(all < 0.05, "{name}, every block: {all}");
            let few = rel(&spark(2, p));
            assert!(few.is_finite() && few < 0.5, "{name}, 2 blocks: {few}");
            eprintln!("{name}: every block {all:.4}, 2 blocks {few:.4} relative RMS from dense");
        }
    }

    /// The reblock's order of tools/spark_reblock_ref.py's q and k: reads `q.bin`, `k.bin` (bf16 [video, heads, 128])
    /// and `grid.txt` ("t h w heads") from SPARK_REF, puts the video after a prefix of rows, and writes `perm.bin` (i32
    /// [heads, video]).
    #[test]
    #[ignore = "needs tools/spark_reblock_ref.py's tensors in SPARK_REF"]
    fn spark_reblock_dump() {
        let dir = std::path::PathBuf::from(std::env::var("SPARK_REF").expect("SPARK_REF"));
        let g: Vec<usize> = std::fs::read_to_string(dir.join("grid.txt")).unwrap().split_whitespace().map(|x| x.parse().unwrap()).collect();
        let (grid, h, hd, prefix) = ((g[0], g[1], g[2]), g[3], HD, 37usize);
        let video = grid.0 * grid.1 * grid.2;
        let l = prefix + video;
        let (inner, qkv) = (h * hd, 3 * h * hd);
        let (qr, kr) = (std::fs::read(dir.join("q.bin")).unwrap(), std::fs::read(dir.join("k.bin")).unwrap());
        assert_eq!(qr.len(), video * inner * 2);
        let mut rows = vec![0u8; l * qkv * 2];
        for t in 0..video {
            let d = (prefix + t) * qkv * 2;
            rows[d..d + inner * 2].copy_from_slice(&qr[t * inner * 2..(t + 1) * inner * 2]);
            rows[d + inner * 2..d + 2 * inner * 2].copy_from_slice(&kr[t * inner * 2..(t + 1) * inner * 2]);
        }
        crate::cuda::init(0).unwrap();
        let st = Stream::new().unwrap();
        let buf = DevBuf::alloc(rows.len()).unwrap();
        buf.upload(0, &rows, &st).unwrap();
        let (q, kp) = (buf.ptr(), off(buf.ptr(), inner * 2));
        let ws = DevBuf::alloc(unsafe { crate::ffi::gpu_spark_reblock_bytes(video as i32, h as i32) } as usize).unwrap();
        let perm = DevBuf::alloc(h * video * 4).unwrap();
        let samples = hilbert_midpoints(grid, video / 64);
        let (levels, level_at) = spark_levels(video / 64);
        let bytes = |v: &[i32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let (sb, lb) = (DevBuf::alloc(samples.len() * 4).unwrap(), DevBuf::alloc(levels.len().max(2) * 4).unwrap());
        sb.upload(0, &bytes(&samples), &st).unwrap();
        lb.upload(0, &bytes(&levels), &st).unwrap();
        k!(gpu_spark_reblock(q, kp, qkv as i64, hd as i64, prefix as i32, video as i32, 0, h as i32, sb.ptr() as *const i32, samples.len() as i32,
            lb.ptr() as *const i32, level_at.as_ptr(), level_at.len() as i32 - 1, SPARK_RIDGE, ws.ptr(), perm.ptr() as *mut i32, s(&st)))
        .unwrap();
        let mut raw = vec![0u8; perm.size()];
        perm.download(0, &mut raw, &st).unwrap();
        std::fs::write(dir.join("perm.bin"), &raw).unwrap();
        std::fs::write(dir.join("samples.bin"), bytes(&samples)).unwrap();
        // the scratch: moment, factor and features, for a closer look
        let mut raw = vec![0u8; ws.size()];
        ws.download(0, &mut raw, &st).unwrap();
        std::fs::write(dir.join("ws.bin"), &raw).unwrap();
    }

    /// The reblock's time on a 768x512, 124-frame clip's video (56 heads, 14,208 rows), keys with some structure.
    #[test]
    #[ignore = "timing only"]
    fn spark_reblock_speed() {
        crate::cuda::init(0).unwrap();
        let st = Stream::new().unwrap();
        let (h, hd, prefix, grid) = (56usize, HD, 439usize, (37usize, 16usize, 24usize));
        let video = grid.0 * grid.1 * grid.2;
        let l = prefix + video;
        let (inner, qkv) = (h * hd, 3 * h * hd);
        let mut seed = 0x51ed27u32;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as f32 / u32::MAX as f32 * 2.0 - 1.0
        };
        let x: Vec<f32> = (0..l * 2 * inner)
            .map(|i| {
                let (t, c) = (i / (2 * inner), i % hd);
                rnd() + ((t % 384 / 40) as f32 * 0.7 + c as f32 * 0.3).sin() * 1.5
            })
            .collect();
        let mut rows = vec![0u8; l * qkv * 2];
        let b = crate::st::bf16_bytes(&x);
        for t in 0..l {
            rows[t * qkv * 2..(t * qkv + 2 * inner) * 2].copy_from_slice(&b[t * 2 * inner * 2..(t + 1) * 2 * inner * 2]);
        }
        let buf = DevBuf::alloc(rows.len()).unwrap();
        buf.upload(0, &rows, &st).unwrap();
        let (q, kp) = (buf.ptr(), off(buf.ptr(), inner * 2));
        let ws = DevBuf::alloc(unsafe { crate::ffi::gpu_spark_reblock_bytes(video as i32, h as i32) } as usize).unwrap();
        let perm = DevBuf::alloc(h * video * 4).unwrap();
        let samples = hilbert_midpoints(grid, video / 64);
        let (levels, level_at) = spark_levels(video / 64);
        let bytes = |v: &[i32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let (sb, lb) = (DevBuf::alloc(samples.len() * 4).unwrap(), DevBuf::alloc(levels.len().max(2) * 4).unwrap());
        sb.upload(0, &bytes(&samples), &st).unwrap();
        lb.upload(0, &bytes(&levels), &st).unwrap();
        for i in 0..4 {
            let t0 = std::time::Instant::now();
            k!(gpu_spark_reblock(q, kp, qkv as i64, hd as i64, prefix as i32, video as i32, 0, h as i32, sb.ptr() as *const i32,
                samples.len() as i32, lb.ptr() as *const i32, level_at.as_ptr(), level_at.len() as i32 - 1, SPARK_RIDGE, ws.ptr(),
                perm.ptr() as *mut i32, s(&st)))
            .unwrap();
            st.sync().unwrap();
            eprintln!("reblock {i}: {:.2} ms", t0.elapsed().as_secs_f64() * 1e3);
        }
    }

    #[test]
    fn reused_condition_keys_attend_as_the_whole_layout() {
        crate::cuda::init(0).unwrap();
        let st = Stream::new().unwrap();
        let (h, hd, text, nc, rest) = (4usize, HD, 7usize, 70usize, 150usize);
        let (inner, qkv) = (h * hd, 3 * h * hd);
        let l = text + nc + rest;
        let lc = l - nc;
        let mut seed = 0x2545f491u32;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as f32 / u32::MAX as f32 * 2.0 - 1.0
        };
        let x: Vec<f32> = (0..l * qkv).map(|_| rnd()).collect();
        let table: Vec<f32> = (0..l * ROPE_PAIRS).flat_map(|_| {
            let a = rnd() * 3.0;
            [a.cos(), a.sin()]
        }).collect();
        let rope = DevBuf::alloc(table.len() * 4).unwrap();
        rope.upload(0, &f32_bytes(&table), &st).unwrap();
        let rope_rows = |buf: PM, first: usize, rows: usize, at: usize| {
            for col in [0, inner] {
                k!(gpu_rope_bf16(off(buf, (first * qkv + col) * 2), qkv as i64, hd as i64, null(), EPS, off(rope.ptr(), at * ROPE_PAIRS * 8), rows as i32, h as i32,
                    hd as i32, ROPE_PAIRS as i32, s(&st)))
                .unwrap();
            }
        };
        let attend = |buf: PM, lq: usize, lk: usize, int8: bool| -> Vec<f32> {
            let out = DevBuf::alloc(lq * inner * 2).unwrap();
            let ws = DevBuf::alloc(unsafe { crate::ffi::gpu_int8_attn_workspace(1, h as i32, h as i32, lk as i32, lk as i32) as usize }.max(h * lk * 4)).unwrap();
            let (hi, hs, sc, rs, bs) = (h as i32, hd as i64, 1.0 / (hd as f32).sqrt(), qkv as i64, (lk * qkv) as i64);
            let (kp, vp) = (off(buf, inner * 2), off(buf, 2 * inner * 2));
            let (ob, or) = ((lq * inner) as i64, inner as i64);
            if int8 {
                k!(gpu_int8_attn(buf, kp, vp, out.ptr(), ws.ptr(), 1, lq as i32, lk as i32, hi, hi, bs, rs, hs, bs, rs, hs, bs, rs, hs, ob, or, hs, sc, s(&st))).unwrap();
            } else {
                k!(gpu_flash_attn(buf, kp, vp, out.ptr(), ws.ptr(), 1, lq as i32, lk as i32, hi, hi, bs, rs, hs, bs, rs, hs, bs, rs, hs, ob, or, hs, sc, 0, s(&st))).unwrap();
            }
            let mut raw = vec![0u8; out.size()];
            out.download(0, &mut raw, &st).unwrap();
            raw.chunks_exact(2).map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32()).collect()
        };
        // the whole layout: [text | conditions | rest]
        let whole = DevBuf::alloc(l * qkv * 2).unwrap();
        whole.upload(0, &crate::st::bf16_bytes(&x), &st).unwrap();
        rope_rows(whole.ptr(), 0, l, 0);
        // the conditions' keys and values out to page-locked memory, as an evaluation that stores them does
        let cache = crate::cuda::PinnedBuf::alloc(nc * 2 * inner * 2).unwrap();
        whole.download_rows((text * qkv + inner) * 2, qkv * 2, &cache, 0, 2 * inner * 2, nc, &st).unwrap();
        // without them: [text | rest | their keys and values]
        let part = DevBuf::alloc(l * qkv * 2).unwrap();
        let bytes = crate::st::bf16_bytes(&x);
        part.upload(0, &bytes[..text * qkv * 2], &st).unwrap();
        part.upload(text * qkv * 2, &bytes[(text + nc) * qkv * 2..], &st).unwrap();
        rope_rows(part.ptr(), 0, text, 0);
        rope_rows(part.ptr(), text, rest, text + nc);
        part.upload_rows((lc * qkv + inner) * 2, qkv * 2, &cache, 0, 2 * inner * 2, nc, &st).unwrap();
        for int8 in [false, true] {
            let (a, b) = (attend(whole.ptr(), l, l, int8), attend(part.ptr(), lc, l, int8));
            let kept: Vec<f32> = a[..text * inner].iter().chain(&a[(text + nc) * inner..]).copied().collect();
            let scale = kept.iter().fold(0f32, |m, v| m.max(v.abs()));
            let worst = kept.iter().zip(&b).fold(0f32, |m, (p, q)| m.max((p - q).abs()));
            // the keys' order only changes the summation order, and int8's per-block key scales
            assert!(worst <= scale * if int8 { 0.05 } else { 0.01 }, "int8 {int8}: worst {worst} of {scale}");
        }
    }
}
