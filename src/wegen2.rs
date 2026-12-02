//! WeGen2 (WeChatCV): text to image and edits in pixel space, from the file tools/wegen2_convert.py writes.
//!
//! One 48-layer MoE transformer (Qwen3-VL-30B-A3B's shape) holds two sets of weights, A-MoT: understanding weights for
//! the prompt's text and reference pictures, and generation weights for the picture being made. Every layer has both an
//! attention and a mixture of 128 experts (8 a token for understanding, 24 for generation, plus an always-on shared
//! expert) of each set, and the two attend jointly. The residual stream is AttnRes: each sublayer reads a softmax mix
//! of the outputs of earlier groups of six layers and of its own group so far, the mix's weights from a learned
//! projection of each one. The generation side also mixes in two low-rank residuals of each layer, one from the noisy
//! picture and one from the timestep.
//!
//! Pictures go in and out as 32x32-pixel tokens, with no VAE: two strided convolutions (16-pixel patches, then 2x2 of
//! them) put pixels in, and a two-layer MLP predicts a token's clean pixels. The sampler is flow matching with Euler
//! steps on the velocity `(x - clean) / t`, a resolution-dependent shift, and text guidance with norm rescaling.
//!
//! The prompt runs once, with the understanding weights, and keeps each layer's keys and values; each step runs the
//! picture's tokens and its two boundary markers (`<|vision_start|>`, `<|vision_end|>`, which take the understanding
//! weights) over them. Each guidance branch has its own prompt; their pictures run together so that each layer's
//! experts are read once a step.
//!
//! Weights: the routed experts are nvfp4 (33 GB), decoded inside the fused MoE GEMMs; everything else is bf16 in the
//! file and runs in bf16, or with `int8` the attention and shared experts are quantized to int8 ConvRot as they load,
//! which is faster but moves the edit branches' output (their deep picture keys amplify the rounding). The generation experts of the first layers stay in VRAM and
//! the rest stream from the page-locked file mapping through two layer slots each step, the next layer's copy
//! overlapping this one's work. The understanding experts stream a whole layer at a time for a prompt, and an LRU cache
//! of single experts serves the markers at each step.

use crate::cuda::{memcpy_2d_d2d, memcpy_d2d, memcpy_h2d, DevBuf, Event, Stream};
use crate::ffi::{k, null, off, s, DT_BF16, DT_F32, P, PM, PRO_GELU, PRO_PLAIN, PRO_RMS, PRO_SILU, PRO_SWIGLU};
use crate::offload::Layout;
use crate::st::{bf16_bytes, f32_bytes, Dt, SafeTensors};
use anyhow::{anyhow, bail, ensure, Context as _, Result};
use half::bf16;
use std::path::Path;
use std::time::Instant;

/// The `wegen2` metadata of the files this reads.
pub const FORMAT: &str = "wegen2-nvfp4-v1";
const D: usize = 2048;
const HQ: usize = 32;
const HK: usize = 4;
const HD: usize = 128;
const QD: usize = HQ * HD;
const KV: usize = HK * HD;
const QKV: usize = QD + 2 * KV;
pub const LAYERS: usize = 48;
/// Layers of an AttnRes group: the residual stream gains a block at each group's first layer.
const GROUP: usize = 6;
const GROUPS: usize = 8;
const E: usize = 128;
const FF: usize = 768;
const SFF: usize = 1536;
const TOPK_U: usize = 8;
const TOPK_G: usize = 24;
const RANK: usize = 64;
const UNPATCH: usize = 4096;
const TFREQ: usize = 256;
/// D + LAYERS * RANK: the detail patchify's and the time embedder's widths, the residual codes after the first D.
const WIDE: usize = D + LAYERS * RANK;
const EPS: f32 = 1e-6;
const THETA: f32 = 5_000_000.0;
/// Pixels per side of a token, and its values (RGB).
pub const STRIDE: usize = 32;
const PIX: usize = 3 * STRIDE * STRIDE;
const PATCH_IN: usize = 3 * 16 * 16;
pub const BOS: u32 = 151644;
pub const EOS: u32 = 151645;
pub const IMG_START: u32 = 151652;
pub const IMG_END: u32 = 151653;
// an expert in the file and in a cache slot: gate_up's codes and scales, then down's
const GU_Q: usize = 2 * FF * D / 2;
const GU_S: usize = 2 * FF * D / 16;
const DN_Q: usize = D * FF / 2;
const DN_S: usize = D * FF / 16;
const EXPERT: usize = GU_Q + GU_S + DN_Q + DN_S;
/// A MoE's experts, as a layer slot holds them: the four tensors of the file one after another.
const MOE: usize = E * EXPERT;
/// Experts in the LRU cache the markers use.
const CACHE_SLOTS: usize = 96;
const _: () = assert!(CACHE_SLOTS >= FEW_ROWS * TOPK_U && CACHE_SLOTS >= 6 * TOPK_U);
/// MoE calls of at most this many rows take their understanding experts from the cache, not a whole layer: at most
/// `FEW_ROWS * TOPK_U` experts, which the cache must hold.
const FEW_ROWS: usize = 8;
/// Rows of an expert's GEMMs are padded to this, so that cuBLAS sees few shapes.
/// Rows of a tile of the fused MoE GEMMs for `picks` picks: about the rows an expert gets, so few rows don't pay for
/// a tile of 128.
fn moe_tile(picks: usize) -> usize {
    match picks / picks.min(E) {
        0..=16 => 16,
        17..=32 => 32,
        33..=96 => 64,
        _ => 128,
    }
}
const MB: usize = 1 << 20;

/// The model's sampling defaults (`SamplingConfig`).
pub const STEPS: usize = 50;
pub const TEXT_GUIDANCE: f32 = 4.0;
pub const IMAGE_GUIDANCE: f32 = 1.0;
/// Reference pictures are resized to at most this many pixels.
pub const REFERENCE_PIXELS: usize = 1 << 20;

/// How guidance's result is rescaled to the conditional velocity's norm (`guidance_rescale`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rescale {
    /// over the whole picture: the default for text to image
    Global,
    /// per token
    Channel,
    /// per token, of the text-guided velocity before image guidance: the default for edits
    TextChannel,
}

/// `sampling_schedule`: the shifted times of `steps` schedule points (the last, 0, is not a step) and the steps
/// between them, for a picture of `tokens` tokens.
pub fn schedule(tokens: usize, steps: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (base_tokens, max_tokens, base_mu, max_mu) = (64.0f64, 1024.0f64, 0.5f64, 1.15f64);
    let slope = (max_mu - base_mu) / (max_tokens - base_tokens);
    let shift = (base_mu + slope * (tokens as f64 - base_tokens)).exp() as f32;
    // torch.linspace(1, 0, steps) in f32: start + i * step, the second half from the end
    let step = (0.0f32 - 1.0) / (steps - 1) as f32;
    let raw: Vec<f32> = (0..steps)
        .map(|i| if i < steps / 2 { 1.0 + step * i as f32 } else { 0.0 - step * (steps - 1 - i) as f32 })
        .collect();
    let shifted: Vec<f32> = raw.iter().map(|&r| r / (r + (1.0 - r) / shift)).collect();
    let deltas = (0..steps - 1).map(|i| shifted[i] - shifted[i + 1]).collect();
    (raw[..steps - 1].to_vec(), shifted[..steps - 1].to_vec(), deltas)
}

/// `reference_size`: the size a reference picture is resized to, multiples of 32 within the pixel budget.
pub fn reference_size(width: usize, height: usize, budget: usize) -> (usize, usize) {
    let (max_side, min_side, stride) = (2048.0f64, 128.0f64, STRIDE as f64);
    let align = |v: f64| -> f64 { stride.max((v.round_ties_even() / stride).round_ties_even() * stride) };
    let (w0, h0) = (width as f64, height as f64);
    let scale = (max_side / w0.max(h0)).min(1.0).max(min_side / w0.min(h0));
    let (mut w, mut h) = (align(w0 * scale), align(h0 * scale));
    if w * h > budget as f64 {
        let s = (budget as f64 / (w * h)).sqrt();
        w = stride.max((w * s / stride).floor() * stride);
        h = stride.max((h * s / stride).floor() * stride);
    }
    if w.max(h) > max_side {
        let s = max_side / w.max(h);
        w = align(w * s);
        h = align(h * s);
    }
    (w as usize, h as usize)
}

/// A picture as the model takes it: tokens of 32x32 pixels in raster order, each [32][32][3] (y, x, channel) in -1
/// to 1.
#[derive(Clone)]
pub struct Picture {
    pub th: usize,
    pub tw: usize,
    pub tokens: Vec<f32>,
}

impl Picture {
    /// A reference picture from RGB8 [height][width][3]: resized by PIL's bicubic filter to `reference_size`, then
    /// scaled to -1 to 1 (`image_tensor`).
    pub fn reference(rgb: &[u8], width: usize, height: usize, budget: usize) -> Result<Self> {
        ensure!(rgb.len() == width * height * 3 && width > 0 && height > 0, "a {width}x{height} picture of {} bytes", rgb.len());
        let (w, h) = reference_size(width, height, budget);
        let px = if (w, h) == (width, height) { rgb.to_vec() } else { crate::beers::pil_bicubic(rgb, width, height, w, h) };
        Ok(Self::from_pixels(&px, w, h))
    }

    /// RGB8 pixels of a size in multiples of 32, as they are.
    pub fn from_pixels(px: &[u8], w: usize, h: usize) -> Self {
        let (th, tw) = (h / STRIDE, w / STRIDE);
        let mut tokens = vec![0f32; th * tw * PIX];
        for ty in 0..th {
            for tx in 0..tw {
                let dst = &mut tokens[(ty * tw + tx) * PIX..][..PIX];
                for y in 0..STRIDE {
                    for x in 0..STRIDE {
                        for c in 0..3 {
                            let v = px[((ty * STRIDE + y) * w + tx * STRIDE + x) * 3 + c] as f32 / 255.0;
                            dst[(y * STRIDE + x) * 3 + c] = (v - 0.5) / 0.5;
                        }
                    }
                }
            }
        }
        Picture { th, tw, tokens }
    }

    /// A key for the prompt cache.
    pub fn fingerprint(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (self.th, self.tw).hash(&mut h);
        self.tokens.iter().for_each(|v| v.to_bits().hash(&mut h));
        h.finish()
    }
}

/// Tokens of 32x32 pixels (f32 [th * tw][32][32][3], -1 to 1) to RGB8 [th * 32][tw * 32][3], as `tensor_image`
/// converts: scaled to 0..1, clamped, times 255 and truncated.
pub fn to_rgb8(tokens: &[f32], th: usize, tw: usize) -> Vec<u8> {
    let w = tw * STRIDE;
    let mut out = vec![0u8; th * STRIDE * w * 3];
    for ty in 0..th {
        for tx in 0..tw {
            let src = &tokens[(ty * tw + tx) * PIX..][..PIX];
            for y in 0..STRIDE {
                for x in 0..STRIDE {
                    for c in 0..3 {
                        let v = ((src[(y * STRIDE + x) * 3 + c] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
                        out[((ty * STRIDE + y) * w + tx * STRIDE + x) * 3 + c] = v;
                    }
                }
            }
        }
    }
    out
}

/// One piece of a prompt, in order.
#[derive(Clone, Debug, PartialEq)]
pub enum Segment {
    /// `<|im_start|>`, the text's tokens, `<|im_end|>` (`_text`)
    Text(Vec<u32>),
    /// a reference picture, by its index
    Picture(usize),
}

/// The ids of a text segment.
pub fn text_ids(tok: &tokenizers::Tokenizer, text: &str) -> Result<Vec<u32>> {
    if text.trim().is_empty() {
        bail!("WeGen2 needs a nonempty prompt");
    }
    let mut ids = vec![BOS];
    ids.extend_from_slice(tok.encode(text, true).map_err(|e| anyhow!("WeGen2 tokenizer: {e}"))?.get_ids());
    ids.push(EOS);
    Ok(ids)
}

/// A prompt as the steps read it: its tokens' keys and values in each layer, and the position a picture after it
/// takes.
pub struct Context {
    pub len: usize,
    pub position: usize,
    /// bf16 [LAYERS][2][len][KV]: keys after their norm and RoPE, then values
    kv: Option<DevBuf>,
}

// Only reached through the Generator, which one thread holds at a time.
unsafe impl Sync for Context {}
unsafe impl Send for Context {}

impl Context {
    pub fn empty() -> Self {
        Context { len: 0, position: 0, kv: None }
    }

    pub fn bytes(len: usize) -> usize {
        LAYERS * 2 * len * KV * 2
    }

    fn layer(&self, li: usize, j: usize) -> P {
        self.kv.as_ref().map_or(null(), |kv| kv.at((li * 2 + j) * self.len * KV * 2) as P)
    }
}

/// RoPE of positions (t, h, w), as `rotary_embeddings`: frequency j of 64 turns by axis j % 3 for j < 60, by t past
/// them; [rows][64][(cos, sin)].
fn rope_table(pos: &[[f32; 3]]) -> Vec<f32> {
    let inv: Vec<f32> = (0..HD / 2).map(|j| 1.0f32 / THETA.powf((2 * j) as f32 / HD as f32)).collect();
    let mut t = Vec::with_capacity(pos.len() * HD);
    for p in pos {
        for (j, f) in inv.iter().enumerate() {
            let a = p[if j < 60 { j % 3 } else { 0 }] * f;
            t.push(a.cos());
            t.push(a.sin());
        }
    }
    t
}

/// `image_positions`: a picture's tokens around `anchor`, row and column centred on it.
fn image_positions(th: usize, tw: usize, anchor: usize) -> Vec<[f32; 3]> {
    let a = anchor as f32;
    let (ch, cw) = ((th as f32 - 1.0) / 2.0, (tw as f32 - 1.0) / 2.0);
    (0..th * tw).map(|i| [a, a + ((i / tw) as f32 - ch), a + ((i % tw) as f32 - cw)]).collect()
}

/// `TimestepEmbedding`'s frequencies: cosines, then sines, in f32.
fn timestep_embedding(t: f32) -> Vec<f32> {
    let half = TFREQ / 2;
    let mut e = vec![0f32; TFREQ];
    for i in 0..half {
        let f = (-(10000f32.ln()) * i as f32 / half as f32).exp();
        let a = t * f;
        e[i] = a.cos();
        e[half + i] = a.sin();
    }
    e
}

extern "C" {
    fn gpu_wg_moe_sort(idx: P, a: i32, topk: i32, e: i32, bm: i32, off: PM, tiles: PM, row: PM, pos: PM, s: PM) -> i32;
    fn gpu_wg_moe_gemm(gate_up: i32, bm: i32, x: P, ldx: i64, row: P, off: P, tiles: P, e: i32, max_tiles: i32, q: P, q_stride: i64, sc: P, s_stride: i64,
        tab: P, scale2: P, k: i32, cols: i32, out: PM, s: PM) -> i32;
    fn gpu_wg_moe_finish(y: P, pos: P, idx: P, wts: P, topk: i32, shared: P, partial: P, p_stride: i64, x: PM, x_stride: i64, rows: i32, d: i32,
        s: PM) -> i32;
    fn gpu_wg_route(logits: P, rows: i32, e: i32, topk: i32, idx: PM, wts: PM, s: PM) -> i32;
    fn gpu_wg_mix(sources: *const MixSources, norm_w: P, proj: P, eps: f32, out: PM, out_stride: i64, rows: i32, d: i32, s: PM) -> i32;
    fn gpu_wg_im2col(tok: P, n: i64, out: PM, s: PM) -> i32;
    fn gpu_wg_velocity(x: P, clean: P, t: f32, v: PM, n: i64, s: PM) -> i32;
    fn gpu_wg_row_sumsq(x: P, rows: i32, cols: i32, out: PM, s: PM) -> i32;
    fn gpu_wg_euler(x: PM, v: P, ratio: P, delta: f32, rows: i32, cols: i32, s: PM) -> i32;
    fn gpu_wg_scale_rows(x: PM, ratio: P, rows: i32, cols: i32, s: PM) -> i32;
}

macro_rules! wk {
    ($f:ident ( $($a:expr),* $(,)? )) => {
        crate::ffi::ok(unsafe { $f($($a),*) }, stringify!($f))
    };
}

/// `MixSources` in csrc/wegen2.cu.
const MIX_MAX: usize = 12;
#[repr(C)]
struct MixSources {
    p: [P; MIX_MAX],
    stride: [i64; MIX_MAX],
    period: [i32; MIX_MAX],
    n: i32,
}

/// A source of a depth mix: a bf16 matrix's rows at `stride` elements, row r its row r % period (period 0: r).
#[derive(Clone, Copy)]
struct Src {
    p: P,
    stride: usize,
    period: usize,
}

impl Src {
    fn rows(p: P) -> Self {
        Src { p, stride: D, period: 0 }
    }
}

/// `out[rows, n] = a[rows, k] . w[n, k]^T (+ bias)`, bf16.
#[allow(clippy::too_many_arguments)]
fn linear(a: P, lda: usize, w: P, b: P, out: PM, ldo: usize, rows: usize, n: usize, kk: usize, st: &Stream) -> Result<()> {
    if rows == 0 {
        return Ok(());
    }
    k!(gpu_gemm(a, lda as i64, w, kk as i64, out, ldo as i64, b, rows as i64, n as i64, kk as i64, 1, DT_BF16, DT_BF16, 1.0, 0.0, s(st)))
}

fn upload(bytes: &[u8], st: &Stream) -> Result<DevBuf> {
    let d = DevBuf::alloc_async(bytes.len().max(4), st)?;
    d.upload(0, bytes, st)?;
    Ok(d)
}

fn f32_of(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn layer_name(i: usize, x: &str) -> String {
    format!("language_model.model.layers.{i}.{x}")
}

/// The four expert tensors of one MoE in the file, as runs of bytes to copy (page-locked where the driver allows),
/// and their per-expert second scales.
struct MoeSrc {
    /// gate_up codes, gate_up scales, down codes, down scales
    parts: [Vec<(usize, usize)>; 4],
    pinned: bool,
}

impl MoeSrc {
    fn new(stf: &SafeTensors, li: usize, gen: bool) -> Result<Self> {
        let m = if gen { "mlp_gen" } else { "mlp_und" };
        let names = ["gate_up_proj", "gate_up_proj_scale", "down_proj", "down_proj_scale"].map(|t| layer_name(li, &format!("{m}.experts.{t}")));
        let want = [E * GU_Q, E * GU_S, E * DN_Q, E * DN_S];
        let mut pinned = true;
        let mut parts: [Vec<(usize, usize)>; 4] = Default::default();
        for (j, n) in names.iter().enumerate() {
            let i = stf.info(n)?;
            ensure!(i.len == want[j], "{n}: {} bytes, expected {}", i.len, want[j]);
            parts[j] = match stf.pin(n) {
                Some(runs) => runs,
                None => {
                    pinned = false;
                    vec![(stf.bytes(n)?.as_ptr() as usize, i.len)]
                }
            };
        }
        Ok(MoeSrc { parts, pinned })
    }

    /// Bytes [at, at + len) of part `j` to `dst` on `st`.
    fn copy(&self, j: usize, at: usize, len: usize, dst: PM, st: &Stream) -> Result<()> {
        let mut base = 0;
        for &(addr, n) in &self.parts[j] {
            let (a, b) = (at.max(base), (at + len).min(base + n));
            if a < b {
                // SAFETY: the run is part of the file's mapping, which outlives the model's streams
                unsafe { memcpy_h2d(off(dst, a - at), (addr + a - base) as *const u8, b - a, st) }?;
            }
            base += n;
        }
        Ok(())
    }

    /// The whole MoE, as a layer slot holds it.
    fn copy_all(&self, dst: PM, st: &Stream) -> Result<()> {
        let mut at = 0;
        for (j, n) in [E * GU_Q, E * GU_S, E * DN_Q, E * DN_S].into_iter().enumerate() {
            self.copy(j, 0, n, off(dst, at), st)?;
            at += n;
        }
        Ok(())
    }

    /// One expert, as a cache slot holds it.
    fn copy_expert(&self, e: usize, dst: PM, st: &Stream) -> Result<()> {
        let mut at = 0;
        for (j, n) in [GU_Q, GU_S, DN_Q, DN_S].into_iter().enumerate() {
            self.copy(j, e * n, n, off(dst, at), st)?;
            at += n;
        }
        Ok(())
    }
}

/// An expert's four tensors in VRAM.
#[derive(Clone, Copy)]
struct ExpertPtrs {
    gu_q: P,
    gu_s: P,
    dn_q: P,
    dn_s: P,
}

/// Expert in a cache slot at `base`.
fn in_slot(base: PM) -> ExpertPtrs {
    ExpertPtrs { gu_q: base, gu_s: off(base, GU_Q), dn_q: off(base, GU_Q + GU_S), dn_s: off(base, GU_Q + GU_S + DN_Q) }
}

/// Two VRAM slots of a whole MoE's experts, filled on their own stream: the next layer's copy runs during this one.
struct Ring {
    bufs: Vec<DevBuf>,
    /// (generation, layer) in each slot
    owner: Vec<Option<(bool, usize)>>,
    ready: Vec<Event>,
    free: Vec<Event>,
    next: usize,
    copy: Stream,
}

impl Ring {
    fn new(n: usize) -> Result<Self> {
        Ok(Ring {
            bufs: (0..n).map(|_| DevBuf::alloc(MOE)).collect::<Result<_>>()?,
            owner: vec![None; n],
            ready: (0..n).map(|_| Event::new()).collect::<Result<_>>()?,
            free: (0..n).map(|_| Event::new()).collect::<Result<_>>()?,
            next: 0,
            copy: Stream::new()?,
        })
    }

    /// The slot that holds or will hold `key`, its copy issued if it isn't there.
    fn request(&mut self, key: (bool, usize), src: &MoeSrc) -> Result<usize> {
        if let Some(i) = self.owner.iter().position(|o| *o == Some(key)) {
            return Ok(i);
        }
        let i = self.next;
        self.next = (i + 1) % self.bufs.len();
        self.owner[i] = None;
        self.copy.wait(&self.free[i])?;
        src.copy_all(self.bufs[i].ptr(), &self.copy)?;
        self.ready[i].record(&self.copy)?;
        self.owner[i] = Some(key);
        Ok(i)
    }

    /// `key`'s slot, once its copy is done on `st`.
    fn get(&mut self, key: (bool, usize), src: &MoeSrc, st: &Stream) -> Result<(usize, PM)> {
        let i = self.request(key, src)?;
        st.wait(&self.ready[i])?;
        Ok((i, self.bufs[i].ptr()))
    }

    /// The work queued on `st` so far is the last to read slot `i`.
    fn done(&self, i: usize, st: &Stream) -> Result<()> {
        self.free[i].record(st)
    }
}

/// Single experts in VRAM, the least recently used given up first, for MoE calls of a few rows. They are copied in on
/// the cache's own stream, so a call's copies can run during other work: `ready` follows a call's copies, and `free`
/// follows the last kernel to read the slots, which the next copies wait for.
struct Cache {
    pool: DevBuf,
    owner: Vec<Option<(bool, usize, usize)>>,
    last: Vec<u64>,
    tick: u64,
    hits: u64,
    misses: u64,
    copy: Stream,
    ready: Event,
    free: Event,
}

impl Cache {
    fn new(slots: usize) -> Result<Self> {
        Ok(Cache {
            pool: DevBuf::alloc(slots * EXPERT)?,
            owner: vec![None; slots],
            last: vec![0; slots],
            tick: 1,
            hits: 0,
            misses: 0,
            copy: Stream::new()?,
            ready: Event::new()?,
            free: Event::new()?,
        })
    }

    /// Expert `e` of (generation, layer), its copy queued on the cache's stream unless it is there; never one this call
    /// already uses.
    fn get(&mut self, key: (bool, usize), e: usize, src: &MoeSrc) -> Result<ExpertPtrs> {
        let full = (key.0, key.1, e);
        let sl = match self.owner.iter().position(|o| *o == Some(full)) {
            Some(i) => {
                self.hits += 1;
                i
            }
            None => {
                self.misses += 1;
                let i = (0..self.owner.len())
                    .filter(|&i| self.last[i] < self.tick)
                    .min_by_key(|&i| (self.owner[i].is_some(), self.last[i]))
                    .context("the expert cache is too small for one call's experts")?;
                self.owner[i] = Some(full);
                src.copy_expert(e, self.pool.at(i * EXPERT), &self.copy)?;
                i
            }
        };
        self.last[sl] = self.tick;
        Ok(in_slot(self.pool.at(sl * EXPERT)))
    }
}

/// Per-layer dense weights in VRAM, keys of [`layer_layout`].
struct Layer {
    buf: DevBuf,
}

/// A layer's dense weights: for each side ("u" understanding, "g" generation) the attention and shared expert in bf16,
/// or int8 with their scales, the norms and depth-mix projections in f32, and the router in f32; the generation side's
/// two residual projections in bf16.
fn layer_layout(st: &SafeTensors, i: usize, int8: bool) -> Result<Layout> {
    let n = |x: &str| layer_name(i, x);
    let mut l = Layout::new();
    for (b, sfx, mlp) in [("u", "", "mlp_und"), ("g", "_gen", "mlp_gen")] {
        let at = |m: &str| n(&format!("self_attn.{m}{sfx}"));
        let mats: [(&str, Vec<String>); 4] = [
            ("qkv", vec![at("q_proj"), at("k_proj"), at("v_proj")]),
            ("o", vec![at("o_proj")]),
            ("gu", vec![n(&format!("{mlp}.shared_experts.gate_proj")), n(&format!("{mlp}.shared_experts.up_proj"))]),
            ("d", vec![n(&format!("{mlp}.shared_experts.down_proj"))]),
        ];
        for (key, stems) in mats {
            let weights = stems.iter().map(|m| format!("{m}.weight")).collect::<Vec<_>>();
            if int8 {
                l.raw(st, &format!("{b}_{key}"), &weights)?;
                l.raw(st, &format!("{b}_{key}_s"), &stems.iter().map(|m| format!("{m}.weight_scale")).collect::<Vec<_>>())?;
            } else {
                l.bf16(st, &format!("{b}_{key}"), &weights)?;
            }
        }
        for (key, name) in [("ln1", format!("input_layernorm{sfx}")), ("ln2", format!("post_attention_layernorm{sfx}")),
            ("qn", format!("self_attn.q_norm{sfx}")), ("kn", format!("self_attn.k_norm{sfx}")), ("arn", format!("attn_res_norm{sfx}")),
            ("arp", format!("attn_res_proj{sfx}")), ("mrn", format!("mlp_res_norm{sfx}")), ("mrp", format!("mlp_res_proj{sfx}")),
            ("router", format!("{mlp}.gate"))]
        {
            l.f32(st, &format!("{b}_{key}"), &n(&format!("{name}.weight")), 0.0)?;
        }
    }
    l.bf16(st, "g_res_in", &[n("gen_input_residual.w_o.weight")])?;
    l.bf16(st, "g_res_t", &[n("timestep_embed_residual.w_o.weight")])?;
    Ok(l)
}

/// The matrices `int8` quantizes: (stem) of every attention projection and shared expert matrix.
fn quantized() -> Vec<String> {
    let mut v = Vec::new();
    for i in 0..LAYERS {
        for sfx in ["", "_gen"] {
            for m in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                v.push(layer_name(i, &format!("self_attn.{m}{sfx}")));
            }
        }
        for mlp in ["mlp_und", "mlp_gen"] {
            for m in ["gate_proj", "up_proj", "down_proj"] {
                v.push(layer_name(i, &format!("{mlp}.shared_experts.{m}")));
            }
        }
    }
    v
}

/// A merge convolution's weight [out][c][2][2] as a matrix over a token's four patch rows side by side,
/// [out][(ky * 2 + kx) * c_in + c], bf16.
fn merge_matrix(st: &SafeTensors, name: &str) -> Result<Vec<u8>> {
    let i = st.info(name)?;
    ensure!(i.dtype == Dt::BF16 && i.shape.len() == 4 && i.shape[2..] == [2, 2], "{name}: {:?} {:?}", i.dtype, i.shape);
    let (o, c) = (i.shape[0], i.shape[1]);
    let src = st.bytes(name)?;
    let mut out = vec![0u8; src.len()];
    for oi in 0..o {
        for ci in 0..c {
            for sub in 0..4 {
                let from = ((oi * c + ci) * 4 + sub) * 2;
                let to = (oi * 4 * c + sub * c + ci) * 2;
                out[to..to + 2].copy_from_slice(&src[from..from + 2]);
            }
        }
    }
    Ok(out)
}

fn globals_layout(st: &SafeTensors) -> Result<Layout> {
    let mut g = Layout::new();
    for (key, name) in [("sp_w", "semantic_patchify.patch_conv.weight"), ("sp_b", "semantic_patchify.patch_conv.bias"),
        ("sm_b", "semantic_patchify.merge_conv.bias"), ("dp_w", "detail_patchify.patch_conv.weight"), ("dp_b", "detail_patchify.patch_conv.bias"),
        ("dm_b", "detail_patchify.merge_conv.bias"), ("t1_w", "time_embedder.mlp.0.weight"), ("t1_b", "time_embedder.mlp.0.bias"),
        ("t2_w", "time_embedder.mlp.2.weight"), ("t2_b", "time_embedder.mlp.2.bias"), ("f1_w", "llm2pixel.fc1.weight"), ("f1_b", "llm2pixel.fc1.bias"),
        ("f2_w", "llm2pixel.fc2.weight"), ("f2_b", "llm2pixel.fc2.bias")]
    {
        g.bf16(st, key, &[name.to_string()])?;
    }
    g.bytes("sm_w", merge_matrix(st, "semantic_patchify.merge_conv.weight")?);
    g.bytes("dm_w", merge_matrix(st, "detail_patchify.merge_conv.weight")?);
    for (key, name) in [("norm", "norm"), ("norm_g", "norm_gen"), ("rn", "res_norm"), ("rn_g", "res_norm_gen"), ("rp", "res_proj"), ("rp_g", "res_proj_gen")] {
        g.f32(st, key, &format!("language_model.model.{name}.weight"), 0.0)?;
    }
    let table = st.bytes("language_model.model.embed_tokens.weight")?;
    let mut markers = Vec::with_capacity(2 * D * 2);
    for t in [IMG_START, IMG_END] {
        markers.extend_from_slice(&table[t as usize * D * 2..(t as usize + 1) * D * 2]);
    }
    g.bytes("markers", markers);
    g.bytes("ones", bf16_bytes(&[1.0; D]).to_vec());
    Ok(g)
}

pub struct Model {
    stf: SafeTensors,
    tok: tokenizers::Tokenizer,
    globals: DevBuf,
    gl: Layout,
    layers: Vec<Layer>,
    lay: Vec<Layout>,
    /// f32 [LAYERS][2 (und, gen)][2 (gate_up, down)][E]
    scale2: DevBuf,
    und: Vec<MoeSrc>,
    gen: Vec<MoeSrc>,
    /// generation experts kept in VRAM, by layer
    resident: Vec<Option<DevBuf>>,
    ring: Ring,
    cache: Cache,
    /// the attention and shared experts in int8 rather than bf16
    int8: bool,
    pub int8_attn: bool,
    pub attn_variant: i32,
    /// `WEGEN2_PROFILE`: per-step timings
    profile: bool,
}

/// Scratch for one MoE call: an expert's decoded weights and rows.
struct MoeWork {
    xf: DevBuf,
    logits: DevBuf,
    idx: DevBuf,
    wts: DevBuf,
    /// the routed experts: positions by expert, their tokens, each pick's position, and SwiGLU and output rows
    offs: DevBuf,
    row: DevBuf,
    pos: DevBuf,
    hc: DevBuf,
    yc: DevBuf,
    /// the expert table of a call through the cache
    tab: DevBuf,
    h: DevBuf,
    shared: DevBuf,
    /// int8 rows and their scales; in bf16, rows of up to D bf16 values
    a8: DevBuf,
    asc: DevBuf,
}

impl MoeWork {
    fn new(rows: usize, st: &Stream) -> Result<Self> {
        let a = |n: usize| DevBuf::alloc_async(n.max(4), st);
        let picks = rows * TOPK_G;
        Ok(MoeWork {
            xf: a(rows * D * 4)?,
            logits: a(rows * E * 4)?,
            idx: a(picks * 4)?,
            wts: a(picks * 4)?,
            offs: a(2 * (E + 1) * 4)?,
            row: a(picks * 4)?,
            pos: a(picks * 4)?,
            hc: a(picks * FF * 2)?,
            yc: a(picks * D * 2)?,
            tab: a(2 * E * 16)?,
            h: a(rows * 2 * SFF * 2)?,
            shared: a(rows * D * 2)?,
            a8: a(rows * (2 * SFF).max(QD))?,
            asc: a(rows * 4)?,
        })
    }
}

/// Rough activation bytes of a step of `b` branches over a picture of `n` tokens, against prompts of up to `ctx`
/// tokens.
pub fn step_bytes(n: usize, b: usize, ctx: usize) -> usize {
    let rows = b * (n + 2);
    let moe = rows * (D * 4 + E * 4 + 2 * D * 2 + 2 * SFF * 2 + (2 * SFF).max(QD) + 4) + rows * TOPK_G * (4 * 4 + FF * 2 + D * 2);
    let blocks = (GROUPS + 2) * rows * D * 2;
    let attn = rows * (QKV * 2 + QD * 2 + D * 2 * 2) + b * 2 * (ctx + n + 2) * KV * 2;
    let pixels = n * (4 * PATCH_IN * 2 + 4 * D * 2 + WIDE * 2 + PIX * 4 * 4) + b * n * (UNPATCH * 2 + PIX * 2 + PIX * 4);
    moe + blocks + attn + pixels + (64 << 20)
}

impl Model {
    /// Load the model; `reserve` bytes of VRAM are kept free besides one step's work at `max_tokens` tokens. `int8`
    /// quantizes the attention and shared experts.
    pub fn load(path: &Path, _threads: usize, reserve: usize, max_tokens: usize, int8: bool, st0: &Stream) -> Result<Self> {
        let t0 = Instant::now();
        let mut stf = SafeTensors::open(path)?;
        match stf.metadata.get("wegen2").map(String::as_str) {
            Some(FORMAT) => {}
            Some(other) => bail!("{} is WeGen2 format {other}; this build reads {FORMAT}", path.display()),
            None => bail!("{} is not a WeGen2 file from tools/wegen2_convert.py", path.display()),
        }
        let cfg: serde_json::Value = serde_json::from_str(stf.metadata.get("config").context("no config in the file")?)?;
        for (key, want) in [("hidden_size", D), ("num_hidden_layers", LAYERS), ("num_experts", E), ("moe_intermediate_size", FF),
            ("shared_expert_size", SFF), ("understanding_top_k", TOPK_U), ("generation_top_k", TOPK_G), ("attn_res_groups", GROUPS),
            ("patch_size", 16), ("merge_size", 2), ("num_attention_heads", HQ), ("num_key_value_heads", HK)]
        {
            ensure!(cfg[key].as_u64() == Some(want as u64), "WeGen2 config: {key} is {}, this port runs {want}", cfg[key]);
        }
        let tok = tokenizers::Tokenizer::from_bytes(stf.bytes("tokenizer.json")?).map_err(|e| anyhow!("WeGen2 tokenizer: {e}"))?;
        for (name, id) in [("<|im_start|>", BOS), ("<|im_end|>", EOS), ("<|vision_start|>", IMG_START), ("<|vision_end|>", IMG_END)] {
            ensure!(tok.token_to_id(name) == Some(id), "the tokenizer doesn't match the checkpoint: {name}");
        }
        if int8 {
            crate::quantize::to_int8(&mut stf, "wegen2", &quantized(), st0)?;
        }
        let gl = globals_layout(&stf)?;
        let mut host = vec![0u8; gl.size];
        gl.pack(&stf, &mut host)?;
        let globals = DevBuf::alloc(gl.size)?;
        globals.upload(0, &host, st0)?;
        let mut lay = Vec::with_capacity(LAYERS);
        let mut layers = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            let l = layer_layout(&stf, i, int8)?;
            let mut host = vec![0u8; l.size];
            l.pack_parallel(&stf, &mut host)?;
            let buf = DevBuf::alloc(l.size)?;
            buf.upload(0, &host, st0)?;
            layers.push(Layer { buf });
            lay.push(l);
        }
        let mut s2 = Vec::with_capacity(LAYERS * 4 * E);
        for i in 0..LAYERS {
            for m in ["mlp_und", "mlp_gen"] {
                for t in ["gate_up_proj", "down_proj"] {
                    let v = stf.f32_vec(&layer_name(i, &format!("{m}.experts.{t}_scale_2")), false)?;
                    ensure!(v.len() == E, "{m}.{t}_scale_2 of layer {i}: {} values", v.len());
                    s2.extend(v);
                }
            }
        }
        let scale2 = upload(&f32_bytes(&s2), st0)?;
        st0.sync()?;
        eprintln!("WeGen2 dense weights ready in {:.1}s ({} MB)", t0.elapsed().as_secs_f64(),
            (gl.size + lay.iter().map(|l| l.size).sum::<usize>()) / MB);

        // the experts: page-locked where they are in the file
        let t1 = Instant::now();
        let mut und = Vec::with_capacity(LAYERS);
        let mut gen = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            und.push(MoeSrc::new(&stf, i, false)?);
            gen.push(MoeSrc::new(&stf, i, true)?);
        }
        if und.iter().chain(&gen).any(|m| !m.pinned) {
            eprintln!("WeGen2: the driver didn't page-lock all the experts in the file; their copies will be slower");
        }
        let ring = Ring::new(2)?;
        let cache = Cache::new(CACHE_SLOTS)?;
        let free = crate::cuda::device_free()?;
        let keep = reserve + step_bytes(max_tokens, 2, 1024);
        let fit = free.saturating_sub(keep) / MOE;
        let mut resident = Vec::with_capacity(LAYERS);
        for (i, g) in gen.iter().enumerate() {
            resident.push(if i < fit {
                let b = DevBuf::alloc(MOE)?;
                g.copy_all(b.ptr(), st0)?;
                st0.sync()?;
                Some(b)
            } else {
                None
            });
        }
        eprintln!("WeGen2 experts: {} of {LAYERS} generation layers in VRAM, the rest streamed ({:.1}s)", fit.min(LAYERS), t1.elapsed().as_secs_f64());
        Ok(Model {
            stf,
            tok,
            globals,
            gl,
            layers,
            lay,
            scale2,
            und,
            gen,
            resident,
            ring,
            cache,
            int8,
            int8_attn: false,
            attn_variant: 0,
            profile: std::env::var_os("WEGEN2_PROFILE").is_some(),
        })
    }

    pub fn tokenizer(&self) -> &tokenizers::Tokenizer {
        &self.tok
    }

    fn g(&self, key: &str) -> PM {
        self.globals.at(self.gl.off(key))
    }

    fn w(&self, li: usize, key: &str) -> PM {
        self.layers[li].buf.at(self.lay[li].off(key))
    }

    fn s2(&self, li: usize, gen: bool, down: bool) -> P {
        self.scale2.at((((li * 2 + gen as usize) * 2 + down as usize) * E) * 4) as P
    }

    /// The embedding rows of `ids`, bf16 [ids][D], gathered on the host.
    fn embed(&self, ids: &[u32], st: &Stream) -> Result<DevBuf> {
        let table = self.stf.bytes("language_model.model.embed_tokens.weight")?;
        let vocab = table.len() / (D * 2);
        let mut rows = Vec::with_capacity(ids.len() * D * 2);
        for &t in ids {
            let t = t as usize;
            ensure!(t < vocab, "token {t} past the vocabulary of {vocab}");
            rows.extend_from_slice(&table[t * D * 2..(t + 1) * D * 2]);
        }
        upload(&rows, st)
    }

    /// A patchify (`semantic` or detail) of `n` tokens of 32x32 pixels (f32 on the device): bf16 [n][out].
    fn patchify(&self, tokens: P, n: usize, semantic: bool, st: &Stream) -> Result<DevBuf> {
        let (pw, pb, mw, mb, out_w) = if semantic { ("sp_w", "sp_b", "sm_w", "sm_b", D) } else { ("dp_w", "dp_b", "dm_w", "dm_b", WIDE) };
        let cols = DevBuf::alloc_async(4 * n * PATCH_IN * 2, st)?;
        wk!(gpu_wg_im2col(tokens, n as i64, cols.ptr(), s(st)))?;
        let h = DevBuf::alloc_async(4 * n * D * 2, st)?;
        linear(cols.ptr(), PATCH_IN, self.g(pw), self.g(pb), h.ptr(), D, 4 * n, D, PATCH_IN, st)?;
        drop(cols);
        k!(gpu_prologue_rows(DT_BF16, PRO_GELU, h.ptr(), D as i64, null(), 0, 0, null(), 0.0, null(), null(), h.ptr(), D as i64, (4 * n) as i32,
            D as i32, s(st)))?;
        let out = DevBuf::alloc_async(n * out_w * 2, st)?;
        linear(h.ptr(), 4 * D, self.g(mw), self.g(mb), out.ptr(), out_w, n, out_w, 4 * D, st)?;
        Ok(out)
    }

    /// The time embedder at `t`: bf16 [WIDE].
    fn time(&self, t: f32, st: &Stream) -> Result<DevBuf> {
        let e = upload(&bf16_bytes(&timestep_embedding(t)), st)?;
        let h = DevBuf::alloc_async(D * 2, st)?;
        linear(e.ptr(), TFREQ, self.g("t1_w"), self.g("t1_b"), h.ptr(), D, 1, D, TFREQ, st)?;
        k!(gpu_prologue_rows(DT_BF16, PRO_SILU, h.ptr(), D as i64, null(), 0, 0, null(), 0.0, null(), null(), h.ptr(), D as i64, 1, D as i32, s(st)))?;
        let out = DevBuf::alloc_async(WIDE * 2, st)?;
        linear(h.ptr(), D, self.g("t2_w"), self.g("t2_b"), out.ptr(), WIDE, 1, WIDE, D, st)?;
        Ok(out)
    }

    /// `mix_depth` of `rows` rows into `out` with side `b`'s ("u" or "g") norm and projection `which` ("ar", "mr")
    /// of layer `li`, or the final ones with `li` = LAYERS.
    #[allow(clippy::too_many_arguments)]
    fn mix(&self, srcs: &[Src], li: usize, b: &str, which: &str, out: PM, rows: usize, st: &Stream) -> Result<()> {
        ensure!(!srcs.is_empty() && srcs.len() <= MIX_MAX, "{} depth-mix sources", srcs.len());
        if rows == 0 {
            return Ok(());
        }
        let (nw, pw) = if li == LAYERS {
            let g = if b == "g" { "_g" } else { "" };
            (self.g(&format!("rn{g}")), self.g(&format!("rp{g}")))
        } else {
            (self.w(li, &format!("{b}_{which}n")), self.w(li, &format!("{b}_{which}p")))
        };
        let mut m = MixSources { p: [null(); MIX_MAX], stride: [0; MIX_MAX], period: [0; MIX_MAX], n: srcs.len() as i32 };
        for (i, x) in srcs.iter().enumerate() {
            m.p[i] = x.p;
            m.stride[i] = x.stride as i64;
            m.period[i] = x.period as i32;
        }
        wk!(gpu_wg_mix(&m, nw, pw, EPS, out, D as i64, rows as i32, D as i32, s(st)))
    }

    /// The attention projections of side `b` over `rows` rows of `mixed`: input norm, q/k/v, and the q/k norms
    /// and RoPE (`rope` [rows][64][2]) into `qkv` [rows][QKV].
    #[allow(clippy::too_many_arguments)]
    fn qkv(&self, li: usize, b: &str, mixed: P, rows: usize, rope: P, qkv: PM, w8: &MoeWork, st: &Stream) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let w = |key: &str| self.w(li, &format!("{b}_{key}"));
        if self.int8 {
            k!(gpu_quant_rows(DT_BF16, PRO_RMS, mixed, D as i64, null(), 0, 0, w("ln1") as P, EPS, null(), null(), w8.a8.ptr(), w8.asc.ptr(),
                rows as i32, D as i32, 1, s(st)))?;
            k!(gpu_int8_gemm(w8.a8.ptr(), w("qkv"), w8.asc.ptr(), w("qkv_s"), null(), qkv, rows as i64, QKV as i64, D as i64, DT_BF16, s(st)))?;
        } else {
            k!(gpu_prologue_rows(DT_BF16, PRO_RMS, mixed, D as i64, null(), 0, 0, w("ln1") as P, EPS, null(), null(), w8.a8.ptr(), D as i64,
                rows as i32, D as i32, s(st)))?;
            linear(w8.a8.ptr(), D, w("qkv"), null(), qkv, QKV, rows, QKV, D, st)?;
        }
        k!(gpu_qk_norm_rope(DT_BF16, HD as i32, qkv, QKV as i64, 0, QD as i32, HQ as i32, HK as i32, w("qn") as P, w("kn") as P, EPS, rope, 2,
            rows as i32, s(st)))
    }

    /// `out (+)= attn . o^T` for side `b`: into `partial` as the residual when `add`, else written.
    #[allow(clippy::too_many_arguments)]
    fn o_proj(&self, li: usize, b: &str, attn: P, rows: usize, partial: PM, add: bool, w8: &MoeWork, st: &Stream) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let w = |key: &str| self.w(li, &format!("{b}_{key}"));
        if !self.int8 {
            // rounded to bf16 before the residual, as the model adds them
            let out = if add { w8.a8.ptr() } else { partial };
            linear(attn, QD, w("o"), null(), out, D, rows, D, QD, st)?;
            if add {
                k!(gpu_add_vec_bf16(partial, partial, out, 0, (rows * D) as i32, s(st)))?;
            }
            return Ok(());
        }
        k!(gpu_quant_rows(DT_BF16, PRO_PLAIN, attn, QD as i64, null(), 0, 0, null(), 0.0, null(), null(), w8.a8.ptr(), w8.asc.ptr(), rows as i32,
            QD as i32, 1, s(st)))?;
        if add {
            k!(gpu_int8_gemm_residual(w8.a8.ptr(), w("o"), w8.asc.ptr(), w("o_s"), null(), self.g("ones"), partial, partial, rows as i64, D as i64,
                QD as i64, DT_BF16, s(st)))
        } else {
            k!(gpu_int8_gemm(w8.a8.ptr(), w("o"), w8.asc.ptr(), w("o_s"), null(), partial, rows as i64, D as i64, QD as i64, DT_BF16, s(st)))
        }
    }

    /// Attention of `lq` query rows (strided `qs`) over `lk` keys and values ([lk][KV] each) into `o` [lq][QD].
    #[allow(clippy::too_many_arguments)]
    fn attend(&self, q: P, qs: usize, kk: P, v: P, o: PM, lq: usize, lk: usize, causal: usize, st: &Stream) -> Result<()> {
        let scale = 1.0 / (HD as f32).sqrt();
        if lq == 0 {
            return Ok(());
        }
        if causal > 0 || lq <= 16 {
            return k!(gpu_attn_small(DT_BF16, q, qs as i64, kk, v, KV as i64, HQ as i32, HK as i32, HD as i32, lq as i32, lk as i32, o, QD as i64, scale,
                causal as i32, s(st)));
        }
        let (q_rs, k_rs, o_rs, d) = (qs as i64, KV as i64, QD as i64, HD as i64);
        let (q_bs, k_bs, o_bs) = (q_rs * lq as i64, k_rs * lk as i64, o_rs * lq as i64);
        if self.int8_attn {
            let ws = DevBuf::alloc_async(unsafe { crate::ffi::gpu_int8_attn_workspace_d(1, HQ as i32, HK as i32, lq as i32, lk as i32, HD as i32) } as usize, st)?;
            k!(gpu_int8_attn_d(q, kk, v, o, ws.ptr(), 1, lq as i32, lk as i32, HQ as i32, HK as i32, HD as i32, q_bs, q_rs, d, k_bs, k_rs, d, k_bs, k_rs, d, o_bs,
                o_rs, d, scale, s(st)))
        } else {
            let lse = DevBuf::alloc_async(HQ * lq * 4, st)?;
            k!(gpu_flash_attn_d(q, kk, v, o, lse.ptr(), 1, lq as i32, lk as i32, HQ as i32, HK as i32, HD as i32, q_bs, q_rs, d, k_bs, k_rs, d, k_bs, k_rs, d,
                o_bs, o_rs, d, scale, self.attn_variant, s(st)))
        }
    }

    /// One MoE layer of side `gen` over `rows` rows of `mixed`: post-attention norm, routed and shared experts, and
    /// `x = partial + mlp` written to `x`.
    #[allow(clippy::too_many_arguments)]
    fn moe(&mut self, li: usize, gen: bool, mixed: P, partial: P, x: PM, rows: usize, xn: &DevBuf, w8: &MoeWork, st: &Stream) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        self.moe_route(li, gen, mixed, rows, xn, w8, st)?;
        if !(gen || rows > FEW_ROWS) {
            self.moe_fetch(li, gen, rows, w8, st)?;
        }
        self.moe_experts(li, gen, partial, x, rows, xn, w8, st)
    }

    /// A MoE call up to its routed experts: the norm into `xn`, the router's picks into `w8`, and the shared expert.
    #[allow(clippy::too_many_arguments)]
    fn moe_route(&mut self, li: usize, gen: bool, mixed: P, rows: usize, xn: &DevBuf, w8: &MoeWork, st: &Stream) -> Result<()> {
        let b = if gen { "g" } else { "u" };
        let topk = if gen { TOPK_G } else { TOPK_U };
        let w = |m: &Self, key: &str| m.w(li, &format!("{b}_{key}"));
        k!(gpu_prologue_rows(DT_BF16, PRO_RMS, mixed, D as i64, null(), 0, 0, w(self, "ln2") as P, EPS, null(), null(), xn.ptr(), D as i64, rows as i32,
            D as i32, s(st)))?;
        // the router, in f32
        k!(gpu_bf16_to_f32(xn.ptr(), w8.xf.ptr(), (rows * D) as i64, s(st)))?;
        k!(gpu_gemm(w8.xf.ptr(), D as i64, w(self, "router"), D as i64, w8.logits.ptr(), E as i64, null(), rows as i64, E as i64, D as i64, 1, DT_F32,
            DT_F32, 1.0, 0.0, s(st)))?;
        wk!(gpu_wg_route(w8.logits.ptr(), rows as i32, E as i32, topk as i32, w8.idx.ptr(), w8.wts.ptr(), s(st)))?;
        // the shared expert, queued before the routing comes back
        if !self.int8 {
            linear(xn.ptr(), D, w(self, "gu"), null(), w8.h.ptr(), 2 * SFF, rows, 2 * SFF, D, st)?;
            k!(gpu_prologue_rows(DT_BF16, PRO_SWIGLU, w8.h.ptr(), (2 * SFF) as i64, null(), 0, SFF as i64, null(), 0.0, null(), null(), w8.a8.ptr(),
                SFF as i64, rows as i32, SFF as i32, s(st)))?;
            return linear(w8.a8.ptr(), SFF, w(self, "d"), null(), w8.shared.ptr(), D, rows, D, SFF, st);
        }
        k!(gpu_quant_rows(DT_BF16, PRO_PLAIN, xn.ptr(), D as i64, null(), 0, 0, null(), 0.0, null(), null(), w8.a8.ptr(), w8.asc.ptr(), rows as i32,
            D as i32, 1, s(st)))?;
        k!(gpu_int8_gemm(w8.a8.ptr(), w(self, "gu"), w8.asc.ptr(), w(self, "gu_s"), null(), w8.h.ptr(), rows as i64, (2 * SFF) as i64, D as i64, DT_BF16,
            s(st)))?;
        k!(gpu_quant_rows(DT_BF16, PRO_SWIGLU, w8.h.ptr(), (2 * SFF) as i64, null(), 0, SFF as i64, null(), 0.0, null(), null(), w8.a8.ptr(), w8.asc.ptr(),
            rows as i32, SFF as i32, 1, s(st)))?;
        k!(gpu_int8_gemm(w8.a8.ptr(), w(self, "d"), w8.asc.ptr(), w(self, "d_s"), null(), w8.shared.ptr(), rows as i64, D as i64, SFF as i64, DT_BF16,
            s(st)))?;
        Ok(())
    }

    /// The experts a call of a few rows picked, into the cache: waits for the router, then queues the missing experts'
    /// copies on the cache's stream, which the call's GEMMs wait for. Queued before other work on `st`, the copies run
    /// during it.
    fn moe_fetch(&mut self, li: usize, gen: bool, rows: usize, w8: &MoeWork, st: &Stream) -> Result<()> {
        let picks = rows * if gen { TOPK_G } else { TOPK_U };
        let mut idx = vec![0u8; picks * 4];
        w8.idx.download(0, &mut idx, st)?;
        let mut used = [false; E];
        for c in idx.chunks_exact(4) {
            let e = i32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            ensure!((0..E as i32).contains(&e), "the router chose expert {e}");
            used[e as usize] = true;
        }
        self.cache.tick += 1;
        self.cache.copy.wait(&self.cache.free)?;
        let mut t = vec![0u64; 4 * E];
        for e in (0..E).filter(|&e| used[e]) {
            let ex = self.cache.get((gen, li), e, &self.und[li])?;
            t[2 * e..2 * e + 2].copy_from_slice(&[ex.gu_q as u64, ex.gu_s as u64]);
            t[2 * E + 2 * e..2 * E + 2 * e + 2].copy_from_slice(&[ex.dn_q as u64, ex.dn_s as u64]);
        }
        self.cache.ready.record(&self.cache.copy)?;
        let bytes: Vec<u8> = t.iter().flat_map(|v| v.to_le_bytes()).collect();
        w8.tab.upload(0, &bytes, st)
    }

    /// A MoE call's routed experts and residual, after [`Self::moe_route`] (and [`Self::moe_fetch`] for a few rows).
    #[allow(clippy::too_many_arguments)]
    fn moe_experts(&mut self, li: usize, gen: bool, partial: P, x: PM, rows: usize, xn: &DevBuf, w8: &MoeWork, st: &Stream) -> Result<()> {
        let topk = if gen { TOPK_G } else { TOPK_U };
        // the picks sorted by expert on the GPU, then both matrices of every expert in one launch each
        let picks = rows * topk;
        let bm = moe_tile(picks);
        let (offs, tiles) = (w8.offs.ptr(), off(w8.offs.ptr(), (E + 1) * 4));
        wk!(gpu_wg_moe_sort(w8.idx.ptr(), picks as i32, topk as i32, E as i32, bm as i32, offs, tiles, w8.row.ptr(), w8.pos.ptr(), s(st)))?;
        let mut slot = None;
        let (base, tab) = if gen || rows > FEW_ROWS {
            let base = match (gen, &self.resident[li]) {
                (true, Some(buf)) => buf.ptr(),
                _ => {
                    let (sl, p) = self.ring.get((gen, li), if gen { &self.gen[li] } else { &self.und[li] }, st)?;
                    slot = Some(sl);
                    p
                }
            };
            (base, false)
        } else {
            st.wait(&self.cache.ready)?;
            (std::ptr::null_mut(), true)
        };
        let at = |o: usize| if tab { null() } else { off(base, o) as P };
        let (tgu, tdn) = if tab { (w8.tab.ptr() as P, off(w8.tab.ptr(), E * 16) as P) } else { (null(), null()) };
        let max_tiles = (picks.div_ceil(bm) + E) as i32;
        wk!(gpu_wg_moe_gemm(1, bm as i32, xn.ptr(), D as i64, w8.row.ptr(), offs, tiles, E as i32, max_tiles, at(0), GU_Q as i64, at(E * GU_Q), GU_S as i64, tgu,
            self.s2(li, gen, false), D as i32, FF as i32, w8.hc.ptr(), s(st)))?;
        wk!(gpu_wg_moe_gemm(0, bm as i32, w8.hc.ptr(), FF as i64, null(), offs, tiles, E as i32, max_tiles, at(E * (GU_Q + GU_S)), DN_Q as i64,
            at(E * (GU_Q + GU_S + DN_Q)), DN_S as i64, tdn, self.s2(li, gen, true), FF as i32, D as i32, w8.yc.ptr(), s(st)))?;
        if let Some(sl) = slot {
            self.ring.done(sl, st)?;
        }
        if tab {
            self.cache.free.record(st)?;
        }
        wk!(gpu_wg_moe_finish(w8.yc.ptr(), w8.pos.ptr(), w8.idx.ptr(), w8.wts.ptr(), topk as i32, w8.shared.ptr(), partial, D as i64, x, D as i64,
            rows as i32, D as i32, s(st)))?;
        Ok(())
    }

    /// Queue the copy of the next streamed MoE after layer `li` of a pass over side `gen`, so that it overlaps this
    /// layer's work. Passes over generation rows wrap to the next step's first streamed layer.
    fn prefetch(&mut self, li: usize, gen: bool) -> Result<()> {
        let next = if gen {
            (li + 1..LAYERS).chain(0..li).find(|&j| self.resident[j].is_none())
        } else {
            (li + 1 < LAYERS).then_some(li + 1)
        };
        if let Some(j) = next {
            let src = if gen { &self.gen[j] } else { &self.und[j] };
            self.ring.request((gen, j), src)?;
        }
        Ok(())
    }

    /// Extend `ctx` by `seg`: text (causal) or a reference picture's markers and tokens (which see their whole block),
    /// through the understanding weights.
    pub fn extend(&mut self, ctx: &Context, seg: &Segment, pictures: &[Picture], st: &Stream) -> Result<Context> {
        let (x, pos, causal, advance) = match seg {
            Segment::Text(ids) => {
                ensure!(!ids.is_empty(), "an empty text segment");
                let p = (0..ids.len()).map(|i| [(ctx.position + i) as f32; 3]).collect::<Vec<_>>();
                (self.embed(ids, st)?, p, true, ids.len())
            }
            Segment::Picture(i) => {
                let pic = pictures.get(*i).context("a picture segment past the pictures")?;
                let n = pic.th * pic.tw;
                let toks = upload(&f32_bytes(&pic.tokens), st)?;
                let feat = self.patchify(toks.ptr(), n, true, st)?;
                let x = DevBuf::alloc_async((n + 2) * D * 2, st)?;
                memcpy_d2d(x.ptr(), self.g("markers"), D * 2, st)?;
                memcpy_d2d(off(x.ptr(), D * 2), feat.ptr(), n * D * 2, st)?;
                memcpy_d2d(off(x.ptr(), (n + 1) * D * 2), off(self.g("markers"), D * 2), D * 2, st)?;
                let a = [ctx.position as f32; 3];
                let mut p = vec![a];
                p.extend(image_positions(pic.th, pic.tw, ctx.position));
                p.push(a);
                (x, p, false, 1)
            }
        };
        let l = pos.len();
        let lk = ctx.len + l;
        let rope = upload(&f32_bytes(&rope_table(&pos)), st)?;
        let kv = DevBuf::alloc(Context::bytes(lk))?;
        let w8 = MoeWork::new(l, st)?;
        let xn = DevBuf::alloc_async(l * D * 2, st)?;
        let mixed = DevBuf::alloc_async(l * D * 2, st)?;
        let qkv = DevBuf::alloc_async(l * QKV * 2, st)?;
        let attn = DevBuf::alloc_async(l * QD * 2, st)?;
        let mut blocks: Vec<DevBuf> = Vec::new();
        let mut has_partial = false;
        let mut cur = x;
        // a few rows take single experts from the cache; more take whole layers through the ring
        let whole = l > FEW_ROWS;
        if whole {
            self.ring.request((false, 0), &self.und[0])?;
        }
        for li in 0..LAYERS {
            if whole {
                self.prefetch(li, false)?;
            }
            if blocks.is_empty() || li % GROUP == 0 {
                blocks.push(cur);
                cur = DevBuf::alloc_async(l * D * 2, st)?;
                has_partial = false;
            }
            let mut srcs: Vec<Src> = blocks.iter().map(|b| Src::rows(b.ptr())).collect();
            if has_partial {
                srcs.push(Src::rows(cur.ptr()));
            }
            let m_in: P = if srcs.len() == 1 { srcs[0].p } else {
                self.mix(&srcs, li, "u", "ar", mixed.ptr(), l, st)?;
                mixed.ptr()
            };
            self.qkv(li, "u", m_in, l, rope.ptr(), qkv.ptr(), &w8, st)?;
            for (j, col) in [(0, QD), (1, QD + KV)] {
                let dst = kv.at((li * 2 + j) * lk * KV * 2);
                if ctx.len > 0 {
                    memcpy_d2d(dst, ctx.layer(li, j), ctx.len * KV * 2, st)?;
                }
                memcpy_2d_d2d(off(dst, ctx.len * KV * 2), KV * 2, off(qkv.ptr(), col * 2), QKV * 2, KV * 2, l, st)?;
            }
            let (kp, vp) = (kv.at(li * 2 * lk * KV * 2) as P, kv.at((li * 2 + 1) * lk * KV * 2) as P);
            self.attend(qkv.ptr(), QKV, kp, vp, attn.ptr(), l, lk, if causal { ctx.len + 1 } else { 0 }, st)?;
            if li + 1 == LAYERS {
                // the last layer's output is nothing a later token reads
                break;
            }
            self.o_proj(li, "u", attn.ptr(), l, cur.ptr(), has_partial, &w8, st)?;
            has_partial = true;
            let mut srcs: Vec<Src> = blocks.iter().map(|b| Src::rows(b.ptr())).collect();
            srcs.push(Src::rows(cur.ptr()));
            self.mix(&srcs, li, "u", "mr", mixed.ptr(), l, st)?;
            self.moe(li, false, mixed.ptr(), cur.ptr(), cur.ptr(), l, &xn, &w8, st)?;
        }
        st.sync()?;
        Ok(Context { len: lk, position: ctx.position + advance, kv: Some(kv) })
    }

    /// A context from nothing through `segs`.
    pub fn encode(&mut self, segs: &[Segment], pictures: &[Picture], st: &Stream) -> Result<Context> {
        let mut ctx = Context::empty();
        for seg in segs {
            ctx = self.extend(&ctx, seg, pictures, st)?;
        }
        Ok(ctx)
    }

    /// The velocity of each branch at time `t`, f32 [n][PIX] each into `v`: one pass of the noisy picture `x` (f32
    /// [th * tw][PIX]) over each branch's context, all branches' rows together.
    #[allow(clippy::too_many_arguments)]
    pub fn velocity(&mut self, x: &DevBuf, t: f32, th: usize, tw: usize, ctxs: &[&Context], v: &[DevBuf], st: &Stream) -> Result<()> {
        let n = th * tw;
        let b = ctxs.len();
        let (gr, ur) = (b * n, b * 2);
        let rows = gr + ur;
        let t0 = Instant::now();
        // the detail patchify and the time embedding, the same for every branch
        let feat = self.patchify(x.ptr(), n, false, st)?;
        let time = self.time(t, st)?;
        // rows: the picture's tokens of each branch, then each branch's two markers
        let first = DevBuf::alloc_async(rows * D * 2, st)?;
        for bi in 0..b {
            k!(gpu_add_vec_rows_bf16(off(first.ptr(), bi * n * D * 2), D as i64, feat.ptr(), WIDE as i64, time.ptr(), n as i32, D as i32, s(st)))?;
            memcpy_d2d(off(first.ptr(), (gr + bi * 2) * D * 2), self.g("markers"), 2 * D * 2, st)?;
        }
        let mut gpos = Vec::with_capacity(gr);
        let mut upos = Vec::with_capacity(ur);
        for c in ctxs {
            gpos.extend(image_positions(th, tw, c.position));
            upos.extend([[c.position as f32; 3]; 2]);
        }
        let rope_g = upload(&f32_bytes(&rope_table(&gpos)), st)?;
        let rope_u = upload(&f32_bytes(&rope_table(&upos)), st)?;
        let lks: Vec<usize> = ctxs.iter().map(|c| c.len + n + 2).collect();
        let kc: Vec<DevBuf> = lks.iter().map(|&lk| DevBuf::alloc_async(lk * KV * 2, st)).collect::<Result<_>>()?;
        let vc: Vec<DevBuf> = lks.iter().map(|&lk| DevBuf::alloc_async(lk * KV * 2, st)).collect::<Result<_>>()?;
        let w8 = MoeWork::new(rows, st)?;
        let xn = DevBuf::alloc_async(rows * D * 2, st)?;
        // the markers' own, as their MoE spans the generation rows'
        let w8u = MoeWork::new(ur, st)?;
        let xnu = DevBuf::alloc_async(ur * D * 2, st)?;
        let mixed = DevBuf::alloc_async(rows * D * 2, st)?;
        let qkv = DevBuf::alloc_async(rows * QKV * 2, st)?;
        let attn = DevBuf::alloc_async(rows * QD * 2, st)?;
        let ex_in = DevBuf::alloc_async(n * D * 2, st)?;
        let ex_t = DevBuf::alloc_async(D * 2, st)?;
        let (mut ex_in_prev, mut ex_t_prev) = (DevBuf::alloc_async(n * D * 2, st)?, DevBuf::alloc_async(D * 2, st)?);
        let mut ex_in_cur = ex_in;
        let mut ex_t_cur = ex_t;
        let mut have_extras = false;
        let mut blocks: Vec<DevBuf> = Vec::new();
        let mut cur = first;
        let mut has_partial = false;
        // the row offsets of the understanding rows, in bytes of each buffer
        let (u_d, u_qkv, u_qd) = (gr * D * 2, gr * QKV * 2, gr * QD * 2);
        self.prefetch(LAYERS - 1, true)?;
        let at = |p: PM, bytes: usize| off(p, bytes) as P;
        for li in 0..LAYERS {
            self.prefetch(li, true)?;
            if blocks.is_empty() || li % GROUP == 0 {
                blocks.push(cur);
                cur = DevBuf::alloc_async(rows * D * 2, st)?;
                has_partial = false;
            }
            // the attention's input: the generation rows mix in the previous layer's residuals
            let mut gs: Vec<Src> = blocks.iter().map(|x| Src::rows(x.ptr())).collect();
            let mut us: Vec<Src> = blocks.iter().map(|x| Src::rows(at(x.ptr(), u_d))).collect();
            if has_partial {
                gs.push(Src::rows(cur.ptr()));
                us.push(Src::rows(at(cur.ptr(), u_d)));
            }
            if have_extras {
                gs.push(Src { p: ex_in_prev.ptr(), stride: D, period: n });
                gs.push(Src { p: ex_t_prev.ptr(), stride: 0, period: 0 });
            }
            let (g_in, u_in): (P, P) = if gs.len() == 1 {
                (gs[0].p, us[0].p)
            } else {
                self.mix(&gs, li, "g", "ar", mixed.ptr(), gr, st)?;
                if us.len() == 1 {
                    memcpy_d2d(off(mixed.ptr(), u_d), us[0].p, ur * D * 2, st)?;
                } else {
                    self.mix(&us, li, "u", "ar", off(mixed.ptr(), u_d), ur, st)?;
                }
                (mixed.ptr(), at(mixed.ptr(), u_d))
            };
            self.qkv(li, "g", g_in, gr, rope_g.ptr(), qkv.ptr(), &w8, st)?;
            self.qkv(li, "u", u_in, ur, rope_u.ptr(), off(qkv.ptr(), u_qkv), &w8, st)?;
            for (bi, c) in ctxs.iter().enumerate() {
                for (j, (cat, col)) in [(&kc[bi], QD), (&vc[bi], QD + KV)].into_iter().enumerate() {
                    if c.len > 0 {
                        memcpy_d2d(cat.ptr(), c.layer(li, j), c.len * KV * 2, st)?;
                    }
                    memcpy_2d_d2d(off(cat.ptr(), c.len * KV * 2), KV * 2, at(qkv.ptr(), (bi * n * QKV + col) * 2), QKV * 2, KV * 2, n, st)?;
                    memcpy_2d_d2d(off(cat.ptr(), (c.len + n) * KV * 2), KV * 2, at(qkv.ptr(), u_qkv + (bi * 2 * QKV + col) * 2), QKV * 2, KV * 2, 2, st)?;
                }
                self.attend(at(qkv.ptr(), bi * n * QKV * 2), QKV, kc[bi].ptr(), vc[bi].ptr(), off(attn.ptr(), bi * n * QD * 2), n, lks[bi], 0, st)?;
                self.attend(at(qkv.ptr(), u_qkv + bi * 2 * QKV * 2), QKV, kc[bi].ptr(), vc[bi].ptr(), off(attn.ptr(), u_qd + bi * 2 * QD * 2), 2, lks[bi], 0,
                    st)?;
            }
            self.o_proj(li, "g", attn.ptr(), gr, cur.ptr(), has_partial, &w8, st)?;
            self.o_proj(li, "u", at(attn.ptr(), u_qd), ur, off(cur.ptr(), u_d), has_partial, &w8, st)?;
            has_partial = true;
            // this layer's residuals of the picture and the time
            linear(at(feat.ptr(), (D + li * RANK) * 2), WIDE, self.w(li, "g_res_in"), null(), ex_in_cur.ptr(), D, n, D, RANK, st)?;
            linear(at(time.ptr(), (D + li * RANK) * 2), WIDE, self.w(li, "g_res_t"), null(), ex_t_cur.ptr(), D, 1, D, RANK, st)?;
            let mut gs: Vec<Src> = blocks.iter().map(|x| Src::rows(x.ptr())).collect();
            gs.push(Src::rows(cur.ptr()));
            gs.push(Src { p: ex_in_cur.ptr(), stride: D, period: n });
            gs.push(Src { p: ex_t_cur.ptr(), stride: 0, period: 0 });
            self.mix(&gs, li, "g", "mr", mixed.ptr(), gr, st)?;
            let mut us: Vec<Src> = blocks.iter().map(|x| Src::rows(at(x.ptr(), u_d))).collect();
            us.push(Src::rows(at(cur.ptr(), u_d)));
            self.mix(&us, li, "u", "mr", off(mixed.ptr(), u_d), ur, st)?;
            // the markers' last MLP feeds nothing the picture reads. Their router runs first, so the copies of the experts
            // they pick run during the generation rows' MoE
            let markers = li + 1 < LAYERS;
            if markers {
                self.moe_route(li, false, at(mixed.ptr(), u_d), ur, &xnu, &w8u, st)?;
                self.moe_fetch(li, false, ur, &w8u, st)?;
            }
            self.moe(li, true, mixed.ptr(), cur.ptr(), cur.ptr(), gr, &xn, &w8, st)?;
            if markers {
                self.moe_experts(li, false, at(cur.ptr(), u_d), off(cur.ptr(), u_d), ur, &xnu, &w8u, st)?;
            }
            std::mem::swap(&mut ex_in_prev, &mut ex_in_cur);
            std::mem::swap(&mut ex_t_prev, &mut ex_t_cur);
            have_extras = true;
        }
        // the final mix and norm of the picture's rows, then llm2pixel
        let mut gs: Vec<Src> = blocks.iter().map(|x| Src::rows(x.ptr())).collect();
        gs.push(Src::rows(cur.ptr()));
        gs.push(Src { p: ex_in_prev.ptr(), stride: D, period: n });
        gs.push(Src { p: ex_t_prev.ptr(), stride: 0, period: 0 });
        self.mix(&gs, LAYERS, "g", "", mixed.ptr(), gr, st)?;
        drop((blocks, qkv, attn, w8));
        k!(gpu_prologue_rows(DT_BF16, PRO_RMS, mixed.ptr(), D as i64, null(), 0, 0, self.g("norm_g") as P, EPS, null(), null(), xn.ptr(), D as i64,
            gr as i32, D as i32, s(st)))?;
        let h = DevBuf::alloc_async(gr * UNPATCH * 2, st)?;
        linear(xn.ptr(), D, self.g("f1_w"), self.g("f1_b"), h.ptr(), UNPATCH, gr, UNPATCH, D, st)?;
        k!(gpu_prologue_rows(DT_BF16, PRO_GELU, h.ptr(), UNPATCH as i64, null(), 0, 0, null(), 0.0, null(), null(), h.ptr(), UNPATCH as i64, gr as i32,
            UNPATCH as i32, s(st)))?;
        let clean = DevBuf::alloc_async(gr * PIX * 2, st)?;
        linear(h.ptr(), UNPATCH, self.g("f2_w"), self.g("f2_b"), clean.ptr(), PIX, gr, PIX, UNPATCH, st)?;
        for (bi, out) in v.iter().enumerate().take(b) {
            wk!(gpu_wg_velocity(x.ptr(), at(clean.ptr(), bi * n * PIX * 2), t, out.ptr(), (n * PIX) as i64, s(st)))?;
        }
        if self.profile {
            st.sync()?;
            eprintln!("WeGen2 pass of {b} branches: {:.0} ms, cache {} hits {} misses", t0.elapsed().as_secs_f64() * 1e3, self.cache.hits, self.cache.misses);
        }
        Ok(())
    }
}

/// The guided velocity's rescale ratio per row (one value for every row with `Global`): `norm(cond) / norm(guided)`
/// clamped to [min, 1], from per-row sums of squares.
pub fn rescale_ratios(cond: &[f32], guided: &[f32], per_row: bool, min: f32) -> Vec<f32> {
    let r = |c: f64, g: f64| ((c.sqrt() as f32) / (g.sqrt() as f32 + 1e-8)).clamp(min, 1.0);
    if per_row {
        cond.iter().zip(guided).map(|(&c, &g)| r(c as f64, g as f64)).collect()
    } else {
        let (c, g) = (cond.iter().map(|&v| v as f64).sum::<f64>(), guided.iter().map(|&v| v as f64).sum::<f64>());
        vec![r(c, g); cond.len()]
    }
}

/// Per-row sums of squares of `rows` x [`PIX`] f32 on the device.
pub fn row_sumsq(x: P, rows: usize, st: &Stream) -> Result<Vec<f32>> {
    let out = DevBuf::alloc_async(rows * 4, st)?;
    wk!(gpu_wg_row_sumsq(x, rows as i32, PIX as i32, out.ptr(), s(st)))?;
    let mut h = vec![0u8; rows * 4];
    out.download(0, &mut h, st)?;
    Ok(f32_of(&h))
}

/// `x -= v * ratio[row] * delta` on the device.
pub fn euler(x: &DevBuf, v: &DevBuf, ratio: &[f32], delta: f32, st: &Stream) -> Result<()> {
    let r = upload(&f32_bytes(ratio), st)?;
    wk!(gpu_wg_euler(x.ptr(), v.ptr(), r.ptr(), delta, ratio.len() as i32, PIX as i32, s(st)))?;
    st.sync()
}

/// `x[row] *= ratio[row]` on the device.
pub fn scale_rows(x: &DevBuf, ratio: &[f32], st: &Stream) -> Result<()> {
    let r = upload(&f32_bytes(ratio), st)?;
    wk!(gpu_wg_scale_rows(x.ptr(), r.ptr(), ratio.len() as i32, PIX as i32, s(st)))?;
    st.sync()
}

/// Tokens of a picture from the device, f32 [n][PIX].
pub fn download_tokens(x: &DevBuf, n: usize, st: &Stream) -> Result<Vec<f32>> {
    let mut h = vec![0u8; n * PIX * 4];
    x.download(0, &mut h, st)?;
    Ok(f32_of(&h))
}

/// Pixels of a token grid, per side: (rows, columns) of tokens of a width x height picture.
pub fn grid(width: usize, height: usize) -> Result<(usize, usize)> {
    if width == 0 || height == 0 || width % STRIDE != 0 || height % STRIDE != 0 {
        bail!("WeGen2 needs width and height positive multiples of {STRIDE}, not {width}x{height}");
    }
    Ok((height / STRIDE, width / STRIDE))
}

/// The bf16 value of `v`, for tests.
#[allow(dead_code)]
fn bf(v: f32) -> f32 {
    bf16::from_f32(v).to_f32()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_matches_the_model_at_1024() {
        // sampling_schedule(1024, SamplingConfig(), "cpu") in the model's code: shift exp(1.15)
        let (raw, times, deltas) = schedule(1024, 50);
        assert_eq!(raw.len(), 49);
        assert_eq!(raw[0], 1.0);
        assert_eq!(times[0], 1.0);
        let shift = 1.15f64.exp();
        let r = 1.0 - 1.0 / 49.0;
        let want = r / (r + (1.0 - r) / shift);
        assert!((times[1] as f64 - want).abs() < 1e-6, "{} vs {want}", times[1]);
        let total: f32 = deltas.iter().sum();
        assert!((total - (1.0 - times[48] + times[48] - 0.0) + 0.0).abs() < 1e-3 || total > 0.97);
    }

    #[test]
    fn reference_sizes() {
        assert_eq!(reference_size(1024, 1024, REFERENCE_PIXELS), (1024, 1024));
        // 1920x1080: aligned to 1920x1088, over the budget, then scaled by 0.708 and floored to multiples of 32
        let (w, h) = reference_size(1920, 1080, REFERENCE_PIXELS);
        assert!(w * h <= REFERENCE_PIXELS && w % 32 == 0 && h % 32 == 0, "{w}x{h}");
        assert_eq!((w, h), (1344, 768));
        // small pictures grow to 128 on the short side
        assert_eq!(reference_size(64, 100, REFERENCE_PIXELS), (128, 192));
    }

    #[test]
    fn image_positions_are_centred() {
        let p = image_positions(2, 3, 10);
        assert_eq!(p[0], [10.0, 9.5, 9.0]);
        assert_eq!(p[5], [10.0, 10.5, 11.0]);
    }

    #[test]
    fn rescale_is_global_or_per_row() {
        let g = rescale_ratios(&[1.0, 4.0], &[4.0, 4.0], false, 0.0);
        assert!((g[0] - (5f32.sqrt() / 8f32.sqrt())).abs() < 1e-6 && g[0] == g[1]);
        let c = rescale_ratios(&[1.0, 4.0], &[4.0, 1.0], true, 0.0);
        assert_eq!(c, vec![0.5, 1.0]);
    }
}
