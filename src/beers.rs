//! Beers-CPT (ernie-research's `cheers_v2`): a Qwen3-VL 4B that draws in pixel space with no VAE. At every step the
//! noisy picture, 16-pixel patches of RGB, goes through the model's own Qwen3-VL vision tower, whose merged tokens take
//! the image tokens' place after the prompt in the language model. The language model's last states at those tokens go
//! through a low-resolution diffusion head (on the 2x2-merged grid), are unmerged to one row per patch and mixed with the
//! vision tower's patch embedding (HiGate), then a high-resolution head and a small transformer over the patches predict
//! the clean picture. The sampler is flow matching, Euler on that prediction, with the model's two-end-dense schedule.
//!
//! The prompt runs once: text attends causally and each reference picture's image tokens see their whole block, so its
//! keys and values are the same at every step. Only the time token and the picture's tokens run at each step, attending
//! to them, as the model's own `_gen_step_forward` does.
//!
//! The weights load from the release's two bf16 shards, read in place, with every large matrix quantized to int8
//! ConvRot as it loads; they run W8A8 with bf16 activations. The model's own code runs everything in bf16.

use crate::cuda::{memcpy_2d_d2d, memcpy_d2d, DevBuf, Stream};
use crate::ffi::{k, null, off, s, DT_BF16, DT_F32, P, PM, PRO_GELU, PRO_GELU_TANH, PRO_LN_AFFINE, PRO_PLAIN, PRO_RMS, PRO_SILU, PRO_SWIGLU};
use crate::offload::{plan, Layout, WeightSet};
use crate::st::{bf16_bytes, f32_bytes, SafeTensors};
use crate::tokenizer::Tokenizer;
use anyhow::{bail, Context, Result};
use half::bf16;
use std::path::{Path, PathBuf};
use std::sync::Arc;

// the language model: Qwen3-VL 4B's
const D: usize = 2560;
const FF: usize = 9728;
const HQ: usize = 32;
const HK: usize = 8;
const HD: usize = 128;
const KV: usize = HK * HD;
const QKV: usize = HQ * HD + 2 * KV;
pub const LAYERS: usize = 36;
const EPS: f32 = 1e-6;

// the vision tower
const VD: usize = 1024;
const VFF: usize = 4096;
const VH: usize = 16;
const VHD: usize = 64;
const VDEPTH: usize = 24;
/// Pixels per patch, and per side of a token of the language model (2 x 2 patches).
pub const PATCH: usize = 16;
pub const TOKEN: usize = 32;
/// Values of a patch: RGB, 16 x 16.
const PIX: usize = 3 * PATCH * PATCH;
const POS_SIDE: usize = 48;

// the diffusion heads: (width, heads, kv heads, head width, layers)
const LOW: Head = Head { d: 2560, h: 32, hk: 8, hd: 80, layers: 4, prefix: "diffusion_head_low.diffusion_head_a" };
const HIGH: Head = Head { d: 1024, h: 16, hk: 16, hd: 64, layers: 6, prefix: "diffusion_head_high.diffusion_head_a" };
const POST: Head = Head { d: 768, h: 16, hk: 16, hd: 48, layers: 3, prefix: "diffusion_head_high_post.layers" };
/// The low head's output per merged token: 2 x 2 patches of the high head's width.
const LOW_OUT: usize = 4 * 1024;
/// Width of the two time embeddings, and of the time token's frequencies.
const TDIM: usize = 1024;
const TT_FREQ: usize = 256;
/// HiGate's gate_fc2 output, padded.
const GATE_ROWS: usize = 8;
/// nn.LayerNorm's default, which HiGate's norms keep.
const LN_EPS: f32 = 1e-5;

pub const IMAGE_PAD: u32 = 151655;
pub const BOI: u32 = 151652;
pub const EOI: u32 = 151653;
pub const TIME: u32 = 151661;
pub const IM_START: u32 = 151644;
pub const IM_END: u32 = 151645;
const USER: u32 = 872;
const ASSISTANT: u32 = 77091;
const NEWLINE: u32 = 198;

/// The model's instruction before a text-to-image prompt. Its code picks one of its training prefixes at random; this is
/// the first English one.
pub const INSTRUCTION: &str = "Generate an image based on the following description: ";
/// `FlowMatchScheduler.sigma_min`.
const SIGMA_MIN: f64 = 0.003 / 1.002;
/// The model card's defaults: text to image, and edits.
pub const GENERATE: Defaults = Defaults { shift: 3.0, cfg: 4.0 };
pub const EDIT: Defaults = Defaults { shift: 6.0, cfg: 6.0 };
pub const IMAGE_CFG: f32 = 1.25;
pub const KAPPA: f64 = 0.35;
pub const STEPS: usize = 75;
/// The reference picture's pixel bounds, as the model runs. preprocessor_config.json says 65536 to 16777216, but the
/// slow Qwen2VLImageProcessor of transformers 4.57 (which the model's requirements pin) drops a config's `size` for its
/// own defaults, 56 * 56 to 28 * 28 * 1280: a 1024 x 1024 picture goes in at 992 x 992.
const REF_MIN_PIXELS: usize = 56 * 56;
const REF_MAX_PIXELS: usize = 28 * 28 * 1280;

#[derive(Clone, Copy, Debug)]
pub struct Defaults {
    pub shift: f64,
    pub cfg: f32,
}

#[derive(Clone, Copy)]
struct Head {
    d: usize,
    h: usize,
    hk: usize,
    hd: usize,
    layers: usize,
    prefix: &'static str,
}

impl Head {
    fn qkv(&self) -> usize {
        (self.h + 2 * self.hk) * self.hd
    }

    fn ff(&self) -> usize {
        4 * self.d
    }

    /// Head width as attention runs it: 64 or 128.
    fn dp(&self) -> usize {
        if self.hd <= 64 { 64 } else { 128 }
    }

    /// Rotated values of a head: `DiTRotaryEmbedding` turns half of them, by row then column.
    fn rot(&self) -> usize {
        self.hd / 2
    }
}

/// `sigma_schedule.sigmas`: the two-end-dense grid of `steps` sigmas, from 1 down, through the flow shift.
pub fn sigmas(steps: usize, shift: f64, kappa: f64) -> Result<Vec<f32>> {
    if !(0.0..1.0).contains(&kappa) {
        bail!("kappa must be in [0, 1), not {kappa}");
    }
    Ok((0..steps)
        .map(|i| {
            let u = i as f64 / steps as f64;
            let x = 1.0 - (u - kappa * (2.0 * std::f64::consts::PI * u).sin() / (2.0 * std::f64::consts::PI)) * (1.0 - SIGMA_MIN);
            (shift * x / (1.0 + (shift - 1.0) * x)) as f32
        })
        .collect())
}

/// `timestep_embedding(t, dim)`: cosines, then sines, in float32.
fn timestep_embedding(t: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut e = vec![0f32; dim];
    for i in 0..half {
        let f = (-(10000f32.ln()) * i as f32 / half as f32).exp();
        let a = t * f;
        e[i] = a.cos();
        e[half + i] = a.sin();
    }
    e
}

/// The starting noise's scale at a grid of `h` x `w` patches.
pub fn noise_scale(h: usize, w: usize) -> f32 {
    ((h * w) as f32 / 256.0).sqrt().min(4.0)
}

/// The text-to-image prompt, `_build_gen_prompt_ids`: a user turn of the instruction and the prompt, then the assistant
/// turn's start. An empty negative prompt is no prompt at all (`_build_uncond_gen`).
pub fn prompt_ids(tok: &Tokenizer, prompt: &str, instruction: &str) -> Result<Vec<u32>> {
    let mut ids = vec![IM_START, USER, NEWLINE];
    ids.extend(tok.encode(&format!("{instruction}{prompt}"))?);
    ids.extend([IM_END, NEWLINE, IM_START, ASSISTANT, NEWLINE]);
    Ok(ids)
}

/// One token of a prompt's prefix: text, or a reference picture's block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Piece {
    Token(u32),
    /// A reference picture's `<BOI><TIME>` image tokens `<EOI>`, by its index.
    Picture(usize),
}

/// The edit prompt, `_build_edit_gen_sequence`: the pictures, then the text, in a user turn; or with `image_only` the
/// pictures alone (`_build_edit_img_only_gen_sequence`).
pub fn edit_pieces(tok: &Tokenizer, prompt: &str, pictures: usize, image_only: bool) -> Result<Vec<Piece>> {
    let pics = (0..pictures).map(Piece::Picture);
    if image_only {
        return Ok(pics.collect());
    }
    let mut v: Vec<Piece> = [IM_START, USER, NEWLINE].map(Piece::Token).to_vec();
    v.extend(pics);
    v.extend(tok.encode(prompt)?.into_iter().map(Piece::Token));
    v.extend([IM_END, NEWLINE, IM_START, ASSISTANT, NEWLINE].map(Piece::Token));
    Ok(v)
}

/// `smart_resize` with the model's processor settings: the grid of 16-pixel patches (even sides) a picture is resized to.
pub fn ref_grid(height: usize, width: usize) -> (usize, usize) {
    let factor = TOKEN as f64;
    let (h, w) = (height as f64, width as f64);
    // Python's round: halves to even
    let mut hb = (h / factor).round_ties_even() * factor;
    let mut wb = (w / factor).round_ties_even() * factor;
    if hb * wb > REF_MAX_PIXELS as f64 {
        let beta = (h * w / REF_MAX_PIXELS as f64).sqrt();
        hb = factor.max((h / beta / factor).floor() * factor);
        wb = factor.max((w / beta / factor).floor() * factor);
    } else if hb * wb < REF_MIN_PIXELS as f64 {
        let beta = (REF_MIN_PIXELS as f64 / (h * w)).sqrt();
        hb = (h * beta / factor).ceil() * factor;
        wb = (w * beta / factor).ceil() * factor;
    }
    (hb as usize / PATCH, wb as usize / PATCH)
}

/// PIL's bicubic `Image.resize` of RGB8 [h][w][3], which the model's image processor resizes with: separable, filter
/// widened by the scale when shrinking, 22-bit fixed-point weights, rows first and the intermediate kept in 8 bits.
pub fn pil_bicubic(rgb: &[u8], w: usize, h: usize, ow: usize, oh: usize) -> Vec<u8> {
    const BITS: u32 = 22;
    fn cubic(x: f64) -> f64 {
        let a = -0.5;
        let x = x.abs();
        if x < 1.0 {
            ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
        } else if x < 2.0 {
            (((x - 5.0) * x + 8.0) * x - 4.0) * a
        } else {
            0.0
        }
    }
    // (first input, weights) of each output
    fn coeffs(inp: usize, out: usize) -> Vec<(usize, Vec<i64>)> {
        let scale = inp as f64 / out as f64;
        let fs = scale.max(1.0);
        let support = 2.0 * fs;
        (0..out)
            .map(|xx| {
                let center = (xx as f64 + 0.5) * scale;
                let xmin = ((center - support + 0.5) as i64).max(0) as usize;
                let xmax = ((center + support + 0.5) as i64).min(inp as i64) as usize;
                let mut k: Vec<f64> = (xmin..xmax).map(|x| cubic((x as f64 - center + 0.5) / fs)).collect();
                let ww: f64 = k.iter().sum();
                if ww != 0.0 {
                    k.iter_mut().for_each(|v| *v /= ww);
                }
                let fixed = k.iter().map(|&v| if v < 0.0 { (-0.5 + v * (1u64 << BITS) as f64) as i64 } else { (0.5 + v * (1u64 << BITS) as f64) as i64 }).collect();
                (xmin, fixed)
            })
            .collect()
    }
    let clip = |ss: i64| -> u8 { (ss >> BITS).clamp(0, 255) as u8 };
    let round = 1i64 << (BITS - 1);
    let mut mid = rgb.to_vec();
    if ow != w {
        let cs = coeffs(w, ow);
        mid = vec![0u8; h * ow * 3];
        for y in 0..h {
            for (x, (x0, k)) in cs.iter().enumerate() {
                for c in 0..3 {
                    let ss: i64 = round + k.iter().enumerate().map(|(i, &kv)| rgb[(y * w + x0 + i) * 3 + c] as i64 * kv).sum::<i64>();
                    mid[(y * ow + x) * 3 + c] = clip(ss);
                }
            }
        }
    }
    if oh == h {
        return mid;
    }
    let cs = coeffs(h, oh);
    let mut out = vec![0u8; oh * ow * 3];
    for (y, (y0, k)) in cs.iter().enumerate() {
        for x in 0..ow {
            for c in 0..3 {
                let ss: i64 = round + k.iter().enumerate().map(|(i, &kv)| mid[((y0 + i) * ow + x) * 3 + c] as i64 * kv).sum::<i64>();
                out[(y * ow + x) * 3 + c] = clip(ss);
            }
        }
    }
    out
}

/// A reference picture for an edit, as the vision tower takes it: patches of 3 x 16 x 16 values in -1 to 1, in raster
/// order over a grid of `gh` x `gw` patches.
#[derive(Clone)]
pub struct Picture {
    pub gh: usize,
    pub gw: usize,
    pub patches: Vec<f32>,
}

impl Picture {
    /// From RGB f32 [height][width][3], 0 to 1: to 8 bits as the model's `_normalize_history_image` does, resized
    /// by PIL's bicubic filter to the processor's grid, then scaled to -1 to 1.
    pub fn new(rgb: &[f32], width: usize, height: usize) -> Result<Self> {
        if rgb.len() != width * height * 3 {
            bail!("a {width}x{height} picture of {} values", rgb.len());
        }
        if width == 0 || height == 0 || width.max(height) > 200 * width.min(height) {
            bail!("a {width}x{height} picture: the model's image processor takes sides at most 200 to 1");
        }
        let u8s: Vec<u8> = rgb.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect();
        let (gh, gw) = ref_grid(height, width);
        let (oh, ow) = (gh * PATCH, gw * PATCH);
        let px = pil_bicubic(&u8s, width, height, ow, oh);
        let mut patches = vec![0f32; gh * gw * PIX];
        for r in 0..gh {
            for c in 0..gw {
                let dst = &mut patches[(r * gw + c) * PIX..][..PIX];
                for ch in 0..3 {
                    for y in 0..PATCH {
                        for x in 0..PATCH {
                            let v = px[((r * PATCH + y) * ow + c * PATCH + x) * 3 + ch] as f32 / 255.0;
                            dst[(ch * PATCH + y) * PATCH + x] = (v - 0.5) / 0.5;
                        }
                    }
                }
            }
        }
        Ok(Picture { gh, gw, patches })
    }

    /// Its image tokens in the language model.
    pub fn tokens(&self) -> usize {
        self.gh * self.gw / 4
    }

    /// A key for the prompt cache.
    pub fn fingerprint(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (self.gh, self.gw).hash(&mut h);
        self.patches.iter().for_each(|v| v.to_bits().hash(&mut h));
        h.finish()
    }
}

/// (row, column) of each patch in the vision tower's order: every 2 x 2 block together.
fn merge_order(gh: usize, gw: usize) -> Vec<(usize, usize)> {
    let mut v = Vec::with_capacity(gh * gw);
    for r in 0..gh / 2 {
        for c in 0..gw / 2 {
            for i in 0..2 {
                for j in 0..2 {
                    v.push((r * 2 + i, c * 2 + j));
                }
            }
        }
    }
    v
}

/// `fast_pos_embed_interpolate`: the learned 48 x 48 table bilinear at this grid, rounded to bf16 as it computes it, in
/// the tower's order. f32 values of bf16 numbers, [n][VD].
fn position_embed(table: &[f32], gh: usize, gw: usize) -> Vec<f32> {
    let line = |n: usize| -> Vec<f32> {
        let last = (POS_SIDE - 1) as f32;
        (0..n).map(|i| if n > 1 { if i == n - 1 { last } else { last * i as f32 / (n - 1) as f32 } } else { 0.0 }).collect()
    };
    let (ys, xs) = (line(gh), line(gw));
    let r = |v: f32| bf16::from_f32(v).to_f32();
    let mut out = vec![0f32; gh * gw * VD];
    for (k, (i, j)) in merge_order(gh, gw).into_iter().enumerate() {
        let (y, x) = (ys[i], xs[j]);
        let (y0, x0) = (y as usize, x as usize);
        let (y1, x1) = ((y0 + 1).min(POS_SIDE - 1), (x0 + 1).min(POS_SIDE - 1));
        let (dy, dx) = (y - y0 as f32, x - x0 as f32);
        let corners = [(y0, x0, (1.0 - dy) * (1.0 - dx)), (y0, x1, (1.0 - dy) * dx), (y1, x0, dy * (1.0 - dx)), (y1, x1, dy * dx)];
        let o = &mut out[k * VD..][..VD];
        for (cy, cx, w) in corners {
            let (w, row) = (r(w), &table[(cy * POS_SIDE + cx) * VD..][..VD]);
            for (o, v) in o.iter_mut().zip(row) {
                *o = r(*o + r(v * w));
            }
        }
    }
    out
}

/// The vision tower's RoPE table, [n][32][(cos, sin)] in its order: 16 frequencies of the row, then 16 of the column.
fn vision_rope(gh: usize, gw: usize) -> Vec<f32> {
    let dim = VHD / 2;
    let inv: Vec<f32> = (0..dim / 2).map(|i| 1.0 / 10000f32.powf((2 * i) as f32 / dim as f32)).collect();
    let mut t = Vec::with_capacity(gh * gw * VHD);
    for (row, col) in merge_order(gh, gw) {
        for pos in [row, col] {
            for f in &inv {
                let a = pos as f32 * f;
                t.push(a.cos());
                t.push(a.sin());
            }
        }
    }
    t
}

/// A head's `DiTRotaryEmbedding` table over a `h` x `w` grid in raster order, [h * w][rot / 2][(cos, sin)]: the row's
/// frequencies, then the column's.
fn head_rope(hd: usize, h: usize, w: usize) -> Vec<f32> {
    let q = hd / 4;
    let inv: Vec<f32> = (0..q / 2).map(|i| 1.0 / 10000f32.powf((2 * i) as f32 / q as f32)).collect();
    let mut t = Vec::with_capacity(h * w * q * 2);
    for r in 0..h {
        for c in 0..w {
            for pos in [r, c] {
                for f in &inv {
                    let a = pos as f32 * f;
                    t.push(a.cos());
                    t.push(a.sin());
                }
            }
        }
    }
    t
}

/// MRoPE positions (t, h, w) of a run of image tokens on a `gh` x `gw` merged grid starting at text position `at`, and
/// the position after it (`_build_mrope_position_ids`).
fn image_positions(at: usize, gh: usize, gw: usize) -> (Vec<[f32; 3]>, usize) {
    let pos = (0..gh * gw).map(|i| [at as f32, (at + i / gw) as f32, (at + i % gw) as f32]).collect();
    (pos, at + gh.max(gw).max(1))
}

/// What the denoising steps need of a prompt: each layer's keys and values, and the position the time token takes.
pub struct Prefix {
    pub len: usize,
    pub next: usize,
    /// bf16 [layers][2][len][KV]: keys, then values, after the norms and RoPE
    kv: DevBuf,
}

// Only reached through the Generator, which one thread holds at a time.
unsafe impl Sync for Prefix {}

impl Prefix {
    pub fn bytes(len: usize) -> usize {
        LAYERS * 2 * len * KV * 2
    }
}

/// The units of the streamed set, in the order a step runs them.
const U_VIT: usize = 0;
const U_LLM: usize = U_VIT + VDEPTH;
const U_LOW: usize = U_LLM + LAYERS;
const U_HIGH: usize = U_LOW + 4;
const U_POST: usize = U_HIGH + 6;
const UNITS: usize = U_POST + 3;

/// Every matrix quantized to int8 as the model loads: (stem, rows of its input), all of them multiples of 256.
fn quantized() -> Vec<String> {
    let mut v = Vec::new();
    for i in 0..VDEPTH {
        for m in ["attn.qkv", "attn.proj", "mlp.linear_fc1", "mlp.linear_fc2"] {
            v.push(format!("model.visual.blocks.{i}.{m}"));
        }
    }
    v.push("model.visual.merger.linear_fc1".into());
    v.push("model.visual.merger.linear_fc2".into());
    for i in 0..LAYERS {
        for m in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"] {
            v.push(format!("model.language_model.layers.{i}.{m}"));
        }
    }
    for hd in [LOW, HIGH, POST] {
        for i in 0..hd.layers {
            for m in ["attn.qkv_proj", "attn.o_proj", "mlp.gate_up_proj", "mlp.down_proj"] {
                v.push(format!("{}.{i}.{m}", hd.prefix));
            }
        }
    }
    v
}

fn vit_layout(st: &SafeTensors, i: usize) -> Result<Layout> {
    let n = |x: &str| format!("model.visual.blocks.{i}.{x}");
    let mut l = Layout::new();
    for (key, name) in [("n1w", "norm1.weight"), ("n1b", "norm1.bias"), ("n2w", "norm2.weight"), ("n2b", "norm2.bias")] {
        l.f32(st, key, &n(name), 0.0)?;
    }
    for (key, m) in [("qkv", "attn.qkv"), ("proj", "attn.proj"), ("fc1", "mlp.linear_fc1"), ("fc2", "mlp.linear_fc2")] {
        l.raw(st, key, &[n(&format!("{m}.weight"))])?;
        l.raw(st, &format!("{key}_s"), &[n(&format!("{m}.weight_scale"))])?;
        l.bf16(st, &format!("{key}_b"), &[n(&format!("{m}.bias"))])?;
    }
    Ok(l)
}

fn llm_layout(st: &SafeTensors, i: usize) -> Result<Layout> {
    let n = |x: &str| format!("model.language_model.layers.{i}.{x}");
    let mut l = Layout::new();
    let w = |m: &[&str]| m.iter().map(|m| n(&format!("{m}.weight"))).collect::<Vec<_>>();
    let sc = |m: &[&str]| m.iter().map(|m| n(&format!("{m}.weight_scale"))).collect::<Vec<_>>();
    for (key, m) in [("wqkv", &["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"][..]), ("wo", &["self_attn.o_proj"]),
        ("wgu", &["mlp.gate_proj", "mlp.up_proj"]), ("wd", &["mlp.down_proj"])]
    {
        l.raw(st, key, &w(m))?;
        l.raw(st, &format!("{key}_s"), &sc(m))?;
    }
    for (key, name) in [("ln1", "input_layernorm"), ("ln2", "post_attention_layernorm"), ("qn", "self_attn.q_norm"), ("kn", "self_attn.k_norm")] {
        l.f32(st, key, &n(&format!("{name}.weight")), 0.0)?;
    }
    Ok(l)
}

fn head_layout(st: &SafeTensors, hd: Head, i: usize) -> Result<Layout> {
    let n = |x: &str| format!("{}.{i}.{x}", hd.prefix);
    let mut l = Layout::new();
    for (key, m) in [("wqkv", "attn.qkv_proj"), ("wo", "attn.o_proj"), ("wgu", "mlp.gate_up_proj"), ("wd", "mlp.down_proj")] {
        l.raw(st, key, &[n(&format!("{m}.weight"))])?;
        l.raw(st, &format!("{key}_s"), &[n(&format!("{m}.weight_scale"))])?;
    }
    for (key, name) in [("ln1", "input_layernorm"), ("ln2", "post_attention_layernorm"), ("qn", "attn.q_norm"), ("kn", "attn.k_norm")] {
        l.f32(st, key, &n(&format!("{name}.weight")), 0.0)?;
    }
    Ok(l)
}

/// The Conv3d patch embedding of two identical frames as one f32 matrix [VD, 768]: its two frames' slices added.
fn patch_matrix(st: &SafeTensors) -> Result<Vec<f32>> {
    let v = st.f32_vec("model.visual.patch_embed.proj.weight", false)?;
    let mut out = vec![0f32; VD * PIX];
    for o in 0..VD {
        for c in 0..3 {
            for t in 0..2 {
                let src = &v[((o * 3 + c) * 2 + t) * PATCH * PATCH..][..PATCH * PATCH];
                for (d, w) in out[(o * 3 + c) * PATCH * PATCH..][..PATCH * PATCH].iter_mut().zip(src) {
                    *d += w;
                }
            }
        }
    }
    Ok(out)
}

fn globals_layout(st: &SafeTensors) -> Result<Layout> {
    let mut g = Layout::new();
    let bf = |g: &mut Layout, key: &str, name: &str| g.bf16(st, key, &[name.to_string()]);
    for (key, name) in [("tl1", "cheers_time_embeddings.low_fc1"), ("tl2", "cheers_time_embeddings.low_fc2"), ("th1", "cheers_time_embeddings.high_fc1"),
        ("th2", "cheers_time_embeddings.high_fc2"), ("tt1", "time_token.fc1"), ("tt2", "time_token.fc2"), ("low_tp", "diffusion_head_low.time_proj"),
        ("low_fl", "diffusion_head_low.diffusion_head_b.linear"), ("high_tp", "diffusion_head_high.time_proj"),
        ("high_fl", "diffusion_head_high.diffusion_head_b.linear"), ("g1", "cheers_hi_gate.gate_fc1"),
        ("a1", "cheers_hi_gate.hi_adapter_fc1"), ("a2", "cheers_hi_gate.hi_adapter_fc2")]
    {
        bf(&mut g, &format!("{key}_w"), &format!("{name}.weight"))?;
        bf(&mut g, &format!("{key}_b"), &format!("{name}.bias"))?;
    }
    for (key, name) in [("low_fn", "diffusion_head_low.diffusion_head_b.norm_final.weight"), ("high_fn", "diffusion_head_high.diffusion_head_b.norm_final.weight"),
        ("norm", "model.language_model.norm.weight"), ("pin_w", "cheers_hi_gate.patch_info_norm.weight"), ("pin_b", "cheers_hi_gate.patch_info_norm.bias"),
        ("hin_w", "cheers_hi_gate.hi_info_norm.weight"), ("hin_b", "cheers_hi_gate.hi_info_norm.bias"), ("ln_w", "cheers_hi_gate.layer_norm.weight"),
        ("ln_b", "cheers_hi_gate.layer_norm.bias"), ("mn_w", "model.visual.merger.norm.weight"), ("mn_b", "model.visual.merger.norm.bias")]
    {
        g.f32(st, key, name, 0.0)?;
    }
    for (key, m) in [("m1", "model.visual.merger.linear_fc1"), ("m2", "model.visual.merger.linear_fc2")] {
        g.raw(st, key, &[format!("{m}.weight")])?;
        g.raw(st, &format!("{key}_s"), &[format!("{m}.weight_scale")])?;
        g.bf16(st, &format!("{key}_b"), &[format!("{m}.bias")])?;
    }
    // gate_fc2 has one output: padded to GATE_ROWS, zeros past it, for an aligned GEMM
    g.padded(st, "g2_w", &[("cheers_hi_gate.gate_fc2.weight".to_string(), GATE_ROWS, VD)])?;
    let mut gb = st.f32_vec("cheers_hi_gate.gate_fc2.bias", false)?;
    gb.resize(GATE_ROWS, 0.0);
    g.bytes("g2_b", bf16_bytes(&gb).to_vec());
    g.bytes("pe_w", f32_bytes(&patch_matrix(st)?));
    g.f32(st, "pe_b", "model.visual.patch_embed.proj.bias", 0.0)?;
    // the residual GEMMs' row scale: the block adds its outputs as they are
    g.bytes("ones", bf16_bytes(&[1.0; D]).to_vec());
    Ok(g)
}

/// The shards of the model `path` names: a shard itself, or the folder holding them.
pub fn shard_path(path: &Path) -> Result<PathBuf> {
    if !path.is_dir() {
        return Ok(path.to_path_buf());
    }
    let mut first: Vec<PathBuf> = std::fs::read_dir(path)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.ends_with(".safetensors") && (n.contains("-00001-of-") || n == "model.safetensors")))
        .collect();
    first.sort();
    first.into_iter().next().with_context(|| format!("no safetensors model in {}", path.display()))
}

/// True when `has` names a Beers checkpoint's tensors (any of its shards' together).
pub fn is_beers(has: impl Fn(&str) -> bool) -> bool {
    has("cheers_hi_gate.gate_fc1.weight") && has("time_token.fc1.weight") && has("diffusion_head_high_post.layers.0.attn.qkv_proj.weight")
}

/// Rough activation bytes of `images` pictures of `gh` x `gw` patches in one evaluation, against a prompt of `prefix`
/// tokens.
pub fn step_bytes(gh: usize, gw: usize, prefix: usize, images: usize) -> usize {
    let n = gh * gw;
    let t = n / 4 + 1;
    let vit = n * (VD * 2 * 8 + VFF * 3 + 3 * VD * 2 + PIX * 8);
    let llm = t * (D * 2 * 3 + QKV * 2 + 2 * FF * 2 + FF) + 2 * (prefix + t) * KV * 2;
    let low = t * (LOW.d * 2 * 3 + 2 * LOW.ff() * 2 + LOW.ff() + (LOW.h + 2 * LOW.hk) * 128 * 2 * 2);
    let high = n * (HIGH.d * 2 * 8 + 2 * HIGH.ff() * 2 + HIGH.ff() + LOW_OUT + 768 * 4 * 3);
    images * (vit.max(llm).max(low).max(high) + n * (VD * 2 * 4 + PIX * 4 * 4)) + (256 << 20)
}

pub struct Model {
    st: SafeTensors,
    globals: DevBuf,
    gl: Layout,
    pub blocks: WeightSet,
    tok: Tokenizer,
    pos_table: Vec<f32>,
    pub int8_attn: bool,
    pub attn_variant: i32,
    /// Per grid (gh, gw): the vision tower's position embedding (f32 [n][VD]), RoPE table and order, and the heads'.
    grids: Vec<((usize, usize), Arc<Grid>)>,
}

struct Grid {
    vit_pos: DevBuf,
    vit_rope: DevBuf,
    /// i32 [n]: the raster patch each of the tower's rows reads, and the tower's row each raster patch is
    to_merge: DevBuf,
    to_raster: DevBuf,
    low_rope: DevBuf,
    high_rope: DevBuf,
    post_rope: DevBuf,
}

// Device tables, only reached through the Generator, which one thread holds at a time.
unsafe impl Send for Grid {}
unsafe impl Sync for Grid {}

/// `out[rows, n] = a[rows, k] @ w[n, k]^T + bias`, bf16 in and out.
#[allow(clippy::too_many_arguments)]
fn linear(a: P, w: P, b: P, out: PM, rows: usize, n: usize, kk: usize, st: &Stream) -> Result<()> {
    k!(gpu_gemm(a, kk as i64, w, kk as i64, out, n as i64, b, rows as i64, n as i64, kk as i64, 1, DT_BF16, DT_BF16, 1.0, 0.0, s(st)))
}

fn i32_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn upload(bytes: &[u8], st: &Stream) -> Result<DevBuf> {
    let d = DevBuf::alloc_async(bytes.len().max(4), st)?;
    d.upload(0, bytes, st)?;
    Ok(d)
}

impl Model {
    /// Load the model from one of its shards, or its folder. Every large matrix is quantized to int8 ConvRot in RAM as
    /// it loads; the units within `budget` bytes of VRAM stay there.
    pub fn load(path: &Path, budget: usize, slots: usize, threads: usize, s0: &Stream) -> Result<Self> {
        let path = shard_path(path)?;
        let mut st = SafeTensors::open_shards(&path)?;
        if !is_beers(|k| st.has(k)) {
            bail!("{} is not a Beers checkpoint (its shards hold no Beers diffusion heads)", path.display());
        }
        let layers = (0..).take_while(|i| st.has(&format!("model.language_model.layers.{i}.input_layernorm.weight"))).count();
        if layers != LAYERS || st.info("model.language_model.layers.0.input_layernorm.weight")?.shape != [D] {
            bail!("a Beers checkpoint of {layers} layers (expected {LAYERS} of width {D}): only the 4B release runs");
        }
        if st.info("model.language_model.layers.0.self_attn.q_proj.weight")?.dtype != crate::st::Dt::BF16 {
            bail!("Beers checkpoints other than the bf16 release");
        }
        crate::quantize::to_int8(&mut st, "beers", &quantized(), s0)?;
        let gl = globals_layout(&st)?;
        let mut host = vec![0u8; gl.size];
        gl.pack(&st, &mut host)?;
        let globals = DevBuf::alloc(gl.size)?;
        globals.upload(0, &host, s0)?;
        s0.sync()?;
        let mut layouts = Vec::with_capacity(UNITS);
        for i in 0..VDEPTH {
            layouts.push(vit_layout(&st, i)?);
        }
        for i in 0..LAYERS {
            layouts.push(llm_layout(&st, i)?);
        }
        for hd in [LOW, HIGH, POST] {
            for i in 0..hd.layers {
                layouts.push(head_layout(&st, hd, i)?);
            }
        }
        let p = plan(&layouts, budget, slots);
        let blocks = WeightSet::load("beers", &st, layouts, p, threads)?;
        let pos_table = st.f32_vec("model.visual.pos_embed.weight", false)?;
        Ok(Model { st, globals, gl, blocks, tok: Tokenizer::new()?, pos_table, int8_attn: true, attn_variant: 0, grids: Vec::new() })
    }

    /// The streamed units and the file they were read from.
    pub fn blocks_and_file(&mut self) -> (&mut WeightSet, &SafeTensors) {
        (&mut self.blocks, &self.st)
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tok
    }

    pub fn globals_bytes(&self) -> usize {
        self.gl.size
    }

    fn g(&self, key: &str) -> PM {
        self.globals.at(self.gl.off(key))
    }

    /// The tables of a grid of `gh` x `gw` patches.
    fn grid(&mut self, gh: usize, gw: usize, st: &Stream) -> Result<Arc<Grid>> {
        if let Some((_, g)) = self.grids.iter().find(|(k, _)| *k == (gh, gw)) {
            return Ok(g.clone());
        }
        let order = merge_order(gh, gw);
        let to_merge: Vec<i32> = order.iter().map(|&(r, c)| (r * gw + c) as i32).collect();
        let mut to_raster = vec![0i32; gh * gw];
        for (k, &(r, c)) in order.iter().enumerate() {
            to_raster[r * gw + c] = k as i32;
        }
        let keep = |b: Vec<u8>| -> Result<DevBuf> {
            let d = DevBuf::alloc(b.len().max(4))?;
            d.upload(0, &b, st)?;
            Ok(d)
        };
        let g = Arc::new(Grid {
            vit_pos: keep(f32_bytes(&position_embed(&self.pos_table, gh, gw)))?,
            vit_rope: keep(f32_bytes(&vision_rope(gh, gw)))?,
            to_merge: keep(i32_bytes(&to_merge))?,
            to_raster: keep(i32_bytes(&to_raster))?,
            low_rope: keep(f32_bytes(&head_rope(LOW.hd, gh / 2, gw / 2)))?,
            high_rope: keep(f32_bytes(&head_rope(HIGH.hd, gh, gw)))?,
            post_rope: keep(f32_bytes(&head_rope(POST.hd, gh, gw)))?,
        });
        st.sync()?;
        self.grids.push(((gh, gw), g.clone()));
        if self.grids.len() > 4 {
            self.grids.remove(0);
        }
        Ok(g)
    }

    /// Attention of `b` batches, bf16 [rows][heads][dp] q, k and v at the given (batch, row) strides, heads `dp` wide
    /// (zero past `hd`), into `o` with the same layout. int8 unless flash was asked for.
    #[allow(clippy::too_many_arguments)]
    fn attend(&self, q: P, kk: P, v: P, o: PM, b: usize, lq: usize, lk: usize, h: usize, hk: usize, dp: usize, hd: usize, qs: (usize, usize),
        ks: (usize, usize), os: (usize, usize), st: &Stream) -> Result<()> {
        let scale = 1.0 / (hd as f32).sqrt();
        let (q_bs, q_rs, k_bs, k_rs, o_bs, o_rs) = (qs.0 as i64, qs.1 as i64, ks.0 as i64, ks.1 as i64, os.0 as i64, os.1 as i64);
        let d = dp as i64;
        if self.int8_attn {
            let ws = DevBuf::alloc_async(unsafe { crate::ffi::gpu_int8_attn_workspace_d(b as i32, h as i32, hk as i32, lq as i32, lk as i32, dp as i32) } as usize, st)?;
            k!(gpu_int8_attn_d(q, kk, v, o, ws.ptr(), b as i32, lq as i32, lk as i32, h as i32, hk as i32, dp as i32, q_bs, q_rs, d, k_bs, k_rs, d, k_bs,
                k_rs, d, o_bs, o_rs, d, scale, s(st)))
        } else {
            let lse = DevBuf::alloc_async(b * h * lq * 4, st)?;
            k!(gpu_flash_attn_d(q, kk, v, o, lse.ptr(), b as i32, lq as i32, lk as i32, h as i32, hk as i32, dp as i32, q_bs, q_rs, d, k_bs, k_rs, d, k_bs,
                k_rs, d, o_bs, o_rs, d, scale, self.attn_variant, s(st)))
        }
    }

    /// The two time embeddings (bf16 [TDIM] each, low then high) and the time token's (bf16 [D]) at timestep `t`.
    fn time_embeddings(&self, t: f32, st: &Stream) -> Result<(DevBuf, DevBuf, DevBuf)> {
        let mlp = |freq: usize, a: &str, b: &str, width: usize| -> Result<DevBuf> {
            let e = upload(&bf16_bytes(&timestep_embedding(t, freq)), st)?;
            let h = DevBuf::alloc_async(width * 2, st)?;
            linear(e.ptr(), self.g(&format!("{a}_w")), self.g(&format!("{a}_b")), h.ptr(), 1, width, freq, st)?;
            k!(gpu_prologue_rows(DT_BF16, PRO_GELU, h.ptr(), width as i64, null(), 0, 0, null(), 0.0, null(), null(), h.ptr(), width as i64, 1,
                width as i32, s(st)))?;
            let out = DevBuf::alloc_async(width * 2, st)?;
            linear(h.ptr(), self.g(&format!("{b}_w")), self.g(&format!("{b}_b")), out.ptr(), 1, width, width, st)?;
            Ok(out)
        };
        Ok((mlp(TDIM, "tl1", "tl2", TDIM)?, mlp(TDIM, "th1", "th2", TDIM)?, mlp(TT_FREQ, "tt1", "tt2", D)?))
    }

    /// The vision tower over `b` pictures of `gh` x `gw` patches, each bf16 rows [n][768] of 3 x 16 x 16 values in
    /// raster order. Returns the merged tokens (bf16 [b][n / 4][D]) and the patch embedding (bf16 [b][n][VD], in the
    /// tower's order).
    fn vision(&mut self, px: &DevBuf, b: usize, gh: usize, gw: usize, st: &Stream) -> Result<(DevBuf, DevBuf)> {
        let g = self.grid(gh, gw, st)?;
        let n = gh * gw;
        let rows = b * n;
        // the tower's order, then the patch embedding in f32 (`_ensure_fast_patch_embed`), rounded to bf16
        let ordered = DevBuf::alloc_async(rows * PIX * 2, st)?;
        for i in 0..b {
            k!(gpu_gather_rows(off(px.ptr(), i * n * PIX * 2), (PIX * 2) as i64, g.to_merge.ptr(), n as i32, off(ordered.ptr(), i * n * PIX * 2), s(st)))?;
        }
        let f = DevBuf::alloc_async(rows * VD.max(PIX) * 4, st)?;
        k!(gpu_bf16_to_f32(ordered.ptr(), f.ptr(), (rows * PIX) as i64, s(st)))?;
        drop(ordered);
        let pe = DevBuf::alloc_async(rows * VD * 4, st)?;
        k!(gpu_gemm(f.ptr(), PIX as i64, self.g("pe_w"), PIX as i64, pe.ptr(), VD as i64, self.g("pe_b"), rows as i64, VD as i64, PIX as i64, 1,
            DT_F32, DT_F32, 1.0, 0.0, s(st)))?;
        let patch = DevBuf::alloc_async(rows * VD * 2, st)?;
        k!(gpu_f32_to_bf16(pe.ptr(), patch.ptr(), (rows * VD) as i64, s(st)))?;
        // + the position embedding, in bf16
        k!(gpu_bf16_to_f32(patch.ptr(), pe.ptr(), (rows * VD) as i64, s(st)))?;
        for i in 0..b {
            let at = off(pe.ptr(), i * n * VD * 4);
            let (p, c) = ([at as P, g.vit_pos.ptr() as P], [1.0f32, 1.0]);
            k!(gpu_lincomb(at, (n * VD) as i64, 2, p.as_ptr(), c.as_ptr(), s(st)))?;
        }
        let x = DevBuf::alloc_async(rows * VD * 2, st)?;
        k!(gpu_f32_to_bf16(pe.ptr(), x.ptr(), (rows * VD) as i64, s(st)))?;
        drop((pe, f));

        let a8 = DevBuf::alloc_async(rows * VFF, st)?;
        let asc = DevBuf::alloc_async(rows * 4, st)?;
        let qkv = DevBuf::alloc_async(rows * 3 * VD * 2, st)?;
        let q = DevBuf::alloc_async(rows * VD * 2, st)?;
        let kb = DevBuf::alloc_async(rows * VD * 2, st)?;
        let v = DevBuf::alloc_async(rows * VD * 2, st)?;
        let attn = DevBuf::alloc_async(rows * VD * 2, st)?;
        let h = DevBuf::alloc_async(rows * VFF * 2, st)?;
        let (mi, xp) = (rows as i32, x.ptr());
        let ones = self.g("ones");
        for u in U_VIT..U_VIT + VDEPTH {
            let base = self.blocks.acquire(u, st)?;
            let lay = &self.blocks.layouts[u];
            let w = |key: &str| off(base, lay.off(key));
            k!(gpu_quant_rows_b(DT_BF16, PRO_LN_AFFINE, xp, VD as i64, w("n1w") as _, w("n1b") as _, EPS, null(), null(), a8.ptr() as _,
                asc.ptr() as _, mi, VD as i32, 1, s(st)))?;
            k!(gpu_int8_gemm(a8.ptr(), w("qkv"), asc.ptr(), w("qkv_s"), w("qkv_b"), qkv.ptr(), rows as i64, (3 * VD) as i64, VD as i64, DT_BF16, s(st)))?;
            k!(gpu_beers_qk(qkv.ptr(), (3 * VD) as i64, VH as i32, VH as i32, VHD as i32, null(), null(), 0.0, g.vit_rope.ptr(), VHD as i32, 0, n as i32,
                0, q.ptr(), kb.ptr(), v.ptr(), VHD as i32, mi, s(st)))?;
            self.attend(q.ptr(), kb.ptr(), v.ptr(), attn.ptr(), b, n, n, VH, VH, VHD, VHD, (n * VD, VD), (n * VD, VD), (n * VD, VD), st)?;
            k!(gpu_quant_rows(DT_BF16, PRO_PLAIN, attn.ptr(), VD as i64, null(), 0, 0, std::ptr::null(), 0.0, null(), null(), a8.ptr() as _, asc.ptr() as _,
                mi, VD as i32, 1, s(st)))?;
            k!(gpu_int8_gemm_residual(a8.ptr(), w("proj"), asc.ptr(), w("proj_s"), w("proj_b"), ones, xp, xp, rows as i64, VD as i64, VD as i64, DT_BF16,
                s(st)))?;
            k!(gpu_quant_rows_b(DT_BF16, PRO_LN_AFFINE, xp, VD as i64, w("n2w") as _, w("n2b") as _, EPS, null(), null(), a8.ptr() as _,
                asc.ptr() as _, mi, VD as i32, 1, s(st)))?;
            k!(gpu_int8_gemm(a8.ptr(), w("fc1"), asc.ptr(), w("fc1_s"), w("fc1_b"), h.ptr(), rows as i64, VFF as i64, VD as i64, DT_BF16, s(st)))?;
            k!(gpu_quant_rows(DT_BF16, PRO_GELU_TANH, h.ptr(), VFF as i64, null(), 0, 0, std::ptr::null(), 0.0, null(), null(), a8.ptr() as _, asc.ptr() as _,
                mi, VFF as i32, 1, s(st)))?;
            k!(gpu_int8_gemm_residual(a8.ptr(), w("fc2"), asc.ptr(), w("fc2_s"), w("fc2_b"), ones, xp, xp, rows as i64, VD as i64, VFF as i64, DT_BF16,
                s(st)))?;
            self.blocks.release(u, st)?;
        }
        drop((qkv, q, kb, v, attn));
        // the merger: LayerNorm per patch, then 2 x 2 patches as one row through fc1, GELU and fc2
        let tokens = rows / 4;
        k!(gpu_prologue_rows_b(DT_BF16, PRO_LN_AFFINE, xp, VD as i64, self.g("mn_w") as _, self.g("mn_b") as _, EPS, null(), null(), h.ptr(), VD as i64,
            mi, VD as i32, s(st)))?;
        k!(gpu_quant_rows(DT_BF16, PRO_PLAIN, h.ptr(), (4 * VD) as i64, null(), 0, 0, std::ptr::null(), 0.0, null(), null(), a8.ptr() as _, asc.ptr() as _,
            tokens as i32, (4 * VD) as i32, 1, s(st)))?;
        let m1 = DevBuf::alloc_async(tokens * 4 * VD * 2, st)?;
        k!(gpu_int8_gemm(a8.ptr(), self.g("m1"), asc.ptr(), self.g("m1_s"), self.g("m1_b"), m1.ptr(), tokens as i64, (4 * VD) as i64, (4 * VD) as i64,
            DT_BF16, s(st)))?;
        k!(gpu_quant_rows(DT_BF16, PRO_GELU, m1.ptr(), (4 * VD) as i64, null(), 0, 0, std::ptr::null(), 0.0, null(), null(), a8.ptr() as _, asc.ptr() as _,
            tokens as i32, (4 * VD) as i32, 1, s(st)))?;
        let merged = DevBuf::alloc_async(tokens * D * 2, st)?;
        k!(gpu_int8_gemm(a8.ptr(), self.g("m2"), asc.ptr(), self.g("m2_s"), self.g("m2_b"), merged.ptr(), tokens as i64, D as i64, (4 * VD) as i64,
            DT_BF16, s(st)))?;
        Ok((merged, patch))
    }

    /// The embedding rows of `ids`, bf16 [ids][D], gathered on the host.
    fn embed(&self, ids: &[u32], st: &Stream) -> Result<DevBuf> {
        let table = self.st.bytes("model.language_model.embed_tokens.weight")?;
        let vocab = table.len() / (D * 2);
        let mut rows = Vec::with_capacity(ids.len() * D * 2);
        for &t in ids {
            let t = t as usize;
            if t >= vocab {
                bail!("token {t} past the vocabulary of {vocab}");
            }
            rows.extend_from_slice(&table[t * D * 2..(t + 1) * D * 2]);
        }
        upload(&rows, st)
    }

    /// The prompt `pieces` through the language model, keeping each layer's keys and values; the prefix ends with
    /// `<BOI>`, the start of the picture's block. A reference picture's block has its time token at 0 and its image
    /// tokens from the vision tower, which see their whole block.
    pub fn encode(&mut self, pieces: &[Piece], pictures: &[Picture], st: &Stream) -> Result<Prefix> {
        // the sequence: (token, or a picture's image tokens), and each row's position
        let mut ids: Vec<u32> = Vec::new();
        let mut pos: Vec<[f32; 3]> = Vec::new();
        // (first row, rows, picture) of each picture's image tokens; rows holding the zero time token
        let (mut runs, mut times) = (Vec::new(), Vec::new());
        let mut at = 0usize;
        for p in pieces {
            match *p {
                Piece::Token(t) => {
                    ids.push(t);
                    pos.push([at as f32; 3]);
                    at += 1;
                }
                Piece::Picture(i) => {
                    let pic = pictures.get(i).context("a picture piece past the pictures")?;
                    for t in [BOI, TIME] {
                        if t == TIME {
                            times.push(ids.len());
                        }
                        ids.push(t);
                        pos.push([at as f32; 3]);
                        at += 1;
                    }
                    let (p2, next) = image_positions(at, pic.gh / 2, pic.gw / 2);
                    runs.push((ids.len(), pic.tokens(), i));
                    ids.extend(std::iter::repeat_n(IMAGE_PAD, pic.tokens()));
                    pos.extend(p2);
                    at = next;
                    ids.push(EOI);
                    pos.push([at as f32; 3]);
                    at += 1;
                }
            }
        }
        ids.push(BOI);
        pos.push([at as f32; 3]);
        at += 1;
        let l = ids.len();

        let x = self.embed(&ids, st)?;
        if !times.is_empty() {
            let (_, _, tt) = self.time_embeddings(0.0, st)?;
            for &r in &times {
                memcpy_d2d(off(x.ptr(), r * D * 2), tt.ptr(), D * 2, st)?;
            }
        }
        for &(first, rows, i) in &runs {
            let pic = &pictures[i];
            let px = upload(&bf16_bytes(&pic.patches), st)?;
            let (merged, _) = self.vision(&px, 1, pic.gh, pic.gw, st)?;
            memcpy_d2d(off(x.ptr(), first * D * 2), merged.ptr(), rows * D * 2, st)?;
        }
        let rope = upload(&f32_bytes(&crate::te::rope_table(&pos)), st)?;
        let kv = DevBuf::alloc(Prefix::bytes(l))?;
        let a8 = DevBuf::alloc_async(l * FF, st)?;
        let asc = DevBuf::alloc_async(l * 4, st)?;
        let qkv = DevBuf::alloc_async(l * QKV * 2, st)?;
        let attn = DevBuf::alloc_async(l * HQ * HD * 2, st)?;
        let gu = DevBuf::alloc_async(l * 2 * FF * 2, st)?;
        let (mi, xp, ones) = (l as i32, x.ptr(), self.g("ones"));
        let image_runs: Vec<(usize, usize)> = runs.iter().map(|&(a, n, _)| (a, a + n)).collect();
        for li in 0..LAYERS {
            let u = U_LLM + li;
            let base = self.blocks.acquire(u, st)?;
            let lay = &self.blocks.layouts[u];
            let w = |key: &str| off(base, lay.off(key));
            k!(gpu_quant_rows(DT_BF16, PRO_RMS, xp, D as i64, null(), 0, 0, w("ln1") as _, EPS, null(), null(), a8.ptr() as _, asc.ptr() as _, mi, D as i32,
                1, s(st)))?;
            k!(gpu_int8_gemm(a8.ptr(), w("wqkv"), asc.ptr(), w("wqkv_s"), null(), qkv.ptr(), l as i64, QKV as i64, D as i64, DT_BF16, s(st)))?;
            k!(gpu_qk_norm_rope(DT_BF16, HD as i32, qkv.ptr(), QKV as i64, 0, (HQ * HD) as i32, HQ as i32, HK as i32, w("qn") as _, w("kn") as _, EPS,
                rope.ptr() as _, 2, mi, s(st)))?;
            for (j, col) in [(0, HQ * HD), (1, HQ * HD + KV)] {
                memcpy_2d_d2d(off(kv.ptr(), (li * 2 + j) * l * KV * 2), KV * 2, off(qkv.ptr(), col * 2), QKV * 2, KV * 2, l, st)?;
            }
            if li + 1 == LAYERS {
                // the last layer's output feeds nothing the picture reads
                self.blocks.release(u, st)?;
                break;
            }
            self.prefix_attention(&qkv, &attn, l, &image_runs, st)?;
            k!(gpu_quant_rows(DT_BF16, PRO_PLAIN, attn.ptr(), (HQ * HD) as i64, null(), 0, 0, std::ptr::null(), 0.0, null(), null(), a8.ptr() as _,
                asc.ptr() as _, mi, (HQ * HD) as i32, 1, s(st)))?;
            k!(gpu_int8_gemm_residual(a8.ptr(), w("wo"), asc.ptr(), w("wo_s"), null(), ones, xp, xp, l as i64, D as i64, (HQ * HD) as i64, DT_BF16, s(st)))?;
            k!(gpu_quant_rows(DT_BF16, PRO_RMS, xp, D as i64, null(), 0, 0, w("ln2") as _, EPS, null(), null(), a8.ptr() as _, asc.ptr() as _, mi, D as i32,
                1, s(st)))?;
            k!(gpu_int8_gemm(a8.ptr(), w("wgu"), asc.ptr(), w("wgu_s"), null(), gu.ptr(), l as i64, (2 * FF) as i64, D as i64, DT_BF16, s(st)))?;
            k!(gpu_quant_rows(DT_BF16, PRO_SWIGLU, gu.ptr(), (2 * FF) as i64, null(), 0, FF as i64, std::ptr::null(), 0.0, null(), null(), a8.ptr() as _,
                asc.ptr() as _, mi, FF as i32, 1, s(st)))?;
            k!(gpu_int8_gemm_residual(a8.ptr(), w("wd"), asc.ptr(), w("wd_s"), null(), ones, xp, xp, l as i64, D as i64, FF as i64, DT_BF16, s(st)))?;
            self.blocks.release(u, st)?;
        }
        st.sync()?;
        Ok(Prefix { len: l, next: at, kv })
    }

    /// The prompt's attention, bf16 [l][QKV] to [l][HQ * HD]: rows causally, each picture's image tokens over every
    /// key up to the end of their run (`_build_edit_attention_mask`'s first two rules).
    fn prefix_attention(&self, qkv: &DevBuf, attn: &DevBuf, l: usize, runs: &[(usize, usize)], st: &Stream) -> Result<()> {
        let scale = 1.0 / (HD as f32).sqrt();
        let row = QKV * 2;
        let text = |a: usize, b: usize| -> Result<()> {
            if a == b {
                return Ok(());
            }
            // row a + i sees keys up to a + i
            k!(gpu_attn_small(DT_BF16, off(qkv.ptr(), a * row), QKV as i64, off(qkv.ptr(), HQ * HD * 2), off(qkv.ptr(), (HQ * HD + KV) * 2), QKV as i64,
                HQ as i32, HK as i32, HD as i32, (b - a) as i32, b as i32, off(attn.ptr(), a * HQ * HD * 2), (HQ * HD) as i64, scale, (a + 1) as i32, s(st)))
        };
        let mut done = 0;
        for &(a, b) in runs {
            text(done, a)?;
            let rows = b - a;
            let (q, kk, v) = (off(qkv.ptr(), a * row), off(qkv.ptr(), HQ * HD * 2), off(qkv.ptr(), (HQ * HD + KV) * 2));
            let (qr, hd) = (QKV as i64, HD as i64);
            let lse = DevBuf::alloc_async(rows * HQ * 4, st)?;
            k!(gpu_flash_attn(q, kk, v, off(attn.ptr(), a * HQ * HD * 2), lse.ptr(), 1, rows as i32, b as i32, HQ as i32, HK as i32, 0, qr, hd, 0, qr, hd, 0,
                qr, hd, 0, (HQ * HD) as i64, hd, scale, 0, s(st)))?;
            done = b;
        }
        text(done, l)
    }

    /// One evaluation of `b` pictures that share the prompt `pf`, each f32 [gh * gw][768] in `x`, at `sigma`: writes the
    /// clean pictures the model predicts to `x0` in the same layout. `probe` sees the first picture's stages.
    #[allow(clippy::too_many_arguments)]
    pub fn predict<'p>(&mut self, x: &DevBuf, b: usize, gh: usize, gw: usize, pf: &Prefix, sigma: f32, x0: &DevBuf, st: &Stream,
        mut probe: Option<&mut (dyn FnMut(&str, &DevBuf, usize, bool) + 'p)>) -> Result<()> {
        if gh % 2 != 0 || gw % 2 != 0 || gh == 0 || gw == 0 {
            bail!("Beers pictures are multiples of {TOKEN} pixels");
        }
        let g = self.grid(gh, gw, st)?;
        let n = gh * gw;
        let (hc, wc) = (gh / 2, gw / 2);
        let t = hc * wc;
        // `scheduler.timesteps`: sigma * 1000 in float32
        let (t_low, t_high, tt) = self.time_embeddings(sigma * 1000.0, st)?;
        if let Some(p) = probe.as_mut() {
            p("t_low", &t_low, TDIM, true);
            p("t_high", &t_high, TDIM, true);
            p("time_token", &tt, D, true);
        }
        let px = DevBuf::alloc_async(b * n * PIX * 2, st)?;
        k!(gpu_f32_to_bf16(x.ptr(), px.ptr(), (b * n * PIX) as i64, s(st)))?;
        let (merged, patch) = self.vision(&px, b, gh, gw, st)?;
        drop(px);
        if let Some(p) = probe.as_mut() {
            p("vit_merged", &merged, t * D, true);
            p("vit_patch", &patch, n * VD, true);
        }
        let hidden = self.llm(&merged, &tt, b, t, hc, wc, pf, st)?;
        drop(merged);
        if let Some(p) = probe.as_mut() {
            p("llm_hidden", &hidden, t * D, true);
        }
        // the low head on the merged grid, then unmerged to one row per patch
        let low = self.head(LOW, &hidden, &t_low, "low", b, t, &g.low_rope, st)?;
        drop(hidden);
        if let Some(p) = probe.as_mut() {
            p("low_out", &low, t * LOW_OUT, true);
        }
        let un = DevBuf::alloc_async(b * n * VD * 2, st)?;
        k!(gpu_beers_unmerge(low.ptr(), un.ptr(), b as i32, hc as i32, wc as i32, VD as i32, s(st)))?;
        drop(low);
        let gated = self.hi_gate(&un, &patch, b, n, &g, st)?;
        drop((un, patch));
        if let Some(p) = probe.as_mut() {
            p("gated", &gated, n * VD, true);
        }
        let high = self.head(HIGH, &gated, &t_high, "high", b, n, &g.high_rope, st)?;
        drop(gated);
        if let Some(p) = probe.as_mut() {
            p("high_out", &high, n * 768, true);
        }
        let post = self.head(POST, &high, &t_high, "post", b, n, &g.post_rope, st)?;
        drop(high);
        if let Some(p) = probe.as_mut() {
            p("post_out", &post, n * 768, true);
        }
        k!(gpu_bf16_to_f32(post.ptr(), x0.ptr(), (b * n * PIX) as i64, s(st)))?;
        if let Some(p) = probe.as_mut() {
            p("x0", x0, n * PIX, false);
        }
        Ok(())
    }

    /// The language model over each picture's time token and image tokens (`merged`, bf16 [b][t][D]) after the prompt:
    /// the last norm of its states at the image tokens, bf16 [b][t][D].
    #[allow(clippy::too_many_arguments)]
    fn llm(&mut self, merged: &DevBuf, tt: &DevBuf, b: usize, t: usize, hc: usize, wc: usize, pf: &Prefix, st: &Stream) -> Result<DevBuf> {
        let per = 1 + t;
        let rows = b * per;
        let (p, lk) = (pf.len, pf.len + per);
        let x = DevBuf::alloc_async(rows * D * 2, st)?;
        for i in 0..b {
            memcpy_d2d(off(x.ptr(), i * per * D * 2), tt.ptr(), D * 2, st)?;
            memcpy_d2d(off(x.ptr(), (i * per + 1) * D * 2), off(merged.ptr(), i * t * D * 2), t * D * 2, st)?;
        }
        let mut pos = vec![[pf.next as f32; 3]];
        pos.extend(image_positions(pf.next + 1, hc, wc).0);
        let rope = upload(&f32_bytes(&crate::te::rope_table(&pos)), st)?;
        let a8 = DevBuf::alloc_async(rows * FF, st)?;
        let asc = DevBuf::alloc_async(rows * 4, st)?;
        let qkv = DevBuf::alloc_async(rows * QKV * 2, st)?;
        let attn = DevBuf::alloc_async(rows * HQ * HD * 2, st)?;
        let kc = DevBuf::alloc_async(b * lk * KV * 2, st)?;
        let vc = DevBuf::alloc_async(b * lk * KV * 2, st)?;
        let (mi, xp, ones) = (rows as i32, x.ptr(), self.g("ones"));
        let scale = 1.0 / (HD as f32).sqrt();
        for li in 0..LAYERS {
            let u = U_LLM + li;
            let base = self.blocks.acquire(u, st)?;
            let lay = self.blocks.layouts[u].clone();
            let w = |key: &str| off(base, lay.off(key));
            k!(gpu_quant_rows(DT_BF16, PRO_RMS, xp, D as i64, null(), 0, 0, w("ln1") as _, EPS, null(), null(), a8.ptr() as _, asc.ptr() as _, mi, D as i32,
                1, s(st)))?;
            k!(gpu_int8_gemm(a8.ptr(), w("wqkv"), asc.ptr(), w("wqkv_s"), null(), qkv.ptr(), rows as i64, QKV as i64, D as i64, DT_BF16, s(st)))?;
            for i in 0..b {
                k!(gpu_qk_norm_rope(DT_BF16, HD as i32, off(qkv.ptr(), i * per * QKV * 2), QKV as i64, 0, (HQ * HD) as i32, HQ as i32, HK as i32,
                    w("qn") as _, w("kn") as _, EPS, rope.ptr() as _, 2, per as i32, s(st)))?;
                let slot = off(pf.kv.ptr(), li * 2 * p * KV * 2);
                for (j, (cat, col)) in [(&kc, HQ * HD), (&vc, HQ * HD + KV)].into_iter().enumerate() {
                    let dst = off(cat.ptr(), i * lk * KV * 2);
                    memcpy_d2d(dst, off(slot, j * p * KV * 2), p * KV * 2, st)?;
                    memcpy_2d_d2d(off(dst, p * KV * 2), KV * 2, off(qkv.ptr(), (i * per * QKV + col) * 2), QKV * 2, KV * 2, per, st)?;
                }
                // the time token sees the prompt and itself
                k!(gpu_attn_small(DT_BF16, off(qkv.ptr(), i * per * QKV * 2), QKV as i64, off(kc.ptr(), i * lk * KV * 2), off(vc.ptr(), i * lk * KV * 2),
                    KV as i64, HQ as i32, HK as i32, HD as i32, 1, (p + 1) as i32, off(attn.ptr(), i * per * HQ * HD * 2), (HQ * HD) as i64, scale, 0,
                    s(st)))?;
            }
            // the image tokens see everything: the prompt, the time token and each other
            self.attend(off(qkv.ptr(), QKV * 2), kc.ptr(), vc.ptr(), off(attn.ptr(), HQ * HD * 2), b, t, lk, HQ, HK, HD, HD, (per * QKV, QKV), (lk * KV, KV),
                (per * HQ * HD, HQ * HD), st)?;
            k!(gpu_quant_rows(DT_BF16, PRO_PLAIN, attn.ptr(), (HQ * HD) as i64, null(), 0, 0, std::ptr::null(), 0.0, null(), null(), a8.ptr() as _,
                asc.ptr() as _, mi, (HQ * HD) as i32, 1, s(st)))?;
            k!(gpu_int8_gemm_residual(a8.ptr(), w("wo"), asc.ptr(), w("wo_s"), null(), ones, xp, xp, rows as i64, D as i64, (HQ * HD) as i64, DT_BF16,
                s(st)))?;
            k!(gpu_quant_rows(DT_BF16, PRO_RMS, xp, D as i64, null(), 0, 0, w("ln2") as _, EPS, null(), null(), a8.ptr() as _, asc.ptr() as _, mi, D as i32,
                1, s(st)))?;
            let gu = DevBuf::alloc_async(rows * 2 * FF * 2, st)?;
            k!(gpu_int8_gemm(a8.ptr(), w("wgu"), asc.ptr(), w("wgu_s"), null(), gu.ptr(), rows as i64, (2 * FF) as i64, D as i64, DT_BF16, s(st)))?;
            k!(gpu_quant_rows(DT_BF16, PRO_SWIGLU, gu.ptr(), (2 * FF) as i64, null(), 0, FF as i64, std::ptr::null(), 0.0, null(), null(), a8.ptr() as _,
                asc.ptr() as _, mi, FF as i32, 1, s(st)))?;
            drop(gu);
            k!(gpu_int8_gemm_residual(a8.ptr(), w("wd"), asc.ptr(), w("wd_s"), null(), ones, xp, xp, rows as i64, D as i64, FF as i64, DT_BF16, s(st)))?;
            self.blocks.release(u, st)?;
        }
        // the last norm, at the image tokens
        let out = DevBuf::alloc_async(b * t * D * 2, st)?;
        for i in 0..b {
            k!(gpu_prologue_rows(DT_BF16, PRO_RMS, off(xp, (i * per + 1) * D * 2), D as i64, null(), 0, 0, self.g("norm") as _, EPS, null(), null(),
                off(out.ptr(), i * t * D * 2), D as i64, t as i32, D as i32, s(st)))?;
        }
        Ok(out)
    }

    /// A diffusion head's blocks over `b` sequences of `n` rows (`x`, bf16 [b][n][hd.d]): the low and high heads put a
    /// time token from `temb` first and end with their final layer; the post transformer has neither.
    #[allow(clippy::too_many_arguments)]
    fn head(&mut self, hd: Head, x_in: &DevBuf, temb: &DevBuf, name: &str, b: usize, n: usize, rope: &DevBuf, st: &Stream) -> Result<DevBuf> {
        let timed = name != "post";
        let per = n + timed as usize;
        let rows = b * per;
        let (d, qkv_w, ff, dp) = (hd.d, hd.qkv(), hd.ff(), hd.dp());
        let x = DevBuf::alloc_async(rows * d * 2, st)?;
        if timed {
            let tok = DevBuf::alloc_async(d * 2, st)?;
            linear(temb.ptr(), self.g(&format!("{name}_tp_w")), self.g(&format!("{name}_tp_b")), tok.ptr(), 1, d, TDIM, st)?;
            for i in 0..b {
                memcpy_d2d(off(x.ptr(), i * per * d * 2), tok.ptr(), d * 2, st)?;
                memcpy_d2d(off(x.ptr(), (i * per + 1) * d * 2), off(x_in.ptr(), i * n * d * 2), n * d * 2, st)?;
            }
        } else {
            memcpy_d2d(x.ptr(), x_in.ptr(), rows * d * 2, st)?;
        }
        let a8 = DevBuf::alloc_async(rows * ff, st)?;
        let asc = DevBuf::alloc_async(rows * 4, st)?;
        let qkv = DevBuf::alloc_async(rows * qkv_w * 2, st)?;
        let q = DevBuf::alloc_async(rows * hd.h * dp * 2, st)?;
        let kb = DevBuf::alloc_async(rows * hd.hk * dp * 2, st)?;
        let v = DevBuf::alloc_async(rows * hd.hk * dp * 2, st)?;
        let o = DevBuf::alloc_async(rows * hd.h * dp * 2, st)?;
        let attn = if dp == hd.hd { None } else { Some(DevBuf::alloc_async(rows * hd.h * hd.hd * 2, st)?) };
        let (mi, xp, ones) = (rows as i32, x.ptr(), self.g("ones"));
        let first = match name {
            "low" => U_LOW,
            "high" => U_HIGH,
            _ => U_POST,
        };
        for u in first..first + hd.layers {
            let base = self.blocks.acquire(u, st)?;
            let lay = self.blocks.layouts[u].clone();
            let w = |key: &str| off(base, lay.off(key));
            k!(gpu_quant_rows(DT_BF16, PRO_RMS, xp, d as i64, null(), 0, 0, w("ln1") as _, EPS, null(), null(), a8.ptr() as _, asc.ptr() as _, mi, d as i32,
                1, s(st)))?;
            k!(gpu_int8_gemm(a8.ptr(), w("wqkv"), asc.ptr(), w("wqkv_s"), null(), qkv.ptr(), rows as i64, qkv_w as i64, d as i64, DT_BF16, s(st)))?;
            k!(gpu_beers_qk(qkv.ptr(), qkv_w as i64, hd.h as i32, hd.hk as i32, hd.hd as i32, w("qn"), w("kn"), EPS, rope.ptr(), hd.rot() as i32,
                timed as i32, per as i32, 1, q.ptr(), kb.ptr(), v.ptr(), dp as i32, mi, s(st)))?;
            self.attend(q.ptr(), kb.ptr(), v.ptr(), o.ptr(), b, per, per, hd.h, hd.hk, dp, hd.hd, (per * hd.h * dp, hd.h * dp), (per * hd.hk * dp, hd.hk * dp),
                (per * hd.h * dp, hd.h * dp), st)?;
            // the heads as o_proj takes them: the padding dropped
            let a = match &attn {
                Some(a) => {
                    memcpy_2d_d2d(a.ptr(), hd.hd * 2, o.ptr(), dp * 2, hd.hd * 2, rows * hd.h, st)?;
                    a.ptr()
                }
                None => o.ptr(),
            };
            let aw = hd.h * hd.hd;
            k!(gpu_quant_rows(DT_BF16, PRO_PLAIN, a, aw as i64, null(), 0, 0, std::ptr::null(), 0.0, null(), null(), a8.ptr() as _, asc.ptr() as _, mi,
                aw as i32, 1, s(st)))?;
            k!(gpu_int8_gemm_residual(a8.ptr(), w("wo"), asc.ptr(), w("wo_s"), null(), ones, xp, xp, rows as i64, d as i64, aw as i64, DT_BF16, s(st)))?;
            k!(gpu_quant_rows(DT_BF16, PRO_RMS, xp, d as i64, null(), 0, 0, w("ln2") as _, EPS, null(), null(), a8.ptr() as _, asc.ptr() as _, mi, d as i32,
                1, s(st)))?;
            let gu = DevBuf::alloc_async(rows * 2 * ff * 2, st)?;
            k!(gpu_int8_gemm(a8.ptr(), w("wgu"), asc.ptr(), w("wgu_s"), null(), gu.ptr(), rows as i64, (2 * ff) as i64, d as i64, DT_BF16, s(st)))?;
            k!(gpu_quant_rows(DT_BF16, PRO_SWIGLU, gu.ptr(), (2 * ff) as i64, null(), 0, ff as i64, std::ptr::null(), 0.0, null(), null(), a8.ptr() as _,
                asc.ptr() as _, mi, ff as i32, 1, s(st)))?;
            drop(gu);
            k!(gpu_int8_gemm_residual(a8.ptr(), w("wd"), asc.ptr(), w("wd_s"), null(), ones, xp, xp, rows as i64, d as i64, ff as i64, DT_BF16, s(st)))?;
            self.blocks.release(u, st)?;
        }
        if !timed {
            return Ok(x);
        }
        // the final layer on the picture's rows: RMSNorm and a linear layer
        let out_w = if name == "low" { LOW_OUT } else { 768 };
        let normed = DevBuf::alloc_async(b * n * d * 2, st)?;
        for i in 0..b {
            k!(gpu_prologue_rows(DT_BF16, PRO_RMS, off(xp, (i * per + 1) * d * 2), d as i64, null(), 0, 0, self.g(&format!("{name}_fn")) as _, EPS, null(),
                null(), off(normed.ptr(), i * n * d * 2), d as i64, n as i32, d as i32, s(st)))?;
        }
        let out = DevBuf::alloc_async(b * n * out_w * 2, st)?;
        linear(normed.ptr(), self.g(&format!("{name}_fl_w")), self.g(&format!("{name}_fl_b")), out.ptr(), b * n, out_w, d, st)?;
        Ok(out)
    }

    /// HiGate: the low head's unmerged rows (`low`, bf16 [b][n][VD] raster) gated with the vision tower's patch
    /// embedding (`patch`, in the tower's order).
    fn hi_gate(&self, low: &DevBuf, patch: &DevBuf, b: usize, n: usize, g: &Grid, st: &Stream) -> Result<DevBuf> {
        let rows = b * n;
        let raster = DevBuf::alloc_async(rows * VD * 2, st)?;
        for i in 0..b {
            k!(gpu_gather_rows(off(patch.ptr(), i * n * VD * 2), (VD * 2) as i64, g.to_raster.ptr(), n as i32, off(raster.ptr(), i * n * VD * 2), s(st)))?;
        }
        let silu = |x: PM, width: usize| -> Result<()> {
            k!(gpu_prologue_rows(DT_BF16, PRO_SILU, x, width as i64, null(), 0, 0, null(), 0.0, null(), null(), x, width as i64, rows as i32, width as i32,
                s(st)))
        };
        // gate = gate_fc2(silu(gate_fc1(low)))
        let h = DevBuf::alloc_async(rows * VD * 2, st)?;
        linear(low.ptr(), self.g("g1_w"), self.g("g1_b"), h.ptr(), rows, VD, VD, st)?;
        silu(h.ptr(), VD)?;
        let gate = DevBuf::alloc_async(rows * GATE_ROWS * 2, st)?;
        linear(h.ptr(), self.g("g2_w"), self.g("g2_b"), gate.ptr(), rows, GATE_ROWS, VD, st)?;
        // hi_info = hi_adapter_fc2(silu(hi_adapter_fc1(patch_info_norm(patch))))
        k!(gpu_prologue_rows_b(DT_BF16, PRO_LN_AFFINE, raster.ptr(), VD as i64, self.g("pin_w") as _, self.g("pin_b") as _, LN_EPS, null(), null(), h.ptr(),
            VD as i64, rows as i32, VD as i32, s(st)))?;
        let a = DevBuf::alloc_async(rows * 64 * 2, st)?;
        linear(h.ptr(), self.g("a1_w"), self.g("a1_b"), a.ptr(), rows, 64, VD, st)?;
        k!(gpu_prologue_rows_b(DT_BF16, PRO_SILU, a.ptr(), 64, null(), null(), 0.0, null(), null(), a.ptr(), 64, rows as i32, 64, s(st)))?;
        linear(a.ptr(), self.g("a2_w"), self.g("a2_b"), raster.ptr(), rows, VD, 64, st)?;
        k!(gpu_beers_gate(low.ptr(), raster.ptr(), gate.ptr(), GATE_ROWS as i32, self.g("hin_w") as _, self.g("hin_b") as _, self.g("ln_w") as _, self.g("ln_b") as _, LN_EPS,
            h.ptr(), rows as i32, VD as i32, s(st)))?;
        Ok(h)
    }
}

/// The sampler's state (-1 to 1, [gh * gw][768] patches) to RGB8 [gh * 16][gw * 16][3], as `_pixel_tokens_to_image`
/// and torchvision's `save_image` make it: clamped, `(x + 1) / 2`, then `x * 255 + 0.5` truncated.
pub fn to_rgb8(state: &[f32], gh: usize, gw: usize) -> Vec<u8> {
    let (h, w) = (gh * PATCH, gw * PATCH);
    let mut out = vec![0u8; h * w * 3];
    for r in 0..gh {
        for c in 0..gw {
            let tok = &state[(r * gw + c) * PIX..][..PIX];
            for ch in 0..3 {
                for y in 0..PATCH {
                    for x in 0..PATCH {
                        let v = tok[(ch * PATCH + y) * PATCH + x].clamp(-1.0, 1.0) * 0.5 + 0.5;
                        out[((r * PATCH + y) * w + c * PATCH + x) * 3 + ch] = (v * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_matches_sigma_schedule() {
        // sigma_schedule.sigmas(8, 3.0, 0.35), in float32
        let want = [1.0f32, 0.9698317, 0.92585313, 0.85644066, 0.7511211, 0.60458487, 0.42350894, 0.22524609];
        for (a, b) in sigmas(8, 3.0, 0.35).unwrap().iter().zip(want) {
            assert!((a - b).abs() < 2e-6, "{a} vs {b}");
        }
    }

    #[test]
    fn prompts_follow_the_model() {
        let tok = Tokenizer::new().unwrap();
        let ids = prompt_ids(&tok, "a lake", INSTRUCTION).unwrap();
        assert_eq!(ids[..3], [IM_START, USER, NEWLINE]);
        assert_eq!(ids[ids.len() - 5..], [IM_END, NEWLINE, IM_START, ASSISTANT, NEWLINE]);
        let edit = edit_pieces(&tok, "make it blue", 1, false).unwrap();
        assert_eq!(edit[3], Piece::Picture(0));
        assert_eq!(edit_pieces(&tok, "x", 2, true).unwrap(), [Piece::Picture(0), Piece::Picture(1)]);
        // the model's own ids for a prompt, up to the assistant turn (tools/beers_ref.py)
        let prompt = "no humans, scenery, a red wooden cabin beside a quiet mountain lake, pine forest, morning light";
        assert_eq!(prompt_ids(&tok, prompt, INSTRUCTION).unwrap(), [
            151644, 872, 198, 31115, 458, 2168, 3118, 389, 279, 2701, 4008, 25, 902, 12677, 11, 50231, 11, 264, 2518, 22360, 13386,
            29388, 264, 11340, 16301, 21800, 11, 33597, 13638, 11, 6556, 3100, 151645, 198, 151644, 77091, 198,
        ]);
    }

    #[test]
    fn reference_grids_follow_smart_resize() {
        // past max_pixels a picture shrinks (the model's own 1024 x 1024 went in at 62 x 62); a small one only rounds;
        // Python's round halves to even
        assert_eq!(ref_grid(1024, 1024), (62, 62));
        assert_eq!(ref_grid(512, 512), (32, 32));
        assert_eq!(ref_grid(100, 100), (6, 6));
        assert_eq!(ref_grid(20, 20), (4, 4));
        assert_eq!(ref_grid(336, 432), (20, 28));
    }

    #[test]
    fn bicubic_keeps_a_flat_picture() {
        let px = vec![77u8; 30 * 20 * 3];
        assert!(pil_bicubic(&px, 30, 20, 64, 48).iter().all(|&v| v == 77));
        assert!(pil_bicubic(&px, 30, 20, 8, 6).iter().all(|&v| v == 77));
    }
}
