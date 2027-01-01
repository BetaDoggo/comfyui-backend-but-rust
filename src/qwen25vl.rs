//! Qwen2.5-VL 7B with its vision tower, Qwen-Image's text encoder, computed in float32 as ComfyUI runs text encoders.
//!
//! It runs once per prompt, so no weight stays in VRAM and none is copied in RAM: each matrix goes from the file's mapping
//! to the device, expanded to float32 there or, in the formats the device doesn't read, on the way.
//!
//! A layer of the language model is causal self attention (28 heads, 4 of keys and values) and a SiLU-gated MLP, each
//! behind an RMSNorm; the conditioning is the last one's normed output. A block of the vision tower has the same parts,
//! its attention kept to windows of 8x8 patches in all but four of them.

use crate::cuda::{memcpy_d2d, DevBuf, Stream};
use crate::ffi::{k, null, off, s, DT_BF16, DT_F16, DT_F32, PM, PRO_RMS, PRO_SWIGLU};
use crate::formats;
use crate::st::{f32_bytes, Dt, SafeTensors};
use crate::te::{self, IMAGE_PAD};
use crate::vision::{bilinear, PromptImage};
use anyhow::{bail, ensure, Result};

pub const D: usize = 3584;
const FF: usize = 18944;
const LAYERS: usize = 28;
const HEADS: usize = 28;
const KV_HEADS: usize = 4;
const HD: usize = D / HEADS;
const EPS: f32 = 1e-6;
const THETA: f32 = 1_000_000.0;
/// The RoPE pairs that read a token's time, row and column.
const MROPE: [usize; 3] = [16, 24, 24];

/// The vision tower's width, MLP, heads and blocks
const V: usize = 1280;
const V_FF: usize = 3420;
const V_HEADS: usize = 16;
const V_HD: usize = V / V_HEADS;
const V_BLOCKS: usize = 32;
/// The blocks that attend over the whole picture
const V_FULL: [usize; 4] = [7, 15, 23, 31];
const V_THETA: f32 = 10000.0;
const PATCH: usize = 14;
const MERGE: usize = 2;
const UNIT: usize = MERGE * MERGE;
/// Merged tokens a side of a window has
const WINDOW: usize = 4;
const FRAME: usize = 3 * PATCH * PATCH;
// process_qwen2vl_images' defaults
const MIN_PIXELS: usize = 3136;
const MAX_PIXELS: usize = 12845056;
const MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

/// Whether a file's tensors, whose shapes `shape` gives, are Qwen2.5-VL 7B's. The vision tower may be missing.
pub fn is_qwen25vl(shape: impl Fn(&str) -> Option<Vec<usize>>) -> bool {
    shape("model.layers.0.input_layernorm.weight") == Some(vec![D]) && shape("model.layers.0.self_attn.q_proj.bias") == Some(vec![D])
        && shape("model.layers.27.input_layernorm.weight").is_some() && shape("model.layers.28.input_layernorm.weight").is_none()
}

/// One picture's tokens for the language model, f32 [tokens, D].
pub struct Embeds {
    rows: DevBuf,
    pub tokens: usize,
    /// Merged (height, width) of the token grid.
    grid: (usize, usize),
}

// Only reached through the Generator, which one thread holds at a time.
unsafe impl Sync for Embeds {}

/// Patch grid (height, width) that ComfyUI resizes a picture to (`smart_resize`).
pub fn patch_grid(height: usize, width: usize) -> (usize, usize) {
    let factor = (PATCH * MERGE) as f64;
    let (h, w) = (height as f64, width as f64);
    let mut hb = (h / factor).round_ties_even() * factor;
    let mut wb = (w / factor).round_ties_even() * factor;
    if hb * wb > MAX_PIXELS as f64 {
        let beta = (h * w / MAX_PIXELS as f64).sqrt();
        hb = factor.max((h / beta / factor).floor() * factor);
        wb = factor.max((w / beta / factor).floor() * factor);
    } else if hb * wb < MIN_PIXELS as f64 {
        let beta = (MIN_PIXELS as f64 / (h * w)).sqrt();
        hb = (h * beta / factor).ceil() * factor;
        wb = (w * beta / factor).ceil() * factor;
    }
    (hb as usize / PATCH, wb as usize / PATCH)
}

/// The merged tokens (row, column) of a grid window by window, and the tokens of each window; those at the edges are cut.
fn windows(gh: usize, gw: usize) -> (Vec<(usize, usize)>, Vec<usize>) {
    let (mut order, mut sizes) = (Vec::with_capacity(gh * gw), Vec::new());
    for y0 in (0..gh).step_by(WINDOW) {
        for x0 in (0..gw).step_by(WINDOW) {
            let before = order.len();
            for y in y0..(y0 + WINDOW).min(gh) {
                order.extend((x0..(x0 + WINDOW).min(gw)).map(|x| (y, x)));
            }
            sizes.push(order.len() - before);
        }
    }
    (order, sizes)
}

/// The patches (row, column) of the merged tokens `order`, each token's four together.
fn patch_order(order: &[(usize, usize)]) -> Vec<(usize, usize)> {
    order.iter().flat_map(|&(r, c)| (0..UNIT).map(move |i| (r * MERGE + i / MERGE, c * MERGE + i % MERGE))).collect()
}

/// The pixels of each patch in `at`, [n, 3 * 14 * 14], normalized, from `rgb` with `gw` patches a row.
fn patches(rgb: &[f32], at: &[(usize, usize)], gw: usize) -> Vec<f32> {
    let stride = gw * PATCH;
    let mut out = Vec::with_capacity(at.len() * FRAME);
    for &(row, col) in at {
        for c in 0..3 {
            for y in 0..PATCH {
                out.extend((0..PATCH).map(|x| (rgb[((row * PATCH + y) * stride + col * PATCH + x) * 3 + c] - MEAN[c]) / STD[c]));
            }
        }
    }
    out
}

/// The vision tower's RoPE table [n][V_HD / 2][(cos, sin)]: the row's frequencies, then the column's.
fn vision_rope(at: &[(usize, usize)]) -> Vec<f32> {
    let dim = V_HD / 2;
    let inv: Vec<f32> = (0..dim / 2).map(|i| 1.0 / V_THETA.powf((2 * i) as f32 / dim as f32)).collect();
    at.iter().flat_map(|&(row, col)| [row, col]).flat_map(|p| inv.iter().flat_map(move |f| [(p as f32 * f).cos(), (p as f32 * f).sin()])).collect()
}

/// The language model's RoPE table [l][HD / 2][(cos, sin)] at positions (time, row, column).
fn text_rope(pos: &[[f32; 3]]) -> Vec<f32> {
    let inv: Vec<f32> = (0..HD / 2).map(|j| 1.0 / THETA.powf((2 * j) as f32 / HD as f32)).collect();
    let axis = |j: usize| if j < MROPE[0] { 0 } else if j < MROPE[0] + MROPE[1] { 1 } else { 2 };
    let inv = &inv;
    pos.iter().flat_map(|p| inv.iter().enumerate().flat_map(move |(j, f)| [(f * p[axis(j)]).cos(), (f * p[axis(j)]).sin()])).collect()
}

pub struct Encoder {
    st: SafeTensors,
}

/// What the layers of one run share: the widest weight as stored and in f32.
struct Scratch {
    raw: DevBuf,
    w: DevBuf,
}

impl Scratch {
    fn new(values: usize, st: &Stream) -> Result<Self> {
        Ok(Scratch { raw: DevBuf::alloc_async(values * 2, st)?, w: DevBuf::alloc_async(values * 4, st)? })
    }
}

/// The widths of a gated MLP's layer and its rows: [`Encoder::mlp`].
struct Mlp<'a> {
    name: &'a str,
    d: usize,
    ff: usize,
    bias: bool,
}

impl Encoder {
    pub fn load(st: SafeTensors) -> Result<Self> {
        if !is_qwen25vl(|k| st.info(k).ok().map(|i| i.shape.clone())) {
            bail!("not a Qwen2.5-VL 7B text encoder");
        }
        Ok(Encoder { st })
    }

    /// The matrix `name` as float32 [n, kk] in `t.w`.
    fn weight(&self, name: &str, (n, kk): (usize, usize), t: &Scratch, st: &Stream) -> Result<()> {
        let key = format!("{name}.weight");
        let info = self.st.info(&key)?;
        let values = n * kk;
        let whole = info.numel() == values;
        let scale = format!("{name}.weight_scale");
        // one fp8 scale for the whole matrix, and no factors for its inputs
        let fp8 = || -> Result<Option<f32>> {
            if info.dtype != Dt::F8 || self.st.has(&format!("{name}.pre_quant_scale")) {
                return Ok(None);
            }
            if !self.st.has(&scale) {
                return Ok(Some(1.0));
            }
            Ok(match self.st.f32_vec(&scale, false)?[..] {
                [v] => Some(v),
                _ => None,
            })
        };
        match info.dtype {
            Dt::BF16 | Dt::F16 if whole => {
                t.raw.upload(0, self.st.bytes(&key)?, st)?;
                let dt = if info.dtype == Dt::F16 { DT_F16 } else { DT_BF16 };
                k!(gpu_cast(dt, DT_F32, t.raw.ptr(), t.w.ptr(), values as i64, s(st)))?;
            }
            _ => match fp8()? {
                Some(v) if whole => {
                    t.raw.upload(0, self.st.bytes(&key)?, st)?;
                    k!(gpu_e4m3_to_f32(t.raw.ptr(), t.w.ptr(), values as i64, v, s(st)))?;
                }
                _ => {
                    let host = formats::rows(&self.st, &key, &(0..n).collect::<Vec<_>>())?;
                    ensure!(host.len() == values, "{key}: {} values, expected {n}x{kk}", host.len());
                    t.w.upload(0, &f32_bytes(&host), st)?;
                }
            },
        }
        self.st.evict(&key);
        Ok(())
    }

    /// A norm's weight or a bias, f32 [n].
    fn vector(&self, name: &str, n: usize, st: &Stream) -> Result<DevBuf> {
        let v = formats::rows(&self.st, name, &(0..n).collect::<Vec<_>>())?;
        ensure!(v.len() == n && self.st.info(name)?.numel() == n, "{name}: {:?}, expected {n} values", self.st.info(name)?.shape);
        let b = DevBuf::alloc_async(n * 4, st)?;
        b.upload(0, &f32_bytes(&v), st)?;
        Ok(b)
    }

    /// `out` = `a` through the layer `name`, plus `beta` times itself: `rows` rows, `to` values each, `stride` apart.
    #[allow(clippy::too_many_arguments)]
    fn linear(&self, name: &str, a: PM, (out, stride): (PM, usize), rows: usize, (to, from): (usize, usize), bias: bool, beta: f32, t: &Scratch, st: &Stream) -> Result<()> {
        self.weight(name, (to, from), t, st)?;
        let b = if bias { Some(self.vector(&format!("{name}.bias"), to, st)?) } else { None };
        k!(gpu_gemm(a, from as i64, t.w.ptr(), from as i64, out, stride as i64, b.as_ref().map_or(null(), |b| b.ptr()), rows as i64, to as i64, from as i64, 1,
            DT_F32, DT_F32, 1.0, beta, s(st)))
    }

    /// RMSNorm of `rows` rows of `x` into `out`.
    fn norm(&self, name: &str, x: PM, out: PM, rows: usize, d: usize, st: &Stream) -> Result<()> {
        let w = self.vector(name, d, st)?;
        k!(gpu_prologue_rows(DT_F32, PRO_RMS, x, d as i64, null(), 0, 0, w.ptr(), EPS, null(), null(), out, d as i64, rows as i32, d as i32, s(st)))
    }

    /// `x += down(silu(gate(n)) * up(n))` over `rows` rows; `n` is overwritten.
    fn mlp(&self, m: &Mlp, x: &DevBuf, n: &DevBuf, wide: &DevBuf, act: &DevBuf, rows: usize, t: &Scratch, st: &Stream) -> Result<()> {
        let (d, ff) = (m.d, m.ff);
        for (i, key) in ["gate_proj", "up_proj"].iter().enumerate() {
            self.linear(&format!("{}.{key}", m.name), n.ptr(), (wide.at(i * ff * 4), 2 * ff), rows, (ff, d), m.bias, 0.0, t, st)?;
        }
        k!(gpu_prologue_rows(DT_F32, PRO_SWIGLU, wide.ptr(), 2 * ff as i64, null(), 0, ff as i64, null(), 0.0, null(), null(), act.ptr(), ff as i64, rows as i32,
            ff as i32, s(st)))?;
        self.linear(&format!("{}.down_proj", m.name), act.ptr(), (n.ptr(), d), rows, (d, ff), m.bias, 0.0, t, st)?;
        add(x, n, rows * d, st)
    }

    pub fn has_vision(&self) -> bool {
        self.st.has("visual.patch_embed.proj.weight")
    }

    /// The tokens of one picture.
    pub fn see(&self, img: &PromptImage, st: &Stream) -> Result<Embeds> {
        ensure!(self.has_vision(), "this text encoder file has no vision tower, which pictures need");
        let (gh, gw) = patch_grid(img.height, img.width);
        let grid = (gh / MERGE, gw / MERGE);
        let (order, sizes) = windows(grid.0, grid.1);
        let at = patch_order(&order);
        let (n, tokens) = (at.len(), order.len());
        let buf = |d: usize| DevBuf::alloc_async(n * d * 4, st);
        let t = Scratch::new((V * UNIT * V * UNIT).max(V_FF * V), st)?;
        let x = buf(V)?;
        {
            let px = buf(FRAME)?;
            px.upload(0, &f32_bytes(&patches(&bilinear(img, gh * PATCH, gw * PATCH), &at, gw)), st)?;
            // the picture is both frames of the Conv3d's patch, so its two slices add up
            let name = "visual.patch_embed.proj.weight";
            let v = formats::rows(&self.st, name, &(0..V).collect::<Vec<_>>())?;
            ensure!(v.len() == V * 2 * FRAME, "{name}: {} values", v.len());
            let side = PATCH * PATCH;
            let w: Vec<f32> = v.chunks_exact(2 * side).flat_map(|c| (0..side).map(move |i| c[i] + c[side + i])).collect();
            t.w.upload(0, &f32_bytes(&w), st)?;
            k!(gpu_gemm(px.ptr(), FRAME as i64, t.w.ptr(), FRAME as i64, x.ptr(), V as i64, null(), n as i64, V as i64, FRAME as i64, 1, DT_F32, DT_F32, 1.0, 0.0,
                s(st)))?;
        }
        let rope = DevBuf::alloc_async(n * V_HD * 4, st)?;
        rope.upload(0, &f32_bytes(&vision_rope(&at)), st)?;
        let (normed, qkv, wide, act) = (buf(V)?, buf(3 * V)?, buf(2 * V_FF)?, buf(V_FF)?);
        let (row, h, hd) = (3 * V as i64, V_HEADS as i32, V_HD as i32);
        for b in 0..V_BLOCKS {
            let name = |k: &str| format!("visual.blocks.{b}.{k}");
            self.norm(&name("norm1.weight"), x.ptr(), normed.ptr(), n, V, st)?;
            self.linear(&name("attn.qkv"), normed.ptr(), (qkv.ptr(), 3 * V), n, (3 * V, V), true, 0.0, &t, st)?;
            k!(gpu_rope_rows(qkv.ptr(), row, rope.ptr(), n as i32, h, hd, s(st)))?;
            k!(gpu_rope_rows(qkv.at(V * 4), row, rope.ptr(), n as i32, h, hd, s(st)))?;
            let whole = [tokens];
            let mut from = 0;
            for &size in if V_FULL.contains(&b) { &whole[..] } else { &sizes[..] } {
                let (q, len) = (qkv.at(from * 3 * V * 4), (size * UNIT) as i32);
                k!(gpu_attn_small(DT_F32, q, row, off(q, V * 4), off(q, 2 * V * 4), row, h, h, hd, len, len, act.at(from * V * 4), V as i64,
                    1.0 / (V_HD as f32).sqrt(), 0, s(st)))?;
                from += size * UNIT;
            }
            self.linear(&name("attn.proj"), act.ptr(), (normed.ptr(), V), n, (V, V), true, 0.0, &t, st)?;
            add(&x, &normed, n * V, st)?;
            self.norm(&name("norm2.weight"), x.ptr(), normed.ptr(), n, V, st)?;
            self.mlp(&Mlp { name: &name("mlp"), d: V, ff: V_FF, bias: true }, &x, &normed, &wide, &act, n, &t, st)?;
        }
        self.norm("visual.merger.ln_q.weight", x.ptr(), normed.ptr(), n, V, st)?;
        let m = UNIT * V;
        self.linear("visual.merger.mlp.0", normed.ptr(), (x.ptr(), m), tokens, (m, m), true, 0.0, &t, st)?;
        k!(gpu_gelu_f32(x.ptr(), (tokens * m) as i64, 0, s(st)))?;
        let out = DevBuf::alloc_async(tokens * D * 4, st)?;
        self.linear("visual.merger.mlp.2", x.ptr(), (out.ptr(), D), tokens, (D, m), true, 0.0, &t, st)?;
        // back from the windows' order to rows
        let rows = DevBuf::alloc(tokens * D * 4)?;
        for (i, &(r, c)) in order.iter().enumerate() {
            memcpy_d2d(rows.at((r * grid.1 + c) * D * 4), out.at(i * D * 4), D * 4, st)?;
        }
        st.sync()?;
        Ok(Embeds { rows, tokens, grid })
    }

    /// The conditioning of `ids`, f32 [rows, D], from the template's user turn on. Each of `pictures` takes the place of an
    /// `<|image_pad|>`, in order.
    pub fn encode(&self, ids: &[u32], pictures: &[&Embeds], st: &Stream) -> Result<(DevBuf, usize)> {
        ensure!(!ids.is_empty(), "no tokens for the text encoder");
        let text = formats::rows(&self.st, "model.embed_tokens.weight", &ids.iter().map(|&t| t as usize).collect::<Vec<_>>())?;
        ensure!(text.len() == ids.len() * D, "token embeddings of {} values", text.len() / ids.len());
        let pads: Vec<usize> = (0..ids.len()).filter(|&i| ids[i] == IMAGE_PAD).take(pictures.len()).collect();
        ensure!(pads.len() == pictures.len(), "{} pictures in a prompt with room for {}", pictures.len(), pads.len());
        let l = ids.len() + pictures.iter().map(|p| p.tokens).sum::<usize>() - pictures.len();
        let x = DevBuf::alloc_async(l * D * 4, st)?;
        let mut spans = Vec::new();
        let (mut from, mut to) = (0, 0);
        for (&pad, p) in pads.iter().zip(pictures) {
            x.upload(to * D * 4, &f32_bytes(&text[from * D..pad * D]), st)?;
            to += pad - from;
            memcpy_d2d(x.at(to * D * 4), p.rows.ptr(), p.tokens * D * 4, st)?;
            spans.push((to, p.tokens, p.grid));
            to += p.tokens;
            from = pad + 1;
        }
        x.upload(to * D * 4, &f32_bytes(&text[from * D..]), st)?;
        let rope = DevBuf::alloc_async(l * HD * 4, st)?;
        rope.upload(0, &f32_bytes(&text_rope(&te::position_ids(l, &spans))), st)?;

        let t = Scratch::new(FF * D, st)?;
        let buf = |d: usize| DevBuf::alloc_async(l * d * 4, st);
        // q, then k, then v
        let kv = KV_HEADS * HD;
        let row = D + 2 * kv;
        let (normed, qkv, wide, act) = (buf(D)?, buf(row)?, buf(2 * FF)?, buf(FF)?);
        let (li, ri) = (l as i32, row as i64);
        for i in 0..LAYERS {
            let name = |k: &str| format!("model.layers.{i}.{k}");
            self.norm(&name("input_layernorm.weight"), x.ptr(), normed.ptr(), l, D, st)?;
            for (key, at, n) in [("q_proj", 0, D), ("k_proj", D, kv), ("v_proj", D + kv, kv)] {
                self.linear(&name(&format!("self_attn.{key}")), normed.ptr(), (qkv.at(at * 4), row), l, (n, D), true, 0.0, &t, st)?;
            }
            k!(gpu_rope_rows(qkv.ptr(), ri, rope.ptr(), li, HEADS as i32, HD as i32, s(st)))?;
            k!(gpu_rope_rows(qkv.at(D * 4), ri, rope.ptr(), li, KV_HEADS as i32, HD as i32, s(st)))?;
            k!(gpu_attn_small(DT_F32, qkv.ptr(), ri, qkv.at(D * 4), qkv.at((D + kv) * 4), ri, HEADS as i32, KV_HEADS as i32, HD as i32, li, li, act.ptr(), D as i64,
                1.0 / (HD as f32).sqrt(), 1, s(st)))?;
            self.linear(&name("self_attn.o_proj"), act.ptr(), (x.ptr(), D), l, (D, D), false, 1.0, &t, st)?;
            self.norm(&name("post_attention_layernorm.weight"), x.ptr(), normed.ptr(), l, D, st)?;
            self.mlp(&Mlp { name: &name("mlp"), d: D, ff: FF, bias: false }, &x, &normed, &wide, &act, l, &t, st)?;
        }
        self.norm("model.norm.weight", x.ptr(), normed.ptr(), l, D, st)?;
        // every picture comes after the system turn
        let skip = te::template_end(ids);
        let out = DevBuf::alloc_async((l - skip) * D * 4, st)?;
        memcpy_d2d(out.ptr(), normed.at(skip * D * 4), (l - skip) * D * 4, st)?;
        Ok((out, l - skip))
    }
}

/// `x += y` over `n` values.
fn add(x: &DevBuf, y: &DevBuf, n: usize, st: &Stream) -> Result<()> {
    k!(gpu_add_f32(x.ptr(), y.ptr(), n as i64, s(st)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grids_match_smart_resize() {
        // 384x384 and 1024x1024, as the edit nodes size their pictures, a wide one, and one below the smallest
        assert_eq!(patch_grid(384, 384), (28, 28));
        assert_eq!(patch_grid(1024, 1024), (74, 74));
        assert_eq!(patch_grid(288, 512), (20, 36));
        assert_eq!(patch_grid(28, 28), (4, 4));
    }

    #[test]
    fn windows_are_cut_at_the_edges() {
        let (order, sizes) = windows(5, 6);
        assert_eq!(sizes, [16, 8, 4, 2]);
        assert_eq!((order[4], order[16], order[28]), ((1, 0), (0, 4), (4, 4)));
        let mut all = order.clone();
        all.sort();
        all.dedup();
        assert_eq!(all.len(), 30);
        assert_eq!(windows(4, 4).1, [16]);
        assert_eq!(patch_order(&[(1, 2)]), [(2, 4), (2, 5), (3, 4), (3, 5)]);
    }

    #[test]
    fn rope_sections_read_their_axis() {
        let t = text_rope(&[[0.0, 1.0, 2.0]]);
        assert_eq!(t.len(), HD);
        let angle = |j: usize, p: f32| (p / THETA.powf((2 * j) as f32 / HD as f32)).sin();
        assert_eq!((t[2 * 15 + 1], t[2 * 16 + 1], t[2 * 40 + 1]), (0.0, angle(16, 1.0), angle(40, 2.0)));
        assert_eq!(vision_rope(&[(1, 0)]).len(), V_HD);
    }

    #[test]
    fn tells_the_encoder_from_others() {
        let shape = |k: &str| match k {
            "model.layers.0.input_layernorm.weight" | "model.layers.0.self_attn.q_proj.bias" | "model.layers.27.input_layernorm.weight" => Some(vec![D]),
            _ => None,
        };
        assert!(is_qwen25vl(shape));
        // Qwen3's layers have no biases
        assert!(!is_qwen25vl(|k| shape(k).filter(|_| !k.ends_with("bias"))));
    }
}
