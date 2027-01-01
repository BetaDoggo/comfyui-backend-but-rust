//! Ming-Image: a single-stream DiT of the Z-Image / Lumina 2 kind (int8 ConvRot blocks, bf16 activations like ComfyUI)
//! over [context ; image]. The context is the text encoder's connector rows, then its direct rows; two refiner blocks run
//! over it once per prompt. Two modulated refiner blocks run over the image alone, then the main blocks over both.
//!
//! Blocks are sandwich-normed: an RMSNorm before and another after each of the attention and the MLP, the second one
//! inside the gate.
//!
//! Z-Image is the same model with learned pad tokens: the context is a Qwen3 4B's hidden states alone, and both it and the
//! image are filled up to a multiple of 32 tokens with their pad token before the refiners.

use crate::cuda::{memcpy_d2d, DevBuf, Stream};
use crate::dit::Dit as KreaDit;
use crate::ffi::{k, null, off, s, DT_BF16, P, PM, PRO_LAYERNORM, PRO_PLAIN, PRO_RMS, PRO_SILU, PRO_SWIGLU};
use crate::mingte;
use crate::offload::{plan, Layout, Plan, Store, WeightSet};
use crate::st::{bf16_bytes, f32_bytes, Dt, SafeTensors};
use anyhow::{bail, ensure, Result};
use std::collections::HashMap;

pub const F: usize = 3840;
const H: usize = 30;
const HD: usize = 128;
const QKV: usize = 3 * F;
const MLP: usize = 10240;
/// Latent channels, at /8; a token is a 2x2 patch of them.
pub const CH: usize = 16;
pub const PATCH: usize = 2;
const TOK: usize = CH * PATCH * PATCH;
const TDIM: usize = 256;
const THID: usize = 1024;
const EPS: f32 = 1e-5;
/// torch's default for an RMSNorm without one, which the q and k norms are.
const QK_EPS: f32 = f32::EPSILON;
const THETA: f64 = 256.0;
const AXES: [usize; 3] = [32, 48, 48];
const REFINERS: usize = 2;
/// The image's position on the first RoPE axis follows the context rounded up to this.
const PAD_MULTIPLE: usize = 32;
/// Sigmas whose modulation stays cached.
const MOD_CACHE: usize = 64;

/// True if `rows` (a tensor's first dimension) finds a Ming-Image diffusion model: Z-Image's keys and width, without its
/// learned pad tokens.
pub fn is_ming(rows: impl Fn(&str) -> Option<usize>) -> bool {
    rows("cap_embedder.1.weight") == Some(F) && rows("noise_refiner.0.attention.k_norm.weight").is_some()
        && rows("layers.0.attention.qkv.weight").is_some() && rows("cap_pad_token").is_none() && rows("dec_net.cond_embed.weight").is_none()
}

/// True if `rows` finds a Z-Image diffusion model: the same with its learned pad tokens.
pub fn is_zimage(rows: impl Fn(&str) -> Option<usize>) -> bool {
    rows("cap_embedder.1.weight") == Some(F) && rows("noise_refiner.0.attention.k_norm.weight").is_some()
        && rows("layers.0.attention.qkv.weight").is_some() && rows("cap_pad_token").is_some() && rows("x_pad_token").is_some()
        && rows("dec_net.cond_embed.weight").is_none() && rows("siglip_embedder.0.weight").is_none()
}

/// The width of the hidden states Z-Image reads: Qwen3 4B's.
pub const Z_CAP: usize = 2560;

/// True if the blocks are int8, the only format they run in ([`prepare`]).
pub fn is_int8(st: &SafeTensors) -> bool {
    st.has("layers.0.attention.qkv.weight_scale") && st.info("layers.0.attention.qkv.weight").is_ok_and(|i| i.dtype == Dt::I8)
}

/// Ready a file for [`Dit::load`]: every block's projections in int8 ConvRot, the rest in floats.
pub fn prepare(st: &mut SafeTensors, s0: &Stream) -> Result<()> {
    const PROJ: [&str; 6] = ["attention.qkv", "attention.out", "feed_forward.w1", "feed_forward.w3", "feed_forward.w2", "adaLN_modulation.0"];
    let names: Vec<String> = ["noise_refiner.", "context_refiner.", "layers."].iter().flat_map(|p| crate::formats::layers(st, p, &PROJ)).collect();
    crate::formats::int8_model(st, "ming", &names, s0)
}

/// Which main blocks take int8 attention: those the checkpoint marks for it, as ComfyUI runs them, or every one when it
/// marks none. The published file leaves out 16 to 18, where int8 visibly changes the image.
fn int8_blocks(st: &SafeTensors, n: usize) -> Vec<bool> {
    let marked: Vec<bool> = (0..n).map(|i| {
        let config = st.bytes(&format!("layers.{i}.attention.comfy_attention.config")).ok().and_then(|b| serde_json::from_slice::<serde_json::Value>(b).ok());
        config.is_some_and(|c| c["attention"] == "comfy_kitchen_int8")
    }).collect();
    if marked.contains(&true) { marked } else { vec![true; n] }
}

extern "C" {
    fn gpu_ming_norm_add(x: PM, ldx: i64, y: P, ldy: i64, w: P, gate: P, eps: f32, rows: i32, k: i32, s: PM) -> i32;
    fn gpu_ming_patchify(lat: P, tok: PM, c: i32, h: i32, w: i32, p: i32, s: PM) -> i32;
}

macro_rules! mk {
    ($f:ident ( $($a:expr),* $(,)? )) => {
        crate::ffi::ok(unsafe { $f($($a),*) }, stringify!($f))
    };
}

/// One prompt, through the context refiner.
pub struct Context {
    /// bf16 [len, F]
    pub ctx: DevBuf,
    pub len: usize,
}

/// Everything derived from sigma alone.
struct Mods {
    /// bf16 [blocks][4][F]: the attention's scale and gate (tanh), then the MLP's
    blocks: DevBuf,
    /// bf16 [F]: the final layer's scale
    head: DevBuf,
    /// bf16 [TDIM]: the timestep embedding every modulation comes from
    temb: DevBuf,
}

pub struct Dit {
    globals: DevBuf,
    gl: Layout,
    /// The image's refiner blocks, then the main ones.
    pub blocks: WeightSet,
    /// The context's refiner blocks, which run once per prompt.
    refiner: WeightSet,
    pub attn_variant: i32,
    pub int8_attn: bool,
    /// Int8 attention on every block, whatever the checkpoint marks.
    pub override_attn: bool,
    /// Z-Image: the learned pad tokens fill the context and the image.
    zimage: bool,
    /// [`int8_blocks`], after the image's refiner blocks, which are int8.
    int8_blocks: Vec<bool>,
    mods: HashMap<u32, Mods>,
    prof: std::cell::RefCell<crate::prof::Prof>,
}

fn block_layout(st: &SafeTensors, pre: &str, modulated: bool) -> Result<Layout> {
    let n = |x: &str| format!("{pre}.{x}");
    let mut l = Layout::new();
    for (key, names) in [("qkv", &["attention.qkv"][..]), ("o", &["attention.out"]), ("gu", &["feed_forward.w1", "feed_forward.w3"]),
        ("d", &["feed_forward.w2"])]
    {
        let of = |suffix: &str| names.iter().map(|x| n(&format!("{x}.{suffix}"))).collect::<Vec<_>>();
        l.raw(st, &format!("w{key}"), &of("weight"))?;
        l.raw(st, &format!("s{key}"), &of("weight_scale"))?;
    }
    for (key, name) in [("n1", "attention_norm1"), ("n2", "attention_norm2"), ("f1", "ffn_norm1"), ("f2", "ffn_norm2"), ("qn", "attention.q_norm"),
        ("kn", "attention.k_norm")]
    {
        l.f32(st, key, &n(&format!("{name}.weight")), 0.0)?;
    }
    if modulated {
        l.raw(st, "wm", &[n("adaLN_modulation.0.weight")])?;
        l.raw(st, "sm", &[n("adaLN_modulation.0.weight_scale")])?;
        l.bf16(st, "bm", &[n("adaLN_modulation.0.bias")])?;
    }
    Ok(l)
}

pub fn globals_layout(st: &SafeTensors) -> Result<Layout> {
    let mut g = Layout::new();
    for (key, name) in [("x_w", "x_embedder.weight"), ("x_b", "x_embedder.bias"), ("t0_w", "t_embedder.mlp.0.weight"), ("t0_b", "t_embedder.mlp.0.bias"),
        ("t2_w", "t_embedder.mlp.2.weight"), ("t2_b", "t_embedder.mlp.2.bias"), ("c_w", "cap_embedder.1.weight"), ("c_b", "cap_embedder.1.bias"),
        ("fm_w", "final_layer.adaLN_modulation.1.weight"), ("fm_b", "final_layer.adaLN_modulation.1.bias"), ("fl_w", "final_layer.linear.weight"),
        ("fl_b", "final_layer.linear.bias")]
    {
        g.bf16(st, key, &[name.to_string()])?;
    }
    g.f32(st, "c_n", "cap_embedder.0.weight", 0.0)?;
    if st.has("cap_pad_token") {
        g.bf16(st, "c_pad", &["cap_pad_token".to_string()])?;
        g.bf16(st, "x_pad", &["x_pad_token".to_string()])?;
    }
    g.bytes("zero", vec![0u8; F * 2]);
    Ok(g)
}

pub fn n_blocks(st: &SafeTensors) -> usize {
    (0..).take_while(|i| st.has(&format!("layers.{i}.attention.qkv.weight"))).count()
}

/// Rough activation footprint of one denoising step (bytes) over `l` tokens.
pub fn step_activation_bytes(l: usize) -> usize {
    l * (F * 2 /*x*/ + QKV * 2 + F * 2 /*attn*/ + 2 * MLP * 2 + MLP /*int8*/ + F * 2 /*projection*/ + 8) + 2 * l * 2 * F * 2 /*int8 attn*/ + (128 << 20)
}

/// RoPE table [len + h * w][64][(cos, sin)]: context tokens count up from 1 on the first axis; the image sits at one
/// place on it past them, its rows and columns on the other two. The image's `pad` tokens (Z-Image) are all at the origin.
pub fn rope_table(len: usize, h: usize, w: usize, pad: usize) -> Vec<f32> {
    let omegas: Vec<Vec<f64>> = AXES.iter().map(|&d| (0..d / 2).map(|i| 1.0 / THETA.powf(2.0 * i as f64 / d as f64)).collect()).collect();
    let mut t = Vec::with_capacity((len + h * w + pad) * HD);
    let mut row = |pos: [usize; 3]| {
        for (om, p) in omegas.iter().zip(pos) {
            for o in om {
                let a = p as f64 * o;
                t.push(a.cos() as f32);
                t.push(a.sin() as f32);
            }
        }
    };
    for i in 0..len {
        row([i + 1, 0, 0]);
    }
    let at = len.next_multiple_of(PAD_MULTIPLE) + 1;
    for y in 0..h {
        for x in 0..w {
            row([at, y, x]);
        }
    }
    for _ in 0..pad {
        row([0; 3]);
    }
    t
}

impl Dit {
    pub fn load(st: &SafeTensors, block_budget: usize, slots: usize, threads: usize, s0: &Stream) -> Result<Self> {
        if !is_int8(st) {
            bail!("only int8 ConvRot Ming-Image checkpoints");
        }
        let gl = globals_layout(st)?;
        let mut host = vec![0u8; gl.size];
        gl.pack(st, &mut host)?;
        let globals = DevBuf::alloc(gl.size)?;
        globals.upload(0, &host, s0)?;
        s0.sync()?;
        let mut layouts = (0..REFINERS).map(|i| block_layout(st, &format!("noise_refiner.{i}"), true)).collect::<Result<Vec<_>>>()?;
        let n = n_blocks(st);
        let zimage = gl.keys().iter().any(|k| k == "c_pad");
        let int8_blocks = [vec![true; REFINERS], int8_blocks(st, n)].concat();
        for i in 0..n {
            layouts.push(block_layout(st, &format!("layers.{i}"), true)?);
        }
        let p = plan(&layouts, block_budget, slots);
        let blocks = WeightSet::load("ming blocks", st, layouts, p, threads)?;
        let refiner = (0..REFINERS).map(|i| block_layout(st, &format!("context_refiner.{i}"), false)).collect::<Result<Vec<_>>>()?;
        let refiner = WeightSet::load("ming context refiner", st, refiner, Plan { resident: 0, slots: 1 }, threads)?;
        Ok(Dit { globals, gl, blocks, refiner, attn_variant: 0, int8_attn: true, override_attn: false, zimage, int8_blocks, mods: HashMap::new(), prof: Default::default() })
    }

    /// Everywhere this model keeps weights, to patch them in place.
    pub fn stores(&mut self) -> Vec<Store<'_>> {
        vec![Store::Set(&mut self.blocks), Store::Set(&mut self.refiner), Store::Buf(&self.globals, &self.gl)]
    }

    /// Forget what was derived from the weights. A [`Context`] is too, and is its holder's to drop.
    pub fn clear_mods(&mut self) {
        self.mods.clear();
    }

    fn g(&self, key: &str) -> PM {
        self.globals.at(self.gl.off(key))
    }

    fn mark(&self, stage: &'static str, st: &Stream) -> Result<()> {
        self.prof.borrow_mut().mark(stage, st)
    }

    /// bf16 linear with its bias inside the product, which is torch's result for the patch embedder.
    #[allow(clippy::too_many_arguments)]
    fn gemm(&self, a: PM, w: PM, bias: PM, out: PM, rows: usize, n: usize, kk: usize, st: &Stream) -> Result<()> {
        let (ki, ni) = (kk as i64, n as i64);
        k!(gpu_gemm(a, ki, w, ki, out, ni, bias, rows as i64, ni, ki, 1, DT_BF16, DT_BF16, 1.0, 0.0, s(st)))
    }

    fn rms(&self, x: PM, w: P, out: PM, rows: usize, width: usize, st: &Stream) -> Result<()> {
        let ld = width as i64;
        k!(gpu_prologue_rows(DT_BF16, PRO_RMS, x, ld, null(), 0, 0, w, EPS, null(), null(), out, ld, rows as i32, width as i32, s(st)))
    }

    /// flash attention only needs a softmax scratch; int8 attention quantizes q, k and v into it
    fn attn_workspace(&self, batch: usize, l: usize) -> usize {
        let flash = H * batch * l * 4;
        if self.int8_attn {
            flash.max(unsafe { crate::ffi::gpu_int8_attn_workspace(batch as i32, H as i32, H as i32, l as i32, l as i32) as usize })
        } else {
            flash
        }
    }

    /// Self attention of `batch` sequences of `l` rows, packed q, k, v from `q`, after per-head RMSNorm and RoPE of q and k.
    #[allow(clippy::too_many_arguments)]
    fn attention(&self, q: PM, out: PM, ws: PM, batch: usize, l: usize, int8: bool, (qn, kn, rope): (P, P, P), st: &Stream) -> Result<()> {
        let (kp, vp) = (off(q, F * 2), off(q, 2 * F * 2));
        let (hi, hs, sc, b, li) = (H as i32, HD as i64, 1.0 / (HD as f32).sqrt(), batch as i32, l as i32);
        let (bs, rs, ob, or) = ((l * QKV) as i64, QKV as i64, (l * F) as i64, F as i64);
        if int8 {
            return k!(gpu_int8_attn_norm_rope(q, kp, vp, out, ws, b, li, li, hi, hi, bs, rs, hs, bs, rs, hs, bs, rs, hs, ob, or, hs, sc, qn, kn, QK_EPS,
                rope, 1, s(st)));
        }
        for i in 0..batch {
            k!(gpu_qk_norm_rope(DT_BF16, HD as i32, off(q, i * l * QKV * 2), rs, 0, F as i32, hi, hi, qn, kn, QK_EPS, rope, 1, li, s(st)))?;
        }
        k!(gpu_flash_attn(q, kp, vp, out, ws, b, li, li, hi, hi, bs, rs, hs, bs, rs, hs, bs, rs, hs, ob, or, hs, sc, self.attn_variant, s(st)))
    }

    /// One block over `batch` sequences of `l` rows of `x`, with its modulation (bf16 [4][F]) or none.
    #[allow(clippy::too_many_arguments)]
    fn block(&self, base: PM, lay: &Layout, x: PM, batch: usize, l: usize, int8: bool, rope: P, mods: Option<PM>, w: &Work, st: &Stream) -> Result<()> {
        let wp = |key: &str| off(base, lay.off(key));
        let rows = batch * l;
        let (fi, m, r) = (F as i64, rows as i32, rows as i64);
        // scale and gate of the attention, then of the MLP; a null scale is no modulation
        let md = |j: usize| mods.map_or(std::ptr::null_mut(), |p| off(p, j * F * 2));
        let zero = if mods.is_some() { self.g("zero") as P } else { null() };
        let (a8, asc) = (w.a8.ptr(), w.asc.ptr());
        k!(gpu_quant_rows(DT_BF16, PRO_RMS, x, fi, null(), 0, 0, wp("n1"), EPS, md(0), zero, a8, asc, m, F as i32, 1, s(st)))?;
        k!(gpu_int8_gemm(a8, wp("wqkv"), asc, wp("sqkv"), null(), w.qkv.ptr(), r, QKV as i64, fi, DT_BF16, s(st)))?;
        self.mark("qkv", st)?;
        self.attention(w.qkv.ptr(), w.attn.ptr(), w.ws.ptr(), batch, l, int8, (wp("qn"), wp("kn"), rope), st)?;
        self.mark("attention", st)?;
        k!(gpu_quant_rows(DT_BF16, PRO_PLAIN, w.attn.ptr(), fi, null(), 0, 0, null(), 0.0, null(), null(), a8, asc, m, F as i32, 1, s(st)))?;
        k!(gpu_int8_gemm(a8, wp("wo"), asc, wp("so"), null(), w.attn.ptr(), r, fi, fi, DT_BF16, s(st)))?;
        mk!(gpu_ming_norm_add(x, fi, w.attn.ptr(), fi, wp("n2"), md(1), EPS, m, F as i32, s(st)))?;
        self.mark("out", st)?;
        k!(gpu_quant_rows(DT_BF16, PRO_RMS, x, fi, null(), 0, 0, wp("f1"), EPS, md(2), zero, a8, asc, m, F as i32, 1, s(st)))?;
        k!(gpu_int8_gemm(a8, wp("wgu"), asc, wp("sgu"), null(), w.gu.ptr(), r, (2 * MLP) as i64, fi, DT_BF16, s(st)))?;
        k!(gpu_quant_rows(DT_BF16, PRO_SWIGLU, w.gu.ptr(), (2 * MLP) as i64, null(), 0, MLP as i64, null(), 0.0, null(), null(), a8, asc, m, MLP as i32,
            1, s(st)))?;
        k!(gpu_int8_gemm(a8, wp("wd"), asc, wp("sd"), null(), w.attn.ptr(), r, fi, MLP as i64, DT_BF16, s(st)))?;
        mk!(gpu_ming_norm_add(x, fi, w.attn.ptr(), fi, wp("f2"), md(3), EPS, m, F as i32, s(st)))?;
        self.mark("mlp", st)
    }

    /// The context embedder and refiner depend on the prompt alone, so they run once per prompt.
    pub fn encode_context(&mut self, c: &mingte::Cond, st: &Stream) -> Result<Context> {
        ensure!(self.refiner.len() == REFINERS, "no context refiner");
        let (q, len) = (mingte::QUERIES, mingte::QUERIES + c.len);
        let c16 = DevBuf::alloc_async(q * mingte::CAP * 2, st)?;
        k!(gpu_f32_to_bf16(c.cap.ptr(), c16.ptr(), (q * mingte::CAP) as i64, s(st)))?;
        let n = DevBuf::alloc_async(q * mingte::CAP * 2, st)?;
        self.rms(c16.ptr(), self.g("c_n"), n.ptr(), q, mingte::CAP, st)?;
        let x = DevBuf::alloc(len * F * 2)?;
        self.gemm(n.ptr(), self.g("c_w"), self.g("c_b"), x.ptr(), q, F, mingte::CAP, st)?;
        k!(gpu_f32_to_bf16(c.direct.ptr(), off(x.ptr(), q * F * 2), (c.len * F) as i64, s(st)))?;
        self.refine(x, len, st)
    }

    /// Z-Image's context: `rows` of a Qwen3 4B's hidden states (f32 [rows][`Z_CAP`]) through the embedder, then the pad
    /// token up to a multiple of 32.
    pub fn encode_zimage(&mut self, cap: &DevBuf, rows: usize, st: &Stream) -> Result<Context> {
        ensure!(self.zimage && rows > 0, "not a Z-Image model, or an empty prompt");
        let (c16, n) = (DevBuf::alloc_async(rows * Z_CAP * 2, st)?, DevBuf::alloc_async(rows * Z_CAP * 2, st)?);
        k!(gpu_f32_to_bf16(cap.ptr(), c16.ptr(), (rows * Z_CAP) as i64, s(st)))?;
        self.rms(c16.ptr(), self.g("c_n"), n.ptr(), rows, Z_CAP, st)?;
        let len = rows.next_multiple_of(PAD_MULTIPLE);
        let x = DevBuf::alloc(len * F * 2)?;
        self.gemm(n.ptr(), self.g("c_w"), self.g("c_b"), x.ptr(), rows, F, Z_CAP, st)?;
        for i in rows..len {
            memcpy_d2d(off(x.ptr(), i * F * 2), self.g("c_pad"), F * 2, st)?;
        }
        self.refine(x, len, st)
    }

    /// The context's refiner blocks over `x`.
    fn refine(&mut self, x: DevBuf, len: usize, st: &Stream) -> Result<Context> {
        let rope = self.rope(len, 0, 0, st)?;
        let w = self.work(1, len, st)?;
        for b in 0..REFINERS {
            let base = self.refiner.acquire(b, st)?;
            let lay = self.refiner.layouts[b].clone();
            self.block(base, &lay, x.ptr(), 1, len, self.int8_attn, rope.ptr(), None, &w, st)?;
            self.refiner.release(b, st)?;
        }
        Ok(Context { ctx: x, len })
    }

    pub fn rope(&self, len: usize, h: usize, w: usize, st: &Stream) -> Result<DevBuf> {
        let t = rope_table(len, h, w, self.image_pad(h * w));
        let d = DevBuf::alloc_async(t.len() * 4, st)?;
        d.upload(0, &f32_bytes(&t), st)?;
        Ok(d)
    }

    /// Pad tokens after an image of `li` tokens.
    fn image_pad(&self, li: usize) -> usize {
        if self.zimage { li.next_multiple_of(PAD_MULTIPLE) - li } else { 0 }
    }

    fn work(&self, batch: usize, l: usize, st: &Stream) -> Result<Work> {
        let rows = batch * l;
        Ok(Work {
            a8: DevBuf::alloc_async(rows * MLP, st)?,
            asc: DevBuf::alloc_async(rows * 4, st)?,
            qkv: DevBuf::alloc_async(rows * QKV * 2, st)?,
            attn: DevBuf::alloc_async(rows * F * 2, st)?,
            gu: DevBuf::alloc_async(rows * 2 * MLP * 2, st)?,
            ws: DevBuf::alloc_async(self.attn_workspace(batch, l), st)?,
        })
    }

    /// The timestep embedding and the final layer's scale; the blocks fill in theirs as they come.
    fn time_mods(&self, sigma: f32, st: &Stream) -> Result<Mods> {
        let silu = |x: PM, n: usize, out: PM| -> Result<()> {
            k!(gpu_prologue_rows(DT_BF16, PRO_SILU, x, n as i64, null(), 0, 0, null(), 0.0, null(), null(), out, n as i64, 1, n as i32, s(st)))
        };
        // the model's time runs the other way
        let emb = DevBuf::alloc_async(TDIM * 2, st)?;
        emb.upload(0, &bf16_bytes(&KreaDit::timestep_embedding(1.0 - sigma)), st)?;
        let (a, b) = (DevBuf::alloc_async(THID * 2, st)?, DevBuf::alloc_async(THID * 2, st)?);
        self.gemm(emb.ptr(), self.g("t0_w"), self.g("t0_b"), a.ptr(), 1, THID, TDIM, st)?;
        silu(a.ptr(), THID, b.ptr())?;
        let temb = DevBuf::alloc(TDIM * 2)?;
        self.gemm(b.ptr(), self.g("t2_w"), self.g("t2_b"), temb.ptr(), 1, TDIM, THID, st)?;
        silu(temb.ptr(), TDIM, b.ptr())?;
        let head = DevBuf::alloc(F * 2)?;
        self.gemm(b.ptr(), self.g("fm_w"), self.g("fm_b"), head.ptr(), 1, F, TDIM, st)?;
        Ok(Mods { blocks: DevBuf::alloc(self.blocks.len() * 4 * F * 2)?, head, temb })
    }

    /// One model evaluation of `batch` latents (f32 [batch, 16, h, w]) that share the prompt: writes the denoised ones to
    /// `den`. `rope` is [`Self::rope`]'s for this context and size.
    #[allow(clippy::too_many_arguments)]
    pub fn predict(&mut self, latent: &DevBuf, batch: usize, h: usize, w: usize, c: &Context, rope: &DevBuf, sigma: f32, den: &DevBuf, st: &Stream,
        mut probe: Option<&mut dyn FnMut(&str, &DevBuf, usize)>) -> Result<()> {
        // the image's tokens, then with its pad tokens
        let lt = (h / PATCH) * (w / PATCH);
        let li = lt + self.image_pad(lt);
        let l = c.len + li;
        let plane = CH * h * w * 4;
        let row = F * 2;
        let cached = self.mods.remove(&sigma.to_bits());
        let hit = cached.is_some();
        if !hit && self.mods.len() >= MOD_CACHE {
            self.mods.clear();
        }
        let mods = match cached {
            Some(md) => md,
            None => self.time_mods(sigma, st)?,
        };
        self.mark("start", st)?;
        // each sequence's [context ; image], the image refined first
        let img = DevBuf::alloc_async(batch * li * row, st)?;
        let tok = DevBuf::alloc_async(batch * li * TOK * 2, st)?;
        for i in 0..batch {
            let ti = off(tok.ptr(), i * li * TOK * 2);
            mk!(gpu_ming_patchify(off(latent.ptr(), i * plane), ti, CH as i32, h as i32, w as i32, PATCH as i32, s(st)))?;
            // cuBLAS picks its algorithm by the rows, so each image keeps its own GEMM and its result alone
            self.gemm(ti, self.g("x_w"), self.g("x_b"), off(img.ptr(), i * li * row), lt, F, TOK, st)?;
            for j in lt..li {
                memcpy_d2d(off(img.ptr(), (i * li + j) * row), self.g("x_pad"), row, st)?;
            }
        }
        if let Some(p) = probe.as_mut() {
            p("x_embedder", &img, li * row);
        }
        let x = DevBuf::alloc_async(batch * l * row, st)?;
        let work = self.work(batch, l, st)?;
        for b in 0..self.blocks.len() {
            let base = self.blocks.acquire(b, st)?;
            let lay = self.blocks.layouts[b].clone();
            let md = off(mods.blocks.ptr(), b * 4 * row);
            let int8 = self.int8_attn && (self.override_attn || self.int8_blocks[b]);
            if !hit {
                let wp = |key: &str| off(base, lay.off(key));
                k!(gpu_quant_rows(DT_BF16, PRO_PLAIN, mods.temb.ptr(), TDIM as i64, null(), 0, 0, null(), 0.0, null(), null(), work.a8.ptr(),
                    work.asc.ptr(), 1, TDIM as i32, 1, s(st)))?;
                k!(gpu_int8_gemm(work.a8.ptr(), wp("wm"), work.asc.ptr(), wp("sm"), wp("bm"), md, 1, 4 * F as i64, TDIM as i64, DT_BF16, s(st)))?;
                k!(gpu_tanh_bf16(off(md, row), F as i64, s(st)))?;
                k!(gpu_tanh_bf16(off(md, 3 * row), F as i64, s(st)))?;
            }
            if b < REFINERS {
                self.block(base, &lay, img.ptr(), batch, li, int8, off(rope.ptr(), c.len * HD * 4), Some(md), &work, st)?;
                if let (0, Some(p)) = (b, probe.as_mut()) {
                    p("mods", &mods.blocks, 4 * row);
                }
                if b + 1 == REFINERS {
                    if let Some(p) = probe.as_mut() {
                        p("noise_refiner", &img, li * row);
                    }
                    for i in 0..batch {
                        memcpy_d2d(off(x.ptr(), i * l * row), c.ctx.ptr(), c.len * row, st)?;
                        memcpy_d2d(off(x.ptr(), (i * l + c.len) * row), off(img.ptr(), i * li * row), li * row, st)?;
                    }
                }
            } else {
                self.block(base, &lay, x.ptr(), batch, l, int8, rope.ptr(), Some(md), &work, st)?;
                if let Some(p) = probe.as_mut() {
                    p(&format!("layer{}", b - REFINERS), &x, l * row);
                }
            }
            self.blocks.release(b, st)?;
        }
        let (fi, zero) = (F as i64, self.g("zero"));
        for i in 0..batch {
            let (ai, ti) = (off(work.attn.ptr(), i * li * row), off(tok.ptr(), i * li * TOK * 2));
            k!(gpu_prologue_rows(DT_BF16, PRO_LAYERNORM, off(x.ptr(), (i * l + c.len) * row), fi, null(), 0, 0, null(), 1e-6, mods.head.ptr(), zero, ai, fi,
                lt as i32, F as i32, s(st)))?;
            self.gemm(ai, self.g("fl_w"), self.g("fl_b"), ti, lt, TOK, F, st)?;
            // the model's output is negated: its velocity points from the noise to the image
            k!(gpu_unpatch_denoised(ti, TOK as i64, off(latent.ptr(), i * plane), off(den.ptr(), i * plane), CH as i32, h as i32, w as i32, PATCH as i32,
                -sigma, s(st)))?;
        }
        if let Some(p) = probe.as_mut() {
            p("final", &tok, li * TOK * 2);
        }
        self.mark("final", st)?;
        self.prof.borrow_mut().report("Ming-Image step", st)?;
        self.mods.insert(sigma.to_bits(), mods);
        Ok(())
    }
}

/// A block's activations.
struct Work {
    a8: DevBuf,
    asc: DevBuf,
    qkv: DevBuf,
    attn: DevBuf,
    gu: DevBuf,
    ws: DevBuf,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_puts_the_image_after_the_padded_context() {
        // 33 context tokens round up to 64
        let t = rope_table(33, 2, 3, 0);
        assert_eq!(t.len(), (33 + 6) * HD);
        let row = |i: usize| &t[i * HD..(i + 1) * HD];
        assert_eq!(row(0)[0], 1f64.cos() as f32);
        assert_eq!(row(32)[1], 33f64.sin() as f32);
        // the last token: t = 65, row 1, column 2
        assert_eq!(row(38)[0], 65f64.cos() as f32);
        assert_eq!(row(38)[AXES[0]], 1f64.cos() as f32);
        assert_eq!(row(38)[AXES[0] + AXES[1]], 2f64.cos() as f32);
        // a multiple of 32 isn't padded
        assert_eq!(rope_table(64, 1, 1, 0)[64 * HD], 65f64.cos() as f32);
    }

    #[test]
    fn z_image_pads_sit_at_the_origin() {
        let t = rope_table(32, 1, 2, 30);
        assert_eq!(t.len(), 64 * HD);
        assert!(t[34 * HD..].chunks_exact(2).all(|c| c == [1.0, 0.0]));
    }

    #[test]
    fn ming_is_z_image_without_pad_tokens() {
        let keys = ["cap_embedder.1.weight", "noise_refiner.0.attention.k_norm.weight", "layers.0.attention.qkv.weight"];
        let z_image = |k: &str| (keys.contains(&k) || k == "cap_pad_token").then_some(F);
        assert!(is_ming(|k| keys.contains(&k).then_some(F)));
        assert!(!is_ming(z_image));
        assert!(is_zimage(|k| z_image(k).or((k == "x_pad_token").then_some(1))) && !is_zimage(|k| keys.contains(&k).then_some(F)));
        // Lumina 2 is narrower
        assert!(!is_ming(|k| keys.contains(&k).then_some(2304)));
    }
}
