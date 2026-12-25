//! MOSS Image: single-stream DiT over [image tokens ; text tokens] with one modulation shared by all blocks,
//! 128-channel latents at /16. bf16 activations like ComfyUI. The blocks run int8 ConvRot weights, from the file or
//! quantized at load ([`quantize_blocks`]), or bf16 weights as stored.

use crate::cuda::{self, DevBuf, Stream};
use crate::dit::Dit as KreaDit;
use crate::ffi::{k, null, off, s, MergeGroups, DT_BF16, MERGE_GROUPS, P, PM, PRO_ADALN, PRO_PLAIN, PRO_RMS, PRO_SITU, PRO_SITU_FAST};
use crate::snapref_moss::{self as srm, Adapter as SrmAdapter, Side as SrmSide};
use crate::st::Dt;
use crate::offload::{plan, Layout, Store, WeightSet};
use crate::st::{bf16_bytes, SafeTensors};
use anyhow::{bail, Result};
use std::collections::HashMap;

pub const F: usize = 3072;
pub const H: usize = 24;
const HD: usize = 128;
const QKV: usize = 3 * F;
const MLP: usize = 8192;
const TXT: usize = 4096;
pub const CH: usize = 128;
const TDIM: usize = 256;
const EPS: f32 = 1e-6;
const THETA: f64 = 10000.0;
const TXT_BLOCKS: usize = 2;
/// One axis of the (r, f, h, w) RoPE.
const AXIS: usize = HD / 4;
/// Sigmas whose modulation stays cached.
const MOD_CACHE: usize = 64;

/// True if `has` finds the keys of a MOSS Image diffusion model.
pub fn is_moss(has: impl Fn(&str) -> bool) -> bool {
    has("shared_block_modulation.weight") && has("layers.0.proj.ffn_up_gate.weight")
}

/// The block projections, as the file names them after `layers.{i}.proj.`.
const PROJ: [(&str, &str); 4] = [("qkv", "qkv"), ("o", "o"), ("ug", "ffn_up_gate"), ("d", "ffn_down")];

/// The name after `layers.{i}.proj.` of the file's first q/k/v tensor, given `has` finds its keys: `qkv` when they
/// are fused, `q` when q, k and v are stored apart. Apart ones are stacked into the fused weight as the blocks load:
/// they share one input, so one ConvRot rotation, and each row keeps its own scale, so the stack is exact.
pub fn first_qkv(has: impl Fn(&str) -> bool) -> &'static str {
    if has("layers.0.proj.qkv.weight") { "qkv" } else { "q" }
}

/// The file's tensors for block `i`'s projection `name` (from [`PROJ`]), in the order they stack.
fn proj_stems(st: &SafeTensors, i: usize, name: &str) -> Vec<String> {
    let parts: &[&str] = match (name, first_qkv(|k| st.has(k))) {
        ("qkv", "q") => &["q", "k", "v"],
        _ => &[name],
    };
    parts.iter().map(|p| format!("layers.{i}.proj.{p}")).collect()
}

/// True if the blocks hold int8 ConvRot weights with their row scales.
pub fn is_int8(st: &SafeTensors) -> bool {
    st.has(&format!("layers.0.proj.{}.weight_scale", first_qkv(|k| st.has(k))))
}

/// True if the blocks hold bf16 weights, which run as stored or quantize at load.
pub fn is_bf16(st: &SafeTensors) -> bool {
    st.info(&format!("layers.0.proj.{}.weight", first_qkv(|k| st.has(k)))).is_ok_and(|i| i.dtype == Dt::BF16) && !is_int8(st)
}

/// Quantize the block projections of a bf16 file to int8 ConvRot in RAM ([`crate::quantize`]).
pub fn quantize_blocks(st: &mut SafeTensors, s0: &Stream) -> Result<()> {
    let ro: &SafeTensors = st;
    let names: Vec<String> = (0..n_blocks(ro)).flat_map(|i| PROJ.iter().flat_map(move |(_, name)| proj_stems(ro, i, name))).collect();
    crate::quantize::to_int8(st, "moss", &names, s0)
}

pub struct Dit {
    globals: DevBuf,
    gl: Layout,
    pub blocks: WeightSet,
    /// int8 ConvRot block weights; bf16 otherwise.
    int8: bool,
    pub attn_variant: i32,
    pub int8_attn: bool,
    /// `--lossy`: the int8 blocks' SiTU activation with hardware tanh and fast exponentials; the image isn't
    /// byte-identical.
    pub lossy: bool,
    mods: HashMap<u32, Mods>,
}

/// Everything derived from sigma alone.
struct Mods {
    /// bf16 [6][F]: shift, scale, gate of the attention, then of the MLP
    shared: DevBuf,
    /// bf16 [F] x 2: shift, scale folded with the final norm weight
    head: DevBuf,
    /// bf16 [blocks][2][F]: the two scales folded with each block's norm weights
    scales: DevBuf,
}

/// One prompt, ready for the blocks.
pub struct Context {
    /// bf16 [len, 3072]
    pub ctx: DevBuf,
    pub len: usize,
    pub key_bias: Vec<f32>,
}

/// The joint sequence puts image keys first, with zero bias.
pub(crate) fn upload_key_bias(image_rows: usize, text_bias: &[f32], st: &Stream) -> Result<Option<DevBuf>> {
    if text_bias.iter().all(|b| b.abs() <= 1e-6) {
        return Ok(None);
    }
    let mut padded = vec![0.0; image_rows];
    padded.extend_from_slice(text_bias);
    let bias = DevBuf::alloc_async(padded.len() * 4, st)?;
    bias.upload(0, &crate::st::f32_bytes(&padded), st)?;
    Ok(Some(bias))
}

pub fn block_layout(st: &SafeTensors, i: usize) -> Result<Layout> {
    let n = |x: &str| format!("layers.{i}.{x}");
    let mut l = Layout::new();
    let int8 = is_int8(st);
    for (key, name) in PROJ {
        let stems = proj_stems(st, i, name);
        let names = |suffix: &str| stems.iter().map(|s| format!("{s}.{suffix}")).collect::<Vec<_>>();
        if key == "qkv" {
            let rows = names("weight").iter().map(|w| Ok(st.info(w)?.shape[0])).sum::<Result<usize>>()?;
            if rows != QKV {
                bail!("layers.{i}: q/k/v hold {rows} rows, not {QKV}");
            }
        }
        if int8 {
            l.raw(st, &format!("w_{key}"), &names("weight"))?;
            l.raw(st, &format!("s_{key}"), &names("weight_scale"))?;
        } else {
            l.bf16(st, &format!("w_{key}"), &names("weight"))?;
        }
    }
    l.bf16(st, "n1", &[n("norm1.weight")])?;
    l.bf16(st, "n2", &[n("norm2.weight")])?;
    l.f32(st, "qn", &n("q_norm.weight"), 0.0)?;
    l.f32(st, "kn", &n("k_norm.weight"), 0.0)?;
    Ok(l)
}

pub fn globals_layout(st: &SafeTensors) -> Result<Layout> {
    let mut g = Layout::new();
    for (key, name) in [("vid_w", "video_embedder.weight"), ("vid_b", "video_embedder.bias"), ("t0_w", "time_embedding.0.weight"),
        ("t0_b", "time_embedding.0.bias"), ("t2_w", "time_embedding.2.weight"), ("t2_b", "time_embedding.2.bias"),
        ("sm_w", "shared_block_modulation.weight"), ("sm_b", "shared_block_modulation.bias"), ("hm_w", "video_head_modulation.weight"),
        ("hm_b", "video_head_modulation.bias"), ("fn", "final_norm_video.weight"), ("fl", "final_linear_video.weight"),
        ("tp_w", "text_embedder.proj.weight"), ("tp_b", "text_embedder.proj.bias")]
    {
        g.bf16(st, key, &[name.to_string()])?;
    }
    for i in 0..TXT_BLOCKS {
        let b = |x: &str| format!("text_embedder.blocks.{i}.{x}");
        let key = |x: &str| format!("t{i}_{x}");
        for x in ["qkv", "proj", "ffn_up", "ffn_gate", "ffn_down"] {
            g.bf16(st, &key(&format!("{x}_w")), &[b(&format!("{x}.weight"))])?;
            g.bf16(st, &key(&format!("{x}_b")), &[b(&format!("{x}.bias"))])?;
        }
        for x in ["norm1", "norm2", "q_norm", "k_norm"] {
            g.f32(st, &key(x), &b(&format!("{x}.weight")), 0.0)?;
        }
    }
    Ok(g)
}

pub fn n_blocks(st: &SafeTensors) -> usize {
    let qkv = first_qkv(|k| st.has(k));
    (0..).take_while(|i| st.has(&format!("layers.{i}.proj.{qkv}.weight"))).count()
}

/// Rough activation footprint of one denoising step (bytes) for `l` tokens, with int8 or bf16 blocks (the larger).
pub fn step_activation_bytes(l: usize) -> usize {
    l * (F * 2 /*x*/ + QKV * 2 + F * 2 /*attn*/ + 2 * MLP * 2 + MLP * 2 /*bf16 or int8 MLP input*/ + F * 2 /*bf16 projection*/ + 8)
        + 2 * l * 2 * F * 2 /*int8 attn*/ + (128 << 20)
}

/// RoPE table [rows][64][(cos, sin)] for an h x w image, then `len` text tokens. The image sits after
/// the text on the f axis, its rows and columns centered.
pub fn rope_table(h: usize, w: usize, len: usize) -> Vec<f32> {
    let omegas: Vec<f64> = (0..AXIS / 2).map(|i| 1.0 / THETA.powf(2.0 * i as f64 / AXIS as f64)).collect();
    let mut t = Vec::with_capacity((h * w + len) * HD);
    let mut row = |pos: [f32; 4]| {
        for p in pos {
            for om in &omegas {
                let a = p as f64 * om;
                t.push(a.cos() as f32);
                t.push(a.sin() as f32);
            }
        }
    };
    for y in 0..h {
        for x in 0..w {
            row([0.0, len as f32, y as f32 - (h as f32 - 1.0) / 2.0, x as f32 - (w as f32 - 1.0) / 2.0]);
        }
    }
    for i in 0..len {
        row([0.0, i as f32, 0.0, 0.0]);
    }
    t
}

/// RoPE table of a SnapRef Moss reference of h x w tokens encoded alone, as `preprocess_refs` places one: r = 1, f = 0,
/// its rows and columns centered.
pub fn ref_rope_table(h: usize, w: usize) -> Vec<f32> {
    let omegas: Vec<f64> = (0..AXIS / 2).map(|i| 1.0 / THETA.powf(2.0 * i as f64 / AXIS as f64)).collect();
    let mut t = Vec::with_capacity(h * w * HD);
    for y in 0..h {
        for x in 0..w {
            for p in [1.0, 0.0, y as f32 - (h as f32 - 1.0) / 2.0, x as f32 - (w as f32 - 1.0) / 2.0] {
                for om in &omegas {
                    let a = p as f64 * om;
                    t.push(a.cos() as f32);
                    t.push(a.sin() as f32);
                }
            }
        }
    }
    t
}

/// The f axis's turn of the reference keys to f = `len` (the text length, where the image sits): [16][(cos, sin)],
/// the angle in float64 as the node's `rotate_pairs` computes it.
pub fn f_turn(len: usize) -> Vec<f32> {
    (0..AXIS / 2).flat_map(|i| {
        let a = len as f64 * (1.0 / THETA.powf(2.0 * i as f64 / AXIS as f64));
        [a.cos() as f32, a.sin() as f32]
    }).collect()
}

/// Bytes of one reference row of [`srm::RefKv`]: its key and value.
pub const REF_ROW_BYTES: usize = 2 * F * 2;

/// Rough activation footprint of encoding one SnapRef Moss reference of `l` tokens.
pub fn reference_bytes(l: usize, rank: usize) -> usize {
    step_activation_bytes(l) + l * (2 * MLP * 2 + MLP * 2 + 3 * F * 2 + 2 * MLP * 2 + rank * 2)
}

/// Activation memory SnapRef Moss adds to a step of `li` image tokens per image (`batch` of them): for each read
/// ([`ReadSide`]) its `ref_rows` reference keys in `groups` groups and a LoRA of `rank`.
pub fn read_bytes(batch: usize, li: usize, reads: &[(usize, usize, usize)]) -> usize {
    let rows = batch * li;
    rows * F * 2 + (64 << 20)
        + reads.iter().map(|&(ref_rows, groups, rank)| {
            rows * (3 * F * 2 + rank.max(1) * 2) + ref_rows * F * 2 + groups.max(1) * rows * (F * 2 + H * 4)
        }).sum::<usize>()
}

/// One SnapRef Moss read: a reader's references and adapter (v4 reads a character and a style at once).
pub struct ReadSide<'a> {
    pub adapter: &'a SrmAdapter,
    pub kv: &'a srm::RefKv,
    /// f32 [blocks][heads]: lam times the read's strength, rounded to bf16 ([`SrmAdapter::gains`])
    pub gains: &'a DevBuf,
    /// [`srm::groups`] of its references' weights
    pub groups: &'a [(usize, usize, f32)],
}

/// SnapRef Moss's reads in one model evaluation: the character's first, then the style's.
pub struct Read<'a> {
    pub sides: &'a [ReadSide<'a>],
    /// The negative's share (1 - Fidelity), 1 for the positive.
    pub share: f32,
}

/// bf16 `out` [rows][ldo] = scale * B(A(x)) of a SnapRef Moss LoRA, each product rounded to bf16 as torch's two linears
/// are; `tmp` holds [rows][rank].
#[allow(clippy::too_many_arguments)]
fn lora(ad: &SrmAdapter, d: srm::Delta, x: P, ldx: usize, rows: usize, tmp: PM, out: PM, ldo: usize, st: &Stream) -> Result<()> {
    if rows == 0 {
        return Ok(());
    }
    k!(gpu_gemm(x, ldx as i64, ad.at(d.a), d.input as i64, tmp, d.rank as i64, null(), rows as i64, d.rank as i64, d.input as i64, 1, DT_BF16,
        DT_BF16, 1.0, 0.0, s(st)))?;
    k!(gpu_gemm(tmp, d.rank as i64, ad.at(d.b), d.rank as i64, out, ldo as i64, null(), rows as i64, d.output as i64, d.rank as i64, 1, DT_BF16,
        DT_BF16, 1.0, 0.0, s(st)))?;
    for r in 0..if d.scale == 1.0 { 0 } else { rows } {
        k!(gpu_scale_bf16(off(out, r * ldo * 2), d.output as i64, d.scale, s(st)))?;
    }
    Ok(())
}

impl Dit {
    pub fn load(st: &SafeTensors, block_budget: usize, slots: usize, threads: usize, s0: &Stream) -> Result<Self> {
        let gl = globals_layout(st)?;
        let mut host = vec![0u8; gl.size];
        gl.pack(st, &mut host)?;
        let globals = DevBuf::alloc(gl.size)?;
        globals.upload(0, &host, s0)?;
        s0.sync()?;
        let layouts = (0..n_blocks(st)).map(|i| block_layout(st, i)).collect::<Result<Vec<_>>>()?;
        let p = plan(&layouts, block_budget, slots);
        let blocks = WeightSet::load("moss blocks", st, layouts, p, threads)?;
        Ok(Dit { globals, gl, blocks, int8: is_int8(st), attn_variant: 0, int8_attn: true, lossy: false, mods: HashMap::new() })
    }

    fn g(&self, key: &str) -> PM {
        self.globals.at(self.gl.off(key))
    }

    /// Everywhere this model keeps weights.
    pub fn stores(&mut self) -> Vec<Store<'_>> {
        vec![Store::Set(&mut self.blocks), Store::Buf(&self.globals, &self.gl)]
    }

    /// Forget what was derived from the weights.
    pub fn clear_mods(&mut self) {
        self.mods.clear();
    }

    /// bf16 linear. With image-sized inputs torch's result is the rounded product plus the bias (exact
    /// here); with short ones it isn't, and the fused bias lands closest (measured on the first step).
    fn gemm(&self, a: PM, w: PM, bias: PM, out: PM, rows: usize, n: usize, kk: usize, ldd: usize, st: &Stream) -> Result<()> {
        if rows < 1024 {
            return k!(gpu_gemm(a, kk as i64, w, kk as i64, out, ldd as i64, bias, rows as i64, n as i64, kk as i64, 1, DT_BF16, DT_BF16, 1.0,
                0.0, s(st)));
        }
        k!(gpu_gemm(a, kk as i64, w, kk as i64, out, ldd as i64, null(), rows as i64, n as i64, kk as i64, 1, DT_BF16, DT_BF16, 1.0, 0.0,
            s(st)))?;
        if bias.is_null() {
            return Ok(());
        }
        k!(gpu_add_gated_bf16(out, ldd as i64, bias, 0, null(), rows as i32, n as i32, s(st)))
    }

    /// The text embedder depends on the prompt alone, so it runs once per prompt.
    pub fn encode_context(&self, cond: &DevBuf, len: usize, key_bias: Vec<f32>, st: &Stream) -> Result<Context> {
        let (l, m, fi) = (len, len as i32, F as i64);
        let c16 = DevBuf::alloc_async(l * TXT * 2, st)?;
        k!(gpu_f32_to_bf16(cond.ptr(), c16.ptr(), (l * TXT) as i64, s(st)))?;
        let x = DevBuf::alloc_async(l * F * 2, st)?;
        self.gemm(c16.ptr(), self.g("tp_w"), self.g("tp_b"), x.ptr(), l, F, TXT, F, st)?;
        let rope = rope_table(0, 0, l);
        let rope_d = DevBuf::alloc_async(rope.len() * 4, st)?;
        rope_d.upload(0, &crate::st::f32_bytes(&rope), st)?;
        let h = DevBuf::alloc_async(l * F * 2, st)?;
        let qkv = DevBuf::alloc_async(l * QKV * 2, st)?;
        let attn = DevBuf::alloc_async(l * F * 2, st)?;
        let y = DevBuf::alloc_async(l * F * 2, st)?;
        let ug = DevBuf::alloc_async(l * 2 * MLP * 2, st)?;
        let a = DevBuf::alloc_async(l * MLP * 2, st)?;
        let bias = upload_key_bias(0, &key_bias, st)?;
        let ws = DevBuf::alloc_async(self.attn_workspace(1, l, bias.is_some()), st)?;
        let xp = x.ptr();
        for i in 0..TXT_BLOCKS {
            let g = |x: &str| self.g(&format!("t{i}_{x}"));
            k!(gpu_prologue_rows(DT_BF16, PRO_RMS, xp, fi, null(), 0, 0, g("norm1"), EPS, null(), null(), h.ptr(), fi, m, F as i32, s(st)))?;
            self.gemm(h.ptr(), g("qkv_w"), g("qkv_b"), qkv.ptr(), l, QKV, F, QKV, st)?;
            let q = qkv.ptr();
            self.attention(q, attn.ptr(), ws.ptr(), 1, l, (g("q_norm"), g("k_norm"), rope_d.ptr()), bias.as_ref(), st)?;
            self.gemm(attn.ptr(), g("proj_w"), g("proj_b"), y.ptr(), l, F, F, F, st)?;
            k!(gpu_add_gated_bf16(xp, fi, y.ptr(), fi, null(), m, F as i32, s(st)))?;
            k!(gpu_prologue_rows(DT_BF16, PRO_RMS, xp, fi, null(), 0, 0, g("norm2"), EPS, null(), null(), h.ptr(), fi, m, F as i32, s(st)))?;
            self.gemm(h.ptr(), g("ffn_up_w"), g("ffn_up_b"), ug.ptr(), l, MLP, F, 2 * MLP, st)?;
            self.gemm(h.ptr(), g("ffn_gate_w"), g("ffn_gate_b"), off(ug.ptr(), MLP * 2), l, MLP, F, 2 * MLP, st)?;
            k!(gpu_prologue_rows(DT_BF16, PRO_SITU, ug.ptr(), (2 * MLP) as i64, null(), 0, MLP as i64, null(), 0.0, null(), null(), a.ptr(),
                MLP as i64, m, MLP as i32, s(st)))?;
            self.gemm(a.ptr(), g("ffn_down_w"), g("ffn_down_b"), y.ptr(), l, F, MLP, F, st)?;
            k!(gpu_add_gated_bf16(xp, fi, y.ptr(), fi, null(), m, F as i32, s(st)))?;
        }
        Ok(Context { ctx: x, len, key_bias })
    }

    pub fn rope(&self, h: usize, w: usize, len: usize, st: &Stream) -> Result<DevBuf> {
        let rope = rope_table(h, w, len);
        let d = DevBuf::alloc_async(rope.len() * 4, st)?;
        d.upload(0, &crate::st::f32_bytes(&rope), st)?;
        Ok(d)
    }

    /// vec = time_embedding(sinusoid), then the shared and head modulation. `role` (bf16 [F]) is added to vec first, as
    /// SnapRef Moss does for its references.
    fn time_mods(&self, sigma: f32, role: Option<PM>, st: &Stream) -> Result<Mods> {
        let fi = F as i64;
        let emb = DevBuf::alloc_async(TDIM * 2, st)?;
        emb.upload(0, &bf16_bytes(&KreaDit::timestep_embedding(sigma)), st)?;
        let t0 = DevBuf::alloc_async(F * 2, st)?;
        let t1 = DevBuf::alloc_async(F * 2, st)?;
        let vec = DevBuf::alloc_async(F * 2, st)?;
        self.gemm(emb.ptr(), self.g("t0_w"), self.g("t0_b"), t0.ptr(), 1, F, TDIM, F, st)?;
        k!(gpu_prologue_rows(DT_BF16, crate::ffi::PRO_SILU, t0.ptr(), fi, null(), 0, 0, null(), 0.0, null(), null(), t1.ptr(), fi, 1, F as i32,
            s(st)))?;
        self.gemm(t1.ptr(), self.g("t2_w"), self.g("t2_b"), vec.ptr(), 1, F, F, F, st)?;
        if let Some(role) = role {
            k!(gpu_add_gated_bf16(vec.ptr(), F as i64, role, F as i64, null(), 1, F as i32, s(st)))?;
        }
        let shared = DevBuf::alloc(6 * F * 2)?;
        self.gemm(vec.ptr(), self.g("sm_w"), self.g("sm_b"), shared.ptr(), 1, 6 * F, F, 6 * F, st)?;
        let head = DevBuf::alloc(2 * F * 2)?;
        self.gemm(vec.ptr(), self.g("hm_w"), self.g("hm_b"), head.ptr(), 1, 2 * F, F, 2 * F, st)?;
        let scale = off(head.ptr(), F * 2);
        k!(gpu_adaln_weight(self.g("fn"), scale, scale, F as i32, s(st)))?;
        let scales = DevBuf::alloc(self.blocks.len() * 2 * F * 2)?;
        Ok(Mods { shared, head, scales })
    }

    /// flash attention only needs a softmax scratch; int8 attention quantizes q, k and v into it
    fn attn_workspace(&self, batch: usize, l: usize, biased: bool) -> usize {
        if biased {
            unsafe { crate::ffi::gpu_int8_attn_key_bias_workspace(batch as i32, H as i32, H as i32, l as i32, l as i32) as usize }
        } else if self.int8_attn {
            unsafe { crate::ffi::gpu_int8_attn_workspace(batch as i32, H as i32, H as i32, l as i32, l as i32) as usize }
        } else {
            H * batch * l * 4
        }
    }

    /// Self attention of `batch` sequences of `l` rows each, packed q, k, v from `q`, after per-head RMSNorm (q and k
    /// weights) and RoPE (one image's table) of q and k. Plain int8 attention does those in its quantizer; otherwise
    /// they're applied in place first.
    #[allow(clippy::too_many_arguments)]
    fn attention(&self, q: PM, out: PM, ws: PM, batch: usize, l: usize, (qn, kn, rope): (P, P, P), bias: Option<&DevBuf>, st: &Stream) -> Result<()> {
        let (kp, vp) = (off(q, F * 2), off(q, 2 * F * 2));
        let (hi, hs, sc, b) = (H as i32, HD as i64, 1.0 / (HD as f32).sqrt(), batch as i32);
        let (bs, rs, ob, or) = ((l * QKV) as i64, QKV as i64, (l * F) as i64, F as i64);
        if self.int8_attn && bias.is_none() {
            return k!(gpu_int8_attn_norm_rope(q, kp, vp, out, ws, b, l as i32, l as i32, hi, hi, bs, rs, hs, bs, rs, hs, bs, rs, hs, ob, or,
                hs, sc, qn, kn, EPS, rope, 2, s(st)));
        }
        for i in 0..batch {
            k!(gpu_qk_norm_rope(DT_BF16, HD as i32, off(q, i * l * QKV * 2), QKV as i64, 0, F as i32, hi, hi, qn, kn, EPS, rope, 2, l as i32,
                s(st)))?;
        }
        if let Some(bias) = bias {
            k!(gpu_int8_attn_key_bias(q, kp, vp, out, ws, b, l as i32, l as i32, hi, hi, bs, rs, hs, bs, rs, hs, bs, rs, hs, ob, or,
                hs, sc, bias.ptr(), s(st)))
        } else {
            k!(gpu_flash_attn(q, kp, vp, out, ws, b, l as i32, l as i32, hi, hi, bs, rs, hs, bs, rs, hs, bs, rs, hs, ob, or, hs, sc,
                self.attn_variant, s(st)))
        }
    }

    /// One model evaluation of `batch` latents (f32 [batch, 128, H, W]) that share the prompt: writes the denoised ones
    /// to `den`.
    #[allow(clippy::too_many_arguments)]
    /// A bf16 block's MLP on `x`: x + gate * W_d(situ(W_ug(modulated norm2 of x))), each rounded to bf16 as torch does.
    #[allow(clippy::too_many_arguments)]
    fn mlp_bf16(&self, wp: &dyn Fn(&str) -> PM, xp: PM, a8: PM, hid: PM, y: PM, rows: usize, (scale, shift, gate): (PM, PM, PM), st: &Stream)
        -> Result<()> {
        let (fi, m, nil) = (F as i64, rows as i32, std::ptr::null_mut());
        k!(gpu_prologue_rows(DT_BF16, PRO_ADALN, xp, fi, null(), 0, 0, null(), EPS, scale, shift, a8, fi, m, F as i32, s(st)))?;
        self.gemm(a8, wp("w_ug"), nil, hid, rows, 2 * MLP, F, 2 * MLP, st)?;
        k!(gpu_prologue_rows(DT_BF16, PRO_SITU, hid, (2 * MLP) as i64, null(), 0, MLP as i64, null(), 0.0, null(), null(), a8, MLP as i64, m,
            MLP as i32, s(st)))?;
        self.gemm(a8, wp("w_d"), nil, y, rows, F, MLP, F, st)?;
        k!(gpu_add_gated_bf16(xp, fi, y, fi, gate, m, F as i32, s(st)))
    }

    /// SnapRef Moss's read of `batch` images' `li` normed queries each (bf16 [batch * li][F]) over the reference keys
    /// `kr` ([rows][F], turned) and values (`kv`'s, every 2F values): into `out` ([batch * li][F]). One group is one
    /// attention, in this model's attention; picture weights take a flash attention per group, merged with their biases.
    #[allow(clippy::too_many_arguments)]
    fn read_attention(&self, groups: &[(usize, usize, f32)], qt: PM, kr: PM, kv: PM, out: PM, outs: &DevBuf, lses: &DevBuf, ws: PM, batch: usize,
        li: usize, st: &Stream) -> Result<()> {
        let (hi, hs, sc) = (H as i32, HD as i64, 1.0 / (HD as f32).sqrt());
        let (fr, kvr) = (F as i64, (2 * F) as i64);
        let qb = (li * F) as i64;
        for i in 0..batch {
            let q = off(qt, i * li * F * 2);
            let o = off(out, i * li * F * 2);
            if let [(start, size, _)] = groups {
                let (k_, v_) = (off(kr, start * F * 2), off(kv, (start * 2 * F + F) * 2));
                if self.int8_attn {
                    k!(gpu_int8_attn(q, k_, v_, o, ws, 1, li as i32, *size as i32, hi, hi, qb, fr, hs, 0, fr, hs, 0, kvr, hs, qb, fr, hs, sc, s(st)))?;
                } else {
                    k!(gpu_flash_attn(q, k_, v_, o, ws, 1, li as i32, *size as i32, hi, hi, qb, fr, hs, 0, fr, hs, 0, kvr, hs, qb, fr, hs, sc,
                        self.attn_variant, s(st)))?;
                }
                continue;
            }
            let mut mg = MergeGroups { o: [null(); MERGE_GROUPS], lse: [null(); MERGE_GROUPS], bias: [0.0; MERGE_GROUPS] };
            for (g, &(start, size, bias)) in groups.iter().enumerate() {
                let og = off(outs.ptr(), g * li * F * 2);
                let lg = off(lses.ptr(), g * H * li * 4);
                let (k_, v_) = (off(kr, start * F * 2), off(kv, (start * 2 * F + F) * 2));
                k!(gpu_flash_attn(q, k_, v_, og, lg, 1, li as i32, size as i32, hi, hi, qb, fr, hs, 0, fr, hs, 0, kvr, hs, qb, fr, hs, sc,
                    self.attn_variant, s(st)))?;
                (mg.o[g], mg.lse[g], mg.bias[g]) = (og as P, lg as P, bias);
            }
            k!(gpu_attn_merge(&mg, groups.len() as i32, o, 1, li as i32, hi, HD as i32, s(st)))?;
        }
        Ok(())
    }

    /// `read`: SnapRef Moss's references, read by the image tokens ([`Read`]).
    /// `skip`: blocks left out of this evaluation, each passing its input on unchanged (skip-layer guidance's negative).
    pub fn predict(&mut self, latent: &DevBuf, batch: usize, h: usize, w: usize, c: &Context, rope: &DevBuf, sigma: f32, den: &DevBuf,
        read: Option<&Read>, skip: &[usize], bias: Option<&DevBuf>, st: &Stream, mut probe: Option<&mut dyn FnMut(&str, &DevBuf, usize)>) -> Result<()> {
        let li = h * w;
        let l = li + c.len;
        let rows = batch * l;
        let plane = CH * li * 4;
        let (fi, m, nil) = (F as i64, rows as i32, std::ptr::null_mut());

        let cached = self.mods.remove(&sigma.to_bits());
        let hit = cached.is_some();
        if !hit && self.mods.len() >= MOD_CACHE {
            self.mods.clear();
        }
        let mods = match cached {
            Some(md) => md,
            None => self.time_mods(sigma, None, st)?,
        };

        // each image's [image tokens ; text tokens]
        let x = DevBuf::alloc_async(rows * F * 2, st)?;
        let tok = DevBuf::alloc_async(batch * li * CH * 2, st)?;
        for i in 0..batch {
            let (xi, ti) = (off(x.ptr(), i * l * F * 2), off(tok.ptr(), i * li * CH * 2));
            k!(gpu_patchify(off(latent.ptr(), i * plane), ti, CH as i32, h as i32, w as i32, 1, s(st)))?;
            self.gemm(ti, self.g("vid_w"), self.g("vid_b"), xi, li, F, CH, F, st)?;
            crate::cuda::memcpy_d2d(off(xi, li * F * 2), c.ctx.ptr(), c.len * F * 2, st)?;
        }
        if let Some(p) = probe.as_mut() {
            p("video_embedder_out", &x, li * F * 2);
        }

        // int8 blocks quantize each projection's input to a8; bf16 ones write it to a8 in bf16 and project into y
        let a8 = DevBuf::alloc_async(rows * MLP * if self.int8 { 1 } else { 2 }, st)?;
        let asc = DevBuf::alloc_async(rows * 4, st)?;
        let y = DevBuf::alloc_async(if self.int8 { 0 } else { rows * F * 2 }, st)?;
        let qkv = DevBuf::alloc_async(rows * QKV * 2, st)?;
        let attn = DevBuf::alloc_async(rows * F * 2, st)?;
        let hid = DevBuf::alloc_async(rows * 2 * MLP * 2, st)?;
        let ws = DevBuf::alloc_async(self.attn_workspace(batch, l, bias.is_some()), st)?;
        let (xp, q) = (x.ptr(), qkv.ptr());
        let shared = |j: usize| off(mods.shared.ptr(), j * F * 2);

        // SnapRef Moss: the image rows' normed input; per read, their queries with its drawing LoRA, the read, its LoRA
        // scratch, the keys turned to this text length, and each group's output and log-sum-exp; the keys' turn
        let ir = batch * li;
        let rd = match read {
            Some(r) => {
                if r.sides.is_empty() || r.sides.len() > 2 || r.sides.iter().any(|s| s.groups.is_empty() || s.groups.len() > MERGE_GROUPS) {
                    bail!("SnapRef Moss: 1 or 2 reads, each with 1 to {MERGE_GROUPS} groups of picture weights");
                }
                let turn = DevBuf::alloc_async(16 * 2 * 4, st)?;
                turn.upload(0, &crate::st::f32_bytes(&f_turn(c.len)), st)?;
                let mut sides = Vec::new();
                for s in r.sides.iter() {
                    let (rank, multi) = (s.adapter.max_rank.max(1), s.groups.len() > 1);
                    let rws = if self.int8_attn && !multi {
                        unsafe { crate::ffi::gpu_int8_attn_workspace(1, H as i32, H as i32, li as i32, s.kv.rows as i32) as usize }
                    } else {
                        H * li * 4
                    };
                    sides.push((
                        DevBuf::alloc_async(ir * F * 2, st)?, DevBuf::alloc_async(ir * F * 2, st)?, DevBuf::alloc_async(ir * rank * 2, st)?,
                        DevBuf::alloc_async(ir * 2 * MLP * 2, st)?, DevBuf::alloc_async(s.kv.rows * F * 2, st)?,
                        DevBuf::alloc_async(if multi { s.groups.len() * ir * F * 2 } else { 0 }, st)?,
                        DevBuf::alloc_async(if multi { s.groups.len() * batch * H * li * 4 } else { 0 }, st)?, DevBuf::alloc_async(rws, st)?));
                }
                // the output projection apart from the residual
                Some((DevBuf::alloc_async(ir * F * 2, st)?, sides, DevBuf::alloc_async(rows * F * 2, st)?, turn))
            }
            None => None,
        };

        for b in 0..self.blocks.len() {
            let base = self.blocks.acquire(b, st)?;
            let lay = self.blocks.layouts[b].clone();
            let wp = |key: &str| off(base, lay.off(key));
            let scale = |j: usize| off(mods.scales.ptr(), (b * 2 + j) * F * 2);
            if !hit {
                k!(gpu_adaln_weight(wp("n1"), shared(1), scale(0), F as i32, s(st)))?;
                k!(gpu_adaln_weight(wp("n2"), shared(4), scale(1), F as i32, s(st)))?;
            }
            // skipped after its norms' scales, which the modulation cache keeps for every evaluation at this sigma
            if skip.contains(&b) {
                self.blocks.release(b, st)?;
                if let Some(p) = probe.as_mut() {
                    p(&format!("block{b}"), &x, l * F * 2);
                }
                continue;
            }
            if self.int8 {
                k!(gpu_quant_rows(DT_BF16, PRO_ADALN, xp, fi, null(), 0, 0, null(), EPS, scale(0), shared(0), a8.ptr(), asc.ptr(), m, F as i32,
                    1, s(st)))?;
                k!(gpu_int8_gemm(a8.ptr(), wp("w_qkv"), asc.ptr(), wp("s_qkv"), null(), q, rows as i64, QKV as i64, fi, DT_BF16, s(st)))?;
            } else {
                k!(gpu_prologue_rows(DT_BF16, PRO_ADALN, xp, fi, null(), 0, 0, null(), EPS, scale(0), shared(0), a8.ptr(), fi, m, F as i32,
                    s(st)))?;
                self.gemm(a8.ptr(), wp("w_qkv"), nil, q, rows, QKV, F, QKV, st)?;
            }
            // each read's queries: W_q h + dW_q h on the image tokens, taken before anything normalizes q
            if let (Some(r), Some((yb, sides, _, _))) = (read, &rd) {
                for i in 0..batch {
                    k!(gpu_prologue_rows(DT_BF16, PRO_ADALN, off(xp, i * l * F * 2), fi, null(), 0, 0, null(), EPS, scale(0), shared(0),
                        off(yb.ptr(), i * li * F * 2), fi, li as i32, F as i32, s(st)))?;
                }
                for (sd, (qt, _, lt, dl, _, _, _, _)) in r.sides.iter().zip(sides.iter()) {
                    for i in 0..batch {
                        cuda::memcpy_2d_d2d(off(qt.ptr(), i * li * F * 2), F * 2, off(q, i * l * QKV * 2), QKV * 2, F * 2, li, st)?;
                    }
                    if let Some(d) = sd.adapter.delta(SrmSide::Draw, b, "q") {
                        lora(sd.adapter, d, yb.ptr(), F, ir, lt.ptr(), dl.ptr(), F, st)?;
                        k!(gpu_add_gated_bf16(qt.ptr(), fi, dl.ptr(), fi, null(), ir as i32, F as i32, s(st)))?;
                    }
                }
            }
            self.attention(q, attn.ptr(), ws.ptr(), batch, l, (wp("qn"), wp("kn"), rope.ptr()), bias, st)?;
            // each read: one softmax over its reference keys alone, times its gain, added to the image's attention
            if let (Some(r), Some((_, sides, _, turn))) = (read, &rd) {
                for (sd, (qt, rr, _, _, kr, outs, lses, rws)) in r.sides.iter().zip(sides.iter()) {
                    // streamed: this block's matrices and keys, in order before anything reads them
                    sd.adapter.stage(b, st)?;
                    sd.kv.stage(b, st)?;
                    let kv = sd.kv.block(b);
                    k!(gpu_rope_shift_bf16(kv, (2 * F) as i64, kr.ptr(), fi, sd.kv.rows as i64, H as i32, HD as i32, 16, 16, turn.ptr(), s(st)))?;
                    for i in 0..batch {
                        k!(gpu_qk_norm_rope(DT_BF16, HD as i32, off(qt.ptr(), i * li * F * 2), fi, 0, 0, H as i32, 0, wp("qn"), null(), EPS, rope.ptr(), 2,
                            li as i32, s(st)))?;
                    }
                    self.read_attention(sd.groups, qt.ptr(), kr.ptr(), kv, rr.ptr(), outs, lses, rws.ptr(), batch, li, st)?;
                    k!(gpu_scale_heads_bf16(rr.ptr(), fi, ir as i64, H as i32, HD as i32, off(sd.gains.ptr(), b * H * 4), r.share, s(st)))?;
                    for i in 0..batch {
                        k!(gpu_add_gated_bf16(off(attn.ptr(), i * l * F * 2), fi, off(rr.ptr(), i * li * F * 2), fi, null(), li as i32, F as i32, s(st)))?;
                    }
                }
            }
            if let (Some(r), Some((_, sides, ob, _))) = (read, &rd) {
                // o = W_o(native + the reads) + each read's dW_o(its own read) on the image tokens, then the gated residual
                if self.int8 {
                    k!(gpu_quant_rows(DT_BF16, PRO_PLAIN, attn.ptr(), fi, null(), 0, 0, null(), 0.0, null(), null(), a8.ptr(), asc.ptr(), m,
                        F as i32, 1, s(st)))?;
                    k!(gpu_int8_gemm(a8.ptr(), wp("w_o"), asc.ptr(), wp("s_o"), null(), ob.ptr(), rows as i64, fi, fi, DT_BF16, s(st)))?;
                } else {
                    self.gemm(attn.ptr(), wp("w_o"), nil, ob.ptr(), rows, F, F, F, st)?;
                }
                for (sd, (_, rr, lt, dl, _, _, _, _)) in r.sides.iter().zip(sides.iter()) {
                    if let Some(d) = sd.adapter.delta(SrmSide::Draw, b, "o") {
                        lora(sd.adapter, d, rr.ptr(), F, ir, lt.ptr(), dl.ptr(), F, st)?;
                        for i in 0..batch {
                            k!(gpu_add_gated_bf16(off(ob.ptr(), i * l * F * 2), fi, off(dl.ptr(), i * li * F * 2), fi, null(), li as i32, F as i32,
                                s(st)))?;
                        }
                    }
                }
                k!(gpu_add_gated_bf16(xp, fi, ob.ptr(), fi, shared(2), m, F as i32, s(st)))?;
                if self.int8 {
                    k!(gpu_quant_rows(DT_BF16, PRO_ADALN, xp, fi, null(), 0, 0, null(), EPS, scale(1), shared(3), a8.ptr(), asc.ptr(), m,
                        F as i32, 1, s(st)))?;
                    k!(gpu_int8_gemm(a8.ptr(), wp("w_ug"), asc.ptr(), wp("s_ug"), null(), hid.ptr(), rows as i64, (2 * MLP) as i64, fi, DT_BF16,
                        s(st)))?;
                    let situ = if self.lossy { PRO_SITU_FAST } else { PRO_SITU };
                    k!(gpu_quant_rows(DT_BF16, situ, hid.ptr(), (2 * MLP) as i64, null(), 0, MLP as i64, null(), 0.0, null(), null(), a8.ptr(),
                        asc.ptr(), m, MLP as i32, 1, s(st)))?;
                    k!(gpu_int8_gemm_residual(a8.ptr(), wp("w_d"), asc.ptr(), wp("s_d"), null(), shared(5), xp, xp, rows as i64, fi,
                        MLP as i64, DT_BF16, s(st)))?;
                } else {
                    self.mlp_bf16(&wp, xp, a8.ptr(), hid.ptr(), y.ptr(), rows, (scale(1), shared(3), shared(5)), st)?;
                }
            } else if self.int8 {
                k!(gpu_quant_rows(DT_BF16, PRO_PLAIN, attn.ptr(), fi, null(), 0, 0, null(), 0.0, null(), null(), a8.ptr(), asc.ptr(), m, F as i32,
                    1, s(st)))?;
                k!(gpu_int8_gemm_residual(a8.ptr(), wp("w_o"), asc.ptr(), wp("s_o"), null(), shared(2), xp, xp, rows as i64, fi, fi, DT_BF16,
                    s(st)))?;
                k!(gpu_quant_rows(DT_BF16, PRO_ADALN, xp, fi, null(), 0, 0, null(), EPS, scale(1), shared(3), a8.ptr(), asc.ptr(), m, F as i32,
                    1, s(st)))?;
                k!(gpu_int8_gemm(a8.ptr(), wp("w_ug"), asc.ptr(), wp("s_ug"), null(), hid.ptr(), rows as i64, (2 * MLP) as i64, fi, DT_BF16,
                    s(st)))?;
                let situ = if self.lossy { PRO_SITU_FAST } else { PRO_SITU };
                k!(gpu_quant_rows(DT_BF16, situ, hid.ptr(), (2 * MLP) as i64, null(), 0, MLP as i64, null(), 0.0, null(), null(), a8.ptr(),
                    asc.ptr(), m, MLP as i32, 1, s(st)))?;
                k!(gpu_int8_gemm_residual(a8.ptr(), wp("w_d"), asc.ptr(), wp("s_d"), null(), shared(5), xp, xp, rows as i64, fi, MLP as i64,
                    DT_BF16, s(st)))?;
            } else {
                // x + gate * (input @ W^T), each rounded to bf16 as torch does
                self.gemm(attn.ptr(), wp("w_o"), nil, y.ptr(), rows, F, F, F, st)?;
                k!(gpu_add_gated_bf16(xp, fi, y.ptr(), fi, shared(2), m, F as i32, s(st)))?;
                self.mlp_bf16(&wp, xp, a8.ptr(), hid.ptr(), y.ptr(), rows, (scale(1), shared(3), shared(5)), st)?;
            }
            self.blocks.release(b, st)?;
            if let Some(p) = probe.as_mut() {
                p(&format!("block{b}"), &x, l * F * 2);
            }
        }

        let head_scale = off(mods.head.ptr(), F * 2);
        // cuBLAS picks its algorithm by the rows, so each image keeps its own GEMM and its result alone
        for i in 0..batch {
            let ai = off(attn.ptr(), i * li * F * 2);
            k!(gpu_prologue_rows(DT_BF16, PRO_ADALN, off(xp, i * l * F * 2), fi, null(), 0, 0, null(), EPS, head_scale, mods.head.ptr(), ai, fi,
                li as i32, F as i32, s(st)))?;
            self.gemm(ai, self.g("fl"), nil, off(tok.ptr(), i * li * CH * 2), li, CH, F, CH, st)?;
        }
        if let Some(p) = probe.as_mut() {
            p("final_tokens", &tok, li * CH * 2);
        }
        for i in 0..batch {
            k!(gpu_unpatch_denoised(off(tok.ptr(), i * li * CH * 2), CH as i64, off(latent.ptr(), i * plane), off(den.ptr(), i * plane), CH as i32,
                h as i32, w as i32, 1, sigma, s(st)))?;
        }
        self.mods.insert(sigma.to_bits(), mods);
        Ok(())
    }

    /// SnapRef Moss: encode one reference latent (f32 [128][h][w], model scale) alone at t = 0 with the adapter's reading
    /// side and its role, as `preprocess_refs` does under the node's hooks, and write every block's keys (at f = 0)
    /// and values of the tokens `keep` (every token when None) to `out` from row `row0`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_reference(&mut self, ad: &SrmAdapter, latent: &[f32], h: usize, w: usize, keep: Option<&[u32]>, out: &srm::RefKv,
        row0: usize, st: &Stream) -> Result<()> {
        let l = h * w;
        let (fi, m, rb) = (F as i64, l as i32, REF_ROW_BYTES);
        if latent.len() != CH * l {
            bail!("reference latent has {} values, expected {}", latent.len(), CH * l);
        }
        let kept = keep.map_or(l, |k| k.len());
        if row0 + kept > out.rows || out.row_bytes != rb {
            bail!("reference keys don't fit their cache");
        }
        if keep.is_some_and(|k| k.iter().any(|&t| t as usize >= l)) {
            bail!("kept tokens outside 0..{}", l - 1);
        }
        let mods = self.time_mods(0.0, Some(ad.role()), st)?;
        let lat = DevBuf::alloc_async(latent.len() * 4, st)?;
        lat.upload(0, &crate::st::f32_bytes(latent), st)?;
        let tok = DevBuf::alloc_async(l * CH * 2, st)?;
        k!(gpu_patchify(lat.ptr(), tok.ptr(), CH as i32, h as i32, w as i32, 1, s(st)))?;
        let x = DevBuf::alloc_async(l * F * 2, st)?;
        self.gemm(tok.ptr(), self.g("vid_w"), self.g("vid_b"), x.ptr(), l, F, CH, F, st)?;
        drop((lat, tok));
        let table = ref_rope_table(h, w);
        let rope = DevBuf::alloc_async(table.len() * 4, st)?;
        rope.upload(0, &crate::st::f32_bytes(&table), st)?;
        let idx = match keep {
            Some(k) => {
                let d = DevBuf::alloc_async(k.len().max(1) * 4, st)?;
                d.upload(0, &k.iter().flat_map(|v| (*v as i32).to_le_bytes()).collect::<Vec<u8>>(), st)?;
                Some(d)
            }
            None => None,
        };
        let int8 = self.int8;
        let rank = ad.max_rank.max(1);
        let yb = DevBuf::alloc_async(l * F * 2, st)?;
        let a8 = DevBuf::alloc_async(if int8 { l * MLP } else { 0 }, st)?;
        let asc = DevBuf::alloc_async(l * 4, st)?;
        let qkv = DevBuf::alloc_async(l * QKV * 2, st)?;
        let attn = DevBuf::alloc_async(l * F * 2, st)?;
        let hid = DevBuf::alloc_async(l * 2 * MLP * 2, st)?;
        let act = DevBuf::alloc_async(l * MLP * 2, st)?;
        let ob = DevBuf::alloc_async(l * F * 2, st)?;
        let lt = DevBuf::alloc_async(l * rank * 2, st)?;
        let dl = DevBuf::alloc_async(l * 2 * MLP * 2, st)?;
        let kvs = DevBuf::alloc_async(if keep.is_some() { l * rb } else { 0 }, st)?;
        let scales = DevBuf::alloc_async(2 * F * 2, st)?;
        let ws = DevBuf::alloc_async(if self.int8_attn {
            unsafe { crate::ffi::gpu_int8_attn_workspace(1, H as i32, H as i32, l as i32, l as i32) as usize }
        } else {
            H * l * 4
        }, st)?;
        let (xp, q) = (x.ptr(), qkv.ptr());
        let shared = |j: usize| off(mods.shared.ptr(), j * F * 2);
        let (sc0, sc1) = (scales.ptr(), off(scales.ptr(), F * 2));
        let (hi, hs, sc) = (H as i32, HD as i64, 1.0 / (HD as f32).sqrt());
        let (bs, rs, ob_s) = ((l * QKV) as i64, QKV as i64, (l * F) as i64);
        // out += the reading LoRA of `target` on `input` ([l][width]), `out` [l][ldo] from column `col`
        let delta = |b: usize, target: &str, input: PM, width: usize, out: PM, ldo: usize| -> Result<()> {
            let Some(d) = ad.delta(SrmSide::Read, b, target) else { return Ok(()) };
            lora(ad, d, input, width, l, lt.ptr(), dl.ptr(), d.output, st)?;
            k!(gpu_add_gated_bf16(out, ldo as i64, dl.ptr(), d.output as i64, null(), m, d.output as i32, s(st)))
        };
        // a projection of the bf16 `input` (also quantized from `pro` of `src` when the blocks are int8)
        let nb = self.blocks.len();
        for b in 0..nb {
            let base = self.blocks.acquire(b, st)?;
            let lay = self.blocks.layouts[b].clone();
            let wp = |key: &str| off(base, lay.off(key));
            ad.stage(b, st)?;
            k!(gpu_adaln_weight(wp("n1"), shared(1), sc0, F as i32, s(st)))?;
            k!(gpu_adaln_weight(wp("n2"), shared(4), sc1, F as i32, s(st)))?;
            k!(gpu_prologue_rows(DT_BF16, PRO_ADALN, xp, fi, null(), 0, 0, null(), EPS, sc0, shared(0), yb.ptr(), fi, m, F as i32, s(st)))?;
            if int8 {
                k!(gpu_quant_rows(DT_BF16, PRO_ADALN, xp, fi, null(), 0, 0, null(), EPS, sc0, shared(0), a8.ptr(), asc.ptr(), m, F as i32, 1,
                    s(st)))?;
                k!(gpu_int8_gemm(a8.ptr(), wp("w_qkv"), asc.ptr(), wp("s_qkv"), null(), q, l as i64, QKV as i64, fi, DT_BF16, s(st)))?;
            } else {
                self.gemm(yb.ptr(), wp("w_qkv"), std::ptr::null_mut(), q, l, QKV, F, QKV, st)?;
            }
            for (j, t) in ["q", "k", "v"].iter().enumerate() {
                delta(b, t, yb.ptr(), F, off(q, j * F * 2), QKV)?;
            }
            k!(gpu_qk_norm_rope(DT_BF16, HD as i32, q, QKV as i64, 0, F as i32, hi, hi, wp("qn"), wp("kn"), EPS, rope.ptr(), 2, m, s(st)))?;
            // the keys and values, [k | v] side by side in each row of the packed projection
            let dst = off(out.block(b), row0 * rb);
            match &idx {
                None => cuda::memcpy_2d_d2d(dst, rb, off(q, F * 2), QKV * 2, rb, l, st)?,
                Some(ix) => {
                    cuda::memcpy_2d_d2d(kvs.ptr(), rb, off(q, F * 2), QKV * 2, rb, l, st)?;
                    k!(gpu_gather_rows(kvs.ptr(), rb as i64, ix.ptr(), kept as i32, dst, s(st)))?;
                }
            }
            // streamed: only the rows just written are this reference's; the rest of the share is another picture's
            out.keep(b, row0, kept, st)?;
            if b + 1 == nb {
                // nothing after the last block's keys reaches them
                self.blocks.release(b, st)?;
                break;
            }
            if self.int8_attn {
                k!(gpu_int8_attn(q, off(q, F * 2), off(q, 2 * F * 2), attn.ptr(), ws.ptr(), 1, m, m, hi, hi, bs, rs, hs, bs, rs, hs, bs, rs, hs,
                    ob_s, fi, hs, sc, s(st)))?;
            } else {
                k!(gpu_flash_attn(q, off(q, F * 2), off(q, 2 * F * 2), attn.ptr(), ws.ptr(), 1, m, m, hi, hi, bs, rs, hs, bs, rs, hs, bs, rs, hs,
                    ob_s, fi, hs, sc, self.attn_variant, s(st)))?;
            }
            if int8 {
                k!(gpu_quant_rows(DT_BF16, PRO_PLAIN, attn.ptr(), fi, null(), 0, 0, null(), 0.0, null(), null(), a8.ptr(), asc.ptr(), m, F as i32,
                    1, s(st)))?;
                k!(gpu_int8_gemm(a8.ptr(), wp("w_o"), asc.ptr(), wp("s_o"), null(), ob.ptr(), l as i64, fi, fi, DT_BF16, s(st)))?;
            } else {
                self.gemm(attn.ptr(), wp("w_o"), std::ptr::null_mut(), ob.ptr(), l, F, F, F, st)?;
            }
            delta(b, "o", attn.ptr(), F, ob.ptr(), F)?;
            k!(gpu_add_gated_bf16(xp, fi, ob.ptr(), fi, shared(2), m, F as i32, s(st)))?;
            k!(gpu_prologue_rows(DT_BF16, PRO_ADALN, xp, fi, null(), 0, 0, null(), EPS, sc1, shared(3), yb.ptr(), fi, m, F as i32, s(st)))?;
            if int8 {
                k!(gpu_quant_rows(DT_BF16, PRO_ADALN, xp, fi, null(), 0, 0, null(), EPS, sc1, shared(3), a8.ptr(), asc.ptr(), m, F as i32, 1,
                    s(st)))?;
                k!(gpu_int8_gemm(a8.ptr(), wp("w_ug"), asc.ptr(), wp("s_ug"), null(), hid.ptr(), l as i64, (2 * MLP) as i64, fi, DT_BF16, s(st)))?;
            } else {
                self.gemm(yb.ptr(), wp("w_ug"), std::ptr::null_mut(), hid.ptr(), l, 2 * MLP, F, 2 * MLP, st)?;
            }
            delta(b, "ffn_up_gate", yb.ptr(), F, hid.ptr(), 2 * MLP)?;
            // the activated input the down projection sees, which its LoRA reads
            k!(gpu_prologue_rows(DT_BF16, PRO_SITU, hid.ptr(), (2 * MLP) as i64, null(), 0, MLP as i64, null(), 0.0, null(), null(), act.ptr(),
                MLP as i64, m, MLP as i32, s(st)))?;
            if int8 {
                let situ = if self.lossy { PRO_SITU_FAST } else { PRO_SITU };
                k!(gpu_quant_rows(DT_BF16, situ, hid.ptr(), (2 * MLP) as i64, null(), 0, MLP as i64, null(), 0.0, null(), null(), a8.ptr(),
                    asc.ptr(), m, MLP as i32, 1, s(st)))?;
                k!(gpu_int8_gemm(a8.ptr(), wp("w_d"), asc.ptr(), wp("s_d"), null(), ob.ptr(), l as i64, fi, MLP as i64, DT_BF16, s(st)))?;
            } else {
                self.gemm(act.ptr(), wp("w_d"), std::ptr::null_mut(), ob.ptr(), l, F, MLP, F, st)?;
            }
            delta(b, "ffn_down", act.ptr(), MLP, ob.ptr(), F)?;
            k!(gpu_add_gated_bf16(xp, fi, ob.ptr(), fi, shared(5), m, F as i32, s(st)))?;
            self.blocks.release(b, st)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_puts_the_image_after_the_text() {
        let t = rope_table(2, 2, 3);
        assert_eq!(t.len(), 7 * HD);
        // first image row: f = 3 on the second axis, h = -0.5 on the third
        let row = &t[..HD];
        assert!((row[AXIS] - 3f32.cos()).abs() < 1e-6);
        assert!((row[2 * AXIS] - 0.5f32.cos()).abs() < 1e-6);
        // text token 2: f = 2, centered axes at zero
        let row = &t[6 * HD..];
        assert!((row[AXIS] - 2f32.cos()).abs() < 1e-6);
        assert_eq!(row[2 * AXIS], 1.0);
    }
}
