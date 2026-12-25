//! Krea 2 single-stream MMDiT (W8A8 int8 ConvRot blocks), bf16 activations like ComfyUI.

use crate::cuda::{memcpy_2d_d2d, DevBuf, Stream};
use crate::ffi::{k, null, off, s, MergeGroups, DT_BF16, MERGE_GROUPS, PRO_GATE, PRO_PLAIN, PRO_RMS, PRO_SWIGLU, P, PM};
use crate::offload::{plan, Layout, Store, WeightSet};
use crate::st::{bf16_bytes, f32_bytes, SafeTensors};
use anyhow::{bail, Result};

pub const F: usize = 6144; // features
const HQ: usize = 48;
const HK: usize = 12;
const HD: usize = 128;
const QKVG: usize = (HQ + 2 * HK) * HD + F; // q | k | v | gate = 15360
const MLP: usize = 16384;
pub const TXT_D: usize = 2560;
pub const TXT_LAYERS: usize = 12;
const TXT_H: usize = 20;
const TXT_QKVG: usize = 4 * TXT_D;
const TXT_MLP: usize = 6912;
const TDIM: usize = 256;
pub const PATCH: usize = 2;
pub const CH: usize = 16;
const EPS: f32 = 1e-5;
const THETA: f64 = 1000.0;
const MOD: usize = 6 * F;

pub struct Dit {
    globals: DevBuf,
    gl: Layout,
    txt: WeightSet,
    pub blocks: WeightSet,
    pub attn_variant: i32,
    /// Use INT8 (Sage-style) attention for the main blocks instead of FlashAttention-2 bf16.
    pub int8_attn: bool,
    pub prof: crate::prof::Prof,
    /// Residual AdaIN towards a style reference (see [`crate::anima::AdaIn`]) over each image's tokens after the
    /// text's: with `capture`, a step fills `stats` from its first image; with `active`, it moves its images towards them.
    pub adain: Option<crate::anima::AdaIn>,
}

/// Reference images as DiT tokens, added after the image's.
pub struct References {
    /// bf16 [tokens, F]
    tokens: DevBuf,
    pub count: usize,
    /// ComfyUI's `index_timestep_zero`: these tokens are modulated as if at timestep 0.
    timestep_zero: bool,
}

/// `pad_to_patch_size` of [16, h, w]: an odd side wraps around.
fn pad_circular(latent: &[f32], h: usize, w: usize) -> (Vec<f32>, usize, usize) {
    let (ph, pw) = (h + h % PATCH, w + w % PATCH);
    let mut out = Vec::with_capacity(CH * ph * pw);
    for c in 0..CH {
        for y in 0..ph {
            for x in 0..pw {
                out.push(latent[(c * h + y % h) * w + x % w]);
            }
        }
    }
    (out, ph, pw)
}

/// The prefix of a Krea 2 file's keys: none, or ComfyUI's for a checkpoint. By the keys SwarmUI's `isKrea2` tests.
pub fn key_prefix(has: impl Fn(&str) -> bool) -> Option<&'static str> {
    ["", "model.diffusion_model."].into_iter()
        .find(|p| ["txtfusion.projector.weight", "blocks.0.attn.gate.weight", "blocks.0.mod.lin"].iter().all(|k| has(&format!("{p}{k}"))))
}

/// A Krea 2 file as the rest of this module reads it: its keys without a prefix, and the text fusion's weights in bf16,
/// which some converters quantize to int8 with the blocks.
pub fn open(path: &std::path::Path, s0: &Stream) -> Result<SafeTensors> {
    let mut st = SafeTensors::open(path)?;
    if let Some(p) = key_prefix(|k| st.has(k)).filter(|p| !p.is_empty()) {
        st.strip_prefix(p);
    }
    const LINEAR: [&str; 8] = ["attn.wq", "attn.wk", "attn.wv", "attn.gate", "attn.wo", "mlp.gate", "mlp.up", "mlp.down"];
    let names: Vec<String> = ["layerwise_blocks.0", "layerwise_blocks.1", "refiner_blocks.0", "refiner_blocks.1"].iter()
        .flat_map(|b| LINEAR.map(|m| format!("txtfusion.{b}.{m}")))
        .filter(|n| st.info(&format!("{n}.weight")).is_ok_and(|i| i.dtype == crate::st::Dt::I8)).collect();
    if !names.is_empty() {
        crate::quantize::to_bf16(&mut st, "txtfusion", &names, s0)?;
    }
    Ok(st)
}

/// Per-block VRAM image size (bytes) without loading, for planning.
pub fn block_layout(st: &SafeTensors, i: usize) -> Result<Layout> {
    let n = |x: &str| format!("blocks.{i}.{x}");
    let mut l = Layout::new();
    l.raw(st, "wqkvg", &[n("attn.wq.weight"), n("attn.wk.weight"), n("attn.wv.weight"), n("attn.gate.weight")])?;
    l.raw(st, "sqkvg", &[n("attn.wq.weight_scale"), n("attn.wk.weight_scale"), n("attn.wv.weight_scale"), n("attn.gate.weight_scale")])?;
    l.raw(st, "wo", &[n("attn.wo.weight")])?;
    l.raw(st, "so", &[n("attn.wo.weight_scale")])?;
    l.raw(st, "wgu", &[n("mlp.gate.weight"), n("mlp.up.weight")])?;
    l.raw(st, "sgu", &[n("mlp.gate.weight_scale"), n("mlp.up.weight_scale")])?;
    l.raw(st, "wd", &[n("mlp.down.weight")])?;
    l.raw(st, "sd", &[n("mlp.down.weight_scale")])?;
    l.f32(st, "pre", &n("prenorm.scale"), 1.0)?;
    l.f32(st, "post", &n("postnorm.scale"), 1.0)?;
    l.f32(st, "qn", &n("attn.qknorm.qnorm.scale"), 1.0)?;
    l.f32(st, "kn", &n("attn.qknorm.knorm.scale"), 1.0)?;
    l.f32(st, "mod", &n("mod.lin"), 0.0)?;
    Ok(l)
}

fn txt_block_layout(st: &SafeTensors, p: &str) -> Result<Layout> {
    let n = |x: &str| format!("{p}.{x}");
    let mut l = Layout::new();
    l.f32(st, "pre", &n("prenorm.scale"), 1.0)?;
    l.f32(st, "post", &n("postnorm.scale"), 1.0)?;
    l.f32(st, "qn", &n("attn.qknorm.qnorm.scale"), 1.0)?;
    l.f32(st, "kn", &n("attn.qknorm.knorm.scale"), 1.0)?;
    l.bf16(st, "wqkvg", &[n("attn.wq.weight"), n("attn.wk.weight"), n("attn.wv.weight"), n("attn.gate.weight")])?;
    l.bf16(st, "wo", &[n("attn.wo.weight")])?;
    l.bf16(st, "wgu", &[n("mlp.gate.weight"), n("mlp.up.weight")])?;
    l.bf16(st, "wd", &[n("mlp.down.weight")])?;
    Ok(l)
}

pub fn globals_layout(st: &SafeTensors) -> Result<Layout> {
    let mut g = Layout::new();
    for (k, n) in [("first_w", "first.weight"), ("first_b", "first.bias"), ("t0_w", "tmlp.0.weight"),
        ("t0_b", "tmlp.0.bias"), ("t2_w", "tmlp.2.weight"), ("t2_b", "tmlp.2.bias"), ("tp_w", "tproj.1.weight"),
        ("tp_b", "tproj.1.bias"), ("last_mod", "last.modulation.lin"), ("last_w", "last.linear.weight"),
        ("last_b", "last.linear.bias"), ("proj", "txtfusion.projector.weight")]
    {
        g.bf16(st, k, &[n.to_string()])?;
    }
    g.f32(st, "last_norm", "last.norm.scale", 1.0)?;
    Ok(g)
}

pub fn txt_layouts(st: &SafeTensors) -> Result<Vec<Layout>> {
    let mut v = Vec::new();
    for i in 0..2 {
        v.push(txt_block_layout(st, &format!("txtfusion.layerwise_blocks.{i}"))?);
    }
    for i in 0..2 {
        v.push(txt_block_layout(st, &format!("txtfusion.refiner_blocks.{i}"))?);
    }
    let mut t = Layout::new();
    t.f32(st, "norm", "txtmlp.0.scale", 1.0)?;
    for (k, n) in [("w1", "txtmlp.1.weight"), ("b1", "txtmlp.1.bias"), ("w3", "txtmlp.3.weight"), ("b3", "txtmlp.3.bias")] {
        t.bf16(st, k, &[n.to_string()])?;
    }
    v.push(t);
    Ok(v)
}

pub fn n_blocks(st: &SafeTensors) -> usize {
    (0..).take_while(|i| st.has(&format!("blocks.{i}.mod.lin"))).count()
}

/// The logit bias `attn1_token_weight_patch` gives a key weighted `w` above 1: (w - 1) * 2, in a tensor of q's dtype.
fn key_bias(w: f32) -> f32 {
    half::bf16::from_f32(((w as f64 - 1.0) * 2.0) as f32).to_f32()
}

/// The distinct logit biases of `weights` (see [`key_bias`]), in order: FlashAttention takes a group of keys for each.
pub fn bias_values(weights: &[(usize, f32)]) -> Vec<f32> {
    let mut out: Vec<f32> = Vec::new();
    for &(_, w) in weights.iter().filter(|(_, w)| *w > 1.0) {
        let b = key_bias(w);
        if !out.contains(&b) {
            out.push(b);
        }
    }
    out
}

/// Most distinct biases FlashAttention takes, one merged key group each next to the plain attention.
pub const BIAS_GROUPS: usize = MERGE_GROUPS - 1;

/// Each bias of `weights` with the runs of consecutive positions (start, length) that take it and their count.
fn bias_runs(weights: &[(usize, f32)]) -> Vec<(f32, Vec<(usize, usize)>, usize)> {
    bias_values(weights).into_iter().map(|b| {
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for &(p, _) in weights.iter().filter(|(_, w)| *w > 1.0 && key_bias(*w) == b) {
            match runs.last_mut() {
                Some((start, len)) if *start + *len == p => *len += 1,
                _ => runs.push((p, 1)),
            }
        }
        let n = runs.iter().map(|r| r.1).sum();
        (b, runs, n)
    }).collect()
}

/// `SwarmAttnTokenWeights` in one evaluation, as ComfyUI's `attn1_token_weight_patch` does on Krea 2, whose `img_slice`
/// always spans the whole sequence, so every block takes it: v of the keys weighted below 1 is multiplied by the
/// weight, and the keys weighted above 1 get [`key_bias`] on their logits, for every image. Positions past the sequence
/// are skipped.
struct TokenWeights {
    /// Rows of v to scale (image * l + position, i32), their factors (f32) and their count.
    v_scale: Option<(DevBuf, DevBuf, usize)>,
    /// INT8 attention: every key's bias, f32 [l].
    bias: Option<DevBuf>,
    /// FlashAttention: the biased keys in groups.
    groups: Option<BiasGroups>,
}

struct BiasGroups {
    /// (bias, runs of positions, keys) per group
    groups: Vec<(f32, Vec<(usize, usize)>, usize)>,
    /// Each group's keys and values, bf16 [batch, keys, 2 * HK * HD].
    kv: Vec<DevBuf>,
    /// The plain attention's output, then each group's, bf16 [rows, F]; and each group's log-sum-exp, f32 [batch, HQ, l].
    outs: DevBuf,
    lses: DevBuf,
}

impl TokenWeights {
    fn new(weights: &[(usize, f32)], batch: usize, l: usize, int8: bool, st: &Stream) -> Result<Self> {
        let mut tw = TokenWeights { v_scale: None, bias: None, groups: None };
        let scaled: Vec<(usize, f32)> = weights.iter().copied().filter(|&(p, w)| w < 1.0 && p < l).collect();
        if !scaled.is_empty() {
            let rows: Vec<u8> = (0..batch).flat_map(|b| scaled.iter().map(move |&(p, _)| (b * l + p) as i32)).flat_map(i32::to_le_bytes).collect();
            let factors: Vec<f32> = (0..batch).flat_map(|_| scaled.iter().map(|&(_, w)| w)).collect();
            let (r, f) = (DevBuf::alloc_async(rows.len(), st)?, DevBuf::alloc_async(factors.len() * 4, st)?);
            r.upload(0, &rows, st)?;
            f.upload(0, &f32_bytes(&factors), st)?;
            tw.v_scale = Some((r, f, factors.len()));
        }
        let biased: Vec<(usize, f32)> = weights.iter().copied().filter(|&(p, w)| w > 1.0 && p < l).collect();
        if biased.is_empty() {
            return Ok(tw);
        }
        if int8 {
            let mut bias = vec![0f32; l];
            for &(p, w) in &biased {
                bias[p] = key_bias(w);
            }
            let b = DevBuf::alloc_async(l * 4, st)?;
            b.upload(0, &f32_bytes(&bias), st)?;
            tw.bias = Some(b);
            return Ok(tw);
        }
        let groups = bias_runs(&biased);
        if groups.len() > BIAS_GROUPS {
            return Err(crate::lora::Unsupported(format!("{} different prompt weights above 1 with FlashAttention (at most {BIAS_GROUPS})",
                groups.len())).into());
        }
        let kv = groups.iter().map(|g| DevBuf::alloc_async(batch * g.2 * 2 * HK * HD * 2, st)).collect::<Result<Vec<_>>>()?;
        let rows = batch * l;
        let outs = DevBuf::alloc_async((groups.len() + 1) * rows * F * 2, st)?;
        let lses = DevBuf::alloc_async(groups.len() * HQ * rows * 4, st)?;
        tw.groups = Some(BiasGroups { groups, kv, outs, lses });
        Ok(tw)
    }
}

/// Activation bytes [`TokenWeights`] adds to a step of `l` tokens per image, with FlashAttention.
pub fn token_weight_bytes(weights: &[(usize, f32)], int8: bool, l: usize) -> usize {
    let groups = bias_values(weights).len();
    if int8 || groups == 0 {
        return 0;
    }
    l * ((groups + 1) * F * 2 + groups * HQ * 4 + 2 * HK * HD * 2)
}

/// Rough activation footprint of one denoising step (bytes) for `l` tokens.
pub fn step_activation_bytes(l: usize) -> usize {
    l * (F * 2 /*x*/ + QKVG * 2 + F * 2 /*attn*/ + 2 * MLP * 2 /*gate|up*/ + MLP /*int8*/ + 16) + HQ * l * 4 + (64 << 20)
}

impl Dit {
    pub fn load(st: &SafeTensors, block_budget: usize, slots: usize, threads: usize, s0: &Stream) -> Result<Self> {
        let gl = globals_layout(st)?;
        let mut host = vec![0u8; gl.size];
        gl.pack(st, &mut host)?;
        let globals = DevBuf::alloc(gl.size)?;
        globals.upload(0, &host, s0)?;
        s0.sync()?;
        let tl = txt_layouts(st)?;
        let tp = plan(&tl, 0, 2);
        let txt = WeightSet::load("txtfusion", st, tl, tp, threads)?;
        let nb = n_blocks(st);
        let layouts = (0..nb).map(|i| block_layout(st, i)).collect::<Result<Vec<_>>>()?;
        let p = plan(&layouts, block_budget, slots);
        let blocks = WeightSet::load("dit blocks", st, layouts, p, threads)?;
        Ok(Dit { globals, gl, txt, blocks, attn_variant: 0, int8_attn: false, prof: crate::prof::Prof::new(), adain: None })
    }

    fn g(&self, key: &str) -> PM {
        self.globals.at(self.gl.off(key))
    }

    /// Everywhere this model keeps weights.
    pub fn stores(&mut self) -> Vec<Store<'_>> {
        vec![Store::Set(&mut self.blocks), Store::Set(&mut self.txt), Store::Buf(&self.globals, &self.gl)]
    }

    fn flash(&self, q: PM, kp: PM, v: PM, o: PM, lse: PM, b: usize, sl: usize, h: usize, hk: usize, row: usize,
        orow: usize, st: &Stream) -> Result<()> {
        let (bs, rs, hs) = ((sl * row) as i64, row as i64, HD as i64);
        let (obs, ors) = ((sl * orow) as i64, orow as i64);
        k!(gpu_flash_attn(q, kp, v, o, lse, b as i32, sl as i32, sl as i32, h as i32, hk as i32, bs, rs, hs, bs, rs,
            hs, bs, rs, hs, obs, ors, hs, 1.0 / (HD as f32).sqrt(), self.attn_variant, s(st)))
    }

    /// The blocks' attention with `g`'s keys biased: plain attention over every key, and over each group's keys alone,
    /// merged by their log-sum-exp with log(e^bias - 1) on each group's, which adds e^bias - 1 more of their weight.
    fn flash_biased(&self, q: PM, g: &BiasGroups, out: PM, lse: PM, batch: usize, l: usize, st: &Stream) -> Result<()> {
        let rows = batch * l;
        let o = |i: usize| off(g.outs.ptr(), i * rows * F * 2);
        let lses = |i: usize| if i == 0 { lse } else { off(g.lses.ptr(), (i - 1) * HQ * rows * 4) };
        let (qb, qr, hs) = ((l * QKVG) as i64, QKVG as i64, HD as i64);
        let (ob, or) = ((l * F) as i64, F as i64);
        let (bi, li, sc) = (batch as i32, l as i32, 1.0 / (HD as f32).sqrt());
        let kvw = 2 * HK * HD;
        let mut mg = MergeGroups { o: [null(); MERGE_GROUPS], lse: [null(); MERGE_GROUPS], bias: [0.0; MERGE_GROUPS] };
        k!(gpu_flash_attn(q, off(q, HQ * HD * 2), off(q, (HQ + HK) * HD * 2), o(0), lses(0), bi, li, li, HQ as i32, HK as i32, qb, qr, hs,
            qb, qr, hs, qb, qr, hs, ob, or, hs, sc, self.attn_variant, s(st)))?;
        (mg.o[0], mg.lse[0]) = (o(0) as P, lses(0) as P);
        for (i, ((bias, runs, n), kv)) in g.groups.iter().zip(&g.kv).enumerate() {
            for b in 0..batch {
                let mut at = 0;
                for &(start, len) in runs {
                    let src = off(q, ((b * l + start) * QKVG + HQ * HD) * 2);
                    memcpy_2d_d2d(off(kv.ptr(), (b * n + at) * kvw * 2), kvw * 2, src, QKVG * 2, kvw * 2, len, st)?;
                    at += len;
                }
            }
            let (kb, kr) = ((n * kvw) as i64, kvw as i64);
            k!(gpu_flash_attn(q, kv.ptr(), off(kv.ptr(), HK * HD * 2), o(i + 1), lses(i + 1), bi, li, *n as i32, HQ as i32, HK as i32, qb,
                qr, hs, kb, kr, hs, kb, kr, hs, ob, or, hs, sc, self.attn_variant, s(st)))?;
            (mg.o[i + 1], mg.lse[i + 1]) = (o(i + 1) as P, lses(i + 1) as P);
            mg.bias[i + 1] = (*bias as f64).exp_m1().ln() as f32;
        }
        k!(gpu_attn_merge(&mg, (g.groups.len() + 1) as i32, out, bi, li, HQ as i32, HD as i32, s(st)))
    }

    /// One text-fusion block on x [nb*sl, 2560] (bf16), attention within groups of `sl` rows.
    fn txt_block(&mut self, unit: usize, x: PM, nb: usize, sl: usize, st: &Stream) -> Result<()> {
        let m = nb * sl;
        let base = self.txt.acquire(unit, st)?;
        let lay = &self.txt.layouts[unit];
        let w = |key: &str| off(base, lay.off(key));
        let h = DevBuf::alloc_async(m * TXT_MLP * 2, st)?;
        let qkvg = DevBuf::alloc_async(m * TXT_QKVG * 2, st)?;
        let attn = DevBuf::alloc_async(m * TXT_D * 2, st)?;
        let y = DevBuf::alloc_async(m * TXT_D * 2, st)?;
        let gu = DevBuf::alloc_async(m * 2 * TXT_MLP * 2, st)?;
        let lse = DevBuf::alloc_async(m * TXT_H * 4, st)?;
        let (mi, d) = (m as i32, TXT_D as i64);
        k!(gpu_prologue_rows(DT_BF16, PRO_RMS, x, d, null(), 0, 0, w("pre"), EPS, null(), null(), h.ptr(), d, mi,
            TXT_D as i32, s(st)))?;
        k!(gpu_gemm(h.ptr(), d, w("wqkvg"), d, qkvg.ptr(), TXT_QKVG as i64, null(), m as i64, TXT_QKVG as i64, d, 1,
            DT_BF16, DT_BF16, 1.0, 0.0, s(st)))?;
        k!(gpu_qk_norm_rope(DT_BF16, HD as i32, qkvg.ptr(), TXT_QKVG as i64, 0, TXT_D as i32, TXT_H as i32, TXT_H as i32,
            w("qn"), w("kn"), EPS, null(), 0, mi, s(st)))?;
        let q = qkvg.ptr();
        self.flash(q, off(q, TXT_D * 2), off(q, 2 * TXT_D * 2), attn.ptr(), lse.ptr(), nb, sl, TXT_H, TXT_H,
            TXT_QKVG, TXT_D, st)?;
        k!(gpu_prologue_rows(DT_BF16, PRO_GATE, attn.ptr(), d, off(q, 3 * TXT_D * 2), TXT_QKVG as i64, 0, null(),
            0.0, null(), null(), h.ptr(), d, mi, TXT_D as i32, s(st)))?;
        k!(gpu_gemm(h.ptr(), d, w("wo"), d, y.ptr(), d, null(), m as i64, d, d, 1, DT_BF16, DT_BF16, 1.0, 0.0, s(st)))?;
        k!(gpu_add_gated_bf16(x, d, y.ptr(), d, null(), mi, TXT_D as i32, s(st)))?;
        k!(gpu_prologue_rows(DT_BF16, PRO_RMS, x, d, null(), 0, 0, w("post"), EPS, null(), null(), h.ptr(), d, mi,
            TXT_D as i32, s(st)))?;
        k!(gpu_gemm(h.ptr(), d, w("wgu"), d, gu.ptr(), (2 * TXT_MLP) as i64, null(), m as i64, (2 * TXT_MLP) as i64,
            d, 1, DT_BF16, DT_BF16, 1.0, 0.0, s(st)))?;
        k!(gpu_prologue_rows(DT_BF16, PRO_SWIGLU, gu.ptr(), (2 * TXT_MLP) as i64, null(), 0, TXT_MLP as i64, null(),
            0.0, null(), null(), h.ptr(), TXT_MLP as i64, mi, TXT_MLP as i32, s(st)))?;
        k!(gpu_gemm(h.ptr(), TXT_MLP as i64, w("wd"), TXT_MLP as i64, y.ptr(), d, null(), m as i64, d,
            TXT_MLP as i64, 1, DT_BF16, DT_BF16, 1.0, 0.0, s(st)))?;
        k!(gpu_add_gated_bf16(x, d, y.ptr(), d, null(), mi, TXT_D as i32, s(st)))?;
        self.txt.release(unit, st)
    }

    /// Text-fusion adapter + txtmlp: cond bf16 [lc, 12*2560] -> context bf16 [lc, 6144].
    /// (Timestep independent, so it runs once per prompt instead of once per step.)
    pub fn encode_context(&mut self, cond: &DevBuf, lc: usize, st: &Stream) -> Result<DevBuf> {
        let rows = lc * TXT_LAYERS;
        let x = DevBuf::alloc_async(rows * TXT_D * 2, st)?;
        crate::cuda::memcpy_d2d(x.ptr(), cond.ptr(), rows * TXT_D * 2, st)?;
        for u in 0..2 {
            self.txt_block(u, x.ptr(), lc, TXT_LAYERS, st)?;
        }
        let y = DevBuf::alloc_async(lc * TXT_D * 2, st)?;
        k!(gpu_layer_project(x.ptr(), self.g("proj"), y.ptr(), lc as i32, TXT_LAYERS as i32, TXT_D as i32, s(st)))?;
        for u in 2..4 {
            self.txt_block(u, y.ptr(), 1, lc, st)?;
        }
        let base = self.txt.acquire(4, st)?;
        let lay = self.txt.layouts[4].clone();
        let w = |key: &str| off(base, lay.off(key));
        let h = DevBuf::alloc_async(lc * TXT_D * 2, st)?;
        let a = DevBuf::alloc_async(lc * F * 2, st)?;
        let out = DevBuf::alloc_async(lc * F * 2, st)?;
        let d = TXT_D as i64;
        k!(gpu_prologue_rows(DT_BF16, PRO_RMS, y.ptr(), d, null(), 0, 0, w("norm"), EPS, null(), null(), h.ptr(), d,
            lc as i32, TXT_D as i32, s(st)))?;
        k!(gpu_gemm(h.ptr(), d, w("w1"), d, a.ptr(), F as i64, w("b1"), lc as i64, F as i64, d, 1, DT_BF16, DT_BF16, 1.0, 0.0,
            s(st)))?;
        k!(gpu_gelu_tanh_bf16(a.ptr(), (lc * F) as i64, s(st)))?;
        k!(gpu_gemm(a.ptr(), F as i64, w("w3"), F as i64, out.ptr(), F as i64, w("b3"), lc as i64, F as i64,
            F as i64, 1, DT_BF16, DT_BF16, 1.0, 0.0, s(st)))?;
        self.txt.release(4, st)?;
        Ok(out)
    }

    /// Run reference latents ([16, h, w] f32, model scale) through the input layer.
    pub fn references(&self, latents: &[(Vec<f32>, usize, usize)], timestep_zero: bool, st: &Stream) -> Result<References> {
        let token_grid = |h: usize, w: usize| h.div_ceil(PATCH) * w.div_ceil(PATCH);
        let count = latents.iter().map(|(_, h, w)| token_grid(*h, *w)).sum();
        let tokens = DevBuf::alloc_async(count * F * 2, st)?;
        let pd = (CH * PATCH * PATCH) as i64;
        let mut at = 0;
        for (latent, h, w) in latents {
            let (padded, ph, pw) = pad_circular(latent, *h, *w);
            let n = token_grid(*h, *w);
            let d = DevBuf::alloc_async(padded.len() * 4, st)?;
            d.upload(0, &crate::st::f32_bytes(&padded), st)?;
            let tok = DevBuf::alloc_async(n * CH * PATCH * PATCH * 2, st)?;
            k!(gpu_patchify(d.ptr(), tok.ptr(), CH as i32, ph as i32, pw as i32, PATCH as i32, s(st)))?;
            k!(gpu_gemm(tok.ptr(), pd, self.g("first_w"), pd, off(tokens.ptr(), at * F * 2), F as i64, self.g("first_b"), n as i64, F as i64,
                pd, 1, DT_BF16, DT_BF16, 1.0, 0.0, s(st)))?;
            at += n;
        }
        Ok(References { tokens, count, timestep_zero })
    }

    /// RoPE table [l][64][(cos, sin)] for lt text tokens (position 0) followed by an ht x wt grid, then
    /// by one grid per reference latent (rows, columns), numbered from 1 on the first axis.
    pub fn rope_table(lt: usize, ht: usize, wt: usize, refs: &[(usize, usize)]) -> Vec<f32> {
        let axes = [HD - 12 * (HD / 16), 6 * (HD / 16), 6 * (HD / 16)]; // 32, 48, 48
        let mut omegas: Vec<(usize, f64)> = Vec::new(); // (axis, omega) per pair
        for (a, &dim) in axes.iter().enumerate() {
            for kk in 0..dim / 2 {
                let scale = kk as f64 * 2.0 / dim as f64;
                omegas.push((a, 1.0 / THETA.powf(scale)));
            }
        }
        let l = lt + ht * wt + refs.iter().map(|(h, w)| h * w).sum::<usize>();
        let mut t = Vec::with_capacity(l * 128);
        let mut push = |pos: [f64; 3]| {
            for &(a, om) in &omegas {
                let ang = pos[a] * om;
                t.push(ang.cos() as f32);
                t.push(ang.sin() as f32);
            }
        };
        (0..lt).for_each(|_| push([0.0; 3]));
        for (index, &(h, w)) in std::iter::once(&(ht, wt)).chain(refs).enumerate() {
            for r in 0..h * w {
                push([index as f64, (r / w) as f64, (r % w) as f64]);
            }
        }
        t
    }

    /// Timestep embedding (flux style, time_factor 1000), rounded to bf16.
    pub fn timestep_embedding(sigma: f32) -> Vec<f32> {
        let half = TDIM / 2;
        let t = 1000.0f32 * sigma;
        let neg_log = -(10000f64.ln()) as f32;
        let mut e = vec![0f32; TDIM];
        for i in 0..half {
            let freq = (neg_log * i as f32 / half as f32).exp();
            let a = t * freq;
            e[i] = a.cos();
            e[half + i] = a.sin();
        }
        e
    }

    /// (t, tvec) of the timestep MLPs: t = tmlp(emb), tvec = tproj(gelu(t)).
    fn timestep(&self, sigma: f32, st: &Stream) -> Result<(DevBuf, DevBuf)> {
        let fi = F as i64;
        let emb = DevBuf::alloc_async(TDIM * 2, st)?;
        emb.upload(0, &bf16_bytes(&Self::timestep_embedding(sigma)), st)?;
        let t1 = DevBuf::alloc_async(F * 2, st)?;
        let t = DevBuf::alloc_async(F * 2, st)?;
        let tg = DevBuf::alloc_async(F * 2, st)?;
        let tvec = DevBuf::alloc_async(MOD * 2, st)?;
        k!(gpu_gemm(emb.ptr(), TDIM as i64, self.g("t0_w"), TDIM as i64, t1.ptr(), fi, self.g("t0_b"), 1, fi,
            TDIM as i64, 1, DT_BF16, DT_BF16, 1.0, 0.0, s(st)))?;
        k!(gpu_gelu_tanh_bf16(t1.ptr(), fi, s(st)))?;
        k!(gpu_gemm(t1.ptr(), fi, self.g("t2_w"), fi, t.ptr(), fi, self.g("t2_b"), 1, fi, fi, 1, DT_BF16, DT_BF16, 1.0, 0.0,
            s(st)))?;
        crate::cuda::memcpy_d2d(tg.ptr(), t.ptr(), F * 2, st)?;
        k!(gpu_gelu_tanh_bf16(tg.ptr(), fi, s(st)))?;
        k!(gpu_gemm(tg.ptr(), fi, self.g("tp_w"), fi, tvec.ptr(), MOD as i64, self.g("tp_b"), 1, MOD as i64, fi, 1,
            DT_BF16, DT_BF16, 1.0, 0.0, s(st)))?;
        Ok((t, tvec))
    }

    /// One model evaluation + Euler update of `latent` (f32 [batch, 16, H, W]) from sigma to sigma_next. The images
    /// share the prompt, the references and the sigma, and go through every block together. `weights` are
    /// `SwarmAttnTokenWeights`' (sequence position, weight) pairs, see [`TokenWeights`].
    #[allow(clippy::too_many_arguments)]
    pub fn step(&mut self, latent: &DevBuf, batch: usize, h: usize, w: usize, ctx: &DevBuf, lt: usize, refs: Option<&References>, rope: &DevBuf,
        sigma: f32, sigma_next: f32, st: &Stream, denoised: Option<&DevBuf>, probe: Option<&mut dyn FnMut(&str, &DevBuf, usize)>,
        weights: &[(usize, f32)]) -> Result<()> {
        if h % PATCH != 0 || w % PATCH != 0 {
            bail!("latent size must be even");
        }
        let (ht, wt) = (h / PATCH, w / PATCH);
        let li = ht * wt;
        let nr = refs.map_or(0, |r| r.count);
        let l = lt + li + nr;
        let rows = batch * l;
        let fi = F as i64;
        let pd = CH * PATCH * PATCH;
        let plane = CH * h * w * 4;
        let mut probe = probe;

        self.prof.mark("start", st)?;
        let (t, tvec) = self.timestep(sigma, st)?;
        let tvec0 = match refs {
            Some(r) if r.timestep_zero => Some(self.timestep(0.0, st)?.1),
            _ => None,
        };

        // each image's sequence x = [context ; first(patchify(latent)) ; references]
        let x = DevBuf::alloc_async(rows * F * 2, st)?;
        let tok = DevBuf::alloc_async(batch * li * pd * 2, st)?;
        for i in 0..batch {
            let xi = off(x.ptr(), i * l * F * 2);
            let ti = off(tok.ptr(), i * li * pd * 2);
            crate::cuda::memcpy_d2d(xi, ctx.ptr(), lt * F * 2, st)?;
            k!(gpu_patchify(off(latent.ptr(), i * plane), ti, CH as i32, h as i32, w as i32, PATCH as i32, s(st)))?;
            k!(gpu_gemm(ti, pd as i64, self.g("first_w"), pd as i64, off(xi, lt * F * 2), fi, self.g("first_b"), li as i64, fi, pd as i64, 1,
                DT_BF16, DT_BF16, 1.0, 0.0, s(st)))?;
            if let Some(r) = refs {
                crate::cuda::memcpy_d2d(off(xi, (lt + li) * F * 2), r.tokens.ptr(), nr * F * 2, st)?;
            }
        }

        self.prof.mark("embed", st)?;
        let a8 = DevBuf::alloc_async(rows * MLP, st)?;
        let asc = DevBuf::alloc_async(rows * 4, st)?;
        let qkvg = DevBuf::alloc_async(rows * QKVG * 2, st)?;
        let attn = DevBuf::alloc_async(rows * F * 2, st)?;
        let gu = DevBuf::alloc_async(rows * 2 * MLP * 2, st)?;
        let lse = DevBuf::alloc_async(HQ * rows * 4, st)?;
        let tw = TokenWeights::new(weights, batch, l, self.int8_attn, st)?;
        let int8_ws = if self.int8_attn {
            let n = if tw.bias.is_some() {
                unsafe { crate::ffi::gpu_int8_attn_key_bias_workspace(batch as i32, HQ as i32, HK as i32, l as i32, l as i32) }
            } else {
                unsafe { crate::ffi::gpu_int8_attn_workspace(batch as i32, HQ as i32, HK as i32, l as i32, l as i32) }
            };
            Some(DevBuf::alloc_async(n as usize, st)?)
        } else {
            None
        };
        let modv = DevBuf::alloc_async(MOD * 2, st)?;
        let modv0 = DevBuf::alloc_async(MOD * 2, st)?;
        let (m, xp) = (rows as i32, x.ptr());
        // (first row, rows, modulation): one group, or each image's references apart at timestep 0
        let split = lt + li;
        let groups: Vec<(usize, usize, &DevBuf)> = if tvec0.is_some() {
            (0..batch).flat_map(|i| [(i * l, split, &modv), (i * l + split, nr, &modv0)]).collect()
        } else {
            vec![(0, rows, &modv)]
        };
        let mo = |b: &DevBuf, i: usize| off(b.ptr(), i * F * 2);

        for b in 0..self.blocks.len() {
            let base = self.blocks.acquire(b, st)?;
            let lay = &self.blocks.layouts[b];
            let wp = |key: &str| off(base, lay.off(key));
            k!(gpu_add_vec_bf16(modv.ptr(), tvec.ptr(), wp("mod"), 1, MOD as i32, s(st)))?;
            if let Some(t0) = &tvec0 {
                k!(gpu_add_vec_bf16(modv0.ptr(), t0.ptr(), wp("mod"), 1, MOD as i32, s(st)))?;
            }
            self.prof.mark("stream", st)?;
            // attention
            for &(r0, n, mv) in &groups {
                k!(gpu_quant_rows(DT_BF16, PRO_RMS, off(xp, r0 * F * 2), fi, null(), 0, 0, wp("pre"), EPS, mo(mv, 0), mo(mv, 1), off(a8.ptr(), r0 * F),
                    off(asc.ptr(), r0 * 4), n as i32, F as i32, 1, s(st)))?;
            }
            self.prof.mark("quant", st)?;
            k!(gpu_int8_gemm(a8.ptr(), wp("wqkvg"), asc.ptr(), wp("sqkvg"), null(), qkvg.ptr(), rows as i64,
                QKVG as i64, fi, DT_BF16, s(st)))?;
            self.prof.mark("gemm qkvg", st)?;
            // plain int8 attention normalizes q and k in its quantizer
            let fused = int8_ws.is_some() && tw.bias.is_none();
            // the RoPE table is one image's
            for i in 0..if fused { 0 } else { batch } {
                k!(gpu_qk_norm_rope(DT_BF16, HD as i32, off(qkvg.ptr(), i * l * QKVG * 2), QKVG as i64, 0, (HQ * HD) as i32, HQ as i32,
                    HK as i32, wp("qn"), wp("kn"), EPS, rope.ptr(), 1, l as i32, s(st)))?;
            }
            self.prof.mark("rope", st)?;
            let q = qkvg.ptr();
            let (kp, vp) = (off(q, HQ * HD * 2), off(q, (HQ + HK) * HD * 2));
            if let Some((rows, factors, n)) = &tw.v_scale {
                k!(gpu_scale_rows_bf16(vp, QKVG as i64, rows.ptr(), factors.ptr(), *n as i32, (HK * HD) as i32, s(st)))?;
            }
            if let Some(ws) = &int8_ws {
                let (bs, rs, hs) = ((l * QKVG) as i64, QKVG as i64, HD as i64);
                match &tw.bias {
                    Some(bias) => k!(gpu_int8_attn_key_bias(q, kp, vp, attn.ptr(), ws.ptr(), batch as i32, l as i32, l as i32, HQ as i32,
                        HK as i32, bs, rs, hs, bs, rs, hs, bs, rs, hs, (l * F) as i64, fi, hs, 1.0 / (HD as f32).sqrt(), bias.ptr(), s(st)))?,
                    None if fused => k!(gpu_int8_attn_norm_rope(q, kp, vp, attn.ptr(), ws.ptr(), batch as i32, l as i32, l as i32, HQ as i32,
                        HK as i32, bs, rs, hs, bs, rs, hs, bs, rs, hs, (l * F) as i64, fi, hs, 1.0 / (HD as f32).sqrt(), wp("qn"), wp("kn"), EPS,
                        rope.ptr(), 1, s(st)))?,
                    None => k!(gpu_int8_attn(q, kp, vp, attn.ptr(), ws.ptr(), batch as i32, l as i32, l as i32, HQ as i32, HK as i32, bs, rs,
                        hs, bs, rs, hs, bs, rs, hs, (l * F) as i64, fi, hs, 1.0 / (HD as f32).sqrt(), s(st)))?,
                }
            } else if let Some(g) = &tw.groups {
                self.flash_biased(q, g, attn.ptr(), lse.ptr(), batch, l, st)?;
            } else {
                self.flash(q, kp, vp, attn.ptr(), lse.ptr(), batch, l, HQ, HK, QKVG, F, st)?;
            }
            self.prof.mark("attn", st)?;
            k!(gpu_quant_rows(DT_BF16, PRO_GATE, attn.ptr(), fi, off(q, (HQ + 2 * HK) * HD * 2), QKVG as i64, 0,
                null(), 0.0, null(), null(), a8.ptr(), asc.ptr(), m, F as i32, 1, s(st)))?;
            self.prof.mark("quant gate", st)?;
            for &(r0, n, mv) in &groups {
                let xr = off(xp, r0 * F * 2);
                k!(gpu_int8_gemm_residual(off(a8.ptr(), r0 * F), wp("wo"), off(asc.ptr(), r0 * 4), wp("so"), null(), mo(mv, 2), xr, xr, n as i64, fi,
                    fi, DT_BF16, s(st)))?;
            }
            self.prof.mark("gemm o", st)?;
            // MLP
            for &(r0, n, mv) in &groups {
                k!(gpu_quant_rows(DT_BF16, PRO_RMS, off(xp, r0 * F * 2), fi, null(), 0, 0, wp("post"), EPS, mo(mv, 3), mo(mv, 4), off(a8.ptr(), r0 * F),
                    off(asc.ptr(), r0 * 4), n as i32, F as i32, 1, s(st)))?;
            }
            self.prof.mark("quant", st)?;
            k!(gpu_int8_gemm(a8.ptr(), wp("wgu"), asc.ptr(), wp("sgu"), null(), gu.ptr(), rows as i64, (2 * MLP) as i64,
                fi, DT_BF16, s(st)))?;
            self.prof.mark("gemm gu", st)?;
            k!(gpu_quant_rows(DT_BF16, PRO_SWIGLU, gu.ptr(), (2 * MLP) as i64, null(), 0, MLP as i64, null(), 0.0,
                null(), null(), a8.ptr(), asc.ptr(), m, MLP as i32, 1, s(st)))?;
            self.prof.mark("quant swiglu", st)?;
            for &(r0, n, mv) in &groups {
                let xr = off(xp, r0 * F * 2);
                k!(gpu_int8_gemm_residual(off(a8.ptr(), r0 * MLP), wp("wd"), off(asc.ptr(), r0 * 4), wp("sd"), null(), mo(mv, 5), xr, xr, n as i64, fi,
                    MLP as i64, DT_BF16, s(st)))?;
            }
            self.prof.mark("gemm down", st)?;
            self.blocks.release(b, st)?;
            // the style reference's statistics, over the tokens after the text's (ComfyUI's `img_slice`)
            if let Some(ad) = self.adain.as_ref().filter(|ad| (ad.blocks.0..ad.blocks.1).contains(&b)) {
                let (fi32, img) = (F as i32, (l - lt) as i32);
                let at = ad.stats.at(b * 2 * F * 4);
                if ad.capture {
                    k!(gpu_zero_f32(at, (2 * F) as i64, s(st)))?;
                    k!(gpu_colstats(off(xp, lt * F * 2), img, fi32, at, s(st)))?;
                } else if ad.active && ad.lambda != 0.0 {
                    let ts = DevBuf::alloc_async(2 * F * 4, st)?;
                    for i in 0..batch {
                        let xi = off(xp, (i * l + lt) * F * 2);
                        k!(gpu_zero_f32(ts.ptr(), (2 * F) as i64, s(st)))?;
                        k!(gpu_colstats(xi, img, fi32, ts.ptr(), s(st)))?;
                        k!(gpu_adain(xi, img, fi32, ts.ptr(), img as f32, at, ad.rows as f32, ad.lambda, s(st)))?;
                    }
                }
            }
            if let Some(p) = probe.as_mut() {
                p(&format!("block{b}"), &x, rows * F * 2);
            }
        }

        // final layer on image tokens: (1 + scale) * norm(x) + shift -> linear
        let lm = DevBuf::alloc_async(2 * F * 2, st)?;
        k!(gpu_add_vec_bf16(lm.ptr(), t.ptr(), self.g("last_mod"), 0, F as i32, s(st)))?;
        k!(gpu_add_vec_bf16(off(lm.ptr(), F * 2), t.ptr(), off(self.g("last_mod"), F * 2), 0, F as i32, s(st)))?;
        // cuBLAS picks its algorithm by the rows, so each image keeps its own GEMM and its result alone
        for i in 0..batch {
            let ai = off(attn.ptr(), i * li * F * 2);
            k!(gpu_prologue_rows(DT_BF16, PRO_RMS, off(xp, (i * l + lt) * F * 2), fi, null(), 0, 0, self.g("last_norm"), EPS, lm.ptr(),
                off(lm.ptr(), F * 2), ai, fi, li as i32, F as i32, s(st)))?;
            k!(gpu_gemm(ai, fi, self.g("last_w"), fi, off(tok.ptr(), i * li * pd * 2), pd as i64, self.g("last_b"), li as i64, pd as i64, fi, 1,
                DT_BF16, DT_BF16, 1.0, 0.0, s(st)))?;
        }
        if let Some(p) = probe.as_mut() {
            p("dit_out_tokens", &tok, batch * li * pd * 2);
        }
        for i in 0..batch {
            let den = denoised.map_or(std::ptr::null_mut(), |d| off(d.ptr(), i * plane));
            k!(gpu_unpatch_euler(off(tok.ptr(), i * li * pd * 2), pd as i64, off(latent.ptr(), i * plane), CH as i32, h as i32, w as i32,
                PATCH as i32, sigma, sigma_next, den, s(st)))?;
        }
        let _ = PRO_PLAIN;
        self.prof.mark("head", st)?;
        self.prof.report("step", st)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_grids_are_numbered_from_one() {
        let t = Dit::rope_table(1, 1, 1, &[(1, 2)]);
        assert_eq!(t.len(), 4 * 128);
        // pair 1 of the first axis: position 0 for the image, 1 for the reference
        let omega = 1.0f64 / 1000f64.powf(2.0 / 32.0);
        assert_eq!(t[128 + 2], 1.0);
        assert!((t[128 * 2 + 2] - omega.cos() as f32).abs() < 1e-6);
    }

    #[test]
    fn biased_keys_group_by_their_bf16_bias() {
        // 1.3 and 2.6 from nested <weight>; below 1 only scales v
        let w = [(3, 1.3), (4, 1.3), (5, 2.6), (6, 2.6), (9, 1.3), (10, 0.5)];
        assert_eq!(key_bias(1.3), half::bf16::from_f32(0.6).to_f32());
        assert_eq!(bias_runs(&w), vec![(key_bias(1.3), vec![(3, 2), (9, 1)], 3), (key_bias(2.6), vec![(5, 2)], 2)]);
        assert_eq!(bias_values(&[(0, 0.5)]), Vec::<f32>::new());
        assert_eq!(token_weight_bytes(&w, true, 100), 0);
    }

    #[test]
    fn odd_sides_wrap_around() {
        let latent: Vec<f32> = (0..CH * 3 * 2).map(|i| i as f32).collect();
        let (out, h, w) = pad_circular(&latent, 3, 2);
        assert_eq!((h, w), (4, 2));
        assert_eq!(out[6..8], latent[0..2]);
    }
}
