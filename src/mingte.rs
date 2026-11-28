//! Ming-Image's text encoder: the Ling-mini 2.0 language model (20 layers, 19 of them mixtures of 256 experts, 8 a
//! token), then a Qwen2 connector over 256 learned query tokens the model reads after the prompt. int8 ConvRot weights,
//! float32 activations like ComfyUI's `full_precision_mm` path.
//!
//! The conditioning is two parts: the connector's output over the query tokens, and the prompt's own hidden states from
//! three depths, projected to the diffusion model's width ("direct" context).
//!
//! The query tokens are an image block to the language model: they take one text position, spread along the width axis
//! of its RoPE, and the image router picks their experts.
//!
//! The experts are 15 GB, streamed a bank at a time. The router's choices are read back once per layer, and each chosen
//! expert runs its rows straight from its int8 weights.

use crate::cuda::{memcpy_2d_d2d, DevBuf, Stream};
use crate::ffi::{k, null, off, s, DT_F32, P, PM, PRO_PLAIN, PRO_RMS, PRO_SWIGLU};
use crate::offload::{Layout, Plan, WeightSet};
use crate::st::{f32_bytes, Dt, SafeTensors};
use anyhow::{anyhow, ensure, Context, Result};
use std::path::Path;
use std::sync::Arc;

const D: usize = 2048;
const LAYERS: usize = 20;
const HQ: usize = 16;
const HK: usize = 4;
const HD: usize = 128;
const QKV: usize = (HQ + 2 * HK) * HD;
/// Pairs of a head that RoPE turns; the other half of the head keeps its values.
const PAIRS: usize = 32;
const THETA: f32 = 600_000.0;
/// The RoPE pairs that read the height (even) and width (odd) axes; the rest read the text position.
const SPATIAL_PAIRS: usize = 24;
const EPS: f32 = 1e-6;
/// Layer 0's MLP, and the shared expert's.
const FF: usize = 5120;
const SFF: usize = 512;
// the routed experts
const E: usize = 256;
const TOPK: usize = 8;
const GROUPS: usize = 8;
const TOP_GROUPS: usize = 4;
const EFF: usize = 512;
const ROUTED_SCALE: f32 = 2.5;
/// The hidden states entering these layers, and the final ones, are the direct context.
const TAPS: [usize; 2] = [5, 12];
const DIRECT_IN: usize = (TAPS.len() + 1) * D;
// the connector
const CD: usize = 1536;
const CFF: usize = 8960;
const CHQ: usize = 12;
const CHK: usize = 2;
const CQKV: usize = (CHQ + 2 * CHK) * HD;
const CTHETA: f32 = 1_000_000.0;

/// Learned query tokens, and the rows of the connector's conditioning.
pub const QUERIES: usize = 256;
/// Width of the connector's conditioning.
pub const CAP: usize = 2560;
/// Width of the direct context, the diffusion model's own.
pub const DIRECT: usize = 3840;
/// `<imagePatch>`, where the query tokens go.
const IMAGE_PATCH: u32 = 157157;
/// ComfyUI's pad token for this encoder, which SwarmUI drops from each prompt piece's tokens.
const PAD: u32 = 156892;
const HEAD: &str = "<role>SYSTEM</role>你是一个友好的AI助手。\n\ndetailed thinking off<|role_end|><role>HUMAN</role>";
const TAIL: &str = "<|role_end|><role>ASSISTANT</role><image><imagePatch></image>";

/// True if `has` finds the keys of a Ming-Image text encoder.
pub fn is_ming_te(has: impl Fn(&str) -> bool) -> bool {
    has("thinker.layers.1.mlp.image_gate.proj.weight")
}

/// True if the experts are int8 ConvRot, the only format this runs (`of` gives a tensor's dtype name).
pub fn is_int8(has: impl Fn(&str) -> bool) -> bool {
    has("thinker.layers.1.mlp.experts.gate_up_proj.weight_scale") && has("connector.layers.0.mlp.gate_proj.weight_scale")
}

extern "C" {
    fn gpu_ming_router(x: P, ldx: i64, w: P, bias: P, rows: i32, e: i32, k: i32, ng: i32, tg: i32, topk: i32, scale: f32, idx: PM, wts: PM, s: PM)
        -> i32;
    fn gpu_ming_experts(jobs: P, njobs: i32, rows: i32, xrow: P, orow: P, x: P, ldx: i64, out: PM, ldo: i64, n: i32, k: i32, s: PM) -> i32;
    fn gpu_nm_moe_combine(x: PM, ldx: i64, shared: P, y: P, wts: P, rows: i32, topk: i32, d: i32, s: PM) -> i32;
}

macro_rules! mk {
    ($f:ident ( $($a:expr),* $(,)? )) => {
        crate::ffi::ok(unsafe { $f($($a),*) }, stringify!($f))
    };
}

/// Bytes of `ExpertJob` in csrc/ming.cu: the pointers to one expert's weights and scales, and the first of its
/// assignments (i32 and padding).
const JOB: usize = 24;

/// The assignments of one layer's tokens to experts, in expert order.
struct Assignments {
    /// (expert, first assignment, count), at most [`MAX_ROWS`] each
    jobs: Vec<(usize, usize, usize)>,
    /// each assignment's slot, `token * TOPK + choice`
    slots: Vec<i32>,
}

/// Rows of one expert in one job.
const MAX_ROWS: usize = 8;

impl Assignments {
    /// From the router's choices, `[tokens][TOPK]`.
    fn new(idx: &[i32]) -> Result<Self> {
        let mut counts = [0usize; E];
        for &e in idx {
            ensure!((0..E as i32).contains(&e), "the router chose expert {e}");
            counts[e as usize] += 1;
        }
        let mut next = [0usize; E];
        let mut jobs = Vec::new();
        let mut at = 0;
        for (e, &n) in counts.iter().enumerate() {
            next[e] = at;
            jobs.extend((0..n).step_by(MAX_ROWS).map(|i| (e, at + i, MAX_ROWS.min(n - i))));
            at += n;
        }
        let mut slots = vec![0i32; idx.len()];
        for (slot, &e) in idx.iter().enumerate() {
            slots[next[e as usize]] = slot as i32;
            next[e as usize] += 1;
        }
        Ok(Assignments { jobs, slots })
    }
}

/// One prompt's conditioning.
pub struct Cond {
    /// f32 [QUERIES, CAP]
    pub cap: DevBuf,
    /// f32 [len, DIRECT]
    pub direct: DevBuf,
    /// Prompt tokens in `direct`, the template's included.
    pub len: usize,
}

pub struct TextEncoder {
    st: Arc<SafeTensors>,
    ws: WeightSet,
    tok: tokenizers::Tokenizer,
}

/// The units in the order a prompt reads them: layer 0, then each other layer and its two banks of expert weights, the
/// projections into and around the connector, its layers, and its output projection.
fn layouts(st: &SafeTensors) -> Result<Vec<Layout>> {
    let mut out = Vec::new();
    let quant = |l: &mut Layout, key: &str, names: &[String]| -> Result<()> {
        let of = |suffix: &str| names.iter().map(|n| format!("{n}.{suffix}")).collect::<Vec<_>>();
        l.raw(st, &format!("w{key}"), &of("weight"))?;
        l.raw(st, &format!("s{key}"), &of("weight_scale"))
    };
    for i in 0..LAYERS {
        let n = |x: &str| format!("thinker.layers.{i}.{x}");
        let mut l = Layout::new();
        quant(&mut l, "qkv", &[n("attention.query_key_value")])?;
        quant(&mut l, "o", &[n("attention.dense")])?;
        let mlp = if i == 0 { "mlp" } else { "mlp.shared_experts" };
        quant(&mut l, "gu", &[n(&format!("{mlp}.gate_proj")), n(&format!("{mlp}.up_proj"))])?;
        quant(&mut l, "d", &[n(&format!("{mlp}.down_proj"))])?;
        l.f32(st, "ln1", &n("input_layernorm.weight"), 0.0)?;
        l.f32(st, "ln2", &n("post_attention_layernorm.weight"), 0.0)?;
        l.f32(st, "qn", &n("attention.q_norm.weight"), 0.0)?;
        l.f32(st, "kn", &n("attention.k_norm.weight"), 0.0)?;
        if i > 0 {
            for (key, gate) in [("t", "gate"), ("i", "image_gate")] {
                l.f32(st, &format!("gw_{key}"), &n(&format!("mlp.{gate}.proj.weight")), 0.0)?;
                // float32 in ComfyUI too
                l.raw(st, &format!("gb_{key}"), &[n(&format!("mlp.{gate}.expert_bias"))])?;
            }
        }
        out.push(l);
        if i > 0 {
            for (bank, shape) in [("gate_up_proj", [E, 2 * EFF, D]), ("down_proj", [E, D, EFF])] {
                let name = n(&format!("mlp.experts.{bank}"));
                let info = st.info(&format!("{name}.weight"))?;
                ensure!(info.dtype == Dt::I8 && info.shape == shape, "{name}: {:?} {:?}, expected int8 {shape:?}", info.dtype, info.shape);
                let mut l = Layout::new();
                quant(&mut l, "e", &[name])?;
                out.push(l);
            }
        }
    }
    let mut l = Layout::new();
    for (key, name) in [("norm", "thinker.norm.weight"), ("in_w", "proj_in.weight"), ("in_b", "proj_in.bias"), ("dn", "proj_directvlm.0.weight"),
        ("d_w", "proj_directvlm.1.weight"), ("d_b", "proj_directvlm.1.bias")]
    {
        l.f32(st, key, name, 0.0)?;
    }
    out.push(l);
    for i in 0.. {
        let n = |x: &str| format!("connector.layers.{i}.{x}");
        if !st.has(&n("self_attn.q_proj.weight")) {
            break;
        }
        let mut l = Layout::new();
        quant(&mut l, "qkv", &[n("self_attn.q_proj"), n("self_attn.k_proj"), n("self_attn.v_proj")])?;
        quant(&mut l, "o", &[n("self_attn.o_proj")])?;
        quant(&mut l, "gu", &[n("mlp.gate_proj"), n("mlp.up_proj")])?;
        quant(&mut l, "d", &[n("mlp.down_proj")])?;
        let mut bias = Vec::with_capacity(CQKV);
        for p in ["q", "k", "v"] {
            bias.extend(st.f32_vec(&n(&format!("self_attn.{p}_proj.bias")), true)?);
        }
        l.bytes("bqkv", f32_bytes(&bias));
        l.f32(st, "ln1", &n("input_layernorm.weight"), 0.0)?;
        l.f32(st, "ln2", &n("post_attention_layernorm.weight"), 0.0)?;
        out.push(l);
    }
    let mut l = Layout::new();
    for (key, name) in [("norm", "connector.norm.weight"), ("out_w", "proj_out.weight"), ("out_b", "proj_out.bias")] {
        l.f32(st, key, name, 0.0)?;
    }
    out.push(l);
    Ok(out)
}

/// RoPE table [p + QUERIES][PAIRS][(cos, sin)]: `p` text tokens, then the query tokens as a 1 x QUERIES grid at one text
/// position, centered on it along the width.
fn thinker_rope(p: usize) -> Vec<f32> {
    let inv: Vec<f32> = (0..PAIRS).map(|j| 1.0 / THETA.powf((2 * j) as f32 / (2 * PAIRS) as f32)).collect();
    let mut t = Vec::with_capacity((p + QUERIES) * PAIRS * 2);
    for i in 0..p + QUERIES {
        let (at, w) = if i < p { (i as f32, i as f32) } else { (p as f32, p as f32 + (i - p) as f32 - ((QUERIES - 1) / 2) as f32) };
        for (j, f) in inv.iter().enumerate() {
            let a = f * if j < SPATIAL_PAIRS && j % 2 == 1 { w } else { at };
            t.push(a.cos());
            t.push(a.sin());
        }
    }
    t
}

/// RoPE table [QUERIES][HD / 2][(cos, sin)] of the connector.
fn connector_rope() -> Vec<f32> {
    let inv: Vec<f32> = (0..HD / 2).map(|j| 1.0 / CTHETA.powf((2 * j) as f32 / HD as f32)).collect();
    (0..QUERIES).flat_map(|i| inv.iter().flat_map(move |f| [(f * i as f32).cos(), (f * i as f32).sin()]).collect::<Vec<_>>()).collect()
}

impl TextEncoder {
    /// Takes no VRAM until it encodes, then streams.
    pub fn load(path: &Path, threads: usize) -> Result<Self> {
        let st = Arc::new(SafeTensors::open(path)?);
        ensure!(is_ming_te(|k| st.has(k)), "{} is not a Ming-Image text encoder", path.display());
        if !is_int8(|k| st.has(k)) {
            return Err(crate::lora::Unsupported(format!("{}: only Ming-Image's int8 ConvRot text encoder", path.display())).into());
        }
        ensure!(st.info("query_tokens")?.shape == [QUERIES, D], "query_tokens: {:?}", st.info("query_tokens")?.shape);
        let tok = tokenizers::Tokenizer::from_bytes(st.bytes("tokenizer_json")?).map_err(|e| anyhow!("the file's tokenizer: {e}"))?;
        let ws = WeightSet::lazy("text encoder", st.clone(), layouts(&st)?, Plan { resident: 0, slots: 0 }, threads)?;
        ws.once_per_prompt();
        Ok(TextEncoder { st, ws, tok })
    }

    fn ids(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self.tok.encode(text, false).map_err(|e| anyhow!("Ming-Image tokenizer: {e}"))?.get_ids().to_vec())
    }

    /// The tokens of a prompt of pieces, each tokenized apart and put inside the template, as SwarmTextEncodeAdvanced
    /// does it; one piece is ComfyUI's own CLIPTextEncode.
    pub fn tokens(&self, pieces: &[&str]) -> Result<Vec<u32>> {
        let mut ids = self.ids(HEAD)?;
        for text in pieces {
            crate::te::check_embedding(text)?;
            let piece = self.ids(&crate::te::unescape(text))?;
            if piece.contains(&IMAGE_PATCH) {
                return Err(crate::lora::Unsupported("<imagePatch> in a Ming-Image prompt".into()).into());
            }
            ids.extend(piece.into_iter().filter(|&t| t != PAD));
        }
        ids.extend(self.ids(TAIL)?);
        Ok(ids)
    }

    /// The conditioning of `ids` (from [`Self::tokens`]). `probe` sees f32 buffers by name.
    pub fn encode(&mut self, ids: &[u32], st: &Stream, mut probe: Option<&mut dyn FnMut(&str, &DevBuf, usize)>) -> Result<Cond> {
        let p = ids.iter().position(|&t| t == IMAGE_PATCH).context("a prompt without its query tokens")?;
        ensure!(p >= 2, "a prompt shorter than its template");
        // nothing after the query tokens reaches them: the language model is causal
        let l = p + QUERIES;
        let row = D * 4;
        let mut host = Vec::with_capacity(l * D);
        let (embed, query) = (self.st.bytes("thinker.embed_tokens.weight")?, self.st.bytes("query_tokens")?);
        let widen = |b: &[u8], out: &mut Vec<f32>| out.extend(b.chunks_exact(2).map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32()));
        for &t in &ids[..p] {
            let at = t as usize * D * 2;
            widen(embed.get(at..at + D * 2).with_context(|| format!("token {t} past the embedding table"))?, &mut host);
        }
        widen(query, &mut host);
        let x = DevBuf::alloc_async(l * row, st)?;
        x.upload(0, &f32_bytes(&host), st)?;
        let rope = DevBuf::alloc_async(l * PAIRS * 2 * 4, st)?;
        rope.upload(0, &f32_bytes(&thinker_rope(p)), st)?;

        self.ws.replan(Plan { resident: 0, slots: 2 })?;
        let slots = l * TOPK;
        let xr = DevBuf::alloc_async((l * FF.max(D)).max(QUERIES * CFF) * 4, st)?;
        // the largest dequantized weight, the connector's gate and up
        let wf = DevBuf::alloc_async(2 * CFF * CD * 4, st)?;
        let qkv = DevBuf::alloc_async(l * QKV * 4, st)?;
        let attn = DevBuf::alloc_async(l * HQ * HD * 4, st)?;
        let gu = DevBuf::alloc_async((l * 2 * FF).max(slots * 2 * EFF).max(QUERIES * 2 * CFF) * 4, st)?;
        let h = DevBuf::alloc_async(l * row, st)?;
        let shared = DevBuf::alloc_async(l * row, st)?;
        let ea = DevBuf::alloc_async(slots * EFF * 4, st)?;
        let y = DevBuf::alloc_async(slots * row, st)?;
        let idx = DevBuf::alloc_async(slots * 4, st)?;
        let wts = DevBuf::alloc_async(slots * 4, st)?;
        let taps = DevBuf::alloc_async(l * DIRECT_IN * 4, st)?;
        let (m, di, xp) = (l as i32, D as i64, x.ptr());
        let prof = std::cell::RefCell::new(crate::prof::Prof::new());
        let mark = |stage: &'static str| prof.borrow_mut().mark(stage, st);
        mark("setup")?;

        // out[rows, n] (+)= a[rows, kk] @ dequant(w[n, kk])^T
        #[allow(clippy::too_many_arguments)]
        let lin = |a: PM, wq: PM, sc: PM, bias: P, n: usize, kk: usize, rows: usize, out: PM, beta: f32| -> Result<()> {
            k!(gpu_dequant_i8(wq, sc, wf.ptr(), n as i64, kk as i64, s(st)))?;
            k!(gpu_gemm(a, kk as i64, wf.ptr(), kk as i64, out, n as i64, bias, rows as i64, n as i64, kk as i64, 1, DT_F32, DT_F32, 1.0, beta, s(st)))
        };
        let rotate = |pro: i32, a: PM, stride: usize, up: usize, norm: P, rows: usize, kk: usize, out: PM| -> Result<()> {
            k!(gpu_rotate_rows_f32(pro, a, stride as i64, up as i64, norm, EPS, out, rows as i32, kk as i32, s(st)))
        };

        let mut unit = 0;
        for i in 0..LAYERS {
            if let Some(t) = TAPS.iter().position(|&t| t == i) {
                memcpy_2d_d2d(off(taps.ptr(), t * row), DIRECT_IN * 4, xp, row, row, l, st)?;
            }
            let base = self.ws.acquire(unit, st)?;
            let lay = &self.ws.layouts[unit];
            let w = |key: &str| off(base, lay.off(key));
            mark("stream")?;
            rotate(PRO_RMS, xp, D, 0, w("ln1"), l, D, xr.ptr())?;
            lin(xr.ptr(), w("wqkv"), w("sqkv"), null(), QKV, D, l, qkv.ptr(), 0.0)?;
            let kp = off(qkv.ptr(), HQ * HD * 4);
            for (buf, norm, heads) in [(qkv.ptr(), w("qn"), HQ), (kp, w("kn"), HK)] {
                k!(gpu_partial_rope(buf, QKV as i64, norm, EPS, rope.ptr(), m, heads as i32, HD as i32, PAIRS as i32, s(st)))?;
            }
            k!(gpu_attn_small(DT_F32, qkv.ptr(), QKV as i64, kp, off(qkv.ptr(), (HQ + HK) * HD * 4), QKV as i64, HQ as i32, HK as i32, HD as i32, m, m,
                attn.ptr(), (HQ * HD) as i64, 1.0 / (HD as f32).sqrt(), 1, s(st)))?;
            rotate(PRO_PLAIN, attn.ptr(), HQ * HD, 0, null(), l, HQ * HD, xr.ptr())?;
            lin(xr.ptr(), w("wo"), w("so"), null(), D, HQ * HD, l, xp, 1.0)?;
            mark("attention")?;
            let moe = i > 0;
            let ff = if moe { SFF } else { FF };
            if moe {
                k!(gpu_prologue_rows(DT_F32, PRO_RMS, xp, di, null(), 0, 0, w("ln2"), EPS, null(), null(), h.ptr(), di, m, D as i32, s(st)))?;
                // the text's router, then the image router on the query tokens
                for (key, at, rows) in [("t", 0, p), ("i", p, QUERIES)] {
                    mk!(gpu_ming_router(off(h.ptr(), at * row), di, w(&format!("gw_{key}")), w(&format!("gb_{key}")), rows as i32, E as i32, D as i32,
                        GROUPS as i32, TOP_GROUPS as i32, TOPK as i32, ROUTED_SCALE, off(idx.ptr(), at * TOPK * 4), off(wts.ptr(), at * TOPK * 4),
                        s(st)))?;
                }
            }
            // layer 0's MLP, or the shared expert
            rotate(PRO_RMS, xp, D, 0, w("ln2"), l, D, xr.ptr())?;
            lin(xr.ptr(), w("wgu"), w("sgu"), null(), 2 * ff, D, l, gu.ptr(), 0.0)?;
            // attn holds nothing now, and is as wide as either MLP's rotated activations need
            let act = if moe { attn.ptr() } else { xr.ptr() };
            rotate(PRO_SWIGLU, gu.ptr(), 2 * ff, ff, null(), l, ff, act)?;
            let (dst, beta) = if moe { (shared.ptr(), 0.0) } else { (xp, 1.0) };
            lin(act, w("wd"), w("sd"), null(), D, ff, l, dst, beta)?;
            self.ws.release(unit, st)?;
            unit += 1;
            mark("mlp")?;
            if moe {
                let mut bytes = vec![0u8; slots * 4];
                idx.download(0, &mut bytes, st)?;
                let chosen: Vec<i32> = bytes.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                let asg = Assignments::new(&chosen)?;
                // `slots` as they are, and as the token each belongs to
                let rows = DevBuf::alloc_async(2 * slots * 4, st)?;
                let both: Vec<u8> = asg.slots.iter().copied().chain(asg.slots.iter().map(|v| v / TOPK as i32)).flat_map(i32::to_le_bytes).collect();
                rows.upload(0, &both, st)?;
                let (slot_rows, token_rows) = (rows.ptr(), off(rows.ptr(), slots * 4));
                mark("route")?;
                for (xrow, a, lda, out, n, kk) in [(token_rows, xr.ptr(), D, gu.ptr(), 2 * EFF, D), (slot_rows, ea.ptr(), EFF, y.ptr(), D, EFF)] {
                    let base = self.ws.acquire(unit, st)?;
                    let lay = &self.ws.layouts[unit];
                    let (we, se) = (off(base, lay.off("we")), off(base, lay.off("se")));
                    mark("stream")?;
                    for count in 1..=MAX_ROWS {
                        let jobs: Vec<u8> = asg.jobs.iter().filter(|j| j.2 == count).flat_map(|&(e, first, _)| {
                            [off(we, e * n * kk) as usize, off(se, e * n * 4) as usize, first].map(usize::to_le_bytes).concat()
                        }).collect();
                        if jobs.is_empty() {
                            continue;
                        }
                        let d = DevBuf::alloc_async(jobs.len(), st)?;
                        d.upload(0, &jobs, st)?;
                        mk!(gpu_ming_experts(d.ptr(), (jobs.len() / JOB) as i32, count as i32, xrow, slot_rows, a, lda as i64, out, n as i64, n as i32, kk as i32,
                            s(st)))?;
                    }
                    self.ws.release(unit, st)?;
                    unit += 1;
                    if kk == D {
                        rotate(PRO_SWIGLU, gu.ptr(), 2 * EFF, EFF, null(), slots, EFF, ea.ptr())?;
                    }
                    mark("experts")?;
                }
                mk!(gpu_nm_moe_combine(xp, di, shared.ptr(), y.ptr(), wts.ptr(), m, TOPK as i32, D as i32, s(st)))?;
            }
            if let Some(f) = probe.as_mut() {
                f(&format!("layer{i}"), &x, l * row);
            }
        }
        drop((ea, y, h, shared));

        let base = self.ws.acquire(unit, st)?;
        let lay = &self.ws.layouts[unit];
        let w = |key: &str| off(base, lay.off(key));
        let last = off(taps.ptr(), TAPS.len() * row);
        k!(gpu_prologue_rows(DT_F32, PRO_RMS, xp, di, null(), 0, 0, w("norm"), EPS, null(), null(), last, DIRECT_IN as i64, m, D as i32, s(st)))?;
        // the prompt's rows, without `<image>`
        let len = p - 1;
        let n = DevBuf::alloc_async(len * DIRECT_IN * 4, st)?;
        k!(gpu_prologue_rows(DT_F32, PRO_RMS, taps.ptr(), DIRECT_IN as i64, null(), 0, 0, w("dn"), 1e-5, null(), null(), n.ptr(), DIRECT_IN as i64,
            len as i32, DIRECT_IN as i32, s(st)))?;
        let direct = DevBuf::alloc(len * DIRECT * 4)?;
        k!(gpu_gemm(n.ptr(), DIRECT_IN as i64, w("d_w"), DIRECT_IN as i64, direct.ptr(), DIRECT as i64, w("d_b"), len as i64, DIRECT as i64,
            DIRECT_IN as i64, 1, DT_F32, DT_F32, 1.0, 0.0, s(st)))?;
        let c = DevBuf::alloc_async(QUERIES * CD * 4, st)?;
        k!(gpu_gemm(off(last, p * DIRECT_IN * 4), DIRECT_IN as i64, w("in_w"), di, c.ptr(), CD as i64, w("in_b"), QUERIES as i64, CD as i64, di, 1, DT_F32,
            DT_F32, 1.0, 0.0, s(st)))?;
        self.ws.release(unit, st)?;
        unit += 1;
        mark("direct")?;

        let crope = DevBuf::alloc_async(QUERIES * HD * 4, st)?;
        crope.upload(0, &f32_bytes(&connector_rope()), st)?;
        let (q, cp) = (QUERIES as i32, c.ptr());
        while unit + 1 < self.ws.len() {
            let base = self.ws.acquire(unit, st)?;
            let lay = &self.ws.layouts[unit];
            let w = |key: &str| off(base, lay.off(key));
            rotate(PRO_RMS, cp, CD, 0, w("ln1"), QUERIES, CD, xr.ptr())?;
            lin(xr.ptr(), w("wqkv"), w("sqkv"), w("bqkv"), CQKV, CD, QUERIES, qkv.ptr(), 0.0)?;
            let kp = off(qkv.ptr(), CHQ * HD * 4);
            for (buf, heads) in [(qkv.ptr(), CHQ), (kp, CHK)] {
                k!(gpu_rope_rows(buf, CQKV as i64, crope.ptr(), q, heads as i32, HD as i32, s(st)))?;
            }
            k!(gpu_attn_small(DT_F32, qkv.ptr(), CQKV as i64, kp, off(qkv.ptr(), (CHQ + CHK) * HD * 4), CQKV as i64, CHQ as i32, CHK as i32, HD as i32, q,
                q, attn.ptr(), CD as i64, 1.0 / (HD as f32).sqrt(), 0, s(st)))?;
            rotate(PRO_PLAIN, attn.ptr(), CD, 0, null(), QUERIES, CD, xr.ptr())?;
            lin(xr.ptr(), w("wo"), w("so"), null(), CD, CD, QUERIES, cp, 1.0)?;
            rotate(PRO_RMS, cp, CD, 0, w("ln2"), QUERIES, CD, xr.ptr())?;
            lin(xr.ptr(), w("wgu"), w("sgu"), null(), 2 * CFF, CD, QUERIES, gu.ptr(), 0.0)?;
            rotate(PRO_SWIGLU, gu.ptr(), 2 * CFF, CFF, null(), QUERIES, CFF, xr.ptr())?;
            lin(xr.ptr(), w("wd"), w("sd"), null(), CD, CFF, QUERIES, cp, 1.0)?;
            self.ws.release(unit, st)?;
            unit += 1;
        }
        let base = self.ws.acquire(unit, st)?;
        let lay = &self.ws.layouts[unit];
        let w = |key: &str| off(base, lay.off(key));
        let cap = DevBuf::alloc(QUERIES * CAP * 4)?;
        k!(gpu_prologue_rows(DT_F32, PRO_RMS, cp, CD as i64, null(), 0, 0, w("norm"), EPS, null(), null(), xr.ptr(), CD as i64, q, CD as i32, s(st)))?;
        k!(gpu_gemm(xr.ptr(), CD as i64, w("out_w"), CD as i64, cap.ptr(), CAP as i64, w("out_b"), QUERIES as i64, CAP as i64, CD as i64, 1, DT_F32, DT_F32,
            1.0, 0.0, s(st)))?;
        self.ws.release(unit, st)?;
        mark("connector")?;
        st.sync()?;
        prof.borrow_mut().report("Ming-Image text encoder", st)?;
        self.ws.replan(Plan { resident: 0, slots: 0 })?;
        Ok(Cond { cap, direct, len })
    }
}

/// Multiply the connector rows of `cond` by `scale`: ComfyUI's `ConditioningMultiply` and `ConditioningZeroOut` leave
/// the direct context as it is.
pub fn scale_cap(cond: &Cond, scale: f32, st: &Stream) -> Result<()> {
    if scale == 1.0 {
        return Ok(());
    }
    let (p, c) = ([cond.cap.ptr() as P], [scale]);
    k!(gpu_lincomb(cond.cap.ptr(), (QUERIES * CAP) as i64, 1, p.as_ptr(), c.as_ptr(), s(st)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assignments_keep_every_slot_with_its_expert() {
        // 3 tokens; expert 7 takes more than a job's rows
        let mut idx: Vec<i32> = (0..3 * TOPK as i32).map(|i| if i % 2 == 0 { 7 } else { 200 - i }).collect();
        idx[3] = 0;
        let a = Assignments::new(&idx).unwrap();
        let mut seen = vec![false; idx.len()];
        for &(e, first, n) in &a.jobs {
            assert!(n >= 1 && n <= MAX_ROWS);
            for &slot in &a.slots[first..first + n] {
                assert_eq!(idx[slot as usize], e as i32);
                assert!(!std::mem::replace(&mut seen[slot as usize], true));
            }
        }
        assert!(seen.iter().all(|s| *s));
        assert_eq!(a.jobs.iter().filter(|j| j.0 == 7).map(|j| j.2).collect::<Vec<_>>(), [8, 4]);
        assert!(Assignments::new(&[256]).is_err());
    }

    #[test]
    fn query_tokens_share_one_text_position() {
        let t = thinker_rope(10);
        let row = |i: usize| &t[i * PAIRS * 2..(i + 1) * PAIRS * 2];
        // pair 0 reads the height, pair 1 the width, pair 24 the text position
        let inv = |j: usize| 1.0f32 / THETA.powf((2 * j) as f32 / 64.0);
        assert_eq!(row(3)[0], 3f32.cos());
        assert_eq!(row(10)[0], 10f32.cos());
        assert_eq!(row(265)[0], 10f32.cos());
        assert_eq!(row(10)[2], (inv(1) * (10.0 - 127.0)).cos());
        assert_eq!(row(265)[2], (inv(1) * (10.0 + 128.0)).cos());
        assert_eq!(row(265)[48], (inv(24) * 10.0).cos());
    }
}
