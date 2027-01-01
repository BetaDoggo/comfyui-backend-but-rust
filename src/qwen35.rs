//! MOSS Image text encoder: Qwen3.5 9B language model (int8 ConvRot weights, fp32 activations like
//! ComfyUI's full_precision_mm path). Three of every four layers are GatedDeltaNet linear attention
//! instead of self attention. Conditioning is the final-norm output of the last layer.

use crate::cuda::{memcpy_2d_d2d, DevBuf, Stream};
use crate::ffi::{k, null, off, s, DT_F32, PM, PRO_GATE, PRO_PLAIN, PRO_RMS, PRO_SWIGLU};
use crate::offload::{plan, Layout, WeightSet};
use crate::st::SafeTensors;
use anyhow::Result;
use half::bf16;
use std::path::Path;

pub const D: usize = 4096;
pub(crate) const FF: usize = 12288;
pub(crate) const LAYERS: usize = 32;
pub(crate) const EPS: f32 = 1e-6;
// linear attention
pub(crate) const HV: usize = 32;
const HK: usize = 16;
pub(crate) const DV: usize = 128;
pub(crate) const CONV: usize = 2 * HK * DV + HV * DV; // q | k | v = 8192
pub(crate) const VAL: usize = HV * DV;
// self attention
pub(crate) const HA: usize = 16;
pub(crate) const HKV: usize = 4;
pub(crate) const HD: usize = 256;
pub(crate) const ROPE_PAIRS: usize = 32;
const THETA: f32 = 10_000_000.0;
pub(crate) const PRE: &str = "model.language_model.";

pub use crate::tokenizer::MOSS_TEMPLATE as TEMPLATE;

pub struct TextEncoder {
    pub(crate) st: SafeTensors,
    pub(crate) ws: WeightSet,
    /// final RMSNorm, f32
    pub(crate) norm: DevBuf,
    lora: crate::lora::State,
    /// The output head, which only generating text uses, read by its first request.
    pub(crate) head: Option<crate::cuda::PinnedBuf>,
}

/// What a token leaves for the next ones in a layer, f32.
pub(crate) enum Memory {
    /// Attention's keys and values, [tokens, HKV * HD] each.
    Attention { keys: DevBuf, values: DevBuf },
    /// The convolution's last three inputs [3, CONV], and the delta rule's state [HV, DV, DV].
    Linear { hist: DevBuf, state: DevBuf },
}

/// What [`TextEncoder::layers`] goes on from, and leaves: none for encoding.
pub(crate) struct Past<'a> {
    pub memory: &'a [Memory],
    /// Tokens already in it: 0 for a prompt, and then one token at a time.
    pub pos: usize,
}

/// RMSNorm weight + 1 as f32, rounded the way ComfyUI's bf16 parameter is.
fn plus_one(st: &SafeTensors, name: &str) -> Result<Vec<f32>> {
    Ok(st.f32_vec(name, true)?.into_iter().map(|x| bf16::from_f32(x + 1.0).to_f32()).collect())
}

pub(crate) fn is_linear(i: usize) -> bool {
    (i + 1) % 4 != 0
}

/// An encoder file with its layers' projections, embedding and output head in int8 ConvRot, whatever the file has them in.
pub fn open(path: &Path, s0: &Stream) -> Result<SafeTensors> {
    let mut st = SafeTensors::open(path)?;
    let mut names = crate::formats::layers(&st, &format!("{PRE}layers."), &["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "linear_attn.in_proj_qkv",
        "linear_attn.in_proj_z", "linear_attn.out_proj", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"]);
    names.push(format!("{PRE}embed_tokens"));
    if st.has("lm_head.weight") {
        names.push("lm_head".into());
    }
    crate::formats::at(path, (|| {
        crate::formats::to_int8(&mut st, "text encoder", &names, s0)?;
        // its vision tower isn't read
        crate::formats::rest_to_bf16(&mut st, "text encoder", |k| k.starts_with(PRE), &names, s0)
    })())?;
    Ok(st)
}

/// Bytes of the weights, for deciding how much of the encoder can stay in VRAM.
pub fn weight_bytes(st: &SafeTensors) -> Result<usize> {
    Ok(layer_layouts(st)?.iter().map(|l| l.size).sum())
}

fn layer_layouts(st: &SafeTensors) -> Result<Vec<Layout>> {
    let mut layouts = Vec::new();
    for i in 0..LAYERS {
        let n = |x: &str| format!("{PRE}layers.{i}.{x}");
        let mut l = Layout::new();
        let raw = |l: &mut Layout, w: &str, sc: &str, names: &[&str]| -> Result<()> {
            l.raw(st, w, &names.iter().map(|x| n(&format!("{x}.weight"))).collect::<Vec<_>>())?;
            l.raw(st, sc, &names.iter().map(|x| n(&format!("{x}.weight_scale"))).collect::<Vec<_>>())
        };
        raw(&mut l, "wgu", "sgu", &["mlp.gate_proj", "mlp.up_proj"])?;
        raw(&mut l, "wd", "sd", &["mlp.down_proj"])?;
        l.bytes("ln1", crate::st::f32_bytes(&plus_one(st, &n("input_layernorm.weight"))?));
        l.bytes("ln2", crate::st::f32_bytes(&plus_one(st, &n("post_attention_layernorm.weight"))?));
        if is_linear(i) {
            raw(&mut l, "wqkv", "sqkv", &["linear_attn.in_proj_qkv"])?;
            raw(&mut l, "wz", "sz", &["linear_attn.in_proj_z"])?;
            raw(&mut l, "wo", "so", &["linear_attn.out_proj"])?;
            l.bf16(st, "wa", &[n("linear_attn.in_proj_a.weight")])?;
            l.bf16(st, "wb", &[n("linear_attn.in_proj_b.weight")])?;
            l.bf16(st, "conv", &[n("linear_attn.conv1d.weight")])?;
            l.f32(st, "dt", &n("linear_attn.dt_bias"), 0.0)?;
            l.f32(st, "alog", &n("linear_attn.A_log"), 0.0)?;
            l.f32(st, "dn", &n("linear_attn.norm.weight"), 0.0)?;
        } else {
            raw(&mut l, "wq", "sq", &["self_attn.q_proj"])?;
            raw(&mut l, "wkv", "skv", &["self_attn.k_proj", "self_attn.v_proj"])?;
            raw(&mut l, "wo", "so", &["self_attn.o_proj"])?;
            l.bytes("qn", crate::st::f32_bytes(&plus_one(st, &n("self_attn.q_norm.weight"))?));
            l.bytes("kn", crate::st::f32_bytes(&plus_one(st, &n("self_attn.k_norm.weight"))?));
        }
        layouts.push(l);
    }
    Ok(layouts)
}

impl TextEncoder {
    /// Load the encoder from its file, as [`open`] reads it.
    pub fn load(st: SafeTensors, vram_budget: usize, threads: usize, s0: &Stream) -> Result<Self> {
        let layouts = layer_layouts(&st)?;
        let p = plan(&layouts, vram_budget, 2);
        let ws = WeightSet::load("text encoder", &st, layouts, p, threads)?;
        ws.once_per_prompt();
        let v = plus_one(&st, &format!("{PRE}norm.weight"))?;
        let norm = DevBuf::alloc(v.len() * 4)?;
        norm.upload(0, &crate::st::f32_bytes(&v), s0)?;
        s0.sync()?;
        Ok(TextEncoder { st, ws, norm, lora: Default::default(), head: None })
    }

    /// Bake `loras` into the encoder. Returns true if any weight changed.
    pub fn apply_loras(&mut self, loras: &[crate::lora::Lora], s0: &Stream) -> Result<bool> {
        crate::lora::apply(crate::lora::Arch::TextEncoder { comfy: "qwen35_9b", vision: false }, &self.st, PRE, vec![crate::offload::Store::Set(&mut self.ws)], &mut self.lora, loras, s0)
    }

    /// ids -> hidden states f32 [len, 4096].
    pub fn encode(&mut self, ids: &[u32], st: &Stream, probe: Option<&mut dyn FnMut(&str, &DevBuf, usize)>) -> Result<DevBuf> {
        let l = ids.len();
        let x = self.embed(ids, st)?;
        let rope = rope_rows(0, l, st)?;
        self.layers(&x, l, rope.ptr(), None, st, probe)?;
        let out = DevBuf::alloc_async(l * D * 4, st)?;
        k!(gpu_prologue_rows(DT_F32, PRO_RMS, x.ptr(), D as i64, null(), 0, 0, self.norm.ptr(), EPS, null(), null(), out.ptr(), D as i64, l as i32,
            D as i32, s(st)))?;
        Ok(out)
    }

    /// The embeddings of `ids`, f32 [len, 4096].
    pub(crate) fn embed(&self, ids: &[u32], st: &Stream) -> Result<DevBuf> {
        let l = ids.len();
        let emb = self.st.bytes(&format!("{PRE}embed_tokens.weight"))?;
        let emb_s = self.st.bytes(&format!("{PRE}embed_tokens.weight_scale"))?;
        let mut q = Vec::with_capacity(l * D);
        let mut sc = Vec::with_capacity(l * 4);
        for &t in ids {
            let t = t as usize;
            q.extend_from_slice(&emb[t * D..(t + 1) * D]);
            sc.extend_from_slice(&emb_s[t * 4..t * 4 + 4]);
        }
        let q_d = DevBuf::alloc_async(q.len(), st)?;
        q_d.upload(0, &q, st)?;
        let s_d = DevBuf::alloc_async(sc.len(), st)?;
        s_d.upload(0, &sc, st)?;
        let x = DevBuf::alloc_async(l * D * 4, st)?;
        k!(gpu_embed_dequant(q_d.ptr(), s_d.ptr(), x.ptr(), l as i32, D as i32, 1, s(st)))?;

        Ok(x)
    }

    /// The layers over the `l` rows at `x`, in place, with their rows of the RoPE table at `rope`.
    pub(crate) fn layers(&mut self, x: &DevBuf, l: usize, rope: PM, past: Option<Past>, st: &Stream,
        mut probe: Option<&mut dyn FnMut(&str, &DevBuf, usize)>) -> Result<()> {
        // a token after a prompt
        let row = past.as_ref().is_some_and(|p| p.pos > 0);
        anyhow::ensure!(!row || l == 1, "{l} rows after a prompt");
        let n = DevBuf::alloc_async(l * D * 4, st)?;
        let xr = DevBuf::alloc_async(l * FF * 4, st)?;
        // Turing expands gate/up in two 192 MiB halves when cuBLASLt supports it.
        // Its scratch follows the chosen plan. A single decoding row only needs GEMV.
        let wf = if row || crate::cuda::device_cc()? == 75 {
            None
        } else {
            Some(DevBuf::alloc_async(2 * FF * D * 4, st)?)
        };
        // Both attention variants finish before gate/up overwrites this storage.
        const _: () = assert!(2 * CONV + 2 * VAL <= 2 * FF && 2 * HA * HD <= CONV && HA * HD <= VAL);
        let gu = DevBuf::alloc_async(l * 2 * FF * 4, st)?;
        let proj = gu.ptr();
        let mix = gu.at(l * CONV * 4);
        let z = gu.at(l * 2 * CONV * 4);
        let delta = gu.at(l * (2 * CONV + VAL) * 4);
        let a = DevBuf::alloc_async(l * HV * 4, st)?;
        let b = DevBuf::alloc_async(l * HV * 4, st)?;
        let kv = DevBuf::alloc_async(l * 2 * HKV * HD * 4, st)?;
        let aw = DevBuf::alloc_async(HV * D * 4, st)?;
        let (m, xp, d) = (l as i32, x.ptr(), D as i64);
        let attn_row = HA * HD;

        for i in 0..LAYERS {
            if crate::comfy_memory::enabled() || i == 0 {
                crate::pipeline::feedback::update("encode_prompt", i, LAYERS)?;
            }
            let base = self.ws.acquire(i, st)?;
            let lay = &self.ws.layouts[i];
            let w = |key: &str| off(base, lay.off(key));
            // x @ ((q*s) H)^T == (x H) @ (q*s)^T, so the activation is rotated instead of the weight
            let lin = |a: PM, wq: &str, sq: &str, rows: usize, kk: usize, out: PM, beta: f32| -> Result<()> {
                if row {
                    return k!(gpu_tg_gemv_i8(w(wq), w(sq), a, out, rows as i32, kk as i32, (beta != 0.0) as i32, s(st)));
                }
                let Some(wf) = &wf else {
                    return k!(gpu_dequant_gemm(a, w(wq), w(sq), out, l as i64, rows as i64, kk as i64, beta, s(st)));
                };
                k!(gpu_dequant_i8(w(wq), w(sq), wf.ptr(), rows as i64, kk as i64, s(st)))?;
                k!(gpu_gemm(a, kk as i64, wf.ptr(), kk as i64, out, rows as i64, null(), l as i64, rows as i64, kk as i64, 1, DT_F32, DT_F32,
                    1.0, beta, s(st)))
            };
            let rotate = |a: PM, stride: usize, kk: usize| -> Result<()> {
                k!(gpu_rotate_rows_f32(PRO_PLAIN, a, stride as i64, 0, null(), 0.0, xr.ptr(), m, kk as i32, s(st)))
            };
            k!(gpu_prologue_rows(DT_F32, PRO_RMS, xp, d, null(), 0, 0, w("ln1"), EPS, null(), null(), n.ptr(), d, m, D as i32, s(st)))?;
            if i == 0 {
                if let Some(p) = probe.as_mut() {
                    p("te_norm0", &n, l * D * 4);
                }
            }
            rotate(n.ptr(), D, D)?;
            if is_linear(i) {
                lin(xr.ptr(), "wqkv", "sqkv", CONV, D, proj, 0.0)?;
                lin(xr.ptr(), "wz", "sz", VAL, D, z, 0.0)?;
                for (key, out) in [("wa", &a), ("wb", &b)] {
                    k!(gpu_bf16_to_f32(w(key), aw.ptr(), (HV * D) as i64, s(st)))?;
                    k!(gpu_gemm(n.ptr(), d, aw.ptr(), d, out.ptr(), HV as i64, null(), l as i64, HV as i64, d, 1, DT_F32, DT_F32, 1.0, 0.0,
                        s(st)))?;
                }
                let kept = match past.as_ref().map(|p| &p.memory[i]) {
                    Some(Memory::Linear { hist, state }) => Some((hist, state)),
                    Some(_) => anyhow::bail!("layer {i} isn't attention"),
                    None => None,
                };
                match kept {
                    Some((hist, _)) if row => k!(gpu_delta_conv_step(proj, hist.ptr(), w("conv"), mix, CONV as i32, s(st)))?,
                    _ => k!(gpu_delta_conv(proj, w("conv"), mix, m, CONV as i32, s(st)))?,
                }
                if let Some((hist, _)) = kept.filter(|_| !row) {
                    let rows = l.min(3);
                    k!(gpu_zero_f32(hist.ptr(), (3 * CONV) as i64, s(st)))?;
                    crate::cuda::memcpy_d2d(hist.at((3 - rows) * CONV * 4), off(proj, (l - rows) * CONV * 4), rows * CONV * 4, st)?;
                }
                k!(gpu_delta_rule(mix, a.ptr(), b.ptr(), w("dt"), w("alog"), delta, m, HV as i32, HK as i32, DV as i32,
                    kept.map_or(std::ptr::null_mut(), |(_, state)| state.ptr()), row as i32, s(st)))?;
                k!(gpu_prologue_rows(DT_F32, PRO_RMS, delta, DV as i64, null(), 0, 0, w("dn"), EPS, null(), null(), proj, DV as i64,
                    (l * HV) as i32, DV as i32, s(st)))?;
                k!(gpu_mul_silu(proj, z, (l * VAL) as i64, s(st)))?;
                rotate(proj, VAL, VAL)?;
                lin(xr.ptr(), "wo", "so", D, VAL, xp, 1.0)?;
            } else {
                lin(xr.ptr(), "wq", "sq", 2 * attn_row, D, proj, 0.0)?;
                lin(xr.ptr(), "wkv", "skv", 2 * HKV * HD, D, kv.ptr(), 0.0)?;
                // each head's q row is followed by its gate row
                let (qs, gs) = (mix, delta);
                memcpy_2d_d2d(qs, HD * 4, proj, 2 * HD * 4, HD * 4, l * HA, st)?;
                memcpy_2d_d2d(gs, HD * 4, off(proj, HD * 4), 2 * HD * 4, HD * 4, l * HA, st)?;
                k!(gpu_partial_rope(qs, attn_row as i64, w("qn"), EPS, rope, m, HA as i32, HD as i32, ROPE_PAIRS as i32, s(st)))?;
                k!(gpu_partial_rope(kv.ptr(), (2 * HKV * HD) as i64, w("kn"), EPS, rope, m, HKV as i32, HD as i32, ROPE_PAIRS as i32,
                    s(st)))?;
                let (mut keys, mut values, mut stride, mut lk) = (kv.ptr(), off(kv.ptr(), HKV * HD * 4), 2 * HKV * HD, l);
                if let Some(p) = &past {
                    let Memory::Attention { keys: kc, values: vc } = &p.memory[i] else { anyhow::bail!("layer {i} is attention") };
                    anyhow::ensure!((p.pos + l) * HKV * HD * 4 <= kc.size(), "past the tokens there is room for");
                    let at = p.pos * HKV * HD * 4;
                    memcpy_2d_d2d(kc.at(at), HKV * HD * 4, keys, stride * 4, HKV * HD * 4, l, st)?;
                    memcpy_2d_d2d(vc.at(at), HKV * HD * 4, values, stride * 4, HKV * HD * 4, l, st)?;
                    (keys, values, stride, lk) = (kc.ptr(), vc.ptr(), HKV * HD, p.pos + l);
                }
                k!(gpu_attn_small(DT_F32, qs, attn_row as i64, keys, values, stride as i64, HA as i32, HKV as i32, HD as i32, m, lk as i32, proj,
                    attn_row as i64, 1.0 / (HD as f32).sqrt(), (lk - l + 1) as i32, s(st)))?;
                k!(gpu_prologue_rows(DT_F32, PRO_GATE, proj, attn_row as i64, gs, attn_row as i64, 0, null(), 0.0, null(), null(),
                    z, attn_row as i64, m, attn_row as i32, s(st)))?;
                rotate(z, attn_row, attn_row)?;
                lin(xr.ptr(), "wo", "so", D, attn_row, xp, 1.0)?;
            }
            if i == 0 {
                if let Some(p) = probe.as_mut() {
                    p("te_attn0_x", x, l * D * 4);
                }
            }
            k!(gpu_rotate_rows_f32(PRO_RMS, xp, d, 0, w("ln2"), EPS, xr.ptr(), m, D as i32, s(st)))?;
            lin(xr.ptr(), "wgu", "sgu", 2 * FF, D, gu.ptr(), 0.0)?;
            k!(gpu_rotate_rows_f32(PRO_SWIGLU, gu.ptr(), (2 * FF) as i64, FF as i64, null(), 0.0, xr.ptr(), m, FF as i32, s(st)))?;
            lin(xr.ptr(), "wd", "sd", D, FF, xp, 1.0)?;
            self.ws.release(i, st)?;
            if let Some(p) = probe.as_mut() {
                if matches!(i, 0 | 3 | 31) {
                    p(&format!("te_layer{i}"), x, l * D * 4);
                }
            }
        }
        Ok(())
    }
}

/// `len` rows of the RoPE table from `first`, [ROPE_PAIRS][(cos, sin)] each.
pub(crate) fn rope_rows(first: usize, len: usize, st: &Stream) -> Result<DevBuf> {
    let mut rope = Vec::with_capacity(len * ROPE_PAIRS * 2);
    for pos in first..first + len {
        for j in 0..ROPE_PAIRS {
            let inv = 1.0f32 / THETA.powf(j as f32 / ROPE_PAIRS as f32);
            let a = inv * pos as f32;
            rope.push(a.cos());
            rope.push(a.sin());
        }
    }
    let b = DevBuf::alloc_async(rope.len() * 4, st)?;
    b.upload(0, &crate::st::f32_bytes(&rope), st)?;
    Ok(b)
}
