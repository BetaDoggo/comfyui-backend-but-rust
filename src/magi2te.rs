//! MAGI-2's text encoder: the first 62 layers of Qwen3.5 27B, in the 4-bit ConvRot weights its authors' ComfyUI nodes
//! use, with fp32 activations. The layers are those of [`crate::qwen35`], wider. Nothing of it stays in VRAM: the
//! weights stream from the file, and each is decoded to int8 on the GPU just before its GEMM.

use crate::cuda::{memcpy_2d_d2d, DevBuf, Stream};
use crate::ffi::{k, null, off, s, DT_F32, P, PM, PRO_GATE, PRO_PLAIN, PRO_RMS, PRO_SWIGLU};
use crate::magi2::{w4, TEXT_C as D};
use crate::offload::{Layout, Plan, WeightSet};
use crate::qwen35::{is_linear, rope_rows, EPS, HD, HKV, PRE, ROPE_PAIRS};
use crate::st::{f32_bytes, SafeTensors};
use crate::tokenizer::Tokenizer;
use anyhow::{ensure, Context, Result};
use std::path::Path;
use std::sync::Arc;

/// The model reads the output of this many layers of 64, without the final norm.
const LAYERS: usize = 62;
const FF: usize = 17408;
// linear attention
const HV: usize = 48;
const HK: usize = 16;
const DV: usize = 128;
const CONV: usize = 2 * HK * DV + HV * DV;
const VAL: usize = HV * DV;
// self attention
const HA: usize = 24;
const ATT: usize = HA * HD;
const KV: usize = HKV * HD;

/// The longest prompt the model was made for, in tokens.
const MAX_PROMPT: usize = 16384;
/// What comes before every prompt: how reference pictures are numbered, whether there are any or not.
const RULES: &str = "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\naudio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n\
请结合参考素材理解后面的 User Prompt。\n\n";

/// A norm's weight, which the file keeps around zero.
fn plus_one(l: &mut Layout, st: &SafeTensors, key: &str, name: &str) -> Result<()> {
    let v: Vec<f32> = st.f32_vec(name, true)?.into_iter().map(|x| half::bf16::from_f32(x + 1.0).to_f32()).collect();
    l.bytes(key, f32_bytes(&v));
    Ok(())
}

fn layouts(st: &SafeTensors) -> Result<Vec<Layout>> {
    (0..LAYERS).map(|i| {
        let n = |x: &str| format!("{PRE}layers.{i}.{x}");
        let mut l = Layout::new();
        w4(&mut l, st, "gu", &[n("mlp.gate_proj"), n("mlp.up_proj")], 2 * FF, D)?;
        w4(&mut l, st, "down", &[n("mlp.down_proj")], D, FF)?;
        plus_one(&mut l, st, "ln1", &n("input_layernorm.weight"))?;
        plus_one(&mut l, st, "ln2", &n("post_attention_layernorm.weight"))?;
        if is_linear(i) {
            w4(&mut l, st, "qkv", &[n("linear_attn.in_proj_qkv")], CONV, D)?;
            w4(&mut l, st, "z", &[n("linear_attn.in_proj_z")], VAL, D)?;
            w4(&mut l, st, "out", &[n("linear_attn.out_proj")], D, VAL)?;
            l.bf16(st, "a", &[n("linear_attn.in_proj_a.weight")])?;
            l.bf16(st, "b", &[n("linear_attn.in_proj_b.weight")])?;
            l.bf16(st, "conv", &[n("linear_attn.conv1d.weight")])?;
            l.f32(st, "dt", &n("linear_attn.dt_bias"), 0.0)?;
            l.f32(st, "alog", &n("linear_attn.A_log"), 0.0)?;
            l.f32(st, "dn", &n("linear_attn.norm.weight"), 0.0)?;
        } else {
            w4(&mut l, st, "q", &[n("self_attn.q_proj")], 2 * ATT, D)?;
            w4(&mut l, st, "kv", &[n("self_attn.k_proj"), n("self_attn.v_proj")], 2 * KV, D)?;
            w4(&mut l, st, "out", &[n("self_attn.o_proj")], D, ATT)?;
            plus_one(&mut l, st, "qn", &n("self_attn.q_norm.weight"))?;
            plus_one(&mut l, st, "kn", &n("self_attn.k_norm.weight"))?;
        }
        Ok(l)
    }).collect()
}

pub struct TextEncoder {
    st: Arc<SafeTensors>,
    ws: WeightSet,
    tok: Tokenizer,
}

/// Whether a file is this encoder: Qwen3.5 27B in 4 bits.
pub fn is_magi2_te(st: &SafeTensors) -> bool {
    st.info(&format!("{PRE}layers.0.mlp.gate_proj.weight_codebook")).is_ok()
        && st.info(&format!("{PRE}layers.0.mlp.gate_proj.weight")).is_ok_and(|i| i.shape == [FF, D / 2])
}

impl TextEncoder {
    /// Takes no VRAM until it encodes, then streams.
    pub fn load(path: &Path, threads: usize) -> Result<Self> {
        let st = Arc::new(SafeTensors::open(path)?);
        if !is_magi2_te(&st) {
            return Err(crate::lora::Unsupported(format!("{}: MAGI-2 takes only Qwen3.5 27B in 4 bits (qwen3.5_27b_w4a8_int.safetensors)", path.display())).into());
        }
        let ws = WeightSet::lazy("text encoder", st.clone(), layouts(&st)?, Plan { resident: 0, slots: 0 }, threads)?;
        ws.once_per_prompt();
        Ok(TextEncoder { st, ws, tok: Tokenizer::qwen35_marks()? })
    }

    /// The tokens of `prompt` in its template, and where it starts in them.
    pub fn tokens(&self, prompt: &str) -> Result<(Vec<u32>, usize)> {
        let mut ids = self.tok.encode("<|im_start|>user\n")?;
        // the authors' code tokenizes each part apart
        ids.extend(self.tok.encode_text(&format!("{RULES}User Prompt:"))?);
        ids.extend(self.tok.encode_text("\n")?);
        let first = ids.len();
        ids.extend(self.tok.encode_text(prompt)?);
        ensure!(ids.len() > first, "MAGI-2 needs a prompt");
        if ids.len() - first > MAX_PROMPT {
            return Err(crate::lora::Unsupported(format!("a MAGI-2 prompt of {} tokens; it takes {MAX_PROMPT}", ids.len() - first)).into());
        }
        ids.extend(self.tok.encode("<|im_end|>\n")?);
        Ok((ids, first))
    }

    /// The features of `prompt`, [tokens][5120], from its first token to the template's end. `progress(layer, of)` stops
    /// the run by returning false.
    pub fn encode(&mut self, prompt: &str, mut progress: impl FnMut(usize, usize) -> bool, st: &Stream) -> Result<Vec<f32>> {
        let (ids, first) = self.tokens(prompt)?;
        let l = ids.len();
        let mut host = Vec::with_capacity(l * D);
        let (emb, scale) = (self.st.bytes(&format!("{PRE}embed_tokens.weight"))?, self.st.f32_vec(&format!("{PRE}embed_tokens.weight_scale"), false)?);
        for &t in &ids {
            let (t, sc) = (t as usize, *scale.get(t as usize).with_context(|| format!("token {t} past the embedding table"))?);
            // the one weight of the file that isn't rotated
            host.extend(emb[t * D..][..D].iter().map(|&q| q as i8 as f32 * sc));
        }
        let alloc = |floats: usize| DevBuf::alloc_async(floats * 4, st);
        let x = alloc(l * D)?;
        x.upload(0, &f32_bytes(&host), st)?;
        let rope = rope_rows(0, l, st)?;
        self.ws.replan(Plan { resident: 0, slots: 2 })?;

        let n = alloc(l * D)?;
        let xr = alloc(l * FF)?;
        let w8 = DevBuf::alloc_async(2 * FF * D, st)?;
        // the projections of either kind of attention, and then gate and up
        const _: () = assert!(2 * CONV + 2 * VAL <= 2 * FF && 5 * ATT <= 2 * FF);
        let work = alloc(l * 2 * FF)?;
        let part = |floats: usize| work.at(l * floats * 4);
        let (a, b, kv, ab) = (alloc(l * HV)?, alloc(l * HV)?, alloc(l * 2 * KV)?, alloc(HV * D)?);
        let (m, xp, d) = (l as i32, x.ptr(), D as i64);

        for i in 0..LAYERS {
            if !progress(i, LAYERS) {
                return Err(crate::pipeline::Cancelled.into());
            }
            let base = self.ws.acquire(i, st)?;
            let lay = &self.ws.layouts[i];
            let w = |key: &str| off(base, lay.off(key));
            // out[l, rows] (+)= the rotated rows at `xr` by weight `key`, which is `parts` tensors with a codebook each
            let lin = |key: &str, parts: usize, rows: usize, kk: usize, out: PM, beta: f32| -> Result<()> {
                let each = rows / parts;
                for p in 0..parts {
                    let at = |suffix: &str, bytes: usize| -> P { off(w(&format!("{key}.{suffix}")), p * bytes) };
                    k!(gpu_magi2_w4_decode(at("q", each * kk / 2), at("r", each * kk / 16), at("b", 64), w8.at(p * each * kk), each as i64, kk as i64, s(st)))?;
                }
                k!(gpu_dequant_gemm(xr.ptr(), w8.ptr(), w(&format!("{key}.s")), out, l as i64, rows as i64, kk as i64, beta, s(st)))
            };
            let rotate = |a: PM, kk: usize| -> Result<()> {
                k!(gpu_rotate_rows_f32(PRO_PLAIN, a, kk as i64, 0, null(), 0.0, xr.ptr(), m, kk as i32, s(st)))
            };
            k!(gpu_prologue_rows(DT_F32, PRO_RMS, xp, d, null(), 0, 0, w("ln1"), EPS, null(), null(), n.ptr(), d, m, D as i32, s(st)))?;
            rotate(n.ptr(), D)?;
            if is_linear(i) {
                let (proj, mix, z, delta) = (part(0), part(CONV), part(2 * CONV), part(2 * CONV + VAL));
                lin("qkv", 1, CONV, D, proj, 0.0)?;
                lin("z", 1, VAL, D, z, 0.0)?;
                for (key, out) in [("a", &a), ("b", &b)] {
                    k!(gpu_bf16_to_f32(w(key), ab.ptr(), (HV * D) as i64, s(st)))?;
                    k!(gpu_gemm(n.ptr(), d, ab.ptr(), d, out.ptr(), HV as i64, null(), l as i64, HV as i64, d, 1, DT_F32, DT_F32, 1.0, 0.0, s(st)))?;
                }
                k!(gpu_delta_conv(proj, w("conv"), mix, m, CONV as i32, s(st)))?;
                k!(gpu_delta_rule(mix, a.ptr(), b.ptr(), w("dt"), w("alog"), delta, m, HV as i32, HK as i32, DV as i32, std::ptr::null_mut(), 0, s(st)))?;
                k!(gpu_prologue_rows(DT_F32, PRO_RMS, delta, DV as i64, null(), 0, 0, w("dn"), EPS, null(), null(), proj, DV as i64, (l * HV) as i32,
                    DV as i32, s(st)))?;
                k!(gpu_mul_silu(proj, z, (l * VAL) as i64, s(st)))?;
                rotate(proj, VAL)?;
                lin("out", 1, D, VAL, xp, 1.0)?;
            } else {
                let (proj, qs, gs, z) = (part(0), part(2 * ATT), part(3 * ATT), part(4 * ATT));
                lin("q", 1, 2 * ATT, D, proj, 0.0)?;
                lin("kv", 2, 2 * KV, D, kv.ptr(), 0.0)?;
                // each head's q row is followed by its gate row
                memcpy_2d_d2d(qs, HD * 4, proj, 2 * HD * 4, HD * 4, l * HA, st)?;
                memcpy_2d_d2d(gs, HD * 4, off(proj, HD * 4), 2 * HD * 4, HD * 4, l * HA, st)?;
                k!(gpu_partial_rope(qs, ATT as i64, w("qn"), EPS, rope.ptr(), m, HA as i32, HD as i32, ROPE_PAIRS as i32, s(st)))?;
                k!(gpu_partial_rope(kv.ptr(), 2 * KV as i64, w("kn"), EPS, rope.ptr(), m, HKV as i32, HD as i32, ROPE_PAIRS as i32, s(st)))?;
                k!(gpu_attn_small(DT_F32, qs, ATT as i64, kv.ptr(), kv.at(KV * 4), 2 * KV as i64, HA as i32, HKV as i32, HD as i32, m, m, proj, ATT as i64,
                    1.0 / (HD as f32).sqrt(), 1, s(st)))?;
                k!(gpu_prologue_rows(DT_F32, PRO_GATE, proj, ATT as i64, gs, ATT as i64, 0, null(), 0.0, null(), null(), z, ATT as i64, m, ATT as i32, s(st)))?;
                rotate(z, ATT)?;
                lin("out", 1, D, ATT, xp, 1.0)?;
            }
            k!(gpu_rotate_rows_f32(PRO_RMS, xp, d, 0, w("ln2"), EPS, xr.ptr(), m, D as i32, s(st)))?;
            lin("gu", 2, 2 * FF, D, work.ptr(), 0.0)?;
            k!(gpu_rotate_rows_f32(PRO_SWIGLU, work.ptr(), 2 * FF as i64, FF as i64, null(), 0.0, xr.ptr(), m, FF as i32, s(st)))?;
            lin("down", 1, D, FF, xp, 1.0)?;
            self.ws.release(i, st)?;
        }
        let mut out = crate::magi2vae::read(&x, l * D, st)?;
        out.drain(..first * D);
        ensure!(out.iter().all(|v| v.is_finite()), "the text encoder gave values that aren't numbers");
        Ok(out)
    }

    /// Give back the VRAM its weights streamed through.
    pub fn park(&mut self) -> Result<()> {
        self.ws.replan(Plan { resident: 0, slots: 0 })
    }
}
