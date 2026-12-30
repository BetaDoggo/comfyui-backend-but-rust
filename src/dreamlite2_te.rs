//! DreamLite2's text encoder: the language model of Qwen3.5 0.8B. The same layers as [`crate::qwen35`]'s 9B, three
//! GatedDeltaNet layers to one of self attention, at its own widths and in bf16 on disk. The weights stay bf16 in VRAM and
//! each matrix is expanded as it is used; activations are f32. The embedding table stays in the file.

use crate::cuda::{memcpy_2d_d2d, DevBuf, Stream};
use crate::dreamlite2::{gemm, rows, Entry, Keep, Mat, Table};
use crate::ffi::{k, null, off, s, DT_F32, PM, PRO_GATE, PRO_RMS, PRO_SWIGLU};
use crate::qwen35::{is_linear, rope_rows, EPS, HD, PRE, ROPE_PAIRS};
use crate::st::SafeTensors;
use crate::tokenizer::Tokenizer;
use anyhow::{bail, ensure, Result};
use std::path::Path;

pub const D: usize = 1024;
const FF: usize = 3584;
const LAYERS: usize = 24;
const VOCAB: usize = 248320;
// linear attention: q, k and v of 16 heads of 128
const H: usize = 16;
const DV: usize = 128;
const VAL: usize = H * DV;
const CONV: usize = 3 * VAL;
// self attention
const HA: usize = 8;
const HKV: usize = 2;
const Q: usize = HA * HD;
const KV: usize = HKV * HD;

/// Tokens of a prompt with its template, at most, as the model's own code cuts it.
const MAX_TOKENS: usize = 300;

const GENERATE: (&str, usize) = ("<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial \
relationships of the objects and background:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n", 34);
const EDIT: (&str, usize) = ("<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, objects, background), \
then explain how the user's text instruction should alter or modify the image. Generate a new image that meets the user's requirements while \
maintaining consistency with the original input where appropriate.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n", 64);

/// A prompt's tokens in the template of a generation or an edit, and how many of the first ones the model doesn't see.
/// The second value says the prompt was cut.
pub fn prompt_ids(tok: &Tokenizer, prompt: &str, edit: bool) -> Result<(Vec<u32>, usize, bool)> {
    let (template, drop) = if edit { EDIT } else { GENERATE };
    let mut ids = tok.encode(&template.replacen("{}", prompt.trim(), 1))?;
    let cut = ids.len() > MAX_TOKENS;
    ids.truncate(MAX_TOKENS);
    Ok((ids, drop, cut))
}

pub struct TextEncoder {
    st: SafeTensors,
    w: Table,
}

fn entries() -> Vec<Entry> {
    let mut e: Vec<Entry> = vec![("norm".into(), vec![format!("{PRE}norm.weight")], D, Keep::PlusOne)];
    for i in 0..LAYERS {
        let mut add = |key: &str, names: &[&str], n: usize, keep: Keep| {
            e.push((format!("{i}.{key}"), names.iter().map(|x| format!("{PRE}layers.{i}.{x}")).collect(), n, keep));
        };
        add("ln1", &["input_layernorm.weight"], D, Keep::PlusOne);
        add("ln2", &["post_attention_layernorm.weight"], D, Keep::PlusOne);
        add("gu", &["mlp.gate_proj.weight", "mlp.up_proj.weight"], FF * D, Keep::Bf16);
        add("down", &["mlp.down_proj.weight"], D * FF, Keep::Bf16);
        if is_linear(i) {
            add("qkv", &["linear_attn.in_proj_qkv.weight"], CONV * D, Keep::Bf16);
            add("z", &["linear_attn.in_proj_z.weight"], VAL * D, Keep::Bf16);
            add("a", &["linear_attn.in_proj_a.weight"], H * D, Keep::Bf16);
            add("b", &["linear_attn.in_proj_b.weight"], H * D, Keep::Bf16);
            add("o", &["linear_attn.out_proj.weight"], D * VAL, Keep::Bf16);
            add("conv", &["linear_attn.conv1d.weight"], CONV * 4, Keep::Bf16);
            add("dt", &["linear_attn.dt_bias"], H, Keep::F32);
            add("alog", &["linear_attn.A_log"], H, Keep::F32);
            add("dn", &["linear_attn.norm.weight"], DV, Keep::F32);
        } else {
            add("q", &["self_attn.q_proj.weight"], 2 * Q * D, Keep::Bf16);
            add("kv", &["self_attn.k_proj.weight", "self_attn.v_proj.weight"], KV * D, Keep::Bf16);
            add("o", &["self_attn.o_proj.weight"], D * Q, Keep::Bf16);
            add("qn", &["self_attn.q_norm.weight"], HD, Keep::PlusOne);
            add("kn", &["self_attn.k_norm.weight"], HD, Keep::PlusOne);
        }
    }
    e
}

/// Whether the file at `st` holds Qwen3.5 0.8B.
pub fn is_encoder(st: &SafeTensors) -> bool {
    st.info(&format!("{PRE}embed_tokens.weight")).is_ok_and(|i| i.shape == [VOCAB, D]) && st.has(&format!("{PRE}layers.{}.mlp.down_proj.weight", LAYERS - 1))
}

impl TextEncoder {
    pub fn load(path: &Path, s0: &Stream) -> Result<Self> {
        let st = SafeTensors::open(path)?;
        if !is_encoder(&st) {
            bail!("{} isn't Qwen3.5 0.8B, DreamLite2's text encoder", path.display());
        }
        let w = Table::load(&st, &entries(), s0)?;
        Ok(TextEncoder { st, w })
    }

    pub fn park(&mut self, st: &Stream) -> Result<()> {
        self.w.park(st)
    }

    pub fn restore(&mut self, st: &Stream) -> Result<()> {
        self.w.restore(st)
    }

    /// The hidden states of `ids` after the final norm, f32 [ids, D].
    pub fn encode(&self, ids: &[u32], st: &Stream) -> Result<DevBuf> {
        let l = ids.len();
        ensure!(l > 0, "no tokens to encode");
        let table = self.st.bytes(&format!("{PRE}embed_tokens.weight"))?;
        ensure!(table.len() == VOCAB * D * 2, "the text encoder's embeddings aren't bf16");
        let mut raw = Vec::with_capacity(l * D * 2);
        for &t in ids {
            let at = t as usize * D * 2;
            raw.extend_from_slice(table.get(at..at + D * 2).ok_or_else(|| anyhow::anyhow!("token {t} is past the vocabulary"))?);
        }
        let packed = DevBuf::alloc_async(raw.len(), st)?;
        packed.upload(0, &raw, st)?;
        let x = rows(l, D, st)?;
        k!(gpu_bf16_to_f32(packed.ptr(), x.ptr(), (l * D) as i64, s(st)))?;

        let rope = rope_rows(0, l, st)?;
        let (n, wide, mix, out) = (rows(l, D, st)?, rows(l, 2 * FF, st)?, rows(l, CONV, st)?, rows(l, FF, st)?);
        let (z, a, b) = (rows(l, VAL, st)?, rows(l, H, st)?, rows(l, H, st)?);
        let expanded = rows(2 * FF, D, st)?;
        let (m, xp, d) = (l as i32, x.ptr(), D as i64);
        for i in 0..LAYERS {
            let w = |key: &str| self.w.p(&format!("{i}.{key}"));
            let lin = |a: PM, key: &str, kk: usize, to: PM, n: usize, beta: f32| -> Result<()> {
                k!(gpu_bf16_to_f32(w(key), expanded.ptr(), (n * kk) as i64, s(st)))?;
                gemm(a, kk, Mat::F32(expanded.ptr()), kk, null(), to, l, n, kk, beta, st)
            };
            let norm = |key: &str| {
                k!(gpu_prologue_rows(DT_F32, PRO_RMS, xp, d, null(), 0, 0, w(key), EPS, null(), null(), n.ptr(), d, m, D as i32, s(st)))
            };
            norm("ln1")?;
            if is_linear(i) {
                lin(n.ptr(), "qkv", D, wide.ptr(), CONV, 0.0)?;
                lin(n.ptr(), "z", D, z.ptr(), VAL, 0.0)?;
                lin(n.ptr(), "a", D, a.ptr(), H, 0.0)?;
                lin(n.ptr(), "b", D, b.ptr(), H, 0.0)?;
                k!(gpu_delta_conv(wide.ptr(), w("conv"), mix.ptr(), m, CONV as i32, s(st)))?;
                k!(gpu_delta_rule(mix.ptr(), a.ptr(), b.ptr(), w("dt"), w("alog"), out.ptr(), m, H as i32, H as i32, DV as i32, std::ptr::null_mut(), 0,
                    s(st)))?;
                k!(gpu_prologue_rows(DT_F32, PRO_RMS, out.ptr(), DV as i64, null(), 0, 0, w("dn"), EPS, null(), null(), mix.ptr(), DV as i64,
                    (l * H) as i32, DV as i32, s(st)))?;
                k!(gpu_mul_silu(mix.ptr(), z.ptr(), (l * VAL) as i64, s(st)))?;
                lin(mix.ptr(), "o", VAL, xp, D, 1.0)?;
            } else {
                lin(n.ptr(), "q", D, wide.ptr(), 2 * Q, 0.0)?;
                lin(n.ptr(), "kv", D, out.ptr(), 2 * KV, 0.0)?;
                // each head's q row is followed by its gate row
                memcpy_2d_d2d(mix.ptr(), HD * 4, wide.ptr(), 2 * HD * 4, HD * 4, l * HA, st)?;
                memcpy_2d_d2d(z.ptr(), HD * 4, off(wide.ptr(), HD * 4), 2 * HD * 4, HD * 4, l * HA, st)?;
                k!(gpu_partial_rope(mix.ptr(), Q as i64, w("qn"), EPS, rope.ptr(), m, HA as i32, HD as i32, ROPE_PAIRS as i32, s(st)))?;
                k!(gpu_partial_rope(out.ptr(), (2 * KV) as i64, w("kn"), EPS, rope.ptr(), m, HKV as i32, HD as i32, ROPE_PAIRS as i32, s(st)))?;
                k!(gpu_attn_small(DT_F32, mix.ptr(), Q as i64, out.ptr(), out.at(KV * 4), (2 * KV) as i64, HA as i32, HKV as i32, HD as i32, m, m, wide.ptr(),
                    Q as i64, 1.0 / (HD as f32).sqrt(), 1, s(st)))?;
                k!(gpu_prologue_rows(DT_F32, PRO_GATE, wide.ptr(), Q as i64, z.ptr(), Q as i64, 0, null(), 0.0, null(), null(), mix.ptr(), Q as i64, m,
                    Q as i32, s(st)))?;
                lin(mix.ptr(), "o", Q, xp, D, 1.0)?;
            }
            norm("ln2")?;
            lin(n.ptr(), "gu", D, wide.ptr(), 2 * FF, 0.0)?;
            k!(gpu_prologue_rows(DT_F32, PRO_SWIGLU, wide.ptr(), (2 * FF) as i64, null(), 0, FF as i64, null(), 0.0, null(), null(), out.ptr(), FF as i64, m,
                FF as i32, s(st)))?;
            lin(out.ptr(), "down", FF, xp, D, 1.0)?;
        }
        let done = rows(l, D, st)?;
        k!(gpu_prologue_rows(DT_F32, PRO_RMS, xp, d, null(), 0, 0, self.w.p("norm"), EPS, null(), null(), done.ptr(), d, m, D as i32, s(st)))?;
        Ok(done)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The template's part of the tokens is what the model's own code drops.
    #[test]
    fn templates_end_where_the_prompt_begins() {
        let tok = Tokenizer::qwen35_marks().unwrap();
        for edit in [false, true] {
            let (ids, drop, cut) = prompt_ids(&tok, " a harbour ", edit).unwrap();
            assert!(!cut);
            assert_eq!(&ids[drop..drop + tok.encode("a harbour").unwrap().len()], tok.encode("a harbour").unwrap());
        }
        assert!(prompt_ids(&tok, &"harbour ".repeat(400), false).unwrap().2);
    }

    /// Combining marks, which the other Qwen3.5 tokenizer here splits from their word, as the release's
    /// `tokenizer.json` has them.
    #[test]
    fn words_split_as_the_release_splits_them() {
        let tok = Tokenizer::qwen35_marks().unwrap();
        for (text, ids) in [
            ("cafe\u{301} au lait, na\u{ef}ve", &[895u32, 56868, 7657, 183816, 11, 91603, 571][..]),
            ("हिन्दी में एक शांत झील", &[215989, 150127, 177453, 170239, 171549, 191128, 182928, 163688, 245501]),
            ("x\u{302} + y\u{302} = 12345", &[87, 136, 224, 478, 25087, 115, 283, 220, 16, 17, 18, 19, 20]),
            ("  two  spaces\n\nand lines", &[220, 1330, 220, 12258, 271, 429, 4965]),
            ("日本の港、夕暮れ", &[161607, 97245, 5205, 99059, 107718, 30967]),
            ("<|im_end|> it's don't", &[248046, 424, 579, 1459, 914]),
        ] {
            assert_eq!(tok.encode(text).unwrap(), ids, "{text}");
        }
    }
}
