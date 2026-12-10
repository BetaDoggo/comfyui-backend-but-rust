//! Text generation with MOSS Image's text encoder, Qwen3.5 9B ([`crate::qwen35`]), as [`crate::textgen`] does it with the
//! Qwen3-VL ones. Its linear attention layers keep a recurrent state instead of the earlier tokens' keys and values. The
//! model's draft head (MTP) isn't used.

use crate::cuda::{memcpy_h2d, DevBuf, PinnedBuf, Stream};
use crate::ffi::{k, off, s, PM, PRO_RMS};
use crate::offload::Layout;
use crate::pipeline::Dump;
use crate::qwen35::{is_linear, rope_rows, Memory, Past, TextEncoder, CONV, D, DV, EPS, FF, HA, HD, HKV, HV, LAYERS, PRE, ROPE_PAIRS, VAL};
use crate::st::{Dt, SafeTensors};
use crate::textgen::{check_request, write_reply, Role, Sampling};
use anyhow::{ensure, Result};
use std::time::Instant;

/// `<|endoftext|>` and `<|im_end|>`.
const STOP: [u32; 2] = [248044, 248046];

/// csrc/textgen.cu's `Tg35Token`: one token's forward pass.
#[repr(C)]
pub struct Token {
    /// `Tg35Layer`s.
    pub layers: PM,
    pub norm: PM,
    pub head: PM,
    pub shead: PM,
    /// This token's row.
    pub rope: PM,
    pub x: PM,
    pub qkv: PM,
    pub z: PM,
    pub gates: PM,
    pub attn: PM,
    pub gu: PM,
    pub logits: PM,
    pub nlayers: i32,
    pub d: i32,
    pub ff: i32,
    pub vocab: i32,
    pub pos: i32,
    pub eps: f32,
}

/// Whether `st` is a whole Qwen3.5 9B in int8.
pub fn writes_text(st: &SafeTensors) -> bool {
    let shape = |x: &str, d: &[usize]| st.info(x).is_ok_and(|i| i.shape == d);
    let int8 = |x: &str| st.info(&format!("{x}.weight")).is_ok_and(|i| i.dtype == Dt::I8) && st.has(&format!("{x}.weight_scale"));
    let last = LAYERS - 1;
    shape(&format!("{PRE}norm.weight"), &[D])
        && shape(&format!("{PRE}layers.0.linear_attn.A_log"), &[HV])
        && shape(&format!("{PRE}layers.{last}.self_attn.q_norm.weight"), &[HD])
        && int8(&format!("{PRE}layers.0.linear_attn.in_proj_qkv"))
        && int8(&format!("{PRE}layers.{last}.self_attn.q_proj"))
        && int8(&format!("{PRE}embed_tokens"))
        && int8("lm_head")
        && st.info("lm_head.weight").is_ok_and(|i| i.shape.len() == 2 && i.shape[1] == D)
        && !st.has(&format!("{PRE}layers.{LAYERS}.input_layernorm.weight"))
}

/// `</think>`, after which a thinking model's reply begins.
pub const THINK_END: u32 = 248069;

/// The model's chat template around `turns`, ready for the assistant's next one, which opens with a thinking block: open, or
/// empty without `thinking`.
pub fn chat(turns: &[(Role, String)], thinking: bool) -> String {
    let turns: Vec<(Role, String)> = turns.iter().map(|(r, t)| (*r, t.trim().to_string())).collect();
    crate::textgen::chat(&turns) + if thinking { "<think>\n" } else { "<think>\n\n</think>\n\n" }
}

fn head_layout(st: &SafeTensors) -> Result<Layout> {
    let mut l = Layout::new();
    l.raw(st, "w", &["lm_head.weight".into()])?;
    l.raw(st, "s", &["lm_head.weight_scale".into()])?;
    Ok(l)
}

impl TextEncoder {
    /// VRAM a reply takes next to the encoder's own weights, with room for `cap` tokens of which `prompt` at once.
    pub fn generate_bytes(&self, prompt: usize, cap: usize) -> Result<usize> {
        let linear = (0..LAYERS).filter(|i| is_linear(*i)).count();
        let memory = linear * (3 * CONV + HV * DV * DV) + (LAYERS - linear) * 2 * cap * HKV * HD;
        let scratch = prompt * (2 * D + 3 * FF + 2 * CONV + 2 * VAL + 2 * HV + 2 * HKV * HD) + 2 * FF * D + HV * D;
        Ok(head_layout(&self.st)?.size + (memory + scratch) * 4)
    }

    fn memory(&self, cap: usize, st: &Stream) -> Result<Vec<Memory>> {
        let f = |n: usize| DevBuf::alloc_async(n * 4, st);
        (0..LAYERS)
            .map(|i| {
                Ok(if is_linear(i) {
                    Memory::Linear { hist: f(3 * CONV)?, state: f(HV * DV * DV)? }
                } else {
                    Memory::Attention { keys: f(cap * HKV * HD)?, values: f(cap * HKV * HD)? }
                })
            })
            .collect()
    }

    /// Every layer's pointers for `gpu_tg35_token` (`Tg35Layer`), with the encoder's units held, if they are all in VRAM;
    /// `None` where the token has to go through the layers one by one.
    fn hold_layers(&mut self, memory: &[Memory], st: &Stream) -> Result<Option<DevBuf>> {
        // SAFETY: reads a device attribute
        if unsafe { crate::ffi::gpu_tg_can_token(D as i32, FF as i32) } == 0 || self.ws.resident() != LAYERS {
            return Ok(None);
        }
        let mut table: Vec<u8> = Vec::new();
        for (i, m) in memory.iter().enumerate() {
            let base = self.ws.acquire(i, st)?;
            let lay = &self.ws.layouts[i];
            let at = |key: &str| off(base, lay.off(key)) as u64;
            let both = |keys: [&str; 12]| keys.map(at);
            let row: [u64; 24] = match m {
                Memory::Attention { keys, values } => {
                    let w = both(["wq", "sq", "wkv", "skv", "wo", "so", "wgu", "sgu", "wd", "sd", "ln1", "ln2"]);
                    let own = [at("qn"), at("kn"), keys.ptr() as u64, values.ptr() as u64];
                    std::array::from_fn(|j| if j < 12 { w[j] } else { own.get(j - 12).copied().unwrap_or(0) })
                }
                Memory::Linear { hist, state } => {
                    let w = both(["wqkv", "sqkv", "wz", "sz", "wo", "so", "wgu", "sgu", "wd", "sd", "ln1", "ln2"]);
                    let own = [at("wa"), at("wb"), at("conv"), at("dt"), at("alog"), at("dn"), hist.ptr() as u64, state.ptr() as u64];
                    std::array::from_fn(|j| if j < 12 { w[j] } else if j < 16 { 0 } else { own[j - 16] })
                }
            };
            table.extend(row.iter().flat_map(|p| p.to_le_bytes()));
        }
        let b = DevBuf::alloc_async(table.len(), st)?;
        b.upload(0, &table, st)?;
        st.sync()?;
        Ok(Some(b))
    }

    /// As the Qwen3-VL encoders' `generate`.
    pub fn generate(&mut self, ids: &[u32], max_tokens: usize, sampling: &Sampling, st: &Stream, dump: Option<&mut Dump>,
        on_token: &mut dyn FnMut(u32) -> bool) -> Result<(Vec<u32>, bool)> {
        check_request(ids, max_tokens, sampling)?;
        if self.head.is_none() {
            ensure!(writes_text(&self.st), "this text encoder file can't write text: it isn't a whole Qwen3.5 9B in int8");
            let t0 = Instant::now();
            let l = head_layout(&self.st)?;
            let mut b = PinnedBuf::alloc(l.size)?;
            l.pack(&self.st, b.as_mut_slice())?;
            eprintln!("text generation: the output head read in {:.1}s", t0.elapsed().as_secs_f64());
            self.head = Some(b);
        }
        self.ws.run_often(true)?;
        let mut held = false;
        let out = self.generate_held(ids, max_tokens, sampling, st, dump, on_token, &mut held);
        if held {
            for i in 0..LAYERS {
                self.ws.release(i, st)?;
            }
        }
        let back = self.ws.run_often(false);
        let out = out?;
        back?;
        Ok(out)
    }

    /// `held` is set when the encoder's units are, which the caller lets go.
    #[allow(clippy::too_many_arguments)]
    fn generate_held(&mut self, ids: &[u32], max_tokens: usize, sampling: &Sampling, st: &Stream, dump: Option<&mut Dump>,
        on_token: &mut dyn FnMut(u32) -> bool, held: &mut bool) -> Result<(Vec<u32>, bool)> {
        let t0 = Instant::now();
        let (l, cap) = (ids.len(), ids.len() + max_tokens);
        let hl = head_layout(&self.st)?;
        let vocab = self.st.info("lm_head.weight")?.shape[0];
        let host = self.head.as_ref().unwrap();
        let head = DevBuf::alloc(host.size())?;
        // SAFETY: the pinned copy lives in `self.head`, and the stream is synchronized before this returns
        unsafe { memcpy_h2d(head.ptr(), host.ptr(), host.size(), st) }?;
        st.sync()?;
        let memory = self.memory(cap, st)?;
        let rope = rope_rows(0, cap, st)?;
        let f = |n: usize| DevBuf::alloc_async(n * 4, st);
        let (xr, logits) = (f(D)?, f(vocab)?);
        let (head_w, head_s, norm) = (head.at(hl.off("w")), head.at(hl.off("s")), self.norm.ptr());
        let score = |x: PM| -> Result<()> {
            k!(gpu_rotate_rows_f32(PRO_RMS, x, D as i64, 0, norm, EPS, xr.ptr(), 1, D as i32, s(st)))?;
            k!(gpu_tg_gemv_i8(head_w, head_s, xr.ptr(), logits.ptr(), vocab as i32, D as i32, 0, s(st)))
        };
        {
            let x = self.embed(ids, st)?;
            self.layers(&x, l, rope.ptr(), Some(Past { memory: &memory, pos: 0 }), st, None)?;
            score(off(x.ptr(), (l - 1) * D * 4))?;
        }
        *held = true;
        let table = self.hold_layers(&memory, st)?;
        let (qkv, z, gates, attn, gu) = (f(CONV + 2 * HA * HD + 2 * HKV * HD)?, f(VAL)?, f(2 * HV)?, f(VAL.max(HA * HD))?, f(2 * FF)?);
        let mut next = |id: u32, pos: usize| -> Result<()> {
            let x = self.embed(&[id], st)?;
            let rope = rope.at(pos * ROPE_PAIRS * 2 * 4);
            let Some(layers) = &table else {
                self.layers(&x, 1, rope, Some(Past { memory: &memory, pos }), st, None)?;
                return score(x.ptr());
            };
            let t = Token {
                layers: layers.ptr(), norm, head: head_w, shead: head_s, rope, x: x.ptr(), qkv: qkv.ptr(), z: z.ptr(), gates: gates.ptr(), attn: attn.ptr(),
                gu: gu.ptr(), logits: logits.ptr(), nlayers: LAYERS as i32, d: D as i32, ff: FF as i32, vocab: vocab as i32, pos: pos as i32, eps: EPS,
            };
            k!(gpu_tg35_token(&t as *const Token as *const _, s(st)))
        };
        let r = write_reply(ids, max_tokens, sampling, &STOP, &logits, vocab, t0, st, dump, on_token, &mut next)?;
        r.report(ids, self.ws.resident(), self.ws.len());
        Ok((r.tokens, r.ended))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_follows_the_template() {
        let turns = [(Role::System, "Be brief.\n".to_string()), (Role::User, " a lake".to_string())];
        let want = "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\na lake<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        assert_eq!(chat(&turns, false), want);
        assert_eq!(chat(&turns, true), want.replace("\n</think>\n\n", ""));
        // ComfyUI's tokens of its template, with the empty thinking block
        let ids = crate::tokenizer::Tokenizer::qwen35().unwrap().encode("<|im_start|>assistant\n<think>\n\n</think>\n\n").unwrap();
        assert_eq!((ids[0], ids[3], ids[5]), (248045, 248068, THINK_END));
    }
}
