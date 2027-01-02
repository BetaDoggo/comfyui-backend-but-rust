//! LTX 2.5's text encoder: Gemma 4 12B, and the projection of all its layers' states that comes in the same file. Its
//! linears run in int8 as the transformer's do ([`crate::ltx`]), from the NVFP4, int8 ConvRot or bf16 the file has,
//! with bf16 activations beside an f32 residual. Nothing of it stays in VRAM: the weights stream from the file.

use crate::cuda::{memcpy_d2d, DevBuf, Stream};
use crate::ffi::{k, null, s, DT_BF16, DT_F32, PRO_PLAIN, PRO_RMS};
use crate::lora::Unsupported;
use crate::ltx::{linear, Int8, Lins, Unit, DA, DV, TEXT};
use crate::offload::{Layout, Plan, WeightSet};
use crate::st::{f32_bytes, SafeTensors};
use anyhow::{anyhow, ensure, Result};
use std::path::Path;
use std::sync::Arc;

const LAYERS: usize = 48;
const D: usize = 3840;
const FF: usize = 15360;
const HEADS: usize = 16;
/// The projection reads the embeddings, what each layer but the last gives, and the normalized output.
const STATES: usize = LAYERS + 1;
const WIDE: usize = D * STATES;
const EPS: f32 = 1e-6;
/// Gemma's `<bos>`, which comes before every prompt.
const BOS: u32 = 2;
/// Rows of the projection in VRAM at once.
const ROWS: usize = 256;

/// Every sixth layer attends to the whole prompt, the others to the 1024 tokens before each: all of a prompt this takes.
/// Returns an attention's head size, key heads and whether its values are its keys.
fn attention(layer: usize) -> (usize, usize, bool) {
    if layer % 6 == 5 { (512, 1, true) } else { (256, 8, false) }
}

/// How fast each pair of a head turns. Of a wide head only the first quarter of the pairs do.
fn frequencies(layer: usize) -> Vec<f32> {
    let (d, _, global) = attention(layer);
    let theta = if global { 1e6f64 } else { 1e4 };
    (0..d / 2).map(|i| if global && i >= d / 8 { 0.0 } else { (1.0 / theta.powf(2.0 * i as f64 / d as f64)) as f32 }).collect()
}

fn layer(st: &SafeTensors, i: usize) -> Result<(Layout, Lins)> {
    let n = |x: &str| format!("model.layers.{i}.{x}");
    let (d, kv, global) = attention(i);
    let (mut l, mut lins) = (Layout::new(), Lins::new());
    linear(&mut l, &mut lins, st, "q", &n("self_attn.q_proj"), HEADS * d, D)?;
    linear(&mut l, &mut lins, st, "k", &n("self_attn.k_proj"), kv * d, D)?;
    if !global {
        linear(&mut l, &mut lins, st, "v", &n("self_attn.v_proj"), kv * d, D)?;
    }
    linear(&mut l, &mut lins, st, "o", &n("self_attn.o_proj"), D, HEADS * d)?;
    linear(&mut l, &mut lins, st, "gate", &n("mlp.gate_proj"), FF, D)?;
    linear(&mut l, &mut lins, st, "up", &n("mlp.up_proj"), FF, D)?;
    linear(&mut l, &mut lins, st, "down", &n("mlp.down_proj"), D, FF)?;
    for (key, name, len) in [("qn", "self_attn.q_norm", d), ("kn", "self_attn.k_norm", d), ("n1", "input_layernorm", D), ("n2", "post_attention_layernorm", D),
        ("n3", "pre_feedforward_layernorm", D), ("n4", "post_feedforward_layernorm", D)] {
        let name = n(&format!("{name}.weight"));
        ensure!(st.info(&name)?.shape == [len], "{name}: unexpected size");
        l.f32(st, key, &name, 0.0)?;
    }
    Ok((l, lins))
}

pub struct TextEncoder {
    st: Arc<SafeTensors>,
    ws: WeightSet,
    lins: Vec<Lins>,
    /// What each layer's output is multiplied by.
    scales: Vec<f32>,
    tok: tokenizers::Tokenizer,
}

/// Whether a file is this encoder, with the projection for LTX 2.5.
pub fn is_ltx_te(st: &SafeTensors) -> bool {
    st.has("model.layers.0.layer_scalar") && st.info("text_embedding_projection.video_aggregate_embed.weight").is_ok_and(|i| i.shape == [DV, WIDE])
}

impl TextEncoder {
    /// Takes no VRAM until it encodes, then streams.
    pub fn load(path: &Path, threads: usize) -> Result<Self> {
        let st = Arc::new(SafeTensors::open(path)?);
        if !is_ltx_te(&st) {
            return Err(Unsupported(format!("{}: LTX 2.5 takes Gemma 4 12B with its projection (gemma4-12b-with-proj-ltx-2.5)", path.display())).into());
        }
        let (layouts, lins) = (0..LAYERS).map(|i| layer(&st, i)).collect::<Result<Vec<_>>>()?.into_iter().unzip();
        let ws = WeightSet::lazy("text encoder", st.clone(), layouts, Plan { resident: 0, slots: 0 }, threads)?;
        ws.once_per_prompt();
        let scales = (0..LAYERS).map(|i| {
            let v = st.f32_vec(&format!("model.layers.{i}.layer_scalar"), false)?;
            v.first().copied().ok_or_else(|| anyhow!("layer {i} has no scale"))
        }).collect::<Result<_>>()?;
        let tok = tokenizers::Tokenizer::from_bytes(st.bytes("tokenizer_json")?).map_err(|e| anyhow!("Gemma 4's tokenizer: {e}"))?;
        Ok(TextEncoder { st, ws, lins, scales, tok })
    }

    pub fn tokens(&self, prompt: &str) -> Result<Vec<u32>> {
        let ids = self.tok.encode(prompt, false).map_err(|e| anyhow!("Gemma 4's tokenizer: {e}"))?;
        let ids: Vec<u32> = [BOS].into_iter().chain(ids.get_ids().iter().copied()).collect();
        if ids.len() > TEXT {
            return Err(Unsupported(format!("an LTX 2.5 prompt of {} tokens; it takes {TEXT}", ids.len())).into());
        }
        Ok(ids)
    }

    /// The features of `prompt`, [tokens][4096 + 2048]: the video's and the sound's. `progress(layer, of)` stops the run by
    /// returning false.
    pub fn encode(&mut self, prompt: &str, progress: impl FnMut(usize, usize) -> bool, st: &Stream) -> Result<Vec<f32>> {
        let ids = self.tokens(prompt)?;
        let states = self.states(&ids, progress, st)?;
        self.project(&states, ids.len(), st)
    }

    /// What the projections read: [tokens][D][49], every state of a token over its root mean square.
    pub fn states(&mut self, ids: &[u32], mut progress: impl FnMut(usize, usize) -> bool, st: &Stream) -> Result<Vec<half::bf16>> {
        let l = ids.len();
        let table = self.st.bytes("model.embed_tokens.weight")?;
        let scale = (D as f32).sqrt();
        let mut host = Vec::with_capacity(l * D);
        for &t in ids {
            let row = table.get(t as usize * D * 2..(t as usize + 1) * D * 2).ok_or_else(|| anyhow!("token {t} past the embedding table"))?;
            host.extend(row.chunks_exact(2).map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32() * scale));
        }
        let mut states = vec![half::bf16::ZERO; l * WIDE];
        let mut keep = |which: usize, v: &[f32]| {
            for (row, out) in v.chunks_exact(D).zip(states.chunks_exact_mut(WIDE)) {
                let r = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / D as f32 + EPS).sqrt();
                for (v, out) in row.iter().zip(out.chunks_exact_mut(STATES)) {
                    out[which] = half::bf16::from_f32(v * r);
                }
            }
        };
        keep(0, &host);

        let alloc = |bytes: usize| DevBuf::alloc_async(bytes, st);
        let put = |v: &[f32]| -> Result<DevBuf> {
            let d = alloc(v.len() * 4)?;
            d.upload(0, &f32_bytes(v), st)?;
            Ok(d)
        };
        let x = put(&host)?;
        let places = put(&(0..l).map(|i| i as f32).collect::<Vec<_>>())?;
        let freqs = [put(&frequencies(0))?, put(&frequencies(5))?];
        self.ws.replan(Plan { resident: 0, slots: 2 })?;
        {
            let int8 = Int8::new(FF * D, l * FF, l, st)?;
            // the widest attention's projections, and then the MLP's
            let (a, b, c, o, y) = (alloc(l * FF * 2)?, alloc(l * FF * 2)?, alloc(l * FF * 2)?, alloc(l * HEADS * 512 * 2)?, alloc(l * D * 2)?);
            let (m, n) = (l as i32, (l * D) as i64);
            for i in 0..LAYERS {
                if !progress(i, LAYERS) {
                    return Err(crate::pipeline::Cancelled.into());
                }
                let base = self.ws.acquire(i, st)?;
                let unit = Unit { base, layout: &self.ws.layouts[i], lins: &self.lins[i] };
                let (d, kv, global) = attention(i);
                let normed = |key: &str| -> Result<()> {
                    k!(gpu_prologue_rows(DT_BF16, PRO_RMS, y.ptr(), D as i64, null(), 0, 0, unit.at(key), EPS, null(), null(), y.ptr(), D as i64, m, D as i32, s(st)))
                };
                int8.quantize(DT_F32, PRO_RMS, x.ptr(), unit.at("n1"), EPS, l, D)?;
                int8.mul(&unit, "q", l, a.ptr())?;
                int8.mul(&unit, "k", l, b.ptr())?;
                if global {
                    memcpy_d2d(c.ptr(), b.ptr(), l * kv * d * 2, st)?;
                } else {
                    int8.mul(&unit, "v", l, c.ptr())?;
                }
                let (qs, ks) = ((HEADS * d) as i64, (kv * d) as i64);
                for (x, norm, heads) in [(&a, "qn", HEADS), (&b, "kn", kv)] {
                    k!(gpu_ltx_qk(x.ptr(), (heads * d) as i64, unit.at(norm), EPS, freqs[global as usize].ptr(), places.ptr(), m, heads as i32, d as i32, d as i32, 0, 1,
                        d as i32 / 2, 1, s(st)))?;
                }
                k!(gpu_prologue_rows(DT_BF16, PRO_RMS, c.ptr(), d as i64, null(), 0, 0, null(), EPS, null(), null(), c.ptr(), d as i64, (l * kv) as i32, d as i32, s(st)))?;
                // Gemma's scores aren't divided by anything. Its heads are too wide for the int8 attention, which has no causal mask either.
                k!(gpu_attn_small(DT_BF16, a.ptr(), qs, b.ptr(), c.ptr(), ks, HEADS as i32, kv as i32, d as i32, m, m, o.ptr(), qs, 1.0, 1, s(st)))?;
                int8.quantize(DT_BF16, PRO_PLAIN, o.ptr(), null(), 0.0, l, HEADS * d)?;
                int8.mul(&unit, "o", l, y.ptr())?;
                normed("n2")?;
                k!(gpu_ltx_add_scaled(x.ptr(), y.ptr(), 1.0, n, s(st)))?;
                int8.quantize(DT_F32, PRO_RMS, x.ptr(), unit.at("n3"), EPS, l, D)?;
                int8.mul(&unit, "gate", l, a.ptr())?;
                int8.mul(&unit, "up", l, b.ptr())?;
                k!(gpu_ltx_gelu_mul(a.ptr(), b.ptr(), c.ptr(), (l * FF) as i64, s(st)))?;
                int8.quantize(DT_BF16, PRO_PLAIN, c.ptr(), null(), 0.0, l, FF)?;
                int8.mul(&unit, "down", l, y.ptr())?;
                normed("n4")?;
                k!(gpu_ltx_add_scaled(x.ptr(), y.ptr(), self.scales[i], n, s(st)))?;
                self.ws.release(i, st)?;
                if i + 1 == LAYERS {
                    let w = put(&self.st.f32_vec("model.norm.weight", false)?)?;
                    k!(gpu_prologue_rows(DT_F32, PRO_RMS, x.ptr(), D as i64, null(), 0, 0, w.ptr(), EPS, null(), null(), x.ptr(), D as i64, m, D as i32, s(st)))?;
                }
                keep(i + 1, &crate::ltxvae::read(&x, l * D, st)?);
            }
        }
        self.park()?;
        st.sync()?;
        crate::cuda::trim_pool()?;
        ensure!(states.iter().all(|v| v.is_finite()), "the text encoder gave values that aren't numbers");
        Ok(states)
    }

    /// The states [l][D * 49] by both projections, in bf16: a row of them sums more products than int8's 32 bits hold.
    fn project(&self, states: &[half::bf16], l: usize, st: &Stream) -> Result<Vec<f32>> {
        let bytes: Vec<u8> = states.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x = DevBuf::alloc_async(bytes.len(), st)?;
        x.upload(0, &bytes, st)?;
        drop(bytes);
        const OUT: usize = DV + DA;
        let out = DevBuf::alloc_async(l * OUT * 4, st)?;
        let w = DevBuf::alloc_async(ROWS * WIDE * 2, st)?;
        for (name, n, at) in [("video", DV, 0), ("audio", DA, DV)] {
            let name = format!("text_embedding_projection.{name}_aggregate_embed");
            ensure!(self.st.info(&format!("{name}.weight"))?.shape == [n, WIDE], "{name}: unexpected size");
            let (weight, scale) = (self.st.bf16_bytes(&format!("{name}.weight"))?, (n as f32 / D as f32).sqrt());
            let bias = self.st.f32_vec(&format!("{name}.bias"), false)?;
            let b = DevBuf::alloc_async(n * 4, st)?;
            b.upload(0, &f32_bytes(&bias), st)?;
            for r in (0..n).step_by(ROWS) {
                let rows = ROWS.min(n - r);
                w.upload(0, &weight[r * WIDE * 2..][..rows * WIDE * 2], st)?;
                k!(gpu_gemm(x.ptr(), WIDE as i64, w.ptr(), WIDE as i64, out.at((at + r) * 4), OUT as i64, b.at(r * 4), l as i64, rows as i64, WIDE as i64, 1, DT_BF16, DT_F32, scale, 0.0,
                    s(st)))?;
            }
        }
        let out = crate::ltxvae::read(&out, l * OUT, st)?;
        ensure!(out.iter().all(|v| v.is_finite()), "the text projection gave values that aren't numbers");
        Ok(out)
    }

    /// Give back the VRAM its weights streamed through.
    pub fn park(&mut self) -> Result<()> {
        self.ws.replan(Plan { resident: 0, slots: 0 })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn global_layers_turn_a_quarter_of_their_pairs() {
        let (near, far) = (frequencies(4), frequencies(47));
        assert_eq!((near.len(), far.len()), (128, 256));
        assert!(near.iter().all(|f| *f > 0.0));
        assert!(far[63] > 0.0 && far[64..].iter().all(|f| *f == 0.0));
        assert_eq!(attention(5), (512, 1, true));
        assert_eq!(attention(6), (256, 8, false));
    }
}
