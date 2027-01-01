//! T5-XXL's encoder, FLUX.1's text encoder, computed in float32 as ComfyUI runs text encoders.
//!
//! It runs once per prompt, so no weight stays in VRAM and none is copied in RAM: each matrix goes from the file's mapping
//! to the device as it is stored, is expanded to float32 there, and is let go after its product. LoRAs are added to it there
//! too, each time, and not requantized as ComfyUI does.
//!
//! A layer is self attention with a relative position bias (the first layer's table, which every layer adds to its logits,
//! and no scaling of them) and a GELU-gated MLP, each behind an RMSNorm. FLUX.1 reads the last layer's normed output, its
//! prompts padded to 256 tokens that nothing masks.

use crate::cuda::{memcpy_d2d, DevBuf, Stream};
use crate::ffi::{k, null, off, s, DT_BF16, DT_F16, DT_F32, PM, PRO_RMS};
use crate::lora::{self, Arch, Lora, Patches, State, Unsupported};
use crate::st::{f32_bytes, Dt, SafeTensors};
use anyhow::{bail, ensure, Context, Result};

pub const D: usize = 4096;
const FF: usize = 10240;
const H: usize = 64;
const HD: usize = 64;
const EPS: f32 = 1e-6;
const BUCKETS: usize = 32;
const MAX_DISTANCE: f32 = 128.0;
/// Shorter prompts are padded to this.
pub const MIN_TOKENS: usize = 256;
pub const PAD: u32 = 0;

const PROJ: [&str; 7] = ["layer.0.SelfAttention.q", "layer.0.SelfAttention.k", "layer.0.SelfAttention.v", "layer.0.SelfAttention.o",
    "layer.1.DenseReluDense.wi_0", "layer.1.DenseReluDense.wi_1", "layer.1.DenseReluDense.wo"];

extern "C" {
    fn gpu_mul_f32(x: PM, y: crate::ffi::P, n: i64, s: PM) -> i32;
}

/// The prefix of T5-XXL's tensors in a file, a text encoder's own or a checkpoint's. `shape` gives a tensor's.
pub fn prefix<'a>(mut names: impl Iterator<Item = &'a String>, shape: impl Fn(&str) -> Option<Vec<usize>>) -> Option<String> {
    let first = "encoder.block.0.layer.0.SelfAttention.q.weight";
    names.find_map(|n| n.strip_suffix(first).filter(|_| shape(n).is_some_and(|s| s == [H * HD, D])).map(str::to_string))
        .filter(|p| shape(&format!("{p}encoder.block.0.layer.1.DenseReluDense.wi_1.weight")).is_some())
}

/// `T5Attention._relative_position_bucket` of a key `distance` tokens after the query, both ways.
fn bucket(distance: i64) -> usize {
    let half = BUCKETS / 2;
    let exact = half / 2;
    let n = distance.unsigned_abs() as usize;
    let near = if n < exact {
        n
    } else {
        let far = (n as f32 / exact as f32).ln() / (MAX_DISTANCE / exact as f32).ln() * (half - exact) as f32;
        (exact + far as usize).min(half - 1)
    };
    near + if distance > 0 { half } else { 0 }
}

/// How a matrix goes to float32 on the device.
enum Stored {
    /// float8_e4m3fn with one scale
    Fp8(f32),
    Float(i32),
    /// int8 ConvRot in groups of 256
    Int8,
}

pub struct T5 {
    st: SafeTensors,
    pre: String,
    layers: usize,
    /// The bias table, [BUCKETS][H]
    bias: Vec<f32>,
    patches: Option<Patches>,
    lora: State,
}

fn stored(st: &SafeTensors, name: &str) -> Option<Stored> {
    let w = st.info(&format!("{name}.weight")).ok()?;
    let scale = format!("{name}.weight_scale");
    match w.dtype {
        Dt::F8 if !st.has(&scale) => Some(Stored::Fp8(1.0)),
        Dt::F8 => st.f32_vec(&scale, false).ok().filter(|v| v.len() == 1).map(|v| Stored::Fp8(v[0])),
        Dt::F16 => Some(Stored::Float(DT_F16)),
        Dt::BF16 => Some(Stored::Float(DT_BF16)),
        Dt::F32 => Some(Stored::Float(DT_F32)),
        _ => None,
    }
}

impl T5 {
    pub fn load(mut st: SafeTensors, s0: &Stream) -> Result<Self> {
        let pre = prefix(st.tensors.keys(), |k| st.info(k).ok().map(|i| i.shape.clone())).context("not a T5-XXL text encoder")?;
        let blocks = format!("{pre}encoder.block.");
        // what isn't expanded from the file as it is, in the one int8 format the kernels read
        let other: Vec<String> = crate::formats::layers(&st, &blocks, &PROJ).into_iter().filter(|n| stored(&st, n).is_none()).collect();
        crate::formats::to_int8(&mut st, "T5", &other, s0)?;
        let small: Vec<String> = st.tensors.iter().filter(|(n, i)| n.starts_with(&pre) && n.ends_with(".weight")
            && (n.contains("shared") || n.contains("relative_attention_bias") || n.contains("layer_norm")) && !matches!(i.dtype, Dt::F16 | Dt::BF16 | Dt::F32))
            .map(|(n, _)| n.clone()).collect();
        crate::formats::to_bf16(&mut st, "T5", &small, s0)?;
        let layers = (0..).take_while(|i| st.has(&format!("{blocks}{i}.{}.weight", PROJ[0]))).count();
        let bias = st.f32_vec(&format!("{blocks}0.layer.0.SelfAttention.relative_attention_bias.weight"), false)?;
        ensure!(bias.len() == BUCKETS * H, "a relative attention bias of {} values", bias.len());
        Ok(T5 { st, pre, layers, bias, patches: None, lora: State::default() })
    }

    /// Make the encoder run with `loras`; which CLIPs are beside it is as in [`Arch::T5`]. Returns true if that changes anything.
    pub fn apply_loras(&mut self, loras: &[Lora], (clip_l, clip_g): (bool, bool), s0: &Stream) -> Result<bool> {
        if self.lora.matches(loras) {
            return Ok(false);
        }
        let picked = Patches::read(Arch::T5 { clip_l, clip_g }, &self.st, &self.pre, loras, &|_| true)?;
        if let Some(t) = picked.tensors().find(|t| !PROJ.iter().any(|p| t.ends_with(&format!(".{p}.weight")))) {
            return Err(Unsupported(format!("LoRAs that change T5's {t} (its attention's and MLP's projections run)")).into());
        }
        let changed = lora::rebuild(Arch::T5 { clip_l, clip_g }, &self.st, &self.pre, &mut self.lora, loras, &|_| true, s0, |_, _| Ok(()))?;
        if changed {
            self.patches = Some(picked);
        }
        Ok(changed)
    }

    /// The matrix `name` of block `i` as float32 [n, kk] in `out`; `raw` holds it as stored on the way.
    fn weight(&self, i: usize, name: &str, (n, kk): (usize, usize), raw: &DevBuf, into: &DevBuf, st: &Stream) -> Result<()> {
        let out = into.ptr();
        let name = format!("{}encoder.block.{i}.{name}", self.pre);
        let key = format!("{name}.weight");
        let info = self.st.info(&key)?;
        ensure!(info.shape == [n, kk], "{key}: {:?}, expected [{n}, {kk}]", info.shape);
        let bytes = self.st.bytes(&key)?;
        let values = (n * kk) as i64;
        match stored(&self.st, &name).unwrap_or(Stored::Int8) {
            Stored::Fp8(scale) => {
                raw.upload(0, bytes, st)?;
                k!(gpu_e4m3_to_f32(raw.ptr(), out, values, scale, s(st)))?;
            }
            Stored::Float(DT_F32) => {
                // straight to its place
                let size = bytes.len();
                for at in (0..size).step_by(raw.size()) {
                    let part = raw.size().min(size - at);
                    raw.upload(0, &bytes[at..at + part], st)?;
                    memcpy_d2d(off(out, at), raw.ptr(), part, st)?;
                }
            }
            Stored::Float(dt) => {
                raw.upload(0, bytes, st)?;
                k!(gpu_cast(dt, DT_F32, raw.ptr(), out, values, s(st)))?;
            }
            Stored::Int8 => {
                raw.upload(0, bytes, st)?;
                let scales = self.st.bytes(&format!("{name}.weight_scale"))?;
                let sc = DevBuf::alloc_async(scales.len(), st)?;
                sc.upload(0, scales, st)?;
                k!(gpu_convrot_dequant(DT_F32, raw.ptr(), sc.ptr(), out, n as i64, kk as i32, s(st)))?;
            }
        }
        self.st.evict(&key);
        match &self.patches {
            Some(p) => p.add_to(&key[self.pre.len()..], into, &[n, kk], st),
            None => Ok(()),
        }
    }

    fn vector(&self, name: &str, st: &Stream) -> Result<DevBuf> {
        let v = self.st.f32_vec(&format!("{}encoder.{name}.weight", self.pre), false)?;
        ensure!(v.len() == D, "{name}: {} values", v.len());
        let b = DevBuf::alloc_async(D * 4, st)?;
        b.upload(0, &f32_bytes(&v), st)?;
        Ok(b)
    }

    /// The last layer's normed output of `ids`, f32 [tokens, 4096].
    pub fn encode(&self, ids: &[u32], st: &Stream) -> Result<DevBuf> {
        let l = ids.len();
        if l == 0 {
            bail!("no tokens for T5");
        }
        let table = format!("{}shared.weight", self.pre);
        let table = if self.st.has(&table) { table } else { format!("{}encoder.embed_tokens.weight", self.pre) };
        let info = self.st.info(&table)?;
        ensure!(info.shape.len() == 2 && info.shape[1] == D && ids.iter().all(|&t| (t as usize) < info.shape[0]), "{table}: {:?}", info.shape);
        let (row, all) = (D * info.dtype.size(), self.st.bytes(&table)?);
        let rows: Vec<u8> = ids.iter().flat_map(|&t| all[t as usize * row..][..row].iter().copied()).collect();
        let raw = DevBuf::alloc_async((FF * D * 2).max(rows.len()), st)?;
        let x = DevBuf::alloc_async(l * D * 4, st)?;
        raw.upload(0, &rows, st)?;
        let dt = match info.dtype {
            Dt::F16 => DT_F16,
            Dt::BF16 => DT_BF16,
            _ => DT_F32,
        };
        if dt == DT_F32 {
            memcpy_d2d(x.ptr(), raw.ptr(), rows.len(), st)?;
        } else {
            k!(gpu_cast(dt, DT_F32, raw.ptr(), x.ptr(), (l * D) as i64, s(st)))?;
        }

        let mut bias = vec![0f32; H * l * l];
        for q in 0..l {
            for key in 0..l {
                let b = bucket(key as i64 - q as i64);
                for h in 0..H {
                    bias[(h * l + q) * l + key] = self.bias[b * H + h];
                }
            }
        }
        let bias_d = DevBuf::alloc_async(bias.len() * 4, st)?;
        bias_d.upload(0, &f32_bytes(&bias), st)?;
        let logits = DevBuf::alloc_async(bias.len() * 4, st)?;
        let w = DevBuf::alloc_async(FF * D * 4, st)?;
        let buf = |n: usize| DevBuf::alloc_async(l * n * 4, st);
        let (n, q, key, v) = (buf(D)?, buf(D)?, buf(D)?, buf(D)?);
        let (up, gate) = (buf(FF)?, buf(FF)?);
        let (li, di, hd) = (l as i64, D as i64, HD as i64);
        let norm = |weight: &DevBuf, out: &DevBuf| -> Result<()> {
            k!(gpu_prologue_rows(DT_F32, PRO_RMS, x.ptr(), di, null(), 0, 0, weight.ptr(), EPS, null(), null(), out.ptr(), di, l as i32, D as i32, s(st)))
        };
        // `out` = `a` through the weight, plus `beta` times itself
        let lin = |i: usize, name: &str, a: &DevBuf, out: &DevBuf, (to, from): (usize, usize), beta: f32| -> Result<()> {
            self.weight(i, name, (to, from), &raw, &w, st)?;
            k!(gpu_gemm(a.ptr(), from as i64, w.ptr(), from as i64, out.ptr(), to as i64, null(), li, to as i64, from as i64, 1, DT_F32, DT_F32, 1.0, beta, s(st)))
        };
        for i in 0..self.layers {
            norm(&self.vector(&format!("block.{i}.layer.0.layer_norm"), st)?, &n)?;
            for (p, out) in PROJ[..3].iter().zip([&q, &key, &v]) {
                lin(i, p, &n, out, (D, D), 0.0)?;
            }
            memcpy_d2d(logits.ptr(), bias_d.ptr(), bias_d.size(), st)?;
            for h in 0..H {
                let head = |b: &DevBuf| off(b.ptr(), h * HD * 4);
                k!(gpu_gemm(head(&q), di, head(&key), di, off(logits.ptr(), h * l * l * 4), li, null(), li, li, hd, 1, DT_F32, DT_F32, 1.0, 1.0, s(st)))?;
            }
            k!(gpu_softmax_f32(logits.ptr(), (H * l) as i32, l as i32, 1.0, s(st)))?;
            for h in 0..H {
                let head = |b: &DevBuf| off(b.ptr(), h * HD * 4);
                k!(gpu_gemm(off(logits.ptr(), h * l * l * 4), li, head(&v), di, head(&n), di, null(), li, hd, li, 0, DT_F32, DT_F32, 1.0, 0.0, s(st)))?;
            }
            lin(i, PROJ[3], &n, &x, (D, D), 1.0)?;
            norm(&self.vector(&format!("block.{i}.layer.1.layer_norm"), st)?, &n)?;
            lin(i, PROJ[4], &n, &gate, (FF, D), 0.0)?;
            lin(i, PROJ[5], &n, &up, (FF, D), 0.0)?;
            k!(gpu_gelu_f32(gate.ptr(), (l * FF) as i64, 1, s(st)))?;
            crate::ffi::ok(unsafe { gpu_mul_f32(gate.ptr(), up.ptr(), (l * FF) as i64, s(st)) }, "gpu_mul_f32")?;
            lin(i, PROJ[6], &gate, &x, (D, FF), 1.0)?;
        }
        norm(&self.vector("final_layer_norm", st)?, &n)?;
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `T5Attention._relative_position_bucket` of -200, -128, ..., 200.
    #[test]
    fn buckets_match_comfy() {
        let at = [-200, -128, -64, -20, -9, -8, -7, -1, 0, 1, 7, 8, 9, 20, 64, 128, 200];
        assert_eq!(at.map(bucket), [15, 15, 14, 10, 8, 8, 7, 1, 0, 17, 23, 24, 24, 26, 30, 31, 31]);
    }
}
