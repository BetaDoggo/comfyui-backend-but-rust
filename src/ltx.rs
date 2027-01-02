//! LTX 2.5: video with sound, by a transformer of 48 layers that carries two streams. The video's tokens are 4096 wide, one
//! for each 32 x 32 pixels of 8 frames, and the sound's 2048, 25 a second. In each layer a stream attends to itself, to its
//! own view of the prompt and to the other stream, where both turn by the time they share.
//!
//! Files hold the linears in NVFP4 or int8 ConvRot, with a few in bf16. Blocks are streamed as they are stored. Products
//! are in int8 behind ConvRot's rotation, which every GPU has where NVFP4's need an RTX 50: int8 weights are read where
//! they are, and the GPU decodes the others just before their product.
//! Activations are bf16.

use crate::cuda::{DevBuf, Stream};
use crate::ffi::{k, null, off, s, DT_BF16, DT_F32, P, PM, PRO_ADALN, PRO_GELU_TANH, PRO_LN_MOD, PRO_PLAIN, PRO_RMS};
use crate::lora::{Lora, Unsupported};
use crate::offload::{Layout, Plan, WeightSet};
use crate::st::{bf16_bytes, f32_bytes, Dt, SafeTensors};
use anyhow::{bail, ensure, Context as _, Result};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

const CONNECTORS: usize = 8;
/// Widths of the video's and the sound's tokens.
pub const DV: usize = 4096;
pub const DA: usize = 2048;
/// Every attention has this many heads.
const HEADS: usize = 32;
/// Channels of a token's latent, the video's and the sound's alike.
pub const VIDEO_C: usize = 128;
pub const AUDIO_C: usize = 8;
pub const AUDIO_F: usize = 16;
/// Pixels to a latent, and frames to one after the first.
pub const STRIDE: usize = 32;
pub const STRIDE_T: usize = 8;
/// Latents of sound to a second.
pub const AUDIO_LATENTS: f64 = 25.0;
pub const AUDIO_RATE: u32 = 48000;
/// The prompt's tokens and the learned ones that follow them.
pub const TEXT: usize = 1024;
const REGISTERS: usize = 128;
pub const SHIFT: f64 = 2.37;
pub const FPS: f64 = 24.0;
/// The steps the model was distilled on, at the size it makes a clip in one pass.
pub const SIGMAS: [f32; 9] = crate::samplers::LTX25;
pub const SAMPLER: &str = "euler_ancestral";

const EPS: f32 = 1e-6;
const QK_EPS: f32 = 1e-5;
const THETA: f64 = 10000.0;
/// Rows of one pass through an MLP.
const FF_ROWS: usize = 2048;
/// Rows of a stream's table: shift, scale and gate of its own attention, of its MLP and of the prompt's.
const TABLE: usize = 9;
/// and with the scales and shifts of its two parts in the attention between the streams.
const ROWS: usize = TABLE + 4;

/// A clip's latents: frames, height and width, and the sound's length.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub t: usize,
    pub h: usize,
    pub w: usize,
    pub audio: usize,
    pub fps: f64,
}

impl Shape {
    /// The clip of at least `frames` frames: 8n + 1 of them.
    pub fn new(width: usize, height: usize, frames: usize, fps: f64) -> Result<Self> {
        ensure!(width > 0 && height > 0 && width % STRIDE == 0 && height % STRIDE == 0, "LTX 2.5 needs a width and height in multiples of {STRIDE}");
        ensure!(frames > 0, "LTX 2.5 needs at least one frame");
        ensure!(fps.is_finite() && fps > 0.0 && fps <= 240.0, "{fps} frames a second");
        let t = (frames - 1).div_ceil(STRIDE_T) + 1;
        let shape = Shape { t, h: height / STRIDE, w: width / STRIDE, audio: audio_latents((t - 1) * STRIDE_T + 1, fps), fps };
        ensure!(shape.audio > 0, "a clip too short to have sound");
        Ok(shape)
    }

    pub fn frames(&self) -> usize {
        (self.t - 1) * STRIDE_T + 1
    }

    pub fn video(&self) -> usize {
        self.t * self.h * self.w
    }

    pub fn video_len(&self) -> usize {
        self.video() * VIDEO_C
    }

    pub fn audio_len(&self) -> usize {
        self.audio * AUDIO_C * AUDIO_F
    }

    /// Seconds at the middle of each latent frame, and at that of each latent of sound.
    fn seconds(&self) -> (Vec<f32>, Vec<f32>) {
        let fps = self.fps as f32;
        // the first latent holds one frame, or one window of sound, and each other a whole stride
        let frame = |i: usize| (i * STRIDE_T + 1).saturating_sub(STRIDE_T) as f32 / fps;
        let sound = |i: usize| (i * 4 + 1).saturating_sub(4) as f32 * 160.0 / 16000.0;
        ((0..self.t).map(|i| (frame(i) + frame(i + 1)) / 2.0).collect(), (0..self.audio).map(|i| (sound(i) + sound(i + 1)) / 2.0).collect())
    }
}

/// RGB from 0 to 1 cropped to a size's shape and scaled to it, as `LTXVImgToVideoInplace` does.
pub fn fill(rgb: &[f32], (w, h): (usize, usize), width: usize, height: usize) -> Result<Vec<f32>> {
    ensure!(rgb.len() == w * h * 3, "a picture that doesn't fit its size");
    let planes: Vec<f32> = (0..rgb.len()).map(|i| rgb[i % (w * h) * 3 + i / (w * h)]).collect();
    let out = crate::latent_ops::common_upscale(&planes, [1, 3, h, w], width, height, "bilinear", true)?;
    Ok((0..out.len()).map(|i| out[i % 3 * width * height + i / 3]).collect())
}

/// The latent of a clip whose first frames are the encoded `first` [128][t][h][w], and the mask of what is denoised:
/// `strength` is how much of those frames is kept.
pub fn start_from(shape: &Shape, first: &[f32], strength: f32) -> Result<(Vec<f32>, Vec<f32>)> {
    let cells = shape.h * shape.w;
    let t = first.len() / (VIDEO_C * cells);
    ensure!(t > 0 && t <= shape.t && first.len() == VIDEO_C * t * cells, "a picture's latent that doesn't fit the clip");
    let n = shape.video_len() + shape.audio_len();
    let (mut latent, mut mask) = (vec![0f32; n], vec![1f32; n]);
    for c in 0..VIDEO_C {
        let (at, len) = (c * shape.t * cells, t * cells);
        latent[at..at + len].copy_from_slice(&first[c * len..(c + 1) * len]);
        mask[at..at + len].fill(1.0 - strength);
    }
    Ok((latent, mask))
}

/// `LTXVEmptyLatentAudio`'s length for a clip.
pub fn audio_latents(frames: usize, fps: f64) -> usize {
    (frames as f64 / fps * AUDIO_LATENTS).round_ties_even() as usize
}

/// How a linear's weight is stored: NVFP4 with its scale for the whole tensor, int8 behind ConvRot's rotation with a scale
/// for each row, or bf16.
#[derive(Clone, Copy, PartialEq)]
enum Stored {
    Nvfp4(f32),
    Int8,
    Bf16,
}

/// A linear's weight [n][k].
#[derive(Clone)]
pub(crate) struct Lin {
    pub n: usize,
    pub k: usize,
    stored: Stored,
    bias: bool,
}
pub(crate) type Lins = HashMap<String, Lin>;

/// Puts the linear `name` in `l` as it is stored.
pub(crate) fn linear(l: &mut Layout, lins: &mut Lins, st: &SafeTensors, key: &str, name: &str, n: usize, k: usize) -> Result<()> {
    let weight = format!("{name}.weight");
    let i = st.info(&weight)?;
    let stored = if i.dtype == Dt::U8 {
        let scales = format!("{name}.weight_scale");
        ensure!(i.shape == [n, k / 2] && n % 128 == 0 && k % 256 == 0 && st.info(&scales)?.len == n * k / 16, "{name}: an NVFP4 weight of {:?}, not {n}x{k}", i.shape);
        l.raw(st, &format!("{key}.w"), &[weight])?;
        l.raw(st, &format!("{key}.s"), &[scales])?;
        let scale = st.f32_vec(&format!("{name}.weight_scale_2"), false)?;
        Stored::Nvfp4(*scale.first().with_context(|| format!("{name}: an NVFP4 weight without its scale"))?)
    } else if i.dtype == Dt::I8 {
        if !crate::h3::is_convrot256(st, &format!("{name}.comfy_quant")) {
            return Err(Unsupported(format!("{name}: LTX 2.5 takes int8 weights in ConvRot only, in groups of 256")).into());
        }
        let scales = format!("{name}.weight_scale");
        let si = st.info(&scales)?;
        ensure!(i.shape == [n, k] && k % 256 == 0 && si.dtype == Dt::F32 && si.numel() == n, "{name}: an int8 weight of {:?} with scales of {:?}, not {n}x{k}", i.shape, si.shape);
        l.raw(st, &format!("{key}.w"), &[weight])?;
        l.raw(st, &format!("{key}.s"), &[scales])?;
        Stored::Int8
    } else {
        if !matches!(i.dtype, Dt::BF16 | Dt::F16 | Dt::F32) {
            return Err(Unsupported(format!("{name} in {:?}: LTX 2.5 takes NVFP4, int8 ConvRot, bf16, fp16 and fp32 weights", i.dtype)).into());
        }
        ensure!(i.shape == [n, k], "{name}: a weight of {:?}, not {n}x{k}", i.shape);
        l.bf16(st, &format!("{key}.w"), &[weight])?;
        Stored::Bf16
    };
    let bias = format!("{name}.bias");
    if st.has(&bias) {
        l.bf16(st, &format!("{key}.b"), &[bias.clone()])?;
    }
    lins.insert(key.to_string(), Lin { n, k, stored, bias: st.has(&bias) });
    Ok(())
}

/// Products with stored weights in int8. Holds the weight, or two of them, and the activations of one product at a time.
pub(crate) struct Int8<'a> {
    w: [DevBuf; 2],
    ws: [DevBuf; 2],
    x: DevBuf,
    xs: DevBuf,
    st: &'a Stream,
}

impl<'a> Int8<'a> {
    /// For weights of up to `weight` values and activations of up to `acts`, in up to `rows` rows.
    pub fn new(weight: usize, acts: usize, rows: usize, st: &'a Stream) -> Result<Self> {
        let alloc = |bytes: usize| DevBuf::alloc_async(bytes, st);
        Ok(Int8 { w: [alloc(weight)?, alloc(weight)?], ws: [alloc(1 << 16)?, alloc(1 << 16)?], x: alloc(acts)?, xs: alloc(rows * 4)?, st })
    }

    pub fn bytes(weight: usize, acts: usize) -> usize {
        2 * weight + acts
    }

    /// The weight `key` of the unit at `base`, into place `to`. One stored in int8 stays in the unit.
    pub fn decode(&self, unit: &Unit, key: &str, to: usize) -> Result<()> {
        let (l, st) = (unit.lin(key)?, self.st);
        let (w, k) = (unit.at(&format!("{key}.w")), l.k);
        ensure!(l.n * k <= self.w[to].size() && l.n * 4 <= self.ws[to].size(), "{key}: a weight larger than its scratch");
        let (q, ws) = (self.w[to].ptr(), self.ws[to].ptr());
        match l.stored {
            Stored::Nvfp4(scale) => k!(gpu_nvfp4_int8(w, unit.at(&format!("{key}.s")), scale, q, ws, l.n as i32, k as i32, s(st))),
            Stored::Int8 => Ok(()),
            Stored::Bf16 => k!(gpu_convrot_requant(DT_BF16, w, q, ws, l.n as i64, k as i32, 0, s(st))),
        }
    }

    /// Quantizes `rows` rows of `k` for the products that follow. `norm` is the prologue's weight, if it has one.
    pub fn quantize(&self, dt: i32, prologue: i32, x: PM, norm: P, eps: f32, rows: usize, k: usize) -> Result<()> {
        k!(gpu_quant_rows(dt, prologue, x, k as i64, null(), 0, 0, norm, eps, null(), null(), self.x.ptr(), self.xs.ptr(), rows as i32, k as i32, 1, s(self.st)))
    }

    /// out bf16 [rows][n] = the quantized rows by the weight at `from`, which is `key`'s
    pub fn product(&self, unit: &Unit, key: &str, from: usize, rows: usize, out: PM) -> Result<()> {
        let l = unit.lin(key)?;
        let bias: P = if l.bias { unit.at(&format!("{key}.b")) } else { null() };
        let (w, ws): (P, P) = match l.stored {
            Stored::Int8 => (unit.at(&format!("{key}.w")), unit.at(&format!("{key}.s"))),
            _ => (self.w[from].ptr(), self.ws[from].ptr()),
        };
        k!(gpu_int8_gemm(self.x.ptr(), w, self.xs.ptr(), ws, bias, out, rows as i64, l.n as i64, l.k as i64, DT_BF16, s(self.st)))
    }

    pub fn mul(&self, unit: &Unit, key: &str, rows: usize, out: PM) -> Result<()> {
        self.decode(unit, key, 0)?;
        self.product(unit, key, 0, rows, out)
    }
}

/// A unit of weights in VRAM.
pub(crate) struct Unit<'a> {
    pub base: PM,
    pub layout: &'a Layout,
    pub lins: &'a Lins,
}

impl Unit<'_> {
    pub fn at(&self, key: &str) -> PM {
        off(self.base, self.layout.off(key))
    }

    fn lin(&self, key: &str) -> Result<&Lin> {
        self.lins.get(key).with_context(|| format!("no linear {key}"))
    }
}

fn attention(l: &mut Layout, lins: &mut Lins, st: &SafeTensors, key: &str, name: &str, (dq, dk): (usize, usize), inner: usize) -> Result<()> {
    linear(l, lins, st, &format!("{key}.q"), &format!("{name}.to_q"), inner, dq)?;
    linear(l, lins, st, &format!("{key}.k"), &format!("{name}.to_k"), inner, dk)?;
    linear(l, lins, st, &format!("{key}.v"), &format!("{name}.to_v"), inner, dk)?;
    linear(l, lins, st, &format!("{key}.o"), &format!("{name}.to_out.0"), dq, inner)?;
    for (key, name, shape) in [(format!("{key}.qn"), format!("{name}.q_norm.weight"), vec![inner]), (format!("{key}.kn"), format!("{name}.k_norm.weight"), vec![inner]),
        (format!("{key}.gb"), format!("{name}.to_gate_logits.bias"), vec![HEADS])] {
        ensure!(st.info(&name)?.shape == shape, "{name}: unexpected size");
        l.f32(st, &key, &name, 0.0)?;
    }
    let gate = format!("{name}.to_gate_logits.weight");
    ensure!(st.info(&gate)?.shape == [HEADS, dq], "{gate}: unexpected size");
    l.bf16(st, &format!("{key}.gw"), &[gate])
}

fn mlp(l: &mut Layout, lins: &mut Lins, st: &SafeTensors, key: &str, name: &str, d: usize) -> Result<()> {
    linear(l, lins, st, &format!("{key}.up"), &format!("{name}.net.0.proj"), 4 * d, d)?;
    linear(l, lins, st, &format!("{key}.down"), &format!("{name}.net.2"), d, 4 * d)
}

fn block(st: &SafeTensors, i: usize) -> Result<(Layout, Lins)> {
    let n = |x: &str| format!("transformer_blocks.{i}.{x}");
    let (mut l, mut lins) = (Layout::new(), Lins::new());
    attention(&mut l, &mut lins, st, "v", &n("attn1"), (DV, DV), DV)?;
    attention(&mut l, &mut lins, st, "vt", &n("attn2"), (DV, DV), DV)?;
    attention(&mut l, &mut lins, st, "a", &n("audio_attn1"), (DA, DA), DA)?;
    attention(&mut l, &mut lins, st, "at", &n("audio_attn2"), (DA, DA), DA)?;
    attention(&mut l, &mut lins, st, "av", &n("audio_to_video_attn"), (DV, DA), DA)?;
    attention(&mut l, &mut lins, st, "va", &n("video_to_audio_attn"), (DA, DV), DA)?;
    mlp(&mut l, &mut lins, st, "vf", &n("ff"), DV)?;
    mlp(&mut l, &mut lins, st, "af", &n("audio_ff"), DA)?;
    Ok((l, lins))
}

/// A connector's layer: `which` is the video's or the sound's, whose width is `d`.
fn connector(st: &SafeTensors, which: &str, i: usize, d: usize) -> Result<(Layout, Lins)> {
    let n = |x: &str| format!("{which}_embeddings_connector.transformer_1d_blocks.{i}.{x}");
    let (mut l, mut lins) = (Layout::new(), Lins::new());
    attention(&mut l, &mut lins, st, "a", &n("attn1"), (d, d), d)?;
    mlp(&mut l, &mut lins, st, "f", &n("ff"), d)?;
    Ok((l, lins))
}

/// A layer's learned shifts, scales and gates, added to what the step's time gives.
struct Tables {
    video: Vec<f32>,
    audio: Vec<f32>,
    video_text: Vec<f32>,
    audio_text: Vec<f32>,
    /// The attention between the streams: four rows that go beside `video` and `audio`, and a gate.
    video_cross: Vec<f32>,
    audio_cross: Vec<f32>,
}

impl Tables {
    fn read(st: &SafeTensors, i: usize) -> Result<Self> {
        let get = |name: &str, rows: usize, d: usize| -> Result<Vec<f32>> {
            let name = format!("transformer_blocks.{i}.{name}");
            ensure!(st.info(&name)?.shape == [rows, d], "{name}: unexpected size");
            st.f32_vec(&name, false)
        };
        Ok(Tables {
            video: get("scale_shift_table", TABLE, DV)?,
            audio: get("audio_scale_shift_table", TABLE, DA)?,
            video_text: get("prompt_scale_shift_table", 2, DV)?,
            audio_text: get("audio_prompt_scale_shift_table", 2, DA)?,
            video_cross: get("scale_shift_table_a2v_ca_video", 5, DV)?,
            audio_cross: get("scale_shift_table_a2v_ca_audio", 5, DA)?,
        })
    }
}

/// The modules that turn a time into shifts, scales and gates: their name, width and rows.
const TIMED: [(&str, usize, usize); 8] = [("adaln_single", DV, TABLE), ("audio_adaln_single", DA, TABLE), ("prompt_adaln_single", DV, 2), ("audio_prompt_adaln_single", DA, 2),
    ("av_ca_video_scale_shift_adaln_single", DV, 4), ("av_ca_audio_scale_shift_adaln_single", DA, 4), ("av_ca_a2v_gate_adaln_single", DV, 1), ("av_ca_v2a_gate_adaln_single", DA, 1)];
const VIDEO: usize = 0;
const AUDIO: usize = 1;
const VIDEO_TEXT: usize = 2;
const AUDIO_TEXT: usize = 3;
const VIDEO_CROSS: usize = 4;
const AUDIO_CROSS: usize = 5;
const VIDEO_GATE: usize = 6;
const AUDIO_GATE: usize = 7;

/// What each of `TIMED` gives for a time, and what the first two embed it as, which shifts and scales the last norms.
struct Timed {
    rows: [Vec<f32>; 8],
    embedded: [Vec<f32>; 2],
}

/// Rows of `x`, each `k` wide, by the weight and bias `name` [n][k], on the CPU. Of these weights, 840 MB in all, a clip
/// needs one row per time: reading them through a pass over the whole schedule costs less than the transfer to VRAM.
fn cpu_linear(st: &SafeTensors, name: &str, x: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
    let shape = &st.info(&format!("{name}.weight"))?.shape;
    let &[n, k] = shape.as_slice() else { bail!("{name}: unexpected size") };
    ensure!(x.iter().all(|r| r.len() == k), "{name}: rows of another width than {k}");
    let bias = st.f32_vec(&format!("{name}.bias"), false)?;
    ensure!(bias.len() == n, "{name}: a bias of {}", bias.len());
    let weight = st.bf16_bytes(&format!("{name}.weight"))?;
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let mut out = vec![0f32; n * x.len()];
    let rows = n.div_ceil(threads);
    std::thread::scope(|scope| {
        for (t, out) in out.chunks_mut(rows * x.len()).enumerate() {
            let (weight, bias) = (&weight, &bias);
            scope.spawn(move || {
                let mut row = vec![0f32; k];
                for (i, out) in out.chunks_exact_mut(x.len()).enumerate() {
                    let i = t * rows + i;
                    for (v, b) in row.iter_mut().zip(weight[i * k * 2..][..k * 2].chunks_exact(2)) {
                        *v = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
                    }
                    for (o, x) in out.iter_mut().zip(x) {
                        // sixteen sums at a time, which the compiler turns into vectors
                        let mut acc = [0f32; 16];
                        for (a, b) in row.chunks_exact(16).zip(x.chunks_exact(16)) {
                            for j in 0..16 {
                                acc[j] += a[j] * b[j];
                            }
                        }
                        *o = acc.iter().sum::<f32>() + bias[i];
                    }
                }
            });
        }
    });
    Ok((0..x.len()).map(|j| (0..n).map(|i| out[i * x.len() + j]).collect()).collect())
}

fn silu(v: &[f32]) -> Vec<f32> {
    v.iter().map(|x| x / (1.0 + (-x).exp())).collect()
}

/// Sines and cosines of a time of 0 to 1000.
fn sinusoid(t: f32) -> Vec<f32> {
    let angle = |i: usize| t * (-(THETA.ln() as f32) * i as f32 / 128.0).exp();
    (0..128).map(|i| angle(i).cos()).chain((0..128).map(|i| angle(i).sin())).collect()
}

/// How the pairs of a row turn: `axes` positions to a row, and the frequencies they share.
struct Rope {
    freqs: DevBuf,
    pos: DevBuf,
    axes: usize,
    pad: usize,
}

impl Rope {
    /// For rows `inner` wide, with positions as fractions of the longest.
    fn new(inner: usize, axes: usize, fractions: &[f32], st: &Stream) -> Result<Self> {
        let n = inner / (2 * axes);
        let freqs: Vec<f32> = (0..n).map(|i| (THETA.powf(i as f64 / (n - 1) as f64) * std::f64::consts::FRAC_PI_2) as f32).collect();
        let pos: Vec<f32> = fractions.iter().map(|f| f * 2.0 - 1.0).collect();
        let put = |v: &[f32]| -> Result<DevBuf> {
            let d = DevBuf::alloc_async(v.len() * 4, st)?;
            d.upload(0, &f32_bytes(v), st)?;
            Ok(d)
        };
        Ok(Rope { freqs: put(&freqs)?, pos: put(&pos)?, axes, pad: inner / 2 - n * axes })
    }
}

/// A prompt as the layers read it: [`TEXT`] tokens, or more in steps of the registers, for either stream.
pub struct Context {
    pub len: usize,
    video: DevBuf,
    audio: DevBuf,
}

impl Context {
    /// From [`Dit::connect`]'s values.
    pub fn new(bytes: &[u8], st: &Stream) -> Result<Self> {
        let len = bytes.len() / (2 * (DV + DA));
        let (v, a) = bytes.split_at(len * DV * 2);
        let put = |b: &[u8]| -> Result<DevBuf> {
            let d = DevBuf::alloc_async(b.len(), st)?;
            d.upload(0, b, st)?;
            Ok(d)
        };
        Ok(Context { len, video: put(v)?, audio: put(a)? })
    }
}

/// How much of each latent is denoised: 1 is all of it, 0 none. A frame's latents share a value, and so do all the sound's.
#[derive(Clone, Debug, PartialEq)]
pub struct Mask {
    pub frames: Vec<f32>,
    pub audio: f32,
}

pub struct Dit {
    st: Arc<SafeTensors>,
    globals: DevBuf,
    gl: Layout,
    blocks: WeightSet,
    lins: Vec<Lins>,
    connectors: WeightSet,
    connector_lins: Vec<Lins>,
    tables: Vec<Tables>,
    /// The last norms' shift and scale, the video's and the sound's.
    last: [Vec<f32>; 2],
    /// By the bits of a time.
    timed: HashMap<u32, Arc<Timed>>,
    pub int8_attention: bool,
    pub attn_variant: i32,
}

/// Whether a file is LTX 2.5's transformer, as its header names its tensors without a prefix.
pub fn is_ltx25(has: impl Fn(&str) -> bool) -> bool {
    has("audio_patchify_proj.weight") && has("keyframes_abs_pos_embedding") && has("transformer_blocks.0.attn1.to_gate_logits.weight")
}

/// An LTX model of another version.
pub fn is_other_ltx(has: impl Fn(&str) -> bool) -> bool {
    has("patchify_proj.weight") && has("transformer_blocks.0.attn1.to_q.weight") && has("adaln_single.linear.weight") && !has("keyframes_abs_pos_embedding")
}
pub const OTHER: &str = "an LTX video model other than LTX 2.5";

impl Dit {
    pub fn load(path: &Path, threads: usize, s0: &Stream) -> Result<Self> {
        let st = Arc::new(SafeTensors::open(path)?);
        if !is_ltx25(|k| st.has(k)) {
            if is_other_ltx(|k| st.has(k)) {
                return Err(Unsupported(format!("{}: {OTHER}", path.display())).into());
            }
            bail!("{} isn't LTX 2.5's transformer", path.display());
        }
        let mut gl = Layout::new();
        for (key, name, n, k) in [("vin", "patchify_proj", DV, VIDEO_C), ("ain", "audio_patchify_proj", DA, VIDEO_C), ("vout", "proj_out", VIDEO_C, DV),
            ("aout", "audio_proj_out", VIDEO_C, DA)] {
            ensure!(st.info(&format!("{name}.weight"))?.shape == [n, k], "{name}: unexpected size");
            gl.bf16(&st, &format!("{key}.w"), &[format!("{name}.weight")])?;
            if key.ends_with("in") {
                gl.bf16(&st, &format!("{key}.b"), &[format!("{name}.bias")])?;
            } else {
                gl.f32(&st, &format!("{key}.b"), &format!("{name}.bias"), 0.0)?;
            }
        }
        gl.bf16(&st, "first", &["keyframes_abs_pos_embedding".into()])?;
        gl.bytes("one", bf16_bytes(&[1.0; DV]));
        gl.bytes("zero", bf16_bytes(&[0.0; DV]));
        let mut host = vec![0u8; gl.size];
        gl.pack(&st, &mut host)?;
        let globals = DevBuf::alloc(gl.size)?;
        globals.upload(0, &host, s0)?;
        s0.sync()?;
        let layers = (0..).take_while(|i| st.has(&format!("transformer_blocks.{i}.scale_shift_table"))).count();
        let (layouts, lins) = (0..layers).map(|i| block(&st, i)).collect::<Result<Vec<_>>>()?.into_iter().unzip();
        let mut blocks = WeightSet::lazy("ltx blocks", st.clone(), layouts, Plan { resident: 0, slots: 2 }, threads)?;
        let (layouts, connector_lins) = [("video", DV), ("audio", DA)].into_iter().flat_map(|(w, d)| (0..CONNECTORS).map(move |i| (w, i, d)))
            .map(|(w, i, d)| connector(&st, w, i, d)).collect::<Result<Vec<_>>>()?.into_iter().unzip();
        // the second step would read them from the file again to keep them
        blocks.keep_staged_blocks();
        let mut connectors = WeightSet::lazy("ltx connectors", st.clone(), layouts, Plan { resident: 0, slots: 0 }, threads)?;
        connectors.once_per_prompt();
        if crate::cuda::pinned_remaining().is_some() {
            // a limit on page-locked RAM is better spent on what every step reads
            connectors.leave_ram_for(blocks.layouts.iter().map(|l| l.size).sum());
        }
        let tables = (0..layers).map(|i| Tables::read(&st, i)).collect::<Result<Vec<_>>>()?;
        let last = [st.f32_vec("scale_shift_table", false)?, st.f32_vec("audio_scale_shift_table", false)?];
        ensure!(last[0].len() == 2 * DV && last[1].len() == 2 * DA, "the last norms' tables have unexpected sizes");
        Ok(Dit { st, globals, gl, blocks, lins, connectors, connector_lins, tables, last, timed: HashMap::new(), int8_attention: true, attn_variant: 0 })
    }

    pub fn set_loras(&mut self, loras: &[Lora]) -> Result<()> {
        if !loras.is_empty() {
            return Err(Unsupported("LoRAs on LTX 2.5".into()).into());
        }
        Ok(())
    }

    pub fn blocks(&mut self) -> (&mut WeightSet, &SafeTensors) {
        (&mut self.blocks, &self.st)
    }

    /// Give back the VRAM the layers stream through.
    pub fn park(&mut self) -> Result<()> {
        self.blocks.replan(Plan { resident: 0, slots: 0 })
    }

    /// Bytes one evaluation takes beside the layers.
    pub fn need(shape: &Shape) -> usize {
        let (wide, acts) = Scratch::sizes(shape.video(), shape.audio, TEXT);
        // six buffers of the wider stream, with the stream itself, and int8 attention's copies of three
        6 * wide * DV * 2 + 4 * wide * DV + FF_ROWS * 4 * DV * 2 + Int8::bytes(4 * DV * DV, acts) + (128 << 20)
    }

    fn g(&self, key: &str) -> PM {
        self.globals.at(self.gl.off(key))
    }

    /// The prompt's features [n][DV + DA] as the layers read them: each stream's part, with learned tokens after them,
    /// through eight layers of its own. bf16, the video's [`TEXT`] rows and then the sound's.
    pub fn connect(&mut self, features: &[f32], st: &Stream) -> Result<Vec<u8>> {
        const WIDE: usize = DV + DA;
        let n = features.len() / WIDE;
        ensure!(n > 0 && features.len() == n * WIDE, "{} prompt features", features.len());
        let len = n.max(TEXT).div_ceil(REGISTERS) * REGISTERS;
        self.connectors.replan(Plan { resident: 0, slots: 2 })?;
        let fractions: Vec<f32> = (0..len).map(|i| i as f32 / 4096.0).collect();
        let mut out = Vec::with_capacity(len * WIDE * 2);
        let one = self.g("one");
        for (c, (which, d, at)) in [("video", DV, 0), ("audio", DA, DV)].into_iter().enumerate() {
            let name = format!("{which}_embeddings_connector.learnable_registers");
            ensure!(self.st.info(&name)?.shape == [REGISTERS, d], "{name}: unexpected size");
            let learned = self.st.f32_vec(&name, false)?;
            let rows: Vec<f32> = (0..len).flat_map(|i| if i < n { &features[i * WIDE + at..][..d] } else { &learned[i % REGISTERS * d..][..d] }).copied().collect();
            let x = DevBuf::alloc_async(len * d * 2, st)?;
            x.upload(0, &bf16_bytes(&rows), st)?;
            let y = Scratch::new(len, 0, 0, self.int8_attention, self.attn_variant, st)?;
            let rope = Rope::new(d, 1, &fractions, st)?;
            let same = DevBuf::alloc_async(len * 4, st)?;
            same.upload(0, &vec![0u8; len * 4], st)?;
            let norm = |x: &DevBuf, out: PM| -> Result<()> {
                k!(gpu_prologue_rows(DT_BF16, PRO_RMS, x.ptr(), d as i64, null(), 0, 0, null(), EPS, null(), null(), out, d as i64, len as i32, d as i32, s(st)))
            };
            let add = |y: PM| -> Result<()> { k!(gpu_add_gated_rows_bf16(x.ptr(), y, one, same.ptr(), len as i32, d as i32, s(st))) };
            for i in c * CONNECTORS..(c + 1) * CONNECTORS {
                let base = self.connectors.acquire(i, st)?;
                let unit = Unit { base, layout: &self.connectors.layouts[i], lins: &self.connector_lins[i] };
                norm(&x, y.n.ptr())?;
                add(y.attend(&unit, "a", (len, d), None, d, Some((&rope, &rope)))?)?;
                norm(&x, y.n.ptr())?;
                for r in (0..len).step_by(FF_ROWS) {
                    let rows = FF_ROWS.min(len - r);
                    y.mlp(&unit, "f", r == 0, y.n.at(r * d * 2), rows, d, y.q.at(r * d * 2))?;
                }
                add(y.q.ptr())?;
                self.connectors.release(i, st)?;
            }
            norm(&x, y.n.ptr())?;
            let mut bytes = vec![0u8; len * d * 2];
            y.n.download(0, &mut bytes, st)?;
            out.extend(bytes);
        }
        self.connectors.replan(Plan { resident: 0, slots: 0 })?;
        ensure!(out.chunks_exact(2).all(|b| half::bf16::from_le_bytes([b[0], b[1]]).is_finite()), "the prompt's connector gave values that aren't numbers");
        Ok(out)
    }

    /// Works out what the layers need for the times of a schedule, and for the parts of it that `mask` keeps.
    pub fn prepare(&mut self, sigmas: &[f32], mask: Option<&Mask>) -> Result<()> {
        let mut new: Vec<f32> = Vec::new();
        for &sigma in sigmas {
            let parts = mask.iter().flat_map(|m| m.frames.iter().chain([&m.audio])).map(|m| m * sigma);
            for t in parts.chain([sigma]) {
                if !self.timed.contains_key(&t.to_bits()) && !new.contains(&t) {
                    new.push(t);
                }
            }
        }
        if new.is_empty() {
            return Ok(());
        }
        if !self.timed.is_empty() && self.timed.len() + new.len() > 256 {
            self.timed.clear();
            return self.prepare(sigmas, mask);
        }
        let waves: Vec<Vec<f32>> = new.iter().map(|t| sinusoid(t * 1000.0)).collect();
        let mut made: Vec<Timed> = new.iter().map(|_| Timed { rows: Default::default(), embedded: Default::default() }).collect();
        for (m, (name, d, rows)) in TIMED.into_iter().enumerate() {
            let first = cpu_linear(&self.st, &format!("{name}.emb.timestep_embedder.linear_1"), &waves)?;
            let embedded = cpu_linear(&self.st, &format!("{name}.emb.timestep_embedder.linear_2"), &first.iter().map(|v| silu(v)).collect::<Vec<_>>())?;
            let out = cpu_linear(&self.st, &format!("{name}.linear"), &embedded.iter().map(|v| silu(v)).collect::<Vec<_>>())?;
            for ((t, out), embedded) in made.iter_mut().zip(out).zip(embedded) {
                ensure!(out.len() == rows * d, "{name}: unexpected size");
                t.rows[m] = out;
                if m < 2 {
                    t.embedded[m] = embedded;
                }
            }
        }
        self.timed.extend(new.iter().map(|t| t.to_bits()).zip(made.into_iter().map(Arc::new)));
        Ok(())
    }

    /// The velocity of `x`, the video's latents [128][t][h][w] and then the sound's [8][audio][16], at `sigma`.
    pub fn forward(&mut self, x: &[f32], shape: &Shape, mask: Option<&Mask>, sigma: f32, text: &Context, st: &Stream) -> Result<Vec<f32>> {
        ensure!(x.len() == shape.video_len() + shape.audio_len(), "latents that don't fit their shape");
        ensure!(mask.is_none_or(|m| m.frames.len() == shape.t), "a mask that doesn't fit the clip");
        self.prepare(&[sigma], mask)?;
        let (lv, la) = (shape.video(), shape.audio);
        let cells = shape.h * shape.w;

        // the times of the clip's frames, and the runs of tokens that share one
        let of = |t: f32| self.timed[&t.to_bits()].clone();
        let times: Vec<f32> = (0..shape.t).map(|f| mask.map_or(sigma, |m| m.frames[f] * sigma)).collect();
        let audio_time = mask.map_or(sigma, |m| m.audio * sigma);
        let mut distinct: Vec<f32> = Vec::new();
        let mut runs: Vec<Run> = Vec::new();
        for (f, t) in times.iter().enumerate() {
            let u = distinct.iter().position(|d| d == t).unwrap_or_else(|| {
                distinct.push(*t);
                distinct.len() - 1
            });
            match runs.last_mut() {
                Some(r) if r.which == u => r.rows += cells,
                _ => runs.push(Run { at: f * cells, rows: cells, which: u }),
            }
        }
        let latest = of(times.iter().copied().fold(0.0, f32::max));
        let video: Vec<Arc<Timed>> = distinct.iter().map(|t| of(*t)).collect();
        let sound = of(audio_time);
        let mods = Mods::new(&self.tables, &self.last, &video, &latest, &sound, st)?;
        let rows: Vec<i32> = runs.iter().flat_map(|r| std::iter::repeat_n((r.which * ROWS) as i32, r.rows)).collect();
        let put = |b: &[u8]| -> Result<DevBuf> {
            let d = DevBuf::alloc_async(b.len(), st)?;
            d.upload(0, b, st)?;
            Ok(d)
        };
        let ints = |v: &[i32]| -> Vec<u8> { v.iter().flat_map(|i| i.to_le_bytes()).collect() };
        // the row of the tables each token's gates start from; the gate between the streams has one for all
        let (video_rows, same) = (put(&ints(&rows))?, put(&ints(&vec![0; lv.max(la)]))?);
        let whole = [Run { at: 0, rows: la, which: 0 }];

        // latents to tokens
        let mut tokens = vec![0f32; x.len()];
        for c in 0..VIDEO_C {
            for i in 0..lv {
                tokens[i * VIDEO_C + c] = x[c * lv + i];
            }
        }
        let (from, to) = (&x[shape.video_len()..], &mut tokens[shape.video_len()..]);
        for c in 0..AUDIO_C {
            for t in 0..la {
                to[(t * AUDIO_C + c) * AUDIO_F..][..AUDIO_F].copy_from_slice(&from[(c * la + t) * AUDIO_F..][..AUDIO_F]);
            }
        }
        let tokens = put(&bf16_bytes(&tokens))?;
        let (vx, ax) = (DevBuf::alloc_async(lv * DV * 2, st)?, DevBuf::alloc_async(la * DA * 2, st)?);
        for (key, from, out, rows, d) in [("vin", 0, &vx, lv, DV), ("ain", shape.video_len() * 2, &ax, la, DA)] {
            let (w, c) = (self.g(&format!("{key}.w")), VIDEO_C as i64);
            k!(gpu_gemm(tokens.at(from), c, w, c, out.ptr(), d as i64, self.g(&format!("{key}.b")), rows as i64, d as i64, c, 1, DT_BF16, DT_BF16, 1.0, 0.0, s(st)))?;
        }
        // the clip's first frame is marked
        k!(gpu_ltx_mod(vx.ptr(), self.g("zero"), self.g("first"), vx.ptr(), cells as i64, DV as i32, s(st)))?;

        let (frame_s, sound_s) = shape.seconds();
        let middle = |i: usize| (i as f32 + 0.5) * STRIDE as f32 / 2048.0;
        let places: Vec<f32> = (0..lv).flat_map(|i| [frame_s[i / cells] / 20.0, middle(i % cells / shape.w), middle(i % shape.w)]).collect();
        let video_s: Vec<f32> = (0..lv).map(|i| frame_s[i / cells] / 20.0).collect();
        let sound_s: Vec<f32> = sound_s.iter().map(|t| t / 20.0).collect();
        let video_rope = Rope::new(DV, 3, &places, st)?;
        let (video_time, sound_time) = (Rope::new(DA, 1, &video_s, st)?, Rope::new(DA, 1, &sound_s, st)?);

        let y = Scratch::new(lv, la, text.len, self.int8_attention, self.attn_variant, st)?;
        for i in 0..self.tables.len() {
            let base = self.blocks.acquire(i, st)?;
            let unit = Unit { base, layout: &self.blocks.layouts[i], lins: &self.lins[i] };
            let m = |which: usize, row: usize| mods.at(i, which, row);
            // rows of a stream over their root mean square, by the scale and shift of their time
            let norm = |x: &DevBuf, runs: &[Run], d: usize, table: usize, scale: usize, shift: usize, out: PM| -> Result<()> {
                for r in runs {
                    let (x, out, of) = (x.at(r.at * d * 2), off(out, r.at * d * 2), r.which * ROWS);
                    k!(gpu_prologue_rows(DT_BF16, PRO_ADALN, x, d as i64, null(), 0, 0, null(), EPS, m(table, of + scale), m(table, of + shift), out, d as i64, r.rows as i32,
                        d as i32, s(st)))?;
                }
                Ok(())
            };
            let add = |x: &DevBuf, y: PM, gate: PM, rows: &DevBuf, n: usize, d: usize| -> Result<()> {
                k!(gpu_add_gated_rows_bf16(x.ptr(), y, gate, rows.ptr(), n as i32, d as i32, s(st)))
            };
            let n = y.n.ptr();
            let streams = [("v", &vx, runs.as_slice(), &video_rows, lv, DV, VIDEO, VIDEO_TEXT, &text.video, &video_rope),
                ("a", &ax, whole.as_slice(), &same, la, DA, AUDIO, AUDIO_TEXT, &text.audio, &sound_time)];
            for (key, x, runs, rows, l, d, table, prompt, context, rope) in streams {
                norm(x, runs, d, table, 1, 0, n)?;
                add(x, y.attend(&unit, key, (l, d), None, d, Some((rope, rope)))?, m(table, 2), rows, l, d)?;
                norm(x, runs, d, table, 7, 6, n)?;
                k!(gpu_ltx_mod(context.ptr(), m(prompt, 1), m(prompt, 0), y.o.ptr(), text.len as i64, d as i32, s(st)))?;
                add(x, y.attend(&unit, &format!("{key}t"), (l, d), Some((y.o.ptr(), text.len, d)), d, None)?, m(table, 8), rows, l, d)?;
            }
            // the video hears the sound, and then the sound sees the video
            norm(&vx, &runs, DV, VIDEO, TABLE, TABLE + 1, n)?;
            norm(&ax, &whole, DA, AUDIO, TABLE, TABLE + 1, y.o.ptr())?;
            let heard = y.attend(&unit, "av", (lv, DV), Some((y.o.ptr(), la, DA)), DA, Some((&video_time, &sound_time)))?;
            add(&vx, heard, m(VIDEO_GATE, 0), &same, lv, DV)?;
            norm(&ax, &whole, DA, AUDIO, TABLE + 2, TABLE + 3, n)?;
            norm(&vx, &runs, DV, VIDEO, TABLE + 2, TABLE + 3, y.o.ptr())?;
            let seen = y.attend(&unit, "va", (la, DA), Some((y.o.ptr(), lv, DV)), DA, Some((&sound_time, &video_time)))?;
            add(&ax, seen, m(AUDIO_GATE, 0), &same, la, DA)?;
            for (key, x, runs, rows, l, d, table) in [("vf", &vx, runs.as_slice(), &video_rows, lv, DV, VIDEO), ("af", &ax, &whole, &same, la, DA, AUDIO)] {
                norm(x, runs, d, table, 4, 3, n)?;
                for r in (0..l).step_by(FF_ROWS) {
                    y.mlp(&unit, key, r == 0, y.n.at(r * d * 2), FF_ROWS.min(l - r), d, y.q.at(r * d * 2))?;
                }
                add(x, y.q.ptr(), m(table, 5), rows, l, d)?;
            }
            self.blocks.release(i, st)?;
        }

        let out = DevBuf::alloc_async(x.len() * 4, st)?;
        for (key, x, runs, at, l, d, stream) in [("vout", &vx, runs.as_slice(), 0, lv, DV, 0), ("aout", &ax, &whole, shape.video_len() * 4, la, DA, 1)] {
            for r in runs {
                let (shift, scale) = mods.last(stream, r.which);
                k!(gpu_prologue_rows_b(DT_BF16, PRO_LN_MOD, x.at(r.at * d * 2), d as i64, null(), null(), EPS, scale, shift, y.n.at(r.at * d * 2), d as i64, r.rows as i32, d as i32,
                    s(st)))?;
            }
            let (w, c) = (self.g(&format!("{key}.w")), VIDEO_C as i64);
            k!(gpu_gemm(y.n.ptr(), d as i64, w, d as i64, out.at(at), c, self.g(&format!("{key}.b")), l as i64, c, d as i64, 1, DT_BF16, DT_F32, 1.0, 0.0, s(st)))?;
        }
        let tokens = crate::ltxvae::read(&out, x.len(), st)?;
        let mut v = vec![0f32; x.len()];
        for c in 0..VIDEO_C {
            for i in 0..lv {
                v[c * lv + i] = tokens[i * VIDEO_C + c];
            }
        }
        let (from, to) = (&tokens[shape.video_len()..], &mut v[shape.video_len()..]);
        for c in 0..AUDIO_C {
            for t in 0..la {
                to[(c * la + t) * AUDIO_F..][..AUDIO_F].copy_from_slice(&from[(t * AUDIO_C + c) * AUDIO_F..][..AUDIO_F]);
            }
        }
        Ok(v)
    }
}

/// Tokens in a row that share a time.
#[derive(Clone, Copy)]
struct Run {
    at: usize,
    rows: usize,
    which: usize,
}

/// A step's shifts, scales and gates for every layer, bf16 in VRAM.
struct Mods {
    d: DevBuf,
    /// Where a layer's part of each of `TIMED`'s kinds starts, in bytes, and a layer's length.
    at: [usize; 8],
    layer: usize,
    /// Where the last norms' rows start.
    last: [usize; 2],
}

impl Mods {
    /// `video` has the distinct times of the video's tokens, and `latest` is the largest of them.
    fn new(tables: &[Tables], last: &[Vec<f32>; 2], video: &[Arc<Timed>], latest: &Timed, sound: &Timed, st: &Stream) -> Result<Self> {
        let mut v: Vec<f32> = Vec::new();
        let (mut at, mut layer) = ([0; 8], 0);
        let add = |v: &mut Vec<f32>, a: &[f32], b: &[f32]| v.extend(a.iter().zip(b).map(|(a, b)| a + b));
        for (i, t) in tables.iter().enumerate() {
            let start = v.len();
            let mut mark = |which: usize, v: &Vec<f32>| at[which] = (v.len() - start) * 2;
            mark(VIDEO, &v);
            for time in video {
                add(&mut v, &t.video, &time.rows[VIDEO]);
                add(&mut v, &t.video_cross[..4 * DV], &time.rows[VIDEO_CROSS]);
            }
            mark(AUDIO, &v);
            add(&mut v, &t.audio, &sound.rows[AUDIO]);
            add(&mut v, &t.audio_cross[..4 * DA], &sound.rows[AUDIO_CROSS]);
            mark(VIDEO_TEXT, &v);
            add(&mut v, &t.video_text, &latest.rows[VIDEO_TEXT]);
            mark(AUDIO_TEXT, &v);
            add(&mut v, &t.audio_text, &sound.rows[AUDIO_TEXT]);
            // how much either stream takes from the other depends on the other's time
            mark(VIDEO_GATE, &v);
            add(&mut v, &t.video_cross[4 * DV..], &sound.rows[VIDEO_GATE]);
            mark(AUDIO_GATE, &v);
            add(&mut v, &t.audio_cross[4 * DA..], &latest.rows[AUDIO_GATE]);
            if i == 0 {
                layer = v.len() * 2;
            }
        }
        let mut ends = [0; 2];
        for (stream, times) in [video.iter().map(|t| &**t).collect::<Vec<_>>(), vec![sound]].into_iter().enumerate() {
            ends[stream] = v.len() * 2;
            let d = [DV, DA][stream];
            for time in times {
                for row in last[stream].chunks_exact(d) {
                    add(&mut v, row, &time.embedded[stream]);
                }
            }
        }
        let bytes = bf16_bytes(&v);
        let d = DevBuf::alloc_async(bytes.len(), st)?;
        d.upload(0, &bytes, st)?;
        Ok(Mods { d, at, layer, last: ends })
    }

    fn at(&self, layer: usize, which: usize, row: usize) -> PM {
        self.d.at(layer * self.layer + self.at[which] + row * TIMED[which].1 * 2)
    }

    /// The last norm's shift and scale.
    fn last(&self, stream: usize, which: usize) -> (PM, PM) {
        let row = [DV, DA][stream] * 2;
        let at = self.last[stream] + which * 2 * row;
        (self.d.at(at), self.d.at(at + row))
    }
}

/// What an attention and an MLP work in.
struct Scratch<'a> {
    int8: Int8<'a>,
    /// The normalized rows a layer reads, and q, which a result takes the place of.
    n: DevBuf,
    q: DevBuf,
    kk: DevBuf,
    v: DevBuf,
    /// Attention's output, and before it the other stream's rows.
    o: DevBuf,
    logits: DevBuf,
    hidden: DevBuf,
    /// For int8 attention, or flash attention's scores.
    ws: DevBuf,
    flash: Option<i32>,
    st: &'a Stream,
}

impl<'a> Scratch<'a> {
    /// The most rows a buffer holds, and the most quantized values.
    fn sizes(lv: usize, la: usize, text: usize) -> (usize, usize) {
        let wide = lv.max(text).max(la.div_ceil(DV / DA));
        (wide, (wide * DV).max(FF_ROWS * 4 * DV))
    }

    fn new(lv: usize, la: usize, text: usize, int8: bool, variant: i32, st: &'a Stream) -> Result<Self> {
        let (wide, acts) = Self::sizes(lv, la, text);
        let alloc = |bytes: usize| DevBuf::alloc_async(bytes, st);
        let row = || alloc(wide * DV * 2);
        let pairs = [(lv, lv, DV), (lv, text, DV), (la, la, DA), (la, text, DA), (lv, la, DA), (la, lv, DA)];
        let scores = if int8 {
            pairs.iter().filter(|(q, k, _)| *q > 0 && *k > 0).map(|(q, k, inner)| unsafe {
                crate::ffi::gpu_int8_attn_workspace_d(1, HEADS as i32, HEADS as i32, *q as i32, *k as i32, (inner / HEADS) as i32)
            } as usize).max().unwrap_or(0)
        } else {
            lv.max(la) * HEADS * 4
        };
        Ok(Scratch {
            int8: Int8::new(4 * DV * DV, acts, lv.max(la).max(text).max(FF_ROWS), st)?,
            n: row()?, q: row()?, kk: row()?, v: row()?, o: row()?,
            logits: alloc(lv.max(la) * HEADS * 4)?,
            hidden: alloc(FF_ROWS * 4 * DV * 2)?,
            ws: alloc(scores)?,
            flash: (!int8).then_some(variant),
            st,
        })
    }

    /// Attention `key` of the rows [lq][dq] at `n` over `other` [lk][dk], or over themselves. The result, [lq][dq], is at
    /// `q`. Each head's share of it is scaled by a gate from the rows it came from.
    fn attend(&self, unit: &Unit, key: &str, (lq, dq): (usize, usize), other: Option<(PM, usize, usize)>, inner: usize, ropes: Option<(&Rope, &Rope)>) -> Result<PM> {
        let (st, d) = (self.st, inner / HEADS);
        let (kv, lk, dk) = other.unwrap_or((self.n.ptr(), lq, dq));
        let w = |x: &str| unit.at(&format!("{key}.{x}"));
        let (i, h) = (&self.int8, HEADS as i32);
        i.quantize(DT_BF16, PRO_PLAIN, self.n.ptr(), null(), 0.0, lq, dq)?;
        i.mul(unit, &format!("{key}.q"), lq, self.q.ptr())?;
        k!(gpu_gemm(self.n.ptr(), dq as i64, w("gw"), dq as i64, self.logits.ptr(), HEADS as i64, w("gb"), lq as i64, HEADS as i64, dq as i64, 1, DT_BF16, DT_F32, 1.0, 0.0,
            s(st)))?;
        if other.is_some() {
            i.quantize(DT_BF16, PRO_PLAIN, kv, null(), 0.0, lk, dk)?;
        }
        i.mul(unit, &format!("{key}.k"), lk, self.kk.ptr())?;
        i.mul(unit, &format!("{key}.v"), lk, self.v.ptr())?;
        for (x, norm, rows, rope) in [(&self.q, "qn", lq, ropes.map(|r| r.0)), (&self.kk, "kn", lk, ropes.map(|r| r.1))] {
            // without places, every pair is among those that stay
            let (freqs, pos, axes, pad) = rope.map_or((null(), null(), 1, inner / 2), |r| (r.freqs.ptr() as P, r.pos.ptr() as P, r.axes, r.pad));
            k!(gpu_ltx_qk(x.ptr(), inner as i64, w(norm), QK_EPS, freqs, pos, rows as i32, 1, inner as i32, d as i32, pad as i32, axes as i32, inner as i32 / 2, 1, s(st)))?;
        }
        let (rows, heads, scale) = (inner as i64, d as i64, 1.0 / (d as f32).sqrt());
        let (q, kk, v, o) = (self.q.ptr(), self.kk.ptr(), self.v.ptr(), self.o.ptr());
        let (bq, bk, lq32, lk32) = (lq as i64 * rows, lk as i64 * rows, lq as i32, lk as i32);
        if let Some(variant) = self.flash {
            k!(gpu_flash_attn_d(q, kk, v, o, self.ws.ptr(), 1, lq32, lk32, h, h, d as i32, bq, rows, heads, bk, rows, heads, bk, rows, heads, bq, rows, heads, scale, variant,
                s(st)))?;
        } else {
            k!(gpu_int8_attn_d(q, kk, v, o, self.ws.ptr(), 1, lq32, lk32, h, h, d as i32, bq, rows, heads, bk, rows, heads, bk, rows, heads, bq, rows, heads, scale, s(st)))?;
        }
        k!(gpu_ltx_gate(o, self.logits.ptr(), lq as i64, h, d as i32, s(st)))?;
        i.quantize(DT_BF16, PRO_PLAIN, o, null(), 0.0, lq, inner)?;
        i.mul(unit, &format!("{key}.o"), lq, q)?;
        Ok(q)
    }

    /// The MLP `key` of `rows` rows of `d`. Both its weights stay decoded between passes, and `first` decodes them.
    #[allow(clippy::too_many_arguments)]
    fn mlp(&self, unit: &Unit, key: &str, first: bool, x: PM, rows: usize, d: usize, out: PM) -> Result<()> {
        let (up, down, i) = (format!("{key}.up"), format!("{key}.down"), &self.int8);
        if first {
            i.decode(unit, &up, 0)?;
            i.decode(unit, &down, 1)?;
        }
        i.quantize(DT_BF16, PRO_PLAIN, x, null(), 0.0, rows, d)?;
        i.product(unit, &up, 0, rows, self.hidden.ptr())?;
        i.quantize(DT_BF16, PRO_GELU_TANH, self.hidden.ptr(), null(), 0.0, rows, 4 * d)?;
        i.product(unit, &down, 1, rows, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clips_measure_as_comfyui_counts_them() {
        let s = Shape::new(768, 512, 97, 24.0).unwrap();
        assert_eq!((s.t, s.h, s.w, s.audio, s.frames()), (13, 16, 24, 101, 97));
        // a length between two clips takes the longer
        assert_eq!(Shape::new(64, 64, 10, 24.0).unwrap().frames(), 17);
        assert!(Shape::new(768, 500, 97, 24.0).is_err());
        assert!(Shape::new(768, 512, 0, 24.0).is_err());
        assert!(Shape::new(768, 512, 97, f64::NAN).is_err());
    }

    #[test]
    fn latents_are_timed_by_their_middle() {
        let (video, sound) = Shape::new(64, 64, 17, 24.0).unwrap().seconds();
        // frame 0, frames 1 to 8 and frames 9 to 16
        assert_eq!(video, [0.5 / 24.0, (1.0 / 24.0 + 9.0 / 24.0) / 2.0, (9.0 / 24.0 + 17.0 / 24.0) / 2.0]);
        assert!((sound[0] - 0.005).abs() < 1e-7 && (sound[1] - 0.03).abs() < 1e-7, "{sound:?}");
    }

    #[test]
    fn times_start_with_cosines() {
        let w = sinusoid(0.0);
        assert!(w[..128].iter().all(|v| *v == 1.0) && w[128..].iter().all(|v| *v == 0.0));
        assert!((sinusoid(1000.0)[0] - 1000f32.cos()).abs() < 1e-5);
    }

    /// One weight in bf16, and the int8 ConvRot that a file would hold of it, give the same products.
    #[test]
    fn stored_int8_multiplies_as_what_it_was_made_from() {
        crate::cuda::init(0).unwrap();
        let st = Stream::new().unwrap();
        let (n, k, rows) = (128usize, 512usize, 5usize);
        let noise = |i: usize| ((i as u32).wrapping_mul(2654435761) >> 16) as f32 / 65536.0 - 0.5;
        let weight = bf16_bytes(&(0..n * k).map(|i| noise(i) * (1.0 + (i / k) as f32)).collect::<Vec<_>>());
        let up = |b: &[u8]| {
            let d = DevBuf::alloc_async(b.len(), &st).unwrap();
            d.upload(0, b, &st).unwrap();
            d
        };
        let down = |d: &DevBuf, len: usize| {
            let mut v = vec![0u8; len];
            d.download(0, &mut v, &st).unwrap();
            v
        };
        let (w, q, scales) = (up(&weight), DevBuf::alloc_async(n * k, &st).unwrap(), DevBuf::alloc_async(n * 4, &st).unwrap());
        k!(gpu_convrot_requant(DT_BF16, w.ptr(), q.ptr(), scales.ptr(), n as i64, k as i32, 0, s(&st))).unwrap();
        let (q, scales) = (down(&q, n * k), down(&scales, n * 4));

        let quant = |rotated: bool| format!(r#"{{"format": "int8_tensorwise", "convrot": {rotated}, "convrot_groupsize": 256}}"#);
        let mut file = SafeTensors::default();
        let mut tensors = vec![("plain.weight".to_string(), Dt::BF16, vec![n, k])];
        for name in ["int8", "straight"] {
            tensors.push((format!("{name}.weight"), Dt::I8, vec![n, k]));
            tensors.push((format!("{name}.weight_scale"), Dt::F32, vec![n, 1]));
            tensors.push((format!("{name}.comfy_quant"), Dt::U8, vec![quant(name == "int8").len()]));
        }
        file.add_memory(tensors, |_, name, dst| {
            dst.copy_from_slice(match name {
                "plain.weight" => &weight,
                _ if name.ends_with(".weight") => &q,
                _ if name.ends_with("_scale") => &scales,
                _ => return Ok(dst.copy_from_slice(quant(name.starts_with("int8")).as_bytes())),
            });
            Ok(())
        }).unwrap();

        let (mut l, mut lins) = (Layout::new(), Lins::new());
        linear(&mut l, &mut lins, &file, "a", "plain", n, k).unwrap();
        linear(&mut l, &mut lins, &file, "b", "int8", n, k).unwrap();
        assert!(linear(&mut l, &mut lins, &file, "c", "straight", n, k).unwrap_err().is::<Unsupported>());
        let mut image = vec![0u8; l.size];
        l.pack(&file, &mut image).unwrap();
        let base = up(&image);
        let unit = Unit { base: base.ptr(), layout: &l, lins: &lins };
        let x = up(&bf16_bytes(&(0..rows * k).map(|i| noise(i + 7)).collect::<Vec<_>>()));
        let int8 = Int8::new(n * k, rows * k, rows, &st).unwrap();
        int8.quantize(DT_BF16, PRO_PLAIN, x.ptr(), null(), 0.0, rows, k).unwrap();
        let of = |key: &str| {
            let out = DevBuf::alloc_async(rows * n * 2, &st).unwrap();
            int8.mul(&unit, key, rows, out.ptr()).unwrap();
            down(&out, rows * n * 2)
        };
        // first, while the scratch holds no weight that it could read by mistake
        let stored = of("b");
        assert!(stored.iter().any(|b| *b != 0));
        assert!(stored == of("a"));
    }

    /// The int8 made of an NVFP4 weight in one go is, to the byte, what comes of decoding it to floats first.
    #[test]
    fn nvfp4_becomes_the_int8_that_its_floats_do() {
        crate::cuda::init(0).unwrap();
        let st = Stream::new().unwrap();
        let mut state = 1u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 40) as u32
        };
        let buf = |bytes: usize| DevBuf::alloc_async(bytes, &st).unwrap();
        let down = |d: &DevBuf, len: usize| {
            let mut v = vec![0u8; len];
            d.download(0, &mut v, &st).unwrap();
            v
        };
        // the widths of the transformer and of the text encoder
        for (n, k, scale) in [(128usize, 256usize, 0.0123f32), (384, 2048, 3.1e-5), (256, 3840, 0.7), (128, 15360, 1.9e-3), (128, 16384, 2.4e-4)] {
            let mut codes: Vec<u8> = (0..n * k / 2).map(|_| next() as u8).collect();
            // a row of zeros still gets a scale; the scales run over all of E4M3's finite values
            codes[k / 2..k].fill(0);
            let blocks: Vec<u8> = (0..n * k / 16).map(|_| (next() % 0x7f) as u8).collect();
            let (q, sf) = (buf(codes.len()), buf(blocks.len()));
            q.upload(0, &codes, &st).unwrap();
            sf.upload(0, &blocks, &st).unwrap();
            let (floats, want, want_s, got, got_s) = (buf(n * k * 4), buf(n * k), buf(n * 4), buf(n * k), buf(n * 4));
            k!(gpu_nvfp4_dequant(q.ptr(), sf.ptr(), scale, null(), floats.ptr(), n as i64, k as i32, s(&st))).unwrap();
            k!(gpu_convrot_requant(DT_F32, floats.ptr(), want.ptr(), want_s.ptr(), n as i64, k as i32, 0, s(&st))).unwrap();
            k!(gpu_nvfp4_int8(q.ptr(), sf.ptr(), scale, got.ptr(), got_s.ptr(), n as i32, k as i32, s(&st))).unwrap();
            assert!(down(&got_s, n * 4) == down(&want_s, n * 4), "{n}x{k}: other scales");
            let (got, want) = (down(&got, n * k), down(&want, n * k));
            let off = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            assert_eq!(off, 0, "{n}x{k}: values that differ, of {}", n * k);
            assert!(want.iter().any(|v| *v == 127 || *v == 129));
        }
    }
}
