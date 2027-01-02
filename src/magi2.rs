//! MAGI-2 cut down to a few of its experts (tools/magi2_prune.py): video with sound from a prompt, by a single
//! stream of 40 layers over the video's, the audio's and the prompt's tokens.
//!
//! The full model sends every token to 8 of 256 experts in each of 16 heads. A file that keeps 8 a head leaves the routing
//! only to weigh them: a head's experts are two dense matrices, and every token runs the same 27B weights. One that keeps
//! more, 32 for instance, is routed as the full model is, over what is left: every token runs every expert, 8 at a time,
//! and those it isn't routed to weigh nothing. The full model is refused.
//!
//! Every token carries four residual streams of 6144 (hyper-connections): each branch reads a weighted sum of them, and
//! its output is spread back over them while they mix. Layers 0, 1, 38 and 39 have a weight per modality and a dense MLP;
//! the others share theirs but for a small expert per modality. Attention is 64 query heads on 8 key and value heads,
//! with a learned sink a head that takes part of the softmax, which needs the scores' log-sum-exp: flash attention only.
//!
//! # Switched off
//!
//! Nothing runs without `MAGI2_UNLOCK=1` (see [`LOCKED`]). To take it up again on a PC with more memory:
//! * The pruning is what ruins the picture, not the port. Given a real picture's latents with noise added, the authors' own
//!   layers recovered no more of it with 8 experts a head than with none, whether those were the ones with the highest
//!   router bias or the ones the routers ask for most, so another choice of 8 isn't worth trying. More experts are.
//! * tools/magi2_prune.py keeps as many a head as its `--experts` file lists, the same number in every layer. The loader
//!   takes any multiple of 8 up to 256, and the SwarmUI extension's `IsMagi2` only 8 or 32. The default source lacks some of
//!   the most important experts; a fuller one goes in `--source`.
//! * Routing among more than 8 (`route_kernel`, `Layer::head`) has no result checked against the authors' code. Start
//!   there, with one layer's output beside theirs.
//! * Every token runs every expert that is kept, so the time of a step grows with their number. Past 32 or so, gather each
//!   expert's tokens and run only those, as the authors do.
//! * A layer's experts are decoded from their 2-bit codes again at each pass, and layers stream from the file. With the RAM or
//!   VRAM to hold them, keep them instead.

use crate::cuda::{memcpy_2d_d2d, DevBuf, Stream};
use crate::ffi::{k, null, off, s, DT_BF16, DT_F32, P, PM, PRO_PLAIN, PRO_RMS};
use crate::lora::{Lora, Unsupported};
use crate::offload::{Layout, Plan, WeightSet};
use crate::st::{bf16_bytes, f32_bytes, Dt, SafeTensors};
use anyhow::{bail, ensure, Context as _, Result};
use std::path::Path;
use std::sync::Arc;

/// The `magi2` metadata of a file tools/magi2_prune.py wrote: with 8 experts a head, or with more to route among.
pub const FORMAT: &str = "magi2-one-set-v1";
pub const ROUTED: &str = "magi2-routed-v1";

pub const LAYERS: usize = 40;
const F: usize = 6144;
const STREAMS: usize = 4;
/// A token's residual: its streams side by side.
const WIDE: usize = STREAMS * F;
const LOGITS: usize = 2 * STREAMS + STREAMS * STREAMS;
const HQ: usize = 64;
const HKV: usize = 8;
const HD: usize = 128;
const QKV: usize = (HQ + 2 * HKV) * HD;
const ATT: usize = HQ * HD;
/// The dense MLPs of the layers with a weight per modality.
const FF: usize = 16384;
/// The expert every token shares, and the one of its modality.
const SHARED: usize = 2048;
/// The routed experts: heads of this many channels each, and experts of this width. Each token uses `EXPERTS` of a head's,
/// and they run that many at a time.
const HEADS: usize = 16;
const EXPERTS: usize = 8;
const DH: usize = 512;
const EFF: usize = 2048;
const MID: usize = HEADS * DH;
const EPS: f32 = 1e-6;
/// Rows of one pass through a layer's linears, whatever their modality. A pass decodes the weights again, so a short clip
/// takes one: about 400 MB of activations.
const ROWS: usize = 2048;
/// Rows of one pass over the four streams in f32.
const WIDE_ROWS: usize = 1024;

pub const VIDEO_C: usize = 48;
pub const AUDIO_C: usize = 64;
pub const TEXT_C: usize = 5120;
/// Channels of the residual that hold the token's time.
const TIME: usize = 64;
/// Pixels to a latent, and frames to one after the first.
pub const STRIDE: usize = 16;
pub const STRIDE_T: usize = 4;
pub const AUDIO_RATE: u32 = 44100;
pub const AUDIO_HOP: usize = 1024;

pub const SHIFT_VIDEO: f64 = 7.0;
pub const SHIFT_AUDIO: f64 = 3.0;
/// Steps without the distilled LoRA, and with it.
pub const STEPS: usize = 16;
pub const STEPS_TURBO: usize = 8;

/// A weight per modality.
fn per_modality(layer: usize) -> bool {
    layer < 2 || layer >= LAYERS - 2
}

/// What one clip's latents measure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub t: usize,
    pub h: usize,
    pub w: usize,
    pub audio: usize,
    pub fps: f64,
}

impl Shape {
    /// A clip of at least `frames` frames: the model makes one more than a multiple of four, and at 25 fps the last is
    /// shown twice, as its authors count them.
    pub fn new(width: usize, height: usize, frames: usize, fps: f64) -> Result<Self> {
        if width == 0 || height == 0 || width % STRIDE != 0 || height % STRIDE != 0 {
            bail!("MAGI-2 needs a width and height in multiples of {STRIDE}, not {width}x{height}");
        }
        if fps != 12.5 && fps != 25.0 {
            bail!("MAGI-2 makes video at 12.5 or 25 frames a second, not {fps}");
        }
        ensure!(frames > 0, "MAGI-2 needs at least one frame");
        let tail = (fps == 25.0) as usize;
        let t = frames.saturating_sub(1 + tail).div_ceil(STRIDE_T) + 1;
        let mut shape = Shape { t, h: height / STRIDE, w: width / STRIDE, audio: 0, fps };
        shape.audio = ((shape.frames() as f64 / fps * AUDIO_RATE as f64 / AUDIO_HOP as f64).ceil() as usize).max(1);
        Ok(shape)
    }

    /// Frames of the finished clip.
    pub fn frames(&self) -> usize {
        1 + STRIDE_T * (self.t - 1) + (self.fps == 25.0) as usize
    }

    pub fn video(&self) -> usize {
        self.t * self.h * self.w
    }

    /// Every token's place on the four axes of the rotary embedding: text order, seconds x 5, height and width around
    /// the middle. Video and audio share the clock, the prompt only has its order.
    fn places(&self, text: usize) -> Vec<[f32; 4]> {
        const CLOCK: f64 = 5.0;
        let latent_rate = AUDIO_RATE as f64 / AUDIO_HOP as f64;
        let seconds = ((1 + (self.t - 1) * STRIDE_T) as f64 / self.fps).max(self.audio as f64 / latent_rate);
        let chunk = if self.t > 1 { (seconds - 1.0 / self.fps) / (self.t - 1) as f64 } else { 0.0 };
        let mut v = Vec::with_capacity(self.video() + self.audio + text);
        for t in 0..self.t {
            // the first latent is the first frame alone
            let at = if t == 0 { 0.0 } else { (1.0 / self.fps + chunk * (t as f64 - 0.5)) * CLOCK };
            for h in 0..self.h {
                for w in 0..self.w {
                    v.push([0.0, at as f32, h as f32 - (self.h - 1) as f32 / 2.0, w as f32 - (self.w - 1) as f32 / 2.0]);
                }
            }
        }
        v.extend((0..self.audio).map(|i| [1.0, ((i as f64 + 0.5) * seconds / self.audio as f64 * CLOCK) as f32, 0.0, 0.0]));
        v.extend((0..text).map(|i| [(2 + i) as f32, 0.0, 0.0, 0.0]));
        v
    }

    /// [tokens][sin 64 | cos 64]
    fn rope(&self, text: usize) -> Vec<f32> {
        let bands: Vec<f32> = (0..16).map(|i| 1.0 / 10000f32.powf(i as f32 / 16.0)).collect();
        let mut out = Vec::new();
        for p in self.places(text) {
            out.extend(p.iter().flat_map(|a| bands.iter().map(move |b| (a * b).sin())));
            out.extend(p.iter().flat_map(|a| bands.iter().map(move |b| (a * b).cos())));
        }
        out
    }
}

/// `steps + 1` times from 1 to 0, shifted.
pub fn schedule(steps: usize, shift: f64) -> Vec<f32> {
    (0..=steps).map(|i| {
        let t = 1.0 - i as f64 / steps as f64;
        (shift * t / (1.0 + (shift - 1.0) * t)) as f32
    }).collect()
}

/// A time's features, which replace the first channels of its tokens' residual.
fn time_features(t: f32) -> Vec<f32> {
    let freq = |i: usize| (-(10000f32.ln()) * i as f32 / (TIME / 2) as f32).exp() * t * 1000.0;
    (0..TIME / 2).map(|i| freq(i).cos()).chain((0..TIME / 2).map(|i| freq(i).sin())).collect()
}

/// The seed the authors' code gives the noise called `stream` of a clip's `seed`: the start of a SHA-256.
fn stream_seed(seed: u64, stream: &str) -> u64 {
    let digest = sha256(format!("{seed}:{stream}").as_bytes());
    u64::from_le_bytes(digest[..8].try_into().unwrap()) & (u64::MAX >> 1)
}

/// SHA-256 of a message shorter than 56 bytes, one block.
fn sha256(text: &[u8]) -> [u8; 32] {
    assert!(text.len() < 56);
    let primes: Vec<u32> = (2u32..).filter(|n| (2..*n).take_while(|d| d * d <= *n).all(|d| n % d != 0)).take(64).collect();
    // the first 32 bits after the point of a root, in integers: `root^power <= p << (32 * power)`
    let fraction = |p: u32, power: u32| -> u32 {
        let (mut lo, mut hi) = (0u128, 1u128 << 37);
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if mid.pow(power) <= (p as u128) << (32 * power) { lo = mid } else { hi = mid }
        }
        lo as u32
    };
    let mut h: [u32; 8] = std::array::from_fn(|i| fraction(primes[i], 2));
    let mut block = [0u8; 64];
    block[..text.len()].copy_from_slice(text);
    block[text.len()] = 0x80;
    block[56..].copy_from_slice(&(text.len() as u64 * 8).to_be_bytes());
    let mut w = [0u32; 64];
    for (i, b) in block.chunks_exact(4).enumerate() {
        w[i] = u32::from_be_bytes(b.try_into().unwrap());
    }
    for i in 16..64 {
        let (a, b) = (w[i - 15], w[i - 2]);
        let s0 = a.rotate_right(7) ^ a.rotate_right(18) ^ (a >> 3);
        let s1 = b.rotate_right(17) ^ b.rotate_right(19) ^ (b >> 10);
        w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
    }
    let mut v = h;
    for i in 0..64 {
        let [a, b, c, d, e, f, g, x] = v;
        let t1 = x.wrapping_add(e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25)).wrapping_add((e & f) ^ (!e & g))
            .wrapping_add(fraction(primes[i], 3)).wrapping_add(w[i]);
        let t2 = (a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22)).wrapping_add((a & b) ^ (a & c) ^ (b & c));
        v = [t1.wrapping_add(t2), a, b, c, d.wrapping_add(t1), e, f, g];
    }
    for (a, b) in h.iter_mut().zip(v) {
        *a = a.wrapping_add(b);
    }
    let mut out = [0u8; 32];
    for (o, x) in out.chunks_exact_mut(4).zip(h) {
        o.copy_from_slice(&x.to_be_bytes());
    }
    out
}

/// A clip's latents, or their noise: the video's tokens [t * h * w][48], then the audio's [audio][64].
#[derive(Clone)]
pub struct Latents {
    pub video: Vec<f32>,
    pub audio: Vec<f32>,
}

pub fn noise(seed: u64, shape: &Shape) -> Latents {
    let n = shape.video();
    // drawn channel by channel, as the authors' code does
    let planar = crate::sampling::torch_randn(stream_seed(seed, "base_video"), n * VIDEO_C);
    let video = (0..n * VIDEO_C).map(|i| planar[i % VIDEO_C * n + i / VIDEO_C]).collect();
    Latents { video, audio: crate::sampling::torch_randn(stream_seed(seed, "base_audio"), shape.audio * AUDIO_C) }
}

/// Lay out a 4-bit weight: its codes, the scale of each 16 columns and of each row, and its codebook.
pub(crate) fn w4(l: &mut Layout, st: &SafeTensors, key: &str, names: &[String], rows: usize, cols: usize) -> Result<()> {
    let of = |part: &str| names.iter().map(|n| format!("{n}.{part}")).collect::<Vec<_>>();
    let sum = of("weight").iter().map(|n| Ok(st.info(n)?.shape[0])).sum::<Result<usize>>()?;
    let first = &st.info(&of("weight")[0])?.shape;
    ensure!(sum == rows && first[1] * 2 == cols, "{}: {sum} rows of {first:?} codes, not {rows}x{cols} in 4 bits", names[0]);
    for (suffix, part) in [("q", "weight"), ("r", "weight_s_rel"), ("s", "weight_s_channel"), ("b", "weight_codebook")] {
        l.raw(st, &format!("{key}.{suffix}"), &of(part))?;
    }
    Ok(())
}

/// How many experts a head the file keeps.
fn kept_experts(st: &SafeTensors) -> Result<usize> {
    let shape = &st.info("block.layers.2.mlp.moe_mlp.router.weight")?.shape;
    let kept = shape[0] / HEADS;
    ensure!(shape[0] % HEADS == 0 && kept % EXPERTS == 0 && (EXPERTS..=256).contains(&kept), "{} experts, not a multiple of {EXPERTS} in each of {HEADS} heads", shape[0]);
    Ok(kept)
}

fn layer_layout(st: &SafeTensors, i: usize, kept: usize) -> Result<Layout> {
    let n = |x: &str| format!("block.layers.{i}.{x}");
    let m = if per_modality(i) { 3 } else { 1 };
    let mut l = Layout::new();
    let raw = |l: &mut Layout, key: &str, name: &str, values: usize| -> Result<()> {
        let info = st.info(&n(name))?;
        ensure!(info.dtype == Dt::F32 && info.numel() == values, "{}: {:?} {:?}, not {values} f32 values", n(name), info.dtype, info.shape);
        l.raw(st, key, &[n(name)])
    };
    for (key, name) in [("ha", "mhc_attn"), ("hm", "mhc_mlp")] {
        raw(&mut l, &format!("{key}.w"), &format!("{name}.proj.weight"), m * LOGITS * WIDE)?;
        raw(&mut l, &format!("{key}.b"), &format!("{name}.bias"), LOGITS)?;
    }
    raw(&mut l, "na", "attention.pre_norm.weight", m * F)?;
    raw(&mut l, "qn", "attention.q_norm.weight", m * HD)?;
    raw(&mut l, "kn", "attention.k_norm.weight", m * HD)?;
    raw(&mut l, "g", "attention.linear_g.weight", m * HQ * F)?;
    raw(&mut l, "sinks", "attention.sinks", HQ)?;
    raw(&mut l, "nm", "mlp.pre_norm.weight", 3 * F)?;
    w4(&mut l, st, "qkv", &[n("attention.linear_qkv")], m * QKV, F)?;
    w4(&mut l, st, "proj", &[n("attention.linear_proj")], m * F, ATT)?;
    if per_modality(i) {
        w4(&mut l, st, "gu", &[n("mlp.gate_up_proj")], 3 * 2 * FF, F)?;
        w4(&mut l, st, "down", &[n("mlp.down_proj")], 3 * F, FF)?;
        return Ok(l);
    }
    w4(&mut l, st, "split", &[n("mlp.split_linear")], MID, F)?;
    w4(&mut l, st, "merge", &[n("mlp.merge_linear")], F, MID)?;
    w4(&mut l, st, "sgu", &[n("mlp.shared_gate_up_proj")], 2 * SHARED, F)?;
    w4(&mut l, st, "sdown", &[n("mlp.shared_down_proj")], F, SHARED)?;
    w4(&mut l, st, "mgu", &[n("mlp.modality_gate_up_proj")], 3 * 2 * SHARED, F)?;
    w4(&mut l, st, "mdown", &[n("mlp.modality_down_proj")], 3 * F, SHARED)?;
    let experts = HEADS * kept;
    raw(&mut l, "route", "mlp.moe_mlp.router.weight", experts * DH)?;
    raw(&mut l, "bias", "mlp.moe_mlp.router.expert_bias", experts)?;
    for (key, name, rows, cols) in [("egu", "W_gate_up", 2 * EFF, DH), ("edown", "W_down", DH, EFF)] {
        let w = n(&format!("mlp.moe_mlp.{name}"));
        let shape = &st.info(&format!("{w}.weight"))?.shape;
        ensure!(shape[..2] == [experts, rows] && (shape[2] == cols / 4 || shape[2] == cols / 16 * 3), "{w}: {shape:?}, not {experts} experts of 2 or 1.5 bits");
        for (suffix, part) in [("q", "weight"), ("r", "weight_s_rel"), ("s", "weight_s_channel"), ("b", "weight_codebook_qtip")] {
            l.raw(st, &format!("{key}.{suffix}"), &[format!("{w}.{part}")])?;
        }
    }
    Ok(l)
}

/// A LoRA's pair on one linear, bf16: `a` [rank, in], `b` [out, rank].
struct Pair {
    a: DevBuf,
    b: DevBuf,
    rank: usize,
    strength: f32,
}

/// The linears a LoRA may change, in the middle layers: their name in the file, rows and columns.
const TARGETS: [(&str, &str, usize, usize); 4] = [("qkv", "attention.linear_qkv", QKV, F), ("proj", "attention.linear_proj", F, ATT),
    ("sgu", "mlp.shared_gate_up_proj", 2 * SHARED, F), ("sdown", "mlp.shared_down_proj", F, SHARED)];

/// A prompt, embedded for the model.
pub struct Context {
    /// bf16 [len][WIDE]
    rows: DevBuf,
    pub len: usize,
}

pub struct Dit {
    st: Arc<SafeTensors>,
    globals: DevBuf,
    gl: Layout,
    blocks: WeightSet,
    /// Pairs by layer and place in [`TARGETS`]. They are applied to the activations: the weights are codes.
    loras: Vec<(usize, usize, Pair)>,
    pub attn_variant: i32,
    /// The largest value of the experts' codebooks by layer, gate and up's and down's.
    peaks: Vec<[f32; 2]>,
    /// Experts a head.
    kept: usize,
    prof: crate::prof::Prof,
}

pub fn is_magi2(st: &SafeTensors) -> bool {
    st.metadata.get("magi2").is_some_and(|v| v == FORMAT || v == ROUTED)
}

/// MAGI-2 with its full or partly pruned mixture of experts, which has far more weights than this engine runs.
pub fn is_unpruned(has: impl Fn(&str) -> bool) -> bool {
    has("block.layers.2.mlp.moe_mlp.router.expert_bias") && has("block.layers.0.mhc_attn.proj.weight")
}

/// Why nothing here runs unless `MAGI2_UNLOCK` is set. Every way in checks it: `Generator::ensure_magi2`, the command line's
/// runner, and in the server the nodes (native-engine's refused.rs) and the model check.
pub const LOCKED: &str = "MAGI-2 is switched off: cut down to fit, it makes only a coloured haze. To work on it, set the environment variable MAGI2_UNLOCK=1";

pub fn is_locked() -> bool {
    !std::env::var_os("MAGI2_UNLOCK").is_some_and(|v| v == "1")
}

pub fn check_unlocked() -> Result<()> {
    if is_locked() {
        return Err(crate::lora::Unsupported(LOCKED.into()).into());
    }
    Ok(())
}

/// What to tell someone with such a file.
pub const UNPRUNED: &str = "MAGI-2 runs only with a few of its experts: write that file with tools/magi2_prune.py";

impl Dit {
    /// Takes no VRAM for the layers until they run.
    pub fn load(path: &Path, threads: usize, s0: &Stream) -> Result<Self> {
        let st = Arc::new(SafeTensors::open(path)?);
        if !is_magi2(&st) {
            if is_unpruned(|k| st.has(k)) {
                return Err(Unsupported(UNPRUNED.into()).into());
            }
            bail!("{} isn't a MAGI-2 file from tools/magi2_prune.py", path.display());
        }
        let mut gl = Layout::new();
        for (key, name, n) in [("video", "pre_adapter.video_embedder", VIDEO_C), ("audio", "pre_adapter.audio_embedder", AUDIO_C)] {
            ensure!(st.info(&format!("{name}.weight"))?.shape == [WIDE, n], "{name}: unexpected size");
            gl.raw(&st, &format!("{key}.w"), &[format!("{name}.weight")])?;
            gl.raw(&st, &format!("{key}.b"), &[format!("{name}.bias")])?;
        }
        gl.raw(&st, "video.out", &["post_adapter.final_linear_video.weight".into()])?;
        gl.raw(&st, "audio.out", &["post_adapter.final_linear_audio.weight".into()])?;
        let mut host = vec![0u8; gl.size];
        gl.pack(&st, &mut host)?;
        let globals = DevBuf::alloc(gl.size)?;
        globals.upload(0, &host, s0)?;
        s0.sync()?;
        let kept = kept_experts(&st)?;
        let layouts = (0..LAYERS).map(|i| layer_layout(&st, i, kept)).collect::<Result<Vec<_>>>()?;
        let blocks = WeightSet::lazy("magi2 blocks", st.clone(), layouts, Plan { resident: 0, slots: 2 }, threads)?;
        let peaks = (0..LAYERS).map(|i| {
            let mut peaks = [0f32; 2];
            if !per_modality(i) {
                for (p, name) in peaks.iter_mut().zip(["W_gate_up", "W_down"]) {
                    let book = st.bytes(&format!("block.layers.{i}.mlp.moe_mlp.{name}.weight_codebook_qtip"))?;
                    *p = book.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap()).abs()).fold(0.0, f32::max);
                    ensure!(p.is_finite() && *p > 0.0, "layer {i}'s {name} has an unusable codebook");
                }
            }
            Ok(peaks)
        }).collect::<Result<Vec<_>>>()?;
        Ok(Dit { st, globals, gl, blocks, loras: Vec::new(), attn_variant: 0, peaks, kept, prof: crate::prof::Prof::new() })
    }

    /// Use `loras` in place of any others.
    pub fn set_loras(&mut self, loras: &[Lora], st: &Stream) -> Result<()> {
        let mut pairs = Vec::new();
        for lora in loras {
            let f = SafeTensors::open(&lora.path)?;
            let refuse = |why: String| anyhow::Error::from(Unsupported(format!("{}: {why}", lora.path.display())));
            let mut names: Vec<&String> = f.tensors.keys().collect();
            names.sort();
            for name in names {
                let Some(target) = name.strip_suffix(".lora_A").or_else(|| name.strip_suffix(".lora_A.weight")) else {
                    if name.ends_with(".lora_B") || name.ends_with(".lora_B.weight") {
                        continue;
                    }
                    return Err(refuse(format!("{name} isn't part of a MAGI-2 LoRA this engine applies (lora_A and lora_B pairs)")));
                };
                let place = target.strip_prefix("block.layers.").and_then(|r| r.split_once('.')).and_then(|(i, rest)| {
                    Some((i.parse::<usize>().ok().filter(|i| *i < LAYERS && !per_modality(*i))?, TARGETS.iter().position(|t| t.1 == rest)?))
                });
                let Some((layer, which)) = place else {
                    return Err(refuse(format!("a LoRA on {target}; MAGI-2 takes them on the attention and shared expert of layers 2 to 37")));
                };
                let (_, _, n, kk) = TARGETS[which];
                let up = name.replace(".lora_A", ".lora_B");
                let (a, b) = (&f.info(name)?.shape, &f.info(&up)?.shape);
                ensure!(a.len() == 2 && b.len() == 2 && a[1] == kk && b[0] == n && a[0] == b[1], "{target}: a LoRA of {a:?} and {b:?} on a {n}x{kk} weight");
                let load = |name: &str| -> Result<DevBuf> {
                    let bytes = f.bf16_bytes(name)?;
                    let d = DevBuf::alloc(bytes.len())?;
                    d.upload(0, &bytes, st)?;
                    Ok(d)
                };
                pairs.push((layer, which, Pair { a: load(name)?, b: load(&up)?, rank: a[0], strength: lora.strength }));
            }
        }
        st.sync()?;
        self.loras = pairs;
        Ok(())
    }

    pub fn has_loras(&self) -> bool {
        !self.loras.is_empty()
    }

    /// The layers and their file, to make room in VRAM or take it.
    pub fn blocks(&mut self) -> (&mut WeightSet, &SafeTensors) {
        (&mut self.blocks, &self.st)
    }

    /// Give back the VRAM the layers stream through.
    pub fn park(&mut self) -> Result<()> {
        self.blocks.replan(Plan { resident: 0, slots: 0 })
    }

    /// Bytes [`Self::forward`] allocates for `rows` tokens, as its `Scratch` has them.
    pub fn need(&self, rows: usize) -> usize {
        let each = HD * 4 + WIDE * 2 + LOGITS * 4 + 4 * F + QKV * 2 + ATT * 2 + 2 * HQ * 4;
        let pass = F * 6 + FF + 6 * FF + MID * 2 + DH * 6 + self.kept * 4 + 4 + 4 * F + 512;
        rows * each + ROWS.min(rows) * pass + WIDE_ROWS.min(rows) * WIDE * 4 + 2 * FF * F + 2 * EXPERTS * EFF * 4
    }

    fn g(&self, key: &str) -> PM {
        self.globals.at(self.gl.off(key))
    }

    /// The prompt's tokens from the text encoder's features [len][5120]. Their time is always 0, so nothing about them
    /// changes between steps.
    pub fn embed(&self, features: &[f32], st: &Stream) -> Result<Context> {
        let len = features.len() / TEXT_C;
        ensure!(len > 0 && features.len() == len * TEXT_C, "{} text features", features.len());
        let x = DevBuf::alloc_async(features.len() * 4, st)?;
        x.upload(0, &f32_bytes(features), st)?;
        let rows = DevBuf::alloc(len * WIDE * 2)?;
        // the weight is 500 MB and used once a prompt: a few output channels at a time
        const COLS: usize = 4096;
        let (w, b) = (self.st.bytes("pre_adapter.text_embedder.weight")?, self.st.bytes("pre_adapter.text_embedder.bias")?);
        ensure!(w.len() == WIDE * TEXT_C * 4 && b.len() == WIDE * 4, "the text embedder's size");
        let (wd, bd) = (DevBuf::alloc_async(COLS * TEXT_C * 4, st)?, DevBuf::alloc_async(COLS * 4, st)?);
        let (out, half) = (DevBuf::alloc_async(len * COLS * 4, st)?, DevBuf::alloc_async(len * COLS * 2, st)?);
        for c in (0..WIDE).step_by(COLS) {
            wd.upload(0, &w[c * TEXT_C * 4..][..COLS * TEXT_C * 4], st)?;
            bd.upload(0, &b[c * 4..][..COLS * 4], st)?;
            k!(gpu_gemm(x.ptr(), TEXT_C as i64, wd.ptr(), TEXT_C as i64, out.ptr(), COLS as i64, bd.ptr(), len as i64, COLS as i64, TEXT_C as i64, 1,
                DT_F32, DT_F32, 1.0, 0.0, s(st)))?;
            k!(gpu_f32_to_bf16(out.ptr(), half.ptr(), (len * COLS) as i64, s(st)))?;
            memcpy_2d_d2d(rows.at(c * 2), WIDE * 2, half.ptr(), COLS * 2, COLS * 2, len, st)?;
        }
        put_time(&rows, 0, len, 0.0, st)?;
        st.sync()?;
        Ok(Context { rows, len })
    }

    /// The velocities of `x` at the video's time and the audio's.
    pub fn forward(&mut self, x: &Latents, shape: &Shape, text: &Context, times: (f32, f32), st: &Stream) -> Result<Latents> {
        let (nv, na, nt) = (shape.video(), shape.audio, text.len);
        ensure!(x.video.len() == nv * VIDEO_C && x.audio.len() == na * AUDIO_C, "latents that don't fit their shape");
        let rows = nv + na + nt;
        ensure!(rows <= i32::MAX as usize / WIDE, "{rows} tokens");
        // the rows of each modality
        let parts = [(0, nv), (nv, na), (nv + na, nt)];
        let small = ROWS.min(rows);
        let alloc = |bytes: usize| DevBuf::alloc_async(bytes, st);

        let rope = alloc(rows * HD * 4)?;
        rope.upload(0, &f32_bytes(&shape.rope(nt)), st)?;
        let streams = alloc(rows * WIDE * 2)?;
        let wide = alloc(WIDE_ROWS.min(rows) * WIDE * 4)?;
        for (key, host, c, (at, n), t) in [("video", &x.video, VIDEO_C, parts[0], times.0), ("audio", &x.audio, AUDIO_C, parts[1], times.1)] {
            let lat = alloc(host.len() * 4)?;
            lat.upload(0, &f32_bytes(host), st)?;
            for r in (0..n).step_by(WIDE_ROWS) {
                let m = WIDE_ROWS.min(n - r);
                k!(gpu_gemm(lat.at(r * c * 4), c as i64, self.g(&format!("{key}.w")), c as i64, wide.ptr(), WIDE as i64, self.g(&format!("{key}.b")), m as i64,
                    WIDE as i64, c as i64, 1, DT_F32, DT_F32, 1.0, 0.0, s(st)))?;
                k!(gpu_f32_to_bf16(wide.ptr(), streams.at((at + r) * WIDE * 2), (m * WIDE) as i64, s(st)))?;
            }
            put_time(&streams, at, n, t, st)?;
        }
        crate::cuda::memcpy_d2d(streams.at(parts[2].0 * WIDE * 2), text.rows.ptr(), nt * WIDE * 2, st)?;

        let b = Scratch {
            wide,
            logits: alloc(rows * LOGITS * 4)?,
            x: alloc(rows * F * 2)?,
            y: alloc(rows * F * 2)?,
            norm: alloc(small * F * 2)?,
            norm_f: alloc(small * F * 4)?,
            qkv: alloc(rows * QKV * 2)?,
            att: alloc(rows * ATT * 2)?,
            lse: alloc(rows * HQ * 4)?,
            gate: alloc(rows * HQ * 4)?,
            q: alloc(small * FF)?,
            qs: alloc(small * 4)?,
            w: alloc(2 * FF * F)?,
            ws: alloc(2 * EXPERTS * EFF * 4)?,
            gu: alloc(small * 2 * FF * 2)?,
            hidden: alloc(small * FF * 2)?,
            mid: alloc(small * MID * 2)?,
            head: alloc(small * DH * 2)?,
            sum: alloc(small * DH * 4)?,
            mul: alloc(small * self.kept * 4)?,
            a: alloc(small * F * 2)?,
            b: alloc(small * F * 2)?,
            pair: alloc(small * 256 * 2)?,
        };
        let mut prof = std::mem::take(&mut self.prof);
        prof.mark("embed", st)?;
        for i in 0..LAYERS {
            let base = self.blocks.acquire(i, st)?;
            let l = Layer { i, base, lay: &self.blocks.layouts[i], loras: &self.loras, peaks: self.peaks[i], kept: self.kept, b: &b, st };
            l.branch_in("ha", &streams, parts)?;
            prof.mark("hyper", st)?;
            l.attention(rows, parts, &rope, self.attn_variant, &mut prof)?;
            l.branch_out(&streams, rows)?;
            l.branch_in("hm", &streams, parts)?;
            prof.mark("hyper", st)?;
            l.mlp(parts, &mut prof)?;
            l.branch_out(&streams, rows)?;
            prof.mark("hyper", st)?;
            self.blocks.release(i, st)?;
        }
        let mut out = Latents { video: Vec::new(), audio: Vec::new() };
        for (key, c, (at, n), to) in [("video.out", VIDEO_C, parts[0], &mut out.video), ("audio.out", AUDIO_C, parts[1], &mut out.audio)] {
            let v = alloc(n * c * 4)?;
            for r in (0..n).step_by(WIDE_ROWS) {
                let m = WIDE_ROWS.min(n - r);
                k!(gpu_magi2_rms_f32(streams.at((at + r) * WIDE * 2), b.wide.ptr(), m as i32, WIDE as i32, s(st)))?;
                k!(gpu_gemm(b.wide.ptr(), WIDE as i64, self.g(key), WIDE as i64, v.at(r * c * 4), c as i64, null(), m as i64, c as i64, WIDE as i64, 1, DT_F32,
                    DT_F32, 1.0, 0.0, s(st)))?;
            }
            *to = crate::magi2vae::read(&v, n * c, st)?;
        }
        prof.mark("out", st)?;
        prof.report("magi2", st)?;
        self.prof = prof;
        ensure!(out.video.iter().chain(&out.audio).all(|v| v.is_finite()), "MAGI-2 gave values that aren't numbers");
        Ok(out)
    }
}

/// Write the features of time `t` over the first channels of `n` rows from `at`.
fn put_time(streams: &DevBuf, at: usize, n: usize, t: f32, st: &Stream) -> Result<()> {
    let row = bf16_bytes(&time_features(t));
    let d = DevBuf::alloc_async(n * TIME * 2, st)?;
    d.upload(0, &row.repeat(n), st)?;
    memcpy_2d_d2d(streams.at(at * WIDE * 2), WIDE * 2, d.ptr(), TIME * 2, TIME * 2, n, st)
}

/// What a layer writes on the way, allocated once for all. Those with every token's rows come first.
struct Scratch {
    wide: DevBuf,
    logits: DevBuf,
    /// A branch's input and output, bf16 [rows][F].
    x: DevBuf,
    y: DevBuf,
    norm: DevBuf,
    norm_f: DevBuf,
    qkv: DevBuf,
    att: DevBuf,
    lse: DevBuf,
    gate: DevBuf,
    /// Quantized activations and their scales.
    q: DevBuf,
    qs: DevBuf,
    /// A decoded weight, and an expert's row scales.
    w: DevBuf,
    ws: DevBuf,
    gu: DevBuf,
    hidden: DevBuf,
    mid: DevBuf,
    /// Eight experts' output for their head, and the f32 sum of the head's.
    head: DevBuf,
    sum: DevBuf,
    mul: DevBuf,
    a: DevBuf,
    b: DevBuf,
    pair: DevBuf,
}

struct Layer<'a> {
    i: usize,
    base: PM,
    lay: &'a Layout,
    loras: &'a [(usize, usize, Pair)],
    peaks: [f32; 2],
    kept: usize,
    b: &'a Scratch,
    st: &'a Stream,
}

impl Layer<'_> {
    fn w(&self, key: &str) -> PM {
        off(self.base, self.lay.off(key))
    }

    /// Passes of up to `most` rows over all of them, whatever their modality: the first row and how many.
    fn passes(parts: [(usize, usize); 3], most: usize) -> impl Iterator<Item = (usize, usize)> {
        let rows = parts[2].0 + parts[2].1;
        (0..rows).step_by(most).map(move |at| (at, most.min(rows - at)))
    }

    /// The rows of a pass of `n` from `at` by the part of a weight they use, counted from the pass's first: a modality to a
    /// part, or all of them to part 0.
    fn spans(parts: [(usize, usize); 3], modal: bool, at: usize, n: usize) -> impl Iterator<Item = (usize, usize, usize)> {
        let of = if modal { parts } else { [(at, n), (0, 0), (0, 0)] };
        of.into_iter().enumerate().filter_map(move |(m, (first, len))| {
            let (from, to) = (first.max(at), (first + len).min(at + n));
            (from < to).then(|| (m, from - at, to - from))
        })
    }

    /// Quantize bf16 rows for [`Self::mul`].
    fn quantize(&self, x: PM, rows: usize, kk: usize) -> Result<()> {
        k!(gpu_quant_rows(DT_BF16, PRO_PLAIN, x, kk as i64, null(), 0, 0, null(), 0.0, null(), null(), self.b.q.ptr(), self.b.qs.ptr(), rows as i32, kk as i32, 1,
            s(self.st)))
    }

    /// `out` [rows][n] bf16 = the quantized rows from `from`, which are `x`, by part `part` of the 4-bit weight `key`, and its LoRAs.
    #[allow(clippy::too_many_arguments)]
    fn mul(&self, key: &str, part: usize, from: usize, x: PM, rows: usize, n: usize, kk: usize, out: PM) -> Result<()> {
        let (b, st) = (self.b, self.st);
        let at = |suffix: &str, bytes: usize| off(self.w(&format!("{key}.{suffix}")), part * n * bytes);
        k!(gpu_magi2_w4_decode(at("q", kk / 2), at("r", kk / 16), self.w(&format!("{key}.b")), b.w.ptr(), n as i64, kk as i64, s(st)))?;
        k!(gpu_int8_gemm(b.q.at(from * kk), b.w.ptr(), b.qs.at(from * 4), at("s", 4), null(), out, rows as i64, n as i64, kk as i64, DT_BF16, s(st)))?;
        for (_, _, p) in self.loras.iter().filter(|(i, which, _)| *i == self.i && TARGETS[*which].0 == key) {
            let own;
            let mid = if p.rank <= 256 { b.pair.ptr() } else { own = DevBuf::alloc_async(rows * p.rank * 2, st)?; own.ptr() };
            let (m, r) = (rows as i64, p.rank as i64);
            k!(gpu_gemm(x, kk as i64, p.a.ptr(), kk as i64, mid, r, null(), m, r, kk as i64, 1, DT_BF16, DT_BF16, 1.0, 0.0, s(st)))?;
            k!(gpu_gemm(mid, r, p.b.ptr(), r, out, n as i64, null(), m, n as i64, r, 1, DT_BF16, DT_BF16, p.strength, 1.0, s(st)))?;
        }
        Ok(())
    }

    /// `rows` rows of the branch's input from `at`, normalized into the pass's from `to`.
    fn norm(&self, key: &str, part: usize, at: usize, to: usize, rows: usize) -> Result<()> {
        k!(gpu_prologue_rows(DT_BF16, PRO_RMS, self.b.x.at(at * F * 2), F as i64, null(), 0, 0, off(self.w(key), part * F * 4), EPS, null(), null(),
            self.b.norm.at(to * F * 2), F as i64, rows as i32, F as i32, s(self.st)))
    }

    /// The branch's input from the streams, and how its output goes back.
    fn branch_in(&self, key: &str, streams: &DevBuf, parts: [(usize, usize); 3]) -> Result<()> {
        let (b, st) = (self.b, self.st);
        for (at, n) in Self::passes(parts, WIDE_ROWS) {
            let (rows, logits) = (streams.at(at * WIDE * 2), b.logits.at(at * LOGITS * 4));
            k!(gpu_magi2_rms_f32(rows, b.wide.ptr(), n as i32, WIDE as i32, s(st)))?;
            for (part, from, len) in Self::spans(parts, per_modality(self.i), at, n) {
                k!(gpu_gemm(b.wide.at(from * WIDE * 4), WIDE as i64, off(self.w(&format!("{key}.w")), part * LOGITS * WIDE * 4), WIDE as i64,
                    b.logits.at((at + from) * LOGITS * 4), LOGITS as i64, self.w(&format!("{key}.b")), len as i64, LOGITS as i64, WIDE as i64, 1, DT_F32, DT_F32,
                    1.0, 0.0, s(st)))?;
            }
            k!(gpu_magi2_mhc_in(rows, logits, b.x.at(at * F * 2), n as i64, F as i32, s(st)))?;
        }
        Ok(())
    }

    fn branch_out(&self, streams: &DevBuf, rows: usize) -> Result<()> {
        k!(gpu_magi2_mhc_out(streams.ptr(), self.b.logits.ptr(), self.b.y.ptr(), rows as i64, F as i32, s(self.st)))
    }

    fn attention(&self, rows: usize, parts: [(usize, usize); 3], rope: &DevBuf, variant: i32, prof: &mut crate::prof::Prof) -> Result<()> {
        let (b, st) = (self.b, self.st);
        let modal = per_modality(self.i);
        for (at, n) in Self::passes(parts, ROWS) {
            for (part, from, len) in Self::spans(parts, modal, at, n) {
                self.norm("na", part, at + from, from, len)?;
            }
            k!(gpu_bf16_to_f32(b.norm.ptr(), b.norm_f.ptr(), (n * F) as i64, s(st)))?;
            self.quantize(b.norm.ptr(), n, F)?;
            for (part, from, len) in Self::spans(parts, modal, at, n) {
                k!(gpu_gemm(b.norm_f.at(from * F * 4), F as i64, off(self.w("g"), part * HQ * F * 4), F as i64, b.gate.at((at + from) * HQ * 4), HQ as i64, null(),
                    len as i64, HQ as i64, F as i64, 1, DT_F32, DT_F32, 1.0, 0.0, s(st)))?;
                let qkv = b.qkv.at((at + from) * QKV * 2);
                self.mul("qkv", part, from, b.norm.at(from * F * 2), len, QKV, F, qkv)?;
                k!(gpu_magi2_qk(qkv, QKV as i64, off(self.w("qn"), part * HD * 4), off(self.w("kn"), part * HD * 4), rope.at((at + from) * HD * 4), len as i32,
                    HQ as i32, HKV as i32, s(st)))?;
            }
        }
        prof.mark("qkv", st)?;
        let (rs, hs, os) = (QKV as i64, HD as i64, ATT as i64);
        let (r, whole) = (rows as i32, rows as i64);
        k!(gpu_flash_attn(b.qkv.ptr(), b.qkv.at(ATT * 2), b.qkv.at((ATT + HKV * HD) * 2), b.att.ptr(), b.lse.ptr(), 1, r, r, HQ as i32, HKV as i32, whole * rs, rs, hs,
            whole * rs, rs, hs, whole * rs, rs, hs, whole * os, os, hs, 1.0 / (HD as f32).sqrt(), variant, s(st)))?;
        k!(gpu_magi2_sink_gate(b.att.ptr(), b.lse.ptr(), self.w("sinks"), b.gate.ptr(), whole, HQ as i32, s(st)))?;
        prof.mark("attention", st)?;
        for (at, n) in Self::passes(parts, ROWS) {
            self.quantize(b.att.at(at * ATT * 2), n, ATT)?;
            for (part, from, len) in Self::spans(parts, modal, at, n) {
                self.mul("proj", part, from, b.att.at((at + from) * ATT * 2), len, F, ATT, b.y.at((at + from) * F * 2))?;
            }
        }
        prof.mark("proj", st)
    }

    fn mlp(&self, parts: [(usize, usize); 3], prof: &mut crate::prof::Prof) -> Result<()> {
        let (b, st) = (self.b, self.st);
        for (at, n) in Self::passes(parts, ROWS) {
            for (m, from, len) in Self::spans(parts, true, at, n) {
                self.norm("nm", m, at + from, from, len)?;
            }
            let y = b.y.at(at * F * 2);
            // gate and up, SwiGLU, down: of every row's modality, or shared
            let expert = |gu: &str, down: &str, modal: bool, f: usize, out: PM| -> Result<()> {
                self.quantize(b.norm.ptr(), n, F)?;
                for (part, from, len) in Self::spans(parts, modal, at, n) {
                    self.mul(gu, part, from, b.norm.at(from * F * 2), len, 2 * f, F, b.gu.at(from * 2 * f * 2))?;
                }
                k!(gpu_magi2_swiglu7(b.gu.ptr(), null(), 0, b.hidden.ptr(), n as i64, 1, f as i32, s(st)))?;
                self.quantize(b.hidden.ptr(), n, f)?;
                for (part, from, len) in Self::spans(parts, modal, at, n) {
                    self.mul(down, part, from, b.hidden.at(from * f * 2), len, F, f, off(out, from * F * 2))?;
                }
                Ok(())
            };
            if per_modality(self.i) {
                expert("gu", "down", true, FF, y)?;
                prof.mark("dense", st)?;
                continue;
            }
            expert("mgu", "mdown", true, SHARED, b.b.ptr())?;
            expert("sgu", "sdown", false, SHARED, b.a.ptr())?;
            self.quantize(b.norm.ptr(), n, F)?;
            self.mul("split", 0, 0, b.norm.ptr(), n, MID, F, b.mid.ptr())?;
            prof.mark("shared", st)?;
            for h in 0..HEADS {
                self.head(h, n)?;
            }
            prof.mark("experts", st)?;
            self.quantize(b.mid.ptr(), n, MID)?;
            self.mul("merge", 0, 0, b.mid.ptr(), n, F, MID, y)?;
            k!(gpu_magi2_add3(y, b.a.ptr(), b.b.ptr(), (n * F) as i64, s(st)))?;
            prof.mark("shared", st)?;
        }
        Ok(())
    }

    /// The experts of head `h` over `n` rows, its channels of `mid` in place, 8 at a time. Each expert's hidden layer is
    /// scaled by its weight in the row, 0 where the row isn't routed to it, so that one int8 product expands for all 8, and
    /// one of their hidden layers side by side adds up their projections.
    fn head(&self, h: usize, n: usize) -> Result<()> {
        let (b, st) = (self.b, self.st);
        let x = b.mid.at(h * DH * 2);
        // 8 of the head's weights from `first`: `joined` of them side by side, or all as one
        let decode = |key: &str, peak: f32, first: usize, rows: usize, cols: usize, joined: usize| -> Result<()> {
            let each = EXPERTS * rows / joined;
            let row = self.lay.size_of(&format!("{key}.q")) / (HEADS * self.kept * rows);
            let at = |suffix: &str, per: usize| -> P { off(self.w(&format!("{key}.{suffix}")), first * rows * per) };
            k!(gpu_magi2_trellis_decode(at("q", row), at("r", cols / 64), at("s", 4), self.w(&format!("{key}.b")), peak, (row == cols / 16 * 3) as i32, b.w.ptr(),
                b.ws.ptr(), each as i64, cols as i32, joined as i32, s(st)))
        };
        let (all, sets) = (EXPERTS * EFF, self.kept / EXPERTS);
        k!(gpu_magi2_route(x, MID as i64, off(self.w("route"), h * self.kept * DH * 4), off(self.w("bias"), h * self.kept * 4), b.mul.ptr(), n as i32, DH as i32,
            self.kept as i32, s(st)))?;
        for set in 0..sets {
            let first = h * self.kept + set * EXPERTS;
            // `q` holds the hidden layers after the first set
            k!(gpu_quant_rows(DT_BF16, PRO_PLAIN, x, MID as i64, null(), 0, 0, null(), 0.0, null(), null(), b.q.ptr(), b.qs.ptr(), n as i32, DH as i32, 1, s(st)))?;
            decode("egu", self.peaks[0], first, 2 * EFF, DH, 1)?;
            k!(gpu_int8_gemm(b.q.ptr(), b.w.ptr(), b.qs.ptr(), b.ws.ptr(), null(), b.gu.ptr(), n as i64, 2 * all as i64, DH as i64, DT_BF16, s(st)))?;
            k!(gpu_magi2_swiglu7(b.gu.ptr(), b.mul.at(set * EXPERTS * 4), self.kept as i32, b.hidden.ptr(), n as i64, EXPERTS as i32, EFF as i32, s(st)))?;
            self.quantize(b.hidden.ptr(), n, all)?;
            decode("edown", self.peaks[1], first, DH, EFF, EXPERTS)?;
            k!(gpu_int8_gemm(b.q.ptr(), b.w.ptr(), b.qs.ptr(), b.ws.ptr(), null(), b.head.ptr(), n as i64, DH as i64, all as i64, DT_BF16, s(st)))?;
            k!(gpu_magi2_head_sum(b.head.ptr(), b.sum.ptr(), x, MID as i64, n as i64, DH as i32, (set == 0) as i32, (set + 1 == sets) as i32, s(st)))?;
        }
        Ok(())
    }
}

/// Euler from noise: `progress(step, of)` hears each step and stops the run by returning false.
#[allow(clippy::too_many_arguments)]
pub fn sample(dit: &mut Dit, mut x: Latents, shape: &Shape, text: &Context, steps: usize, shifts: (f64, f64), mut progress: impl FnMut(usize, usize) -> bool,
    st: &Stream) -> Result<Latents> {
    ensure!(steps > 0, "MAGI-2 needs at least one step");
    let (tv, ta) = (schedule(steps, shifts.0), schedule(steps, shifts.1));
    // a run that failed may have left the layers in the middle of a pass
    dit.blocks.seek(0)?;
    for i in 0..steps {
        let v = dit.forward(&x, shape, text, (tv[i], ta[i]), st).with_context(|| format!("step {}", i + 1))?;
        for (x, v, t) in [(&mut x.video, &v.video, &tv), (&mut x.audio, &v.audio, &ta)] {
            let d = t[i] - t[i + 1];
            x.iter_mut().zip(v).for_each(|(x, v)| *x -= v * d);
        }
        if !progress(i + 1, steps) {
            return Err(crate::pipeline::Cancelled.into());
        }
    }
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeds_come_from_sha256() {
        let hex: String = sha256(b"abc").iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }

    #[test]
    fn clips_measure_as_the_authors_count_them() {
        // 10 s: 63 latents and 250 frames at 25 fps, 32 latents and 125 frames at 12.5
        let a = Shape::new(1280, 720, 250, 25.0).unwrap();
        assert_eq!((a.t, a.frames(), a.h, a.w, a.audio), (63, 250, 45, 80, 431));
        let b = Shape::new(640, 352, 125, 12.5).unwrap();
        assert_eq!((b.t, b.frames(), b.audio), (32, 125, 431));
        assert_eq!(Shape::new(64, 64, 1, 12.5).unwrap().t, 1);
        assert!(Shape::new(64, 60, 1, 12.5).is_err() && Shape::new(64, 64, 1, 24.0).is_err());
    }

    #[test]
    fn schedules_are_shifted_from_one_to_zero() {
        let s = schedule(2, 7.0);
        assert_eq!((s[0], s[1], s[2]), (1.0, 0.875, 0.0));
    }
}
