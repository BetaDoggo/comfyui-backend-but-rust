//! LTX 2.5's VAEs. Video: the convolutional decoder, run a latent frame at a time with each convolution holding the frames
//! it still needs, so that a clip of any length takes the memory of a few frames and has no seams between tiles; and the
//! encoder, for the pictures a clip starts from. Sound: a small decoder to two mel spectrograms, a vocoder to 16 kHz
//! stereo, and a second vocoder that adds what lies above it, at 48 kHz.
//!
//! The convolutions are in fp16, as patches by the kernels' matrix. The vocoders are in f32: what fp16 rounds off a
//! waveform can be heard.

use crate::cuda::{DevBuf, Stream};
use crate::ffi::{k, null, s, DT_F16, DT_F32, P, PM};
use crate::lora::Unsupported;
use crate::ltx::{Shape, AUDIO_C, AUDIO_F, AUDIO_RATE, STRIDE, VIDEO_C};
use crate::st::{f16_bytes, f32_bytes, SafeTensors};
use anyhow::{ensure, Context as _, Result};
use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;

/// `n` floats of `b`.
pub(crate) fn read(b: &DevBuf, n: usize, st: &Stream) -> Result<Vec<f32>> {
    let mut bytes = vec![0u8; n * 4];
    b.download(0, &mut bytes, st)?;
    Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
}

/// Bytes of convolution patches built at once.
const PATCHES: usize = 192 << 20;
/// A latent's pixels are `PATCH` x `PATCH` in the channels at the decoder's end and the encoder's start.
const PATCH: usize = 4;
const PIXEL_C: usize = 3 * PATCH * PATCH;

/// Convolution kernels, turned so that their places come before their channels, as the patches have them.
struct Kernels {
    map: HashMap<String, Kernel>,
    dt: i32,
}

struct Kernel {
    w: DevBuf,
    bias: DevBuf,
    ci: usize,
    co: usize,
    taps: usize,
}

impl Kernels {
    /// The convolutions of `f` whose names start with `prefix`, by what follows it.
    fn load(f: &SafeTensors, prefix: &str, fp16: bool, st: &Stream) -> Result<Self> {
        let pack = if fp16 { f16_bytes } else { f32_bytes };
        let names: Vec<(&str, &str)> = f.tensors.keys().filter_map(|k| k.strip_suffix(".weight")).filter_map(|k| Some((k, k.strip_prefix(prefix)?)))
            .filter(|(k, _)| f.info(&format!("{k}.weight")).is_ok_and(|i| i.shape.len() >= 4)).collect();
        let turn = |key: &str| -> Result<(Vec<u8>, Vec<u8>, [usize; 3])> {
            let shape = &f.info(&format!("{key}.weight"))?.shape;
            let (co, ci, taps) = (shape[0], shape[1], shape[2..].iter().product::<usize>());
            let v = f.f32_vec(&format!("{key}.weight"), false)?;
            let turned: Vec<f32> = v.chunks_exact(taps * ci).flat_map(|v| (0..taps * ci).map(move |i| v[i % ci * taps + i / ci])).collect();
            let bias = f.f32_vec(&format!("{key}.bias"), false)?;
            ensure!(bias.len() == co, "{key}: a bias of {} for {co} channels", bias.len());
            Ok((pack(&turned), pack(&bias), [ci, co, taps]))
        };
        let mut map = HashMap::new();
        // the CPU's cores turn them, a few ahead of the uploads
        let next = AtomicUsize::new(0);
        std::thread::scope(|scope| -> Result<()> {
            let (tx, rx) = mpsc::sync_channel(2);
            for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()).min(8) {
                let (tx, names, next, turn) = (tx.clone(), &names, &next, &turn);
                scope.spawn(move || {
                    while let Some((key, name)) = names.get(next.fetch_add(1, Ordering::Relaxed)) {
                        if tx.send((*name, turn(key))).is_err() {
                            return;
                        }
                    }
                });
            }
            drop(tx);
            for (name, turned) in rx {
                let (w, bias, [ci, co, taps]) = turned?;
                let put = |bytes: &[u8]| -> Result<DevBuf> {
                    let d = DevBuf::alloc(bytes.len())?;
                    d.upload(0, bytes, st)?;
                    Ok(d)
                };
                map.insert(name.strip_suffix(".conv").unwrap_or(name).to_string(), Kernel { w: put(&w)?, bias: put(&bias)?, ci, co, taps });
            }
            Ok(())
        })?;
        st.sync()?;
        Ok(Kernels { map, dt: if fp16 { DT_F16 } else { DT_F32 } })
    }

    fn get(&self, name: &str) -> Result<&Kernel> {
        self.map.get(name).with_context(|| format!("the VAE has no {name}"))
    }

    fn size(&self) -> usize {
        if self.dt == DT_F16 { 2 } else { 4 }
    }

    /// A frame of `v`, [h][w][c].
    fn frame(&self, v: &[f32], h: usize, w: usize, c: usize, st: &Stream) -> Result<Frame> {
        ensure!(v.len() == h * w * c, "a frame that doesn't fit its shape");
        let bytes = if self.dt == DT_F16 { f16_bytes(v) } else { f32_bytes(v) };
        let d = DevBuf::alloc_async(bytes.len(), st)?;
        d.upload(0, &bytes, st)?;
        Ok(Frame { d, h, w, c })
    }

    fn values(&self, f: &Frame, st: &Stream) -> Result<Vec<f32>> {
        let n = f.h * f.w * f.c;
        if self.dt == DT_F32 {
            return read(&f.d, n, st);
        }
        let mut bytes = vec![0u8; n * 2];
        f.d.download(0, &mut bytes, st)?;
        Ok(bytes.chunks_exact(2).map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32()).collect())
    }

    fn norm(&self, x: &Frame, eps: f32, st: &Stream) -> Result<Frame> {
        let d = DevBuf::alloc_async(x.h * x.w * x.c * self.size(), st)?;
        k!(gpu_ltx_pixel_norm(self.dt, x.d.ptr(), d.ptr(), (x.h * x.w) as i64, x.c as i32, eps, s(st)))?;
        Ok(Frame { d, ..*x })
    }

    fn add(&self, x: &Frame, y: &Frame, st: &Stream) -> Result<()> {
        ensure!((x.h, x.w, x.c) == (y.h, y.w, y.c), "a shortcut of another shape");
        let n = (x.h * x.w * x.c) as i64;
        if self.dt == DT_F32 {
            return k!(gpu_add_f32(x.d.ptr(), y.d.ptr(), n, s(st)));
        }
        k!(gpu_add_f16(x.d.ptr(), y.d.ptr(), n, s(st)))
    }

    /// The patches `fill(first row, rows, where)` builds for an output of [h][w], by the kernel `c`.
    fn apply(&self, c: &Kernel, h: usize, w: usize, st: &Stream, fill: impl Fn(usize, usize, PM) -> Result<()>) -> Result<Frame> {
        let (kk, size) = (c.taps * c.ci, self.size());
        let out = Frame { d: DevBuf::alloc_async(h * w * c.co * size, st)?, h, w, c: c.co };
        let rows = (PATCHES / (w * kk * size)).clamp(1, h);
        let patches = DevBuf::alloc_async(rows * w * kk * size, st)?;
        for y in (0..h).step_by(rows) {
            let n = rows.min(h - y);
            fill(y, n, patches.ptr())?;
            k!(gpu_gemm(patches.ptr(), kk as i64, c.w.ptr(), kk as i64, out.d.at(y * w * c.co * size), c.co as i64, c.bias.ptr(), (n * w) as i64, c.co as i64, kk as i64, 1,
                self.dt, self.dt, 1.0, 0.0, s(st)))?;
        }
        Ok(out)
    }

    /// The middle one of three frames through the 3 x 3 x 3 kernel `name`.
    fn conv3(&self, name: &str, f: [&Frame; 3], st: &Stream) -> Result<Frame> {
        let (c, x) = (self.get(name)?, f[1]);
        ensure!(c.ci == x.c && c.taps == 27, "{name}: {} channels, not {}", x.c, c.ci);
        self.apply(c, x.h, x.w, st, |y, n, out| {
            k!(gpu_ltx_im2col3(self.dt, f[0].d.ptr(), f[1].d.ptr(), f[2].d.ptr(), x.h as i32, x.w as i32, x.c as i32, y as i32, n as i32, out, s(st)))
        })
    }
}

/// Values [h][w][c] in VRAM.
struct Frame {
    d: DevBuf,
    h: usize,
    w: usize,
    c: usize,
}
type Shared = Rc<Frame>;

/// A convolution over a clip that arrives a frame at a time.
struct Conv {
    name: String,
    /// The encoder's only see the past: two copies of the first frame come before it. The decoder's have a copy of the
    /// first before it and one of the last after it.
    causal: bool,
    held: Option<(Shared, Shared)>,
}

impl Conv {
    fn new(name: String, causal: bool) -> Self {
        Conv { name, causal, held: None }
    }

    /// What `f` completes; None is the clip's end.
    fn feed(&mut self, f: Option<Shared>, k: &Kernels, st: &Stream) -> Result<Option<Frame>> {
        let Some(f) = f else {
            return match self.held.take() {
                Some((a, b)) if !self.causal => k.conv3(&self.name, [&a, &b, &b], st).map(Some),
                _ => Ok(None),
            };
        };
        match self.held.take() {
            None if !self.causal => {
                self.held = Some((f.clone(), f));
                Ok(None)
            }
            held => {
                let (a, b) = held.unwrap_or_else(|| (f.clone(), f.clone()));
                let out = k.conv3(&self.name, [&a, &b, &f], st)?;
                self.held = Some((b, f));
                Ok(Some(out))
            }
        }
    }
}

/// A part of the decoder or the encoder.
enum Stage {
    Conv(Conv),
    /// Two convolutions around a shortcut, each after a norm and SiLU.
    Res { one: Conv, two: Conv, waiting: VecDeque<Shared> },
    /// Frames, height and width out of the channels. Where a frame becomes two, the clip's first drops its first.
    Up { conv: Conv, pt: usize, ps: usize, started: bool },
    /// The reverse, beside a shortcut of averaged channels. The clip's first frame counts twice.
    Down { conv: Conv, pt: usize, ps: usize, started: bool, pair: Vec<(Shared, Frame)> },
    /// The last norm and SiLU, and the convolution after them.
    Last(Conv),
}

impl Stage {
    fn res(name: String, causal: bool) -> Self {
        Stage::Res { one: Conv::new(format!("{name}.conv1"), causal), two: Conv::new(format!("{name}.conv2"), causal), waiting: VecDeque::new() }
    }

    fn feed(&mut self, f: Option<Shared>, k: &Kernels, st: &Stream) -> Result<Vec<Frame>> {
        match self {
            Stage::Conv(c) => Ok(c.feed(f, k, st)?.into_iter().collect()),
            Stage::Last(c) => {
                let f = f.map(|f| k.norm(&f, 1e-8, st)).transpose()?;
                Ok(c.feed(f.map(Rc::new), k, st)?.into_iter().collect())
            }
            Stage::Res { one, two, waiting } => {
                let (mut out, end) = (Vec::new(), f.is_none());
                let mid = one.feed(f.as_ref().map(|f| k.norm(f, 1e-8, st)).transpose()?.map(Rc::new), k, st)?;
                waiting.extend(f);
                if let Some(mid) = mid {
                    out.extend(two.feed(Some(Rc::new(k.norm(&mid, 1e-8, st)?)), k, st)?);
                }
                if end {
                    out.extend(two.feed(None, k, st)?);
                }
                for y in &out {
                    k.add(y, &*waiting.pop_front().context("a convolution gave more frames than it got")?, st)?;
                }
                Ok(out)
            }
            Stage::Up { conv, pt, ps, started } => {
                let Some(y) = conv.feed(f, k, st)? else { return Ok(Vec::new()) };
                let (pt, ps, c) = (*pt, *ps, y.c / (*pt * *ps * *ps));
                let skip = usize::from(pt == 2 && !std::mem::replace(started, true));
                (skip..pt).map(|t| {
                    let d = DevBuf::alloc_async(y.h * y.w * y.c / pt * k.size(), st)?;
                    k!(gpu_ltx_unfold(k.dt, y.d.ptr(), d.ptr(), y.h as i32, y.w as i32, c as i32, pt as i32, ps as i32, t as i32, s(st)))?;
                    Ok(Frame { d, h: y.h * ps, w: y.w * ps, c })
                }).collect()
            }
            Stage::Down { conv, pt, ps, started, pair } => {
                let Some(f) = f else {
                    ensure!(pair.is_empty(), "an encoder's clip has 8n + 1 frames");
                    return Ok(Vec::new());
                };
                let (pt, ps) = (*pt, *ps);
                let copies = if pt == 2 && !std::mem::replace(started, true) { 2 } else { 1 };
                for _ in 0..copies {
                    let y = conv.feed(Some(f.clone()), k, st)?.context("a causal convolution without a result")?;
                    pair.push((f.clone(), y));
                }
                if pair.len() < pt {
                    return Ok(Vec::new());
                }
                let of = std::mem::take(pair);
                let ((x0, y0), (x1, y1)) = (&of[0], &of[of.len() - 1]);
                let (h, w, c) = (x0.h / ps, x0.w / ps, y0.c * pt * ps * ps);
                let d = DevBuf::alloc_async(h * w * c * k.size(), st)?;
                k!(gpu_ltx_fold(k.dt, y0.d.ptr(), y1.d.ptr(), x0.d.ptr(), x1.d.ptr(), d.ptr(), h as i32, w as i32, y0.c as i32, x0.c as i32, pt as i32, ps as i32, s(st)))?;
                Ok(vec![Frame { d, h, w, c }])
            }
        }
    }
}

/// What a frame, or the clip's end, gives at the end of `stages`.
fn run(stages: &mut [Stage], f: Option<Frame>, k: &Kernels, st: &Stream) -> Result<Vec<Frame>> {
    let end = f.is_none();
    let mut now: Vec<Frame> = f.into_iter().collect();
    for stage in stages {
        let mut next = Vec::new();
        for f in now {
            next.extend(stage.feed(Some(Rc::new(f)), k, st)?);
        }
        if end {
            next.extend(stage.feed(None, k, st)?);
        }
        now = next;
    }
    Ok(now)
}

pub struct VideoVae {
    f: SafeTensors,
    mean: Vec<f32>,
    std: Vec<f32>,
}

/// Whether a file is LTX 2.5's video VAE with either of its decoders. Older versions have other layers.
pub fn is_video_vae(st: &SafeTensors) -> bool {
    has_encoder(st) && (has_conv_decoder(st) || has_diffusion_decoder(st))
}

fn has_encoder(st: &SafeTensors) -> bool {
    st.info("encoder.conv_in.conv.weight").is_ok_and(|i| i.shape == [128, PIXEL_C, 3, 3, 3]) && st.info("encoder.conv_out.conv.weight").is_ok_and(|i| i.shape[0] == VIDEO_C + 1)
        && st.has("encoder.down_blocks.8.res_blocks.1.conv2.conv.weight") && st.has("per_channel_statistics.std-of-means")
}

pub fn has_conv_decoder(st: &SafeTensors) -> bool {
    st.info("decoder.conv_in.conv.weight").is_ok_and(|i| i.shape == [1024, VIDEO_C, 3, 3, 3]) && st.has("decoder.up_blocks.8.res_blocks.3.conv2.conv.weight")
}

/// The decoder that is itself a diffusion model, in a file of its own.
pub fn has_diffusion_decoder(st: &SafeTensors) -> bool {
    st.has("decoder.conv_in_x_t.weight")
}
pub const DIFFUSION_DECODER: &str = "LTX 2.5's diffusion video decoder: use the VAE with the convolutional one (ltx-2.5-video-vae-conv)";

impl VideoVae {
    pub fn load(path: &Path) -> Result<Self> {
        let f = SafeTensors::open(path)?;
        if !is_video_vae(&f) {
            return Err(Unsupported(format!("{}: LTX 2.5 takes its own video VAE (ltx-2.5-video-vae-conv)", path.display())).into());
        }
        let get = |name: &str| f.f32_vec(&format!("per_channel_statistics.{name}"), false);
        let (mean, std) = (get("mean-of-means")?, get("std-of-means")?);
        ensure!(mean.len() == VIDEO_C && std.len() == VIDEO_C, "the video VAE's statistics have an unexpected size");
        Ok(VideoVae { f, mean, std })
    }

    /// RGB frames of the clip, 0 to 255, from its latents [128][t][h][w]. `progress(frame, of)` stops the run by returning
    /// false.
    pub fn decode(&self, latents: &[f32], (t, h, w): (usize, usize, usize), mut progress: impl FnMut(usize, usize) -> bool, st: &Stream) -> Result<Vec<Vec<u8>>> {
        if !has_conv_decoder(&self.f) {
            return Err(Unsupported(DIFFUSION_DECODER.into()).into());
        }
        ensure!(t > 0 && latents.len() == VIDEO_C * t * h * w, "video latents that don't fit their shape");
        match self.decode_in(true, latents, (t, h, w), &mut progress, st) {
            Err(e) if e.is::<Overflow>() => {
                eprintln!("LTX 2.5's video decoder overflowed fp16, decoding again in f32");
                self.decode_in(false, latents, (t, h, w), &mut progress, st)
            }
            r => r,
        }
    }

    fn decode_in(&self, fp16: bool, latents: &[f32], (t, h, w): (usize, usize, usize), progress: &mut dyn FnMut(usize, usize) -> bool, st: &Stream) -> Result<Vec<Vec<u8>>> {
        let kernels = Kernels::load(&self.f, "decoder.", fp16, st)?;
        let mut stages = vec![Stage::Conv(Conv::new("conv_in".into(), false))];
        for (i, part) in [Ok(2), Err((2, 2)), Ok(2), Err((2, 2)), Ok(4), Err((2, 1)), Ok(6), Err((1, 2)), Ok(4)].into_iter().enumerate() {
            match part {
                Ok(n) => stages.extend((0..n).map(|j| Stage::res(format!("up_blocks.{i}.res_blocks.{j}"), false))),
                Err((pt, ps)) => stages.push(Stage::Up { conv: Conv::new(format!("up_blocks.{i}.conv"), false), pt, ps, started: false }),
            }
        }
        stages.push(Stage::Last(Conv::new("conv_out".into(), false)));
        let (plane, frames) = (h * w, (t - 1) * 8 + 1);
        let mut out = Vec::with_capacity(frames);
        for i in 0..=t {
            if !progress(i, t) {
                return Err(crate::pipeline::Cancelled.into());
            }
            let f = if i < t {
                let v: Vec<f32> = (0..plane * VIDEO_C).map(|j| {
                    let (p, c) = (j / VIDEO_C, j % VIDEO_C);
                    latents[(c * t + i) * plane + p] * self.std[c] + self.mean[c]
                }).collect();
                Some(kernels.frame(&v, h, w, VIDEO_C, st)?)
            } else {
                None
            };
            for f in run(&mut stages, f, &kernels, st)? {
                out.push(rgb(&kernels.values(&f, st)?, f.h, f.w)?);
            }
        }
        ensure!(out.len() == frames, "the video decoder gave {} frames, not {frames}", out.len());
        Ok(out)
    }

    /// Latents [128][t][height / 32][width / 32] of 8 (t - 1) + 1 frames, RGB [height][width][3] from 0 to 1.
    pub fn encode(&self, frames: &[&[f32]], width: usize, height: usize, st: &Stream) -> Result<Vec<f32>> {
        ensure!(!frames.is_empty() && frames.len() % 8 == 1, "{} frames: LTX 2.5 encodes 8n + 1", frames.len());
        ensure!(width % STRIDE == 0 && height % STRIDE == 0 && frames.iter().all(|f| f.len() == width * height * 3), "frames that don't fit LTX 2.5's latents");
        match self.encode_in(true, frames, width, height, st) {
            Err(e) if e.is::<Overflow>() => self.encode_in(false, frames, width, height, st),
            r => r,
        }
    }

    fn encode_in(&self, fp16: bool, frames: &[&[f32]], width: usize, height: usize, st: &Stream) -> Result<Vec<f32>> {
        let kernels = Kernels::load(&self.f, "encoder.", fp16, st)?;
        let mut stages = vec![Stage::Conv(Conv::new("conv_in".into(), true))];
        for (i, part) in [Ok(4), Err((1, 2)), Ok(6), Err((2, 1)), Ok(4), Err((2, 2)), Ok(2), Err((2, 2)), Ok(2)].into_iter().enumerate() {
            match part {
                Ok(n) => stages.extend((0..n).map(|j| Stage::res(format!("down_blocks.{i}.res_blocks.{j}"), true))),
                Err((pt, ps)) => stages.push(Stage::Down { conv: Conv::new(format!("down_blocks.{i}.conv"), true), pt, ps, started: false, pair: Vec::new() }),
            }
        }
        stages.push(Stage::Last(Conv::new("conv_out".into(), true)));
        let (w, h) = (width / PATCH, height / PATCH);
        let mut out = Vec::new();
        for f in frames {
            let v: Vec<f32> = (0..w * h * PIXEL_C).map(|i| {
                let (y, x) = place(i, w);
                f[(y * width + x) * 3 + i % PIXEL_C / (PATCH * PATCH)] * 2.0 - 1.0
            }).collect();
            out.extend(run(&mut stages, Some(kernels.frame(&v, h, w, PIXEL_C, st)?), &kernels, st)?);
        }
        out.extend(run(&mut stages, None, &kernels, st)?);
        let (t, plane) = ((frames.len() - 1) / 8 + 1, width / STRIDE * (height / STRIDE));
        ensure!(out.len() == t && out[0].h * out[0].w == plane, "the video encoder gave {} latents, not {t}", out.len());
        let mut z = vec![0f32; VIDEO_C * t * plane];
        for (i, f) in out.iter().enumerate() {
            let v = kernels.values(f, st)?;
            if !v.iter().all(|v| v.is_finite()) {
                return Err(Overflow.into());
            }
            for (p, v) in v.chunks_exact(VIDEO_C + 1).enumerate() {
                for c in 0..VIDEO_C {
                    z[(c * t + i) * plane + p] = (v[c] - self.mean[c]) / self.std[c];
                }
            }
        }
        Ok(z)
    }
}

/// The pixel, down and across, of value `i` of packed pixels [h][w][3 * 4 * 4]: across before down.
fn place(i: usize, w: usize) -> (usize, usize) {
    let (p, c) = (i / PIXEL_C, i % PIXEL_C);
    (p / w * PATCH + c % PATCH, p % w * PATCH + c / PATCH % PATCH)
}

/// Packed pixels from -1 to 1 as RGB.
fn rgb(v: &[f32], h: usize, w: usize) -> Result<Vec<u8>> {
    let mut out = vec![0u8; h * w * PIXEL_C];
    for (i, v) in v.iter().enumerate() {
        if !v.is_finite() {
            return Err(Overflow.into());
        }
        let (y, x) = place(i, w);
        out[(y * w * PATCH + x) * 3 + i % PIXEL_C / (PATCH * PATCH)] = ((v.clamp(-1.0, 1.0) + 1.0) * 127.5).round() as u8;
    }
    Ok(out)
}

#[derive(Debug)]
struct Overflow;

impl std::fmt::Display for Overflow {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("LTX 2.5's video VAE gave values that aren't numbers")
    }
}

impl std::error::Error for Overflow {}

pub struct AudioVae {
    f: SafeTensors,
}

pub fn is_audio_vae(st: &SafeTensors) -> bool {
    st.info("audio_vae.decoder.conv_in.conv.weight").is_ok_and(|i| i.shape == [512, AUDIO_C, 3, 3]) && st.has("vocoder.bwe_generator.conv_pre.weight")
        && st.has("vocoder.mel_stft.stft_fn.forward_basis")
}

const MELS: usize = 64;
/// Samples of the lower rate to a column of the second vocoder's spectrogram, and the window of each.
const HOP: usize = 80;
const WINDOW: usize = 512;
const BINS: usize = WINDOW / 2 + 1;
/// Times the lower rate the sound comes out at.
const RATIO: usize = 3;

impl AudioVae {
    pub fn load(path: &Path) -> Result<Self> {
        let f = SafeTensors::open(path)?;
        if !is_audio_vae(&f) {
            return Err(Unsupported(format!("{}: LTX 2.5 takes its own audio VAE (ltx-2.5-audio-vae)", path.display())).into());
        }
        Ok(AudioVae { f })
    }

    /// The left and right channels at [`AUDIO_RATE`] of latents [8][t][16].
    pub fn decode(&self, latents: &[f32], st: &Stream) -> Result<[Vec<f32>; 2]> {
        let t = latents.len() / (AUDIO_C * AUDIO_F);
        ensure!(t > 0 && latents.len() == t * AUDIO_C * AUDIO_F, "{} audio latents", latents.len());
        let (mel, rows) = self.mels(latents, t, st)?;
        // the channels' bins one after another, [128][time]
        let bins: Vec<f32> = (0..2 * MELS * rows).map(|i| mel[(i % rows * MELS + i / rows % MELS) * 2 + i / rows / MELS]).collect();
        let (mut low, n) = self.vocoder("vocoder.vocoder", &bins, rows, &[(5, 11), (2, 4), (2, 4), (2, 4), (2, 4), (2, 4)], st)?;
        low.iter_mut().for_each(|v| *v = v.clamp(-1.0, 1.0));
        let padded = n.next_multiple_of(HOP);
        let low: Vec<Vec<f32>> = low.chunks_exact(n).map(|c| c.iter().copied().chain(std::iter::repeat_n(0.0, padded - n)).collect()).collect();
        let spectrum = self.spectrum(&low, st)?;
        let (high, len) = self.vocoder("vocoder.bwe_generator", &spectrum, padded / HOP, &[(6, 12), (5, 11), (2, 4), (2, 4), (2, 4)], st)?;
        ensure!(len == padded * RATIO, "the second vocoder gave {len} samples, not {}", padded * RATIO);
        ensure!(high.iter().all(|v| v.is_finite()), "the audio decoder gave values that aren't numbers");
        let filter = resampler();
        let side = |c: usize| -> Vec<f32> {
            resample(&low[c], &filter).iter().zip(&high[c * len..]).take(n * RATIO).map(|(a, b)| (a + b).clamp(-1.0, 1.0)).collect()
        };
        debug_assert_eq!(AUDIO_RATE as usize, 16000 * RATIO);
        Ok([side(0), side(1)])
    }

    /// The spectrograms [time][64][2] of latents, and their length: four columns a latent, but one for the first.
    fn mels(&self, latents: &[f32], t: usize, st: &Stream) -> Result<(Vec<f32>, usize)> {
        let get = |name: &str| self.f.f32_vec(&format!("audio_vae.per_channel_statistics.{name}"), false);
        let (mean, std) = (get("mean-of-means")?, get("std-of-means")?);
        ensure!(mean.len() == AUDIO_C * AUDIO_F && std.len() == mean.len(), "the audio VAE's statistics have an unexpected size");
        let z: Vec<f32> = (0..latents.len()).map(|i| {
            let (row, f, c) = (i / (AUDIO_C * AUDIO_F), i / AUDIO_C % AUDIO_F, i % AUDIO_C);
            latents[(c * t + row) * AUDIO_F + f] * std[c * AUDIO_F + f] + mean[c * AUDIO_F + f]
        }).collect();
        for fp16 in [true, false] {
            let net = Kernels::load(&self.f, "audio_vae.decoder.", fp16, st)?;
            // rows are time and only see what came before them; `up` repeats each value, and the first row of two goes
            let conv = |name: &str, x: &Frame, up: usize| -> Result<Frame> {
                let c = net.get(name)?;
                ensure!(c.ci == x.c, "{name}: {} channels, not {}", x.c, c.ci);
                let (h, w, skip) = (x.h * up - (up - 1), x.w * up, up - 1);
                net.apply(c, h, w, st, |y, n, out| {
                    if c.taps == 1 {
                        return crate::cuda::memcpy_d2d(out, x.d.at(y * w * x.c * net.size()), n * w * x.c * net.size(), st);
                    }
                    k!(gpu_ltx_im2col_causal(net.dt, x.d.ptr(), x.h as i32, x.w as i32, x.c as i32, up as i32, (y + skip) as i32, n as i32, out, s(st)))
                })
            };
            let res = |name: &str, x: Frame| -> Result<Frame> {
                let y = conv(&format!("{name}.conv1"), &net.norm(&x, 1e-6, st)?, 1)?;
                let y = conv(&format!("{name}.conv2"), &net.norm(&y, 1e-6, st)?, 1)?;
                let x = if x.c == y.c { x } else { conv(&format!("{name}.nin_shortcut"), &x, 1)? };
                net.add(&y, &x, st)?;
                Ok(y)
            };
            let mut x = conv("conv_in", &net.frame(&z, t, AUDIO_F, AUDIO_C, st)?, 1)?;
            x = res("mid.block_2", res("mid.block_1", x)?)?;
            for level in [2, 1, 0] {
                for j in 0..3 {
                    x = res(&format!("up.{level}.block.{j}"), x)?;
                }
                if level > 0 {
                    x = conv(&format!("up.{level}.upsample.conv"), &x, 2)?;
                }
            }
            let x = conv("conv_out", &net.norm(&x, 1e-6, st)?, 1)?;
            ensure!((x.h, x.w, x.c) == (4 * t - 3, MELS, 2), "the audio decoder gave {}x{}x{}", x.h, x.w, x.c);
            let v = net.values(&x, st)?;
            if v.iter().all(|v| v.is_finite()) {
                return Ok((v, x.h));
            }
        }
        anyhow::bail!("the audio decoder gave values that aren't numbers")
    }

    /// A BigVGAN from [128][t] to stereo [2][samples], with a stride and a kernel to each of its steps up.
    fn vocoder(&self, name: &str, x: &[f32], mut t: usize, ups: &[(usize, usize)], st: &Stream) -> Result<(Vec<f32>, usize)> {
        let put = |v: &[f32]| -> Result<DevBuf> {
            let d = DevBuf::alloc_async(v.len() * 4, st)?;
            d.upload(0, &f32_bytes(v), st)?;
            Ok(d)
        };
        let get = |n: &str| -> Result<DevBuf> { put(&self.f.f32_vec(&format!("{name}.{n}"), false)?) };
        let conv = |n: &str, x: &DevBuf, ci: usize, co: usize, t: usize, dilation: usize| -> Result<DevBuf> {
            let weight = format!("{n}.weight");
            let shape = &self.f.info(&format!("{name}.{weight}"))?.shape;
            ensure!(shape[..2] == [co, ci], "{name}.{n}: {shape:?}, not {co}x{ci}");
            let (w, kk) = (get(&weight)?, shape[2]);
            let bias = format!("{n}.bias");
            let bias = if self.f.has(&format!("{name}.{bias}")) { Some(get(&bias)?) } else { None };
            let out = DevBuf::alloc_async(co * t * 4, st)?;
            k!(gpu_conv1d(x.ptr(), w.ptr(), bias.as_ref().map_or(null(), |b| b.ptr() as P), out.ptr(), 1, ci as i32, co as i32, t as i32, kk as i32, 1, dilation as i32,
                ((kk - 1) * dilation / 2) as i32, s(st)))?;
            Ok(out)
        };
        let snake = |n: &str, x: &DevBuf, c: usize, t: usize| -> Result<()> {
            let (a, b, up, down) = (get(&format!("{n}.act.alpha"))?, get(&format!("{n}.act.beta"))?, get(&format!("{n}.upsample.filter"))?, get(&format!("{n}.downsample.lowpass.filter"))?);
            let tmp = DevBuf::alloc_async(2 * c * t * 4, st)?;
            k!(gpu_aa_snake(x.ptr(), a.ptr(), b.ptr(), up.ptr(), down.ptr(), tmp.ptr(), 1, c as i32, t as i32, s(st)))
        };
        let mut c = self.f.info(&format!("{name}.conv_pre.weight"))?.shape[0];
        let mut x = conv("conv_pre", &put(x)?, 2 * MELS, c, t, 1)?;
        for (i, &(u, kk)) in ups.iter().enumerate() {
            let shape = &self.f.info(&format!("{name}.ups.{i}.weight"))?.shape;
            ensure!(*shape == [c, c / 2, kk], "{name}.ups.{i}: {shape:?}");
            let y = DevBuf::alloc_async(c / 2 * t * u * 4, st)?;
            k!(gpu_conv_t1d(x.ptr(), get(&format!("ups.{i}.weight"))?.ptr(), get(&format!("ups.{i}.bias"))?.ptr(), y.ptr(), 1, c as i32, c as i32 / 2, t as i32, kk as i32, u as i32,
                ((kk - u) / 2) as i32, s(st)))?;
            (c, t) = (c / 2, t * u);
            let (n, copy) = ((c * t) as i64, |from: &DevBuf| -> Result<DevBuf> {
                let d = DevBuf::alloc_async(c * t * 4, st)?;
                crate::cuda::memcpy_d2d(d.ptr(), from.ptr(), c * t * 4, st)?;
                Ok(d)
            });
            let mut parts = Vec::new();
            for j in 0..3 {
                let block = format!("resblocks.{}", 3 * i + j);
                let sum = copy(&y)?;
                for (l, dilation) in [1, 3, 5].into_iter().enumerate() {
                    let z = copy(&sum)?;
                    snake(&format!("{block}.acts1.{l}"), &z, c, t)?;
                    let z = conv(&format!("{block}.convs1.{l}"), &z, c, c, t, dilation)?;
                    snake(&format!("{block}.acts2.{l}"), &z, c, t)?;
                    let z = conv(&format!("{block}.convs2.{l}"), &z, c, c, t, 1)?;
                    k!(gpu_add_f32(sum.ptr(), z.ptr(), n, s(st)))?;
                }
                parts.push(sum);
            }
            let from: Vec<P> = parts.iter().map(|p| p.ptr() as P).collect();
            k!(gpu_lincomb(y.ptr(), n, 3, from.as_ptr(), [1.0f32 / 3.0; 3].as_ptr(), s(st)))?;
            x = y;
        }
        snake("act_post", &x, c, t)?;
        Ok((read(&conv("conv_post", &x, c, 2, t, 1)?, 2 * t, st)?, t))
    }

    /// The log mel spectrograms [2 * 64][columns] of two channels, whose windows end at their own column.
    fn spectrum(&self, channels: &[Vec<f32>], st: &Stream) -> Result<Vec<f32>> {
        let (basis, mel) = ("vocoder.mel_stft.stft_fn.forward_basis", "vocoder.mel_stft.mel_basis");
        ensure!(self.f.info(basis)?.shape == [2 * BINS, 1, WINDOW] && self.f.info(mel)?.shape == [MELS, BINS], "the vocoder's spectrogram has an unexpected size");
        let (basis, mel) = (self.f.f32_vec(basis, false)?, self.f.f32_vec(mel, false)?);
        let x: Vec<f32> = channels.iter().flat_map(|c| std::iter::repeat_n(0.0, WINDOW - HOP).chain(c.iter().copied())).collect();
        let (t, columns) = (x.len() / 2, channels[0].len() / HOP);
        let put = |v: &[f32]| -> Result<DevBuf> {
            let d = DevBuf::alloc_async(v.len() * 4, st)?;
            d.upload(0, &f32_bytes(v), st)?;
            Ok(d)
        };
        let out = DevBuf::alloc_async(2 * 2 * BINS * columns * 4, st)?;
        k!(gpu_conv1d(put(&x)?.ptr(), put(&basis)?.ptr(), null(), out.ptr(), 2, 1, 2 * BINS as i32, t as i32, WINDOW as i32, HOP as i32, 1, 0, s(st)))?;
        let waves = read(&out, 2 * 2 * BINS * columns, st)?;
        let mut spectrum = vec![0f32; 2 * MELS * columns];
        for (waves, out) in waves.chunks_exact(2 * BINS * columns).zip(spectrum.chunks_exact_mut(MELS * columns)) {
            let (re, im) = waves.split_at(BINS * columns);
            let size: Vec<f32> = re.iter().zip(im).map(|(a, b)| (a * a + b * b).sqrt()).collect();
            for (weights, out) in mel.chunks_exact(BINS).zip(out.chunks_exact_mut(columns)) {
                for (w, size) in weights.iter().zip(size.chunks_exact(columns)).filter(|(w, _)| **w != 0.0) {
                    out.iter_mut().zip(size).for_each(|(o, v)| *o += w * v);
                }
                out.iter_mut().for_each(|v| *v = v.max(1e-5).ln());
            }
        }
        Ok(spectrum)
    }
}

/// Zeros of the resampler's sinc either side of a sample.
const ZEROS: usize = 7;

/// A sinc under a Hann window, at the steps of the higher rate.
fn resampler() -> Vec<f32> {
    use std::f64::consts::PI;
    const ROLLOFF: f64 = 0.99;
    const WIDTH: f64 = 6.0;
    (0..2 * ZEROS * RATIO + 1).map(|i| {
        let t = (i as f64 / RATIO as f64 - ZEROS as f64) * ROLLOFF;
        let window = (t.clamp(-WIDTH, WIDTH) * PI / WIDTH / 2.0).cos().powi(2);
        let sinc = if t == 0.0 { 1.0 } else { (PI * t).sin() / (PI * t) };
        // over the ratio, which the transposed convolution's gain then undoes
        (sinc * window * ROLLOFF) as f32
    }).collect()
}

/// `x` at [`RATIO`] times its rate, its ends repeated.
fn resample(x: &[f32], filter: &[f32]) -> Vec<f32> {
    let last = x.len() as isize - 1;
    (0..x.len() * RATIO).map(|i| {
        // tap j of the sample `at` lands on at * RATIO + j, which the trimmed output counts from ZEROS * RATIO
        let to = i + ZEROS * RATIO;
        (to % RATIO..filter.len()).step_by(RATIO).map(|j| filter[j] * x[(to as isize - j as isize).div_euclid(RATIO as isize).clamp(0, last) as usize]).sum()
    }).collect()
}

/// The sound cut, or filled up with silence, to the length of the clip's frames.
pub fn fit(sound: [Vec<f32>; 2], shape: &Shape) -> [Vec<f32>; 2] {
    let samples = (shape.frames() as f64 / shape.fps * AUDIO_RATE as f64).round() as usize;
    sound.map(|mut c| {
        c.resize(samples, 0.0);
        c
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_resampler_keeps_a_level() {
        let out = resample(&[0.5; 64], &resampler());
        assert_eq!(out.len(), 192);
        assert!(out.iter().all(|v| (v - 0.5).abs() < 2e-3), "{:?}", &out[..6]);
        // a sample's own place keeps it, but for the rolloff
        let mut x = vec![0.0; 64];
        x[30] = 1.0;
        let out = resample(&x, &resampler());
        let top = out.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
        assert_eq!(top.0, 90);
    }

    #[test]
    fn pixels_unpack_across_before_down() {
        // the second channel group of a value is green, its fifth value one pixel right of its first
        assert_eq!(place(0, 2), (0, 0));
        assert_eq!(place(4, 2), (0, 1));
        assert_eq!(place(1, 2), (1, 0));
        assert_eq!(place(PIXEL_C, 2), (0, 4));
        assert_eq!(place(2 * PIXEL_C + 17, 2), (5, 0));
        let mut v = vec![-1.0; PIXEL_C];
        v[16] = 1.0;
        assert_eq!(rgb(&v, 1, 1).unwrap()[..6], [0, 255, 0, 0, 0, 0]);
    }
}
