//! MAGI-2's decoders. Video: a Turbo-VAED, a small convolutional decoder for the latents of Wan 2.2's VAE, run over
//! windows of latents that overlap in time. Sound: the εar-VAE, two small transformer layers and then transposed
//! convolutions up to 44.1 kHz stereo.

use crate::cuda::{memcpy_2d_d2d, DevBuf, Stream};
use crate::ffi::{k, null, s, DT_F16, DT_F32, PM};
use crate::magi2::{Shape, AUDIO_C, AUDIO_HOP, VIDEO_C};
use crate::st::{f16_bytes, f32_bytes, SafeTensors};
use anyhow::{ensure, Result};
use std::collections::HashMap;
use std::path::Path;

/// `n` floats of `b`.
pub(crate) fn read(b: &DevBuf, n: usize, st: &Stream) -> Result<Vec<f32>> {
    let mut bytes = vec![0u8; n * 4];
    b.download(0, &mut bytes, st)?;
    Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
}

const MEAN: [f32; VIDEO_C] = [
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557, -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825, -0.2246, -0.1207,
    -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502, -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230, -0.0313, -0.1649, 0.0117, 0.0723,
    -0.2839, -0.2083, -0.0520, 0.3748, 0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
];
const STD: [f32; VIDEO_C] = [
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013, 0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978, 0.5759, 0.3523, 0.7135, 0.6804,
    0.5833, 1.4146, 0.8986, 0.5659, 0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093, 0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
    0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
];
/// Latents the first window gives, and each later one.
const WINDOW: usize = 7;
/// Frames of one latent, which neighbouring windows both decode.
const OVERLAP: usize = 4;
/// Bytes of convolution patches built at once.
const PATCHES: usize = 192 << 20;

const SILU: i32 = 1;
const RELU: i32 = 2;

struct Conv {
    w: DevBuf,
    bias: DevBuf,
    /// Channels in and out, and the kernel's size in time and in space.
    ci: usize,
    co: usize,
    kt: usize,
    ks: usize,
}

pub struct VideoDecoder {
    convs: HashMap<String, Conv>,
    /// Activations in fp16 or f32.
    dt: i32,
}

/// Frames [t][h][w][c].
struct Clip {
    d: DevBuf,
    t: usize,
    h: usize,
    w: usize,
    c: usize,
}

pub fn is_video_decoder(st: &SafeTensors) -> bool {
    st.info("decoder.up_blocks.0.upsamplers.0.time_conv.conv.weight").is_ok_and(|i| i.shape == [1024, 512, 3, 1, 1])
        && st.info("decoder.conv_in.conv.weight").is_ok_and(|i| i.shape[1] == VIDEO_C)
}

impl VideoDecoder {
    pub fn load(path: &Path, fp16: bool, st: &Stream) -> Result<Self> {
        let f = SafeTensors::open(path)?;
        ensure!(is_video_decoder(&f), "{} isn't MAGI-2's video decoder (magi2_video_vae.safetensors)", path.display());
        let pack = if fp16 { f16_bytes } else { f32_bytes };
        let mut convs = HashMap::new();
        for name in f.tensors.keys().filter_map(|k| k.strip_suffix(".weight")) {
            let shape = f.info(&format!("{name}.weight"))?.shape.clone();
            let (co, ci, ks) = (shape[0], shape[1], *shape.last().unwrap());
            let kt = if shape.len() == 5 { shape[2] } else { 1 };
            let taps = kt * ks * ks;
            let v = f.f32_vec(&format!("{name}.weight"), false)?;
            ensure!(v.len() == co * ci * taps, "{name}: {shape:?}");
            // the kernel's places before its channels, as the patches have them
            let turned: Vec<f32> = (0..v.len()).map(|i| v[(i / (taps * ci) * ci + i % ci) * taps + i / ci % taps]).collect();
            let put = |v: &[f32]| -> Result<DevBuf> {
                let bytes = pack(v);
                let d = DevBuf::alloc(bytes.len())?;
                d.upload(0, &bytes, st)?;
                Ok(d)
            };
            let bias = put(&f.f32_vec(&format!("{name}.bias"), false)?)?;
            convs.insert(name.trim_start_matches("decoder.").trim_end_matches(".conv").to_string(), Conv { w: put(&turned)?, bias, ci, co, kt, ks });
        }
        st.sync()?;
        Ok(VideoDecoder { convs, dt: if fp16 { DT_F16 } else { DT_F32 } })
    }

    fn size(&self) -> usize {
        if self.dt == DT_F16 { 2 } else { 4 }
    }

    /// Convolution `name`, after repeating each pixel `up` times in height and width.
    fn conv(&self, name: &str, x: &Clip, up: usize, st: &Stream) -> Result<Clip> {
        let c = self.convs.get(name).ok_or_else(|| anyhow::anyhow!("the video decoder has no {name}"))?;
        ensure!(c.ci == x.c, "{name}: {} channels, not {}", x.c, c.ci);
        let (h, w, size) = (x.h * up, x.w * up, self.size());
        let out = Clip { d: DevBuf::alloc_async(x.t * h * w * c.co * size, st)?, t: x.t, h, w, c: c.co };
        let kk = c.kt * c.ks * c.ks * c.ci;
        let gemm = |a: PM, d: PM, rows: usize| -> Result<()> {
            k!(gpu_gemm(a, kk as i64, c.w.ptr(), kk as i64, d, c.co as i64, c.bias.ptr(), rows as i64, c.co as i64, kk as i64, 1, self.dt, self.dt, 1.0, 0.0, s(st)))
        };
        if kk == c.ci && up == 1 {
            for t in 0..x.t {
                gemm(x.d.at(t * h * w * c.ci * size), out.d.at(t * h * w * c.co * size), h * w)?;
            }
            return Ok(out);
        }
        let rows = (PATCHES / (w * kk * size)).clamp(1, h);
        let patches = DevBuf::alloc_async(rows * w * kk * size, st)?;
        for t in 0..x.t {
            for y in (0..h).step_by(rows) {
                let n = rows.min(h - y);
                k!(gpu_magi2_im2col(self.dt, x.d.ptr(), x.t as i32, x.h as i32, x.w as i32, c.ci as i32, c.kt as i32, c.ks as i32, up as i32, t as i32, y as i32,
                    n as i32, patches.ptr(), s(st)))?;
                gemm(patches.ptr(), out.d.at((t * h + y) * w * c.co * size), n * w)?;
            }
        }
        Ok(out)
    }

    fn norm(&self, x: &Clip, out: &DevBuf, eps: f32, act: i32, st: &Stream) -> Result<()> {
        k!(gpu_magi2_pixel_norm(self.dt, x.d.ptr(), out.ptr(), (x.t * x.h * x.w) as i64, x.c as i32, eps, act, s(st)))
    }

    fn normed(&self, x: &Clip, eps: f32, act: i32, st: &Stream) -> Result<Clip> {
        let d = DevBuf::alloc_async(x.t * x.h * x.w * x.c * self.size(), st)?;
        self.norm(x, &d, eps, act, st)?;
        Ok(Clip { d, ..*x })
    }

    fn resnet(&self, name: &str, mut x: Clip, act: i32, st: &Stream) -> Result<Clip> {
        let mut h = self.conv(&format!("{name}.conv1"), &self.normed(&x, 1e-8, act, st)?, 1, st)?;
        self.norm(&h, &h.d, 1e-8, SILU, st)?;
        h = self.conv(&format!("{name}.conv2"), &h, 1, st)?;
        if x.c != h.c {
            self.norm(&x, &x.d, 1e-6, 0, st)?;
            x = self.conv(&format!("{name}.conv_shortcut"), &x, 1, st)?;
        }
        k!(gpu_magi2_add(self.dt, h.d.ptr(), x.d.ptr(), (h.t * h.h * h.w * h.c) as i64, s(st)))?;
        Ok(h)
    }

    /// Latents [t][h][w][48] to packed pixels [frames][8 h][8 w][12]: 4 frames a latent, but one for the first of a clip.
    fn window(&self, x: Clip, first: bool, st: &Stream) -> Result<Clip> {
        let mut x = self.conv("conv_in", &x, 1, st)?;
        for j in 0..3 {
            x = self.resnet(&format!("mid_block.resnets.{j}"), x, SILU, st)?;
        }
        for (i, (resnets, in_time, in_space)) in [(3, true, true), (2, true, true), (2, false, true), (2, false, false)].into_iter().enumerate() {
            let name = format!("up_blocks.{i}");
            if i > 0 {
                x = self.resnet(&format!("{name}.conv_in"), x, SILU, st)?;
            }
            if in_time {
                // two frames side by side in the channels
                let pair = self.conv(&format!("{name}.upsamplers.0.time_conv"), &x, 1, st)?;
                let (frame, row) = (x.h * x.w, x.c * self.size());
                let skip = first as usize;
                let d = DevBuf::alloc_async((2 * x.t - skip) * frame * row, st)?;
                for f in skip..2 * x.t {
                    memcpy_2d_d2d(d.at((f - skip) * frame * row), row, pair.d.at((f / 2 * frame * 2 + f % 2) * row), 2 * row, row, frame, st)?;
                }
                x = Clip { d, t: 2 * x.t - skip, ..x };
            }
            if in_space {
                x = self.conv(&format!("{name}.upsamplers.0.resample.1"), &x, 2, st)?;
            }
            for j in 0..resnets {
                x = self.resnet(&format!("{name}.resnets.{j}"), x, if in_space { RELU } else { SILU }, st)?;
            }
        }
        self.norm(&x, &x.d, 1e-8, SILU, st)?;
        self.conv("conv_out", &x, 1, st)
    }

    /// RGB frames of [`Shape::frames`] x height x width, 0 to 255. `progress(window, of)` stops the run by returning
    /// false.
    pub fn decode(&self, latents: &[f32], shape: &Shape, mut progress: impl FnMut(usize, usize) -> bool, st: &Stream) -> Result<Vec<Vec<u8>>> {
        let (h, w) = (shape.h, shape.w);
        let frame = h * w * VIDEO_C;
        ensure!(latents.len() == shape.t * frame, "video latents that don't fit their shape");
        // the last latent is repeated until the windows come out even
        let total = shape.t.max(WINDOW).div_ceil(WINDOW) * WINDOW;
        let windows = total / WINDOW;
        let want = 1 + 4 * (shape.t - 1);
        let mut out: Vec<Vec<u8>> = Vec::with_capacity(want + 1);
        for i in 0..windows {
            if out.len() >= want {
                break;
            }
            let (from, to) = ((i * WINDOW).saturating_sub(1), ((i + 1) * WINDOW + 1).min(total));
            let host: Vec<f32> = (from..to).flat_map(|t| &latents[t.min(shape.t - 1) * frame..][..frame]).enumerate()
                .map(|(j, v)| v * STD[j % VIDEO_C] + MEAN[j % VIDEO_C]).collect();
            let bytes = if self.dt == DT_F16 { f16_bytes(&host) } else { f32_bytes(&host) };
            let d = DevBuf::alloc_async(bytes.len(), st)?;
            d.upload(0, &bytes, st)?;
            let x = self.window(Clip { d, t: to - from, h, w, c: VIDEO_C }, i == 0, st)?;
            let (head, tail) = (if i > 0 { OVERLAP } else { 0 }, if i + 1 < windows { OVERLAP } else { 0 });
            let n = x.h * x.w * x.c;
            let mut bytes = vec![0u8; n * self.size()];
            for t in head..x.t - tail {
                if out.len() == want {
                    break;
                }
                x.d.download(t * bytes.len(), &mut bytes, st)?;
                let v: Vec<f32> = if self.dt == DT_F16 {
                    bytes.chunks_exact(2).map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32()).collect()
                } else {
                    bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
                };
                ensure!(v.iter().all(|v| v.is_finite()), "the video decoder gave values that aren't numbers");
                let mut rgb = vec![0u8; n];
                for (j, v) in v.iter().enumerate() {
                    // each pixel holds 2 x 2, across before down
                    let (p, c) = (j / 12, j % 12);
                    let (y, px) = (p / x.w * 2 + c % 2, p % x.w * 2 + c / 2 % 2);
                    rgb[(y * 2 * x.w + px) * 3 + c / 4] = ((v.clamp(-1.0, 1.0) + 1.0) * 127.5).round() as u8;
                }
                out.push(rgb);
            }
            if !progress(i + 1, windows) {
                return Err(crate::pipeline::Cancelled.into());
            }
        }
        if let Some(last) = out.last().cloned() {
            out.resize(shape.frames(), last);
        }
        Ok(out)
    }
}

pub struct AudioDecoder {
    f: SafeTensors,
}

pub fn is_audio_decoder(st: &SafeTensors) -> bool {
    st.has("latent_mean") && st.has("transformers.layers.1.self_attn.to_qkv.weight") && st.has("decoder.layers.5.layers.1.weight_v")
}

impl AudioDecoder {
    pub fn load(path: &Path) -> Result<Self> {
        let f = SafeTensors::open(path)?;
        ensure!(is_audio_decoder(&f), "{} isn't MAGI-2's audio decoder (magi2_audio_vae.safetensors)", path.display());
        Ok(AudioDecoder { f })
    }

    fn vec(&self, name: &str) -> Result<Vec<f32>> {
        self.f.f32_vec(name, false)
    }

    /// rows of `k` by the weight `name` [n][k], plus its bias if it has one
    fn linear(&self, name: &str, x: &[f32], kk: usize) -> Result<Vec<f32>> {
        let w = self.vec(&format!("{name}.weight"))?;
        let bias = if self.f.has(&format!("{name}.bias")) { self.vec(&format!("{name}.bias"))? } else { vec![0.0; w.len() / kk] };
        Ok(x.chunks_exact(kk).flat_map(|r| w.chunks_exact(kk).zip(&bias).map(|(w, b)| w.iter().zip(r).map(|(a, b)| a * b).sum::<f32>() + b).collect::<Vec<_>>())
            .collect())
    }

    fn layer_norm(&self, name: &str, x: &[f32]) -> Result<Vec<f32>> {
        let (gamma, beta) = (self.vec(&format!("{name}.gamma"))?, self.vec(&format!("{name}.beta"))?);
        Ok(x.chunks_exact(AUDIO_C).flat_map(|r| {
            let mean = r.iter().sum::<f32>() / AUDIO_C as f32;
            let var = r.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / AUDIO_C as f32;
            let scale = 1.0 / (var + 1e-5).sqrt();
            r.iter().zip(gamma.iter().zip(&beta)).map(|(v, (g, b))| (v - mean) * scale * g + b).collect::<Vec<_>>()
        }).collect())
    }

    /// The two transformer layers over [n][64], on the CPU: they are tiny.
    fn transformer(&self, mut x: Vec<f32>) -> Result<Vec<f32>> {
        const HD: usize = 32;
        const HEADS: usize = AUDIO_C / HD;
        let n = x.len() / AUDIO_C;
        for i in 0..2 {
            let name = |p: &str| format!("transformers.layers.{i}.{p}");
            let mut qkv = self.linear(&name("self_attn.to_qkv"), &self.layer_norm(&name("pre_norm"), &x)?, AUDIO_C)?;
            for (t, row) in qkv.chunks_exact_mut(3 * AUDIO_C).enumerate() {
                for head in row[..2 * AUDIO_C].chunks_exact_mut(HD) {
                    for j in 0..HD / 2 {
                        let (sn, cs) = (t as f32 / 10000f32.powf(2.0 * j as f32 / HD as f32)).sin_cos();
                        let (a, b) = (head[j], head[j + HD / 2]);
                        (head[j], head[j + HD / 2]) = (a * cs - b * sn, b * cs + a * sn);
                    }
                }
            }
            let mut att = vec![0f32; n * AUDIO_C];
            for (t, out) in att.chunks_exact_mut(AUDIO_C).enumerate() {
                for (h, out) in out.chunks_exact_mut(HD).enumerate().take(HEADS) {
                    let of = |row: usize, part: usize| &qkv[(row * 3 + part) * AUDIO_C + h * HD..][..HD];
                    let q = of(t, 0);
                    let score: Vec<f32> = (0..n).map(|j| q.iter().zip(of(j, 1)).map(|(a, b)| a * b).sum::<f32>() / (HD as f32).sqrt()).collect();
                    let top = score.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let sum: f32 = score.iter().map(|s| (s - top).exp()).sum();
                    for (j, s) in score.iter().enumerate() {
                        let p = (s - top).exp() / sum;
                        out.iter_mut().zip(of(j, 2)).for_each(|(o, v)| *o += p * v);
                    }
                }
            }
            x.iter_mut().zip(self.linear(&name("self_attn.to_out"), &att, AUDIO_C)?).for_each(|(x, v)| *x += v);
            let gu = self.linear(&name("ff.ff.0.proj"), &self.layer_norm(&name("ff_norm"), &x)?, AUDIO_C)?;
            let hidden: Vec<f32> = gu.chunks_exact(8 * AUDIO_C).flat_map(|r| {
                let (v, g) = r.split_at(4 * AUDIO_C);
                v.iter().zip(g).map(|(v, g)| v * g / (1.0 + (-g).exp())).collect::<Vec<_>>()
            }).collect();
            x.iter_mut().zip(self.linear(&name("ff.ff.2"), &hidden, 4 * AUDIO_C)?).for_each(|(x, v)| *x += v);
        }
        Ok(x)
    }

    fn put(&self, v: &[f32], st: &Stream) -> Result<DevBuf> {
        let d = DevBuf::alloc_async(v.len() * 4, st)?;
        d.upload(0, &f32_bytes(v), st)?;
        Ok(d)
    }

    /// A weight-normalized convolution of [ci][t], transposed by a stride of `up` if given.
    fn conv(&self, name: &str, x: &DevBuf, t: usize, dilation: usize, up: Option<usize>, st: &Stream) -> Result<DevBuf> {
        let shape = self.f.info(&format!("{name}.weight_v"))?.shape.clone();
        let (g, mut w) = (self.vec(&format!("{name}.weight_g"))?, self.vec(&format!("{name}.weight_v"))?);
        for (row, g) in w.chunks_exact_mut(shape[1] * shape[2]).zip(g) {
            let scale = (g as f64 / row.iter().map(|v| *v as f64 * *v as f64).sum::<f64>().sqrt()) as f32;
            row.iter_mut().for_each(|v| *v *= scale);
        }
        let w = self.put(&w, st)?;
        let bias = if self.f.has(&format!("{name}.bias")) { Some(self.put(&self.vec(&format!("{name}.bias"))?, st)?) } else { None };
        let b = bias.as_ref().map_or(null(), |b| b.ptr() as _);
        let kk = shape[2] as i32;
        if let Some(u) = up {
            let (ci, co) = (shape[0], shape[1]);
            ensure!(shape[2] == 2 * u && u % 2 == 0, "{name}: a kernel of {} for a stride of {u}", shape[2]);
            let out = DevBuf::alloc_async(co * t * u * 4, st)?;
            k!(gpu_conv_t1d(x.ptr(), w.ptr(), b, out.ptr(), 1, ci as i32, co as i32, t as i32, kk, u as i32, u as i32 / 2, s(st)))?;
            return Ok(out);
        }
        let (co, ci) = (shape[0], shape[1]);
        let out = DevBuf::alloc_async(co * t * 4, st)?;
        k!(gpu_conv1d(x.ptr(), w.ptr(), b, out.ptr(), 1, ci as i32, co as i32, t as i32, kk, 1, dilation as i32, dilation as i32 * (kk - 1) / 2, s(st)))?;
        Ok(out)
    }

    fn snake(&self, name: &str, x: &DevBuf, c: usize, t: usize, st: &Stream) -> Result<DevBuf> {
        let (a, b) = (self.put(&self.vec(&format!("{name}.alpha"))?, st)?, self.put(&self.vec(&format!("{name}.beta"))?, st)?);
        let out = DevBuf::alloc_async(c * t * 4, st)?;
        k!(gpu_magi2_snake(x.ptr(), out.ptr(), a.ptr(), b.ptr(), c as i32, t as i32, s(st)))?;
        Ok(out)
    }

    /// Latents [n][64] to 44.1 kHz stereo, [left, right] of 1024 samples a latent.
    pub fn decode(&self, latents: &[f32], st: &Stream) -> Result<[Vec<f32>; 2]> {
        let (mean, std) = (self.vec("latent_mean")?, self.vec("latent_std")?);
        let rows: Vec<f32> = latents.iter().enumerate().map(|(i, v)| v * std[i % AUDIO_C] + mean[i % AUDIO_C]).collect();
        let rows = self.transformer(rows)?;
        let mut t = rows.len() / AUDIO_C;
        ensure!(t > 0 && rows.len() == t * AUDIO_C, "{} audio latents", latents.len());
        let planar: Vec<f32> = (0..rows.len()).map(|i| rows[i % t * AUDIO_C + i / t]).collect();
        let mut x = self.conv("decoder.layers.0", &self.put(&planar, st)?, t, 1, None, st)?;
        let mut c = 2048;
        for (i, (up, out)) in [(8, 1024), (4, 512), (4, 256), (4, 128), (2, 128)].into_iter().enumerate() {
            let name = format!("decoder.layers.{}.layers", i + 1);
            x = self.conv(&format!("{name}.1"), &self.snake(&format!("{name}.0"), &x, c, t, st)?, t, 1, Some(up), st)?;
            (c, t) = (out, t * up);
            for (j, dilation) in [1, 3, 9].into_iter().enumerate() {
                let unit = format!("{name}.{}.layers", j + 2);
                let y = self.conv(&format!("{unit}.1"), &self.snake(&format!("{unit}.0"), &x, c, t, st)?, t, dilation, None, st)?;
                let y = self.conv(&format!("{unit}.3"), &self.snake(&format!("{unit}.2"), &y, c, t, st)?, t, 1, None, st)?;
                k!(gpu_magi2_add(DT_F32, x.ptr(), y.ptr(), (c * t) as i64, s(st)))?;
            }
        }
        let y = self.conv("decoder.layers.7", &self.snake("decoder.layers.6", &x, c, t, st)?, t, 1, None, st)?;
        debug_assert_eq!(t, latents.len() / AUDIO_C * AUDIO_HOP);
        let mut left = read(&y, 2 * t, st)?;
        ensure!(left.iter().all(|v| v.is_finite()), "the audio decoder gave values that aren't numbers");
        let right = left.split_off(t);
        Ok([left, right])
    }
}
