//! Steppe (<https://github.com/tensorforger/ComfyUI-Steppe>, MIT): 2x upscalers and translators of image latents.
//!
//! One network serves them all ([`Model`]): a window transformer over the target's 1/8 grid that predicts what a plain
//! estimate of the target (the source enlarged, or a 3x3 convolution of it) is missing, from noise, in one step or, for
//! the base models, a few Euler steps. What the estimate is and which statistics scale the residual depend on the file
//! ([`Task`]). The networks run in bf16; everything between their evaluations is f32 on the host, as the latents are
//! small.
//!
//! Upscalers of Wan 2.1's and MiniMax H3's video latents are other networks, which this doesn't run.

use crate::cuda::{memcpy_d2d, DevBuf, Stream};
use crate::ffi::{k, null, off, s, DT_BF16, P, PM};
use crate::lora::Unsupported;
use crate::offload::{plan, Layout, WeightSet};
use crate::sampling::torch_randn;
use crate::st::{bf16_bytes, SafeTensors};
use crate::vae::{bias_pad, conv2d, conv2d_residual, conv_krsc};
use anyhow::{bail, Context, Result};
use half::bf16;
use std::collections::HashMap;

/// Side of an attention window; a target grid's sides are padded to multiples of it.
const WINDOW: usize = 8;
const HEAD: usize = 64;
const FREQ: usize = 256;
const EPS: f32 = 1e-6;
/// Tokens through a block's attention or feed-forward at a time.
const BAND_TOKENS: usize = 16384;
/// How much of the last step's change of velocity the AyVAE models' Euler steps carry on.
const CORRECTION: f32 = 0.55;
/// AyVAE's latent: 32 colour channels, then 16 of opacity.
pub const AY: usize = 48;
pub const AY_RGB: usize = 32;

/// A VAE's latents as ComfyUI hands them over.
#[derive(Debug)]
pub struct Space {
    pub name: &'static str,
    pub display: &'static str,
    /// Channels as handed over, 2x2 patches included.
    pub channels: usize,
    /// FLUX.2's latents hold 2x2 patches of a 1/8 grid.
    pub patch: usize,
    /// Pixels a side per latent cell, unpacked.
    pub compression: usize,
    /// Per channel statistics the networks take out, none when the values are normalized already. One value is every
    /// channel's.
    mean: &'static [f32],
    std: &'static [f32],
}

const fn space(name: &'static str, display: &'static str, channels: usize, compression: usize, mean: &'static [f32], std: &'static [f32]) -> Space {
    Space { name, display, channels, patch: 1, compression, mean, std }
}

static SPACES: [Space; 13] = [
    space("ayvae_v1", "AyVAE", AY, 8, &[], &[]),
    Space { name: "flux_2", display: "FLUX.2", channels: 128, patch: 2, compression: 8, mean: &[], std: &[] },
    space("wan_2_1", "Wan 2.1", 16, 8, &crate::vae::LATENT_MEAN, &crate::vae::LATENT_STD),
    space("h3_image", "MiniMax-H3-Image", 24, 16, &[], &[]),
    space("h3_video", "MiniMax H3 video", 24, 16, &[], &[]),
    space("sdxl", "SDXL", 4, 8, &[0.0], &[1.0 / 0.13025]),
    space("sd_1_5", "SD 1.5", 4, 8, &[0.0], &[1.0 / 0.18215]),
    space("sd_3_5", "SD 3.5", 16, 8, &[0.0609], &[1.0 / 1.5305]),
    space("flux_1", "FLUX.1", 16, 8, &[0.1159], &[1.0 / 0.3611]),
    space("dinac3_96", "dinac3_96", 96, 16, &[], &[]),
    space("ming_image", "Ming Image 0.2", 16, 8,
        &[-0.0586, -0.0151, -0.0631, 0.0459, -0.0352, -0.0133, -0.0111, 0.0419, -0.0014, -0.0881, 0.0092, 0.0833, 0.0004, -0.0075, 0.0421, 0.019],
        &[0.1275, 0.0958, 0.1072, 0.1255, 0.0866, 0.1087, 0.1125, 0.0955, 0.1485, 0.0929, 0.0989, 0.0901, 0.1011, 0.0909, 0.1086, 0.1081]),
    space("kvae_2d_3_0", "KVAE-2D-3.0", 32, 8,
        &[0.0701, 0.2181, -0.215, -0.1483, -0.262, -0.0249, -0.101, -0.0892, -0.0864, -0.1157, -0.5594, 0.0976, -0.019, -0.1269, 0.3131, 0.1196,
            0.297, 0.3681, -0.007, -0.1479, 0.2229, 0.3058, 0.1596, -0.0709, 0.0925, 0.2874, 0.18, 0.1544, -0.4082, 0.7076, 0.0099, -0.4004],
        &[0.7557, 0.8321, 0.8659, 0.8238, 0.8173, 0.8416, 0.8027, 0.9145, 0.9441, 0.9568, 0.9708, 0.9662, 0.888, 0.9661, 0.8984, 0.8751,
            0.9853, 0.8992, 0.9992, 0.9313, 0.9727, 0.942, 0.8825, 0.9456, 0.9265, 0.8796, 0.878, 0.8101, 0.8616, 0.9596, 1.027, 0.8046]),
    space("qwen_image_2_1", "Qwen Image 2.1", 64, 16, &crate::vae21::LATENT_MEAN, &crate::vae21::LATENT_STD),
];

pub fn space_named(name: &str) -> Option<&'static Space> {
    SPACES.iter().find(|s| s.name == name)
}

impl Space {
    /// Channels of the unpacked latent.
    pub fn model_channels(&self) -> usize {
        self.channels / (self.patch * self.patch)
    }

    fn stat(v: &[f32], c: usize) -> f32 {
        v[if v.len() == 1 { 0 } else { c }]
    }

    /// One latent [channels, h, w] as handed over, unpacked and normalized.
    fn normalize(&self, x: &[f32], h: usize, w: usize) -> Planes {
        let mut p = Planes { c: self.channels, h, w, data: x.to_vec() };
        if self.patch == 2 {
            p = p.pixel_shuffle();
        }
        if !self.mean.is_empty() {
            p.each_channel(|c, v| (v - Self::stat(self.mean, c)) / Self::stat(self.std, c));
        }
        p
    }
}

/// A host image, f32 [c, h, w].
#[derive(Clone, Debug, PartialEq)]
pub struct Planes {
    pub c: usize,
    pub h: usize,
    pub w: usize,
    pub data: Vec<f32>,
}

impl Planes {
    fn each_channel(&mut self, f: impl Fn(usize, f32) -> f32) {
        let hw = self.h * self.w;
        for (c, plane) in self.data.chunks_exact_mut(hw).enumerate() {
            plane.iter_mut().for_each(|v| *v = f(c, *v));
        }
    }

    /// torch's PixelShuffle(2).
    fn pixel_shuffle(&self) -> Planes {
        let (c, h, w) = (self.c / 4, self.h * 2, self.w * 2);
        let mut data = vec![0f32; self.data.len()];
        for (i, row) in data.chunks_exact_mut(w).enumerate() {
            let (o, y) = (i / h, i % h);
            for (x, v) in row.iter_mut().enumerate() {
                *v = self.data[((o * 4 + (y % 2) * 2 + x % 2) * self.h + y / 2) * self.w + x / 2];
            }
        }
        Planes { c, h, w, data }
    }

    /// torch's PixelUnshuffle(2); both sides are even.
    fn pixel_unshuffle(&self) -> Planes {
        let (c, h, w) = (self.c * 4, self.h / 2, self.w / 2);
        let mut data = vec![0f32; self.data.len()];
        for (i, row) in data.chunks_exact_mut(w).enumerate() {
            let (o, y) = (i / h, i % h);
            let (dy, dx) = (o % 4 / 2, o % 2);
            for (x, v) in row.iter_mut().enumerate() {
                *v = self.data[(o / 4 * self.h + y * 2 + dy) * self.w + x * 2 + dx];
            }
        }
        Planes { c, h, w, data }
    }

    /// The last row and column repeated to `h` x `w`, or the image cut to it.
    fn resized(self, h: usize, w: usize) -> Planes {
        if (self.h, self.w) == (h, w) {
            return self;
        }
        let mut data = Vec::with_capacity(self.c * h * w);
        for plane in self.data.chunks_exact(self.h * self.w) {
            for y in 0..h {
                let row = &plane[y.min(self.h - 1) * self.w..][..self.w];
                data.extend_from_slice(&row[..w.min(self.w)]);
                data.extend(std::iter::repeat(row[self.w - 1]).take(w.saturating_sub(self.w)));
            }
        }
        Planes { c: self.c, h, w, data }
    }

    /// Twice the size, bilinear with half-pixel centres (`interpolate(scale_factor=2, align_corners=False)`).
    fn enlarged(&self) -> Planes {
        let (h, w) = (self.h * 2, self.w * 2);
        // each output lies a quarter from its nearer source pixel
        let near = |i: usize, n: usize| (i / 2, if i % 2 == 0 { (i / 2).saturating_sub(1) } else { (i / 2 + 1).min(n - 1) });
        let mut data = Vec::with_capacity(self.c * h * w);
        for plane in self.data.chunks_exact(self.h * self.w) {
            for y in 0..h {
                let (a, b) = near(y, self.h);
                let (ra, rb) = (&plane[a * self.w..][..self.w], &plane[b * self.w..][..self.w]);
                data.extend((0..w).map(|x| {
                    let (p, q) = near(x, self.w);
                    0.75 * (0.75 * ra[p] + 0.25 * ra[q]) + 0.25 * (0.75 * rb[p] + 0.25 * rb[q])
                }));
            }
        }
        Planes { c: self.c, h, w, data }
    }

    /// A 3x3 convolution, `kernel` [out, c, 3, 3], past the border zeros or, with `replicate`, the nearest pixel.
    fn conv3(&self, kernel: &[f32], bias: &[f32], replicate: bool) -> Planes {
        let (h, w) = (self.h, self.w);
        let mut data = vec![0f32; bias.len() * h * w];
        // every input channel with a border of one pixel
        let (ph, pw) = (h + 2, w + 2);
        let mut padded = vec![0f32; self.c * ph * pw];
        for (p, plane) in padded.chunks_exact_mut(ph * pw).zip(self.data.chunks_exact(h * w)) {
            for y in 0..ph {
                for x in 0..pw {
                    let inside = (1..=h).contains(&y) && (1..=w).contains(&x);
                    if inside || replicate {
                        p[y * pw + x] = plane[y.clamp(1, h).wrapping_sub(1) * w + x.clamp(1, w) - 1];
                    }
                }
            }
        }
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let per = bias.len().div_ceil(threads).max(1);
        std::thread::scope(|scope| {
            for (t, part) in data.chunks_mut(per * h * w).enumerate() {
                let padded = &padded;
                scope.spawn(move || {
                    for (j, out) in part.chunks_exact_mut(h * w).enumerate() {
                        let o = t * per + j;
                        out.fill(bias[o]);
                        for c in 0..self.c {
                            for tap in 0..9 {
                                let k = kernel[(o * self.c + c) * 9 + tap];
                                for (y, row) in out.chunks_exact_mut(w).enumerate() {
                                    let src = &padded[(c * ph + y + tap / 3) * pw + tap % 3..][..w];
                                    row.iter_mut().zip(src).for_each(|(d, v)| *d += k * v);
                                }
                            }
                        }
                    }
                });
            }
        });
        Planes { c: bias.len(), h, w, data }
    }

    /// Channel-last bf16 of `parts`, side by side.
    fn nhwc(parts: &[&Planes]) -> Vec<u8> {
        let hw = parts[0].h * parts[0].w;
        let c: usize = parts.iter().map(|p| p.c).sum();
        let mut out = vec![0u8; hw * c * 2];
        let mut at = 0;
        for p in parts {
            for plane in p.data.chunks_exact(hw) {
                for (px, v) in out.chunks_exact_mut(c * 2).zip(plane) {
                    px[at * 2..at * 2 + 2].copy_from_slice(&bf16::from_f32(*v).to_le_bytes());
                }
                at += 1;
            }
        }
        out
    }

    fn from_nhwc(bytes: &[u8], c: usize, h: usize, w: usize) -> Planes {
        let mut data = vec![0f32; c * h * w];
        for (i, px) in bytes.chunks_exact(c * 2).enumerate() {
            for ch in 0..c {
                data[ch * h * w + i] = bf16::from_le_bytes([px[ch * 2], px[ch * 2 + 1]]).to_f32();
            }
        }
        Planes { c, h, w, data }
    }
}

/// What a Steppe file's metadata says it is.
#[derive(Clone, Debug)]
pub struct Info {
    pub name: String,
    /// The space of the result, and of an upscaler's input.
    pub target: &'static Space,
    /// A translator's input space.
    pub source: Option<&'static Space>,
    /// One evaluation, not a base model's several.
    pub single_step: bool,
    config: serde_json::Value,
}

/// True if a file's metadata says it's a Steppe network (not AyVAE).
pub fn is_steppe(metadata: &HashMap<String, String>) -> bool {
    metadata.contains_key("steppe.format")
}

fn refuse<T>(what: String) -> Result<T> {
    Err(Unsupported(what).into())
}

impl Info {
    pub fn read(metadata: &HashMap<String, String>) -> Result<Info> {
        let get = |k: &str| metadata.get(k).map(String::as_str).with_context(|| format!("a Steppe file without {k}"));
        if get("steppe.format")? != "1" {
            return refuse(format!("Steppe file format {}", get("steppe.format")?));
        }
        let name = metadata.get("steppe.name").cloned().unwrap_or_default();
        let find = |s: &str| match space_named(s) {
            Some(s) => Ok(s),
            None => refuse(format!("{name}: Steppe's latent space {s}")),
        };
        let target = find(get("steppe.latent_space")?)?;
        let source = match metadata.get("steppe.source_latent_space").map(String::as_str) {
            None | Some("") => None,
            Some(s) => Some(find(s)?),
        };
        let kind = get("steppe.kind")?;
        // named before anything loads: these are networks of their own
        match (target.name, source) {
            ("ayvae_v1", _) | ("flux_2", None) => {}
            ("flux_2", Some(s)) if s.name == "h3_image" => {}
            ("wan_2_1", None) => return refuse(format!("{name}: Steppe's Wan 2.1 upscalers (this backend runs its AyVAE and FLUX.2 upscalers and its translators)")),
            ("h3_video", None) => return refuse(format!("{name}: Steppe's MiniMax H3 video upscalers (this backend runs its image models)")),
            (t, s) => return refuse(format!("{name}: a Steppe model from {} to {t}", s.map_or(t, |s| s.name))),
        }
        let single_step = match kind {
            "single_step" => true,
            "flow" => false,
            k => return refuse(format!("{name}: a Steppe model of kind {k}")),
        };
        let config = serde_json::from_str(get("steppe.model_config")?).context("steppe.model_config")?;
        Ok(Info { name, target, source, single_step, config })
    }

    /// The space of the latents it reads.
    pub fn input(&self) -> &'static Space {
        self.source.unwrap_or(self.target)
    }

    /// (steps, shift) a base model is meant to run with.
    pub fn recommended(&self) -> (usize, f32) {
        match (self.target.name, self.source.is_some()) {
            ("ayvae_v1", false) => (6, 1.25),
            ("ayvae_v1", true) => (4, 1.25),
            _ => (30, 2.0),
        }
    }

    /// Whether the network also takes a guidance scale, learned by distillation. AyVAE's translators don't.
    pub fn guided(&self) -> bool {
        self.single_step && !(self.source.is_some() && self.target.name == "ayvae_v1")
    }
}

/// `SteppeUpscaleLatent`'s and `SteppeTranslateLatent`'s inputs, `None` where the nodes say "recommended" or "none".
#[derive(Clone, Debug)]
pub struct Settings {
    /// The high frequency feature, 0 to 1: how much fine detail to aim for.
    pub hff: Option<f32>,
    pub negative_hff: Option<f32>,
    pub guidance: f32,
    pub steps: Option<usize>,
    pub shift: Option<f32>,
    pub noise_scale: Option<f32>,
    pub seed: u64,
}

impl Default for Settings {
    fn default() -> Self {
        Settings { hff: None, negative_hff: None, guidance: 1.0, steps: None, shift: None, noise_scale: None, seed: 0 }
    }
}

/// What surrounds the network: the plain estimate its residual is added to, and the statistics.
enum Task {
    /// Twice the size in AyVAE's space.
    AyUpscale(AyStats),
    /// Another VAE's latent to AyVAE's: `std` in place of the residual's scale, and the estimate's convolution.
    AyTranslate { stats: AyStats, kernel: Vec<f32>, bias: Vec<f32> },
    /// Twice the size in FLUX.2's space.
    Flux { std: Vec<f32> },
    /// MiniMax-H3-Image's latent to FLUX.2's.
    FluxTranslate { kernel: Vec<f32>, bias: Vec<f32>, mean: Vec<f32>, std: Vec<f32> },
}

struct AyStats {
    center: Vec<f32>,
    scale: Vec<f32>,
    residual: Vec<f32>,
    rgb_center: Vec<f32>,
    rgb_scale: Vec<f32>,
}

/// AyVAE's opacity code of an opaque image, which its latents are relative to: `opaque` gives the raw [16, h, w] code of
/// a fully opaque h x w latent, and `scale` the channels' scale.
pub struct Opacity<'a> {
    pub scale: &'a [f32],
    pub opaque: &'a mut dyn FnMut(usize, usize) -> Result<Vec<f32>>,
}

/// A linear layer on the host, bf16 weights with bf16 results.
struct HostLinear {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl HostLinear {
    fn load(st: &SafeTensors, name: &str) -> Result<Self> {
        Ok(HostLinear { w: st.f32_vec(&format!("{name}.weight"), true)?, b: st.f32_vec(&format!("{name}.bias"), true)? })
    }

    fn run(&self, x: &[f32]) -> Vec<f32> {
        self.w.chunks_exact(x.len()).zip(&self.b).map(|(w, b)| bf(w.iter().zip(x).map(|(w, x)| w * x).sum::<f32>() + b)).collect()
    }
}

struct Projection(HostLinear, HostLinear);

impl Projection {
    fn load(st: &SafeTensors, name: &str) -> Result<Self> {
        let p = format!("conditioning.{name}_projection");
        Ok(Projection(HostLinear::load(st, &format!("{p}.0"))?, HostLinear::load(st, &format!("{p}.2"))?))
    }

    /// The sinusoidal embedding of `v` through the two layers.
    fn run(&self, v: f32) -> Vec<f32> {
        let half = FREQ / 2;
        let angle = |i: usize| v * (-(10000f32.ln()) * i as f32 / half as f32).exp();
        let e: Vec<f32> = (0..half).map(|i| bf(angle(i).sin())).chain((0..half).map(|i| bf(angle(i).cos()))).collect();
        self.1.run(&self.0.run(&e).into_iter().map(silu).collect::<Vec<_>>())
    }
}

fn bf(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

fn silu(x: f32) -> f32 {
    bf(x / (1.0 + (-x).exp()))
}

/// [`crate::vae::conv2d`]'s weight and bias at `key` in `lay`.
fn add_conv(lay: &mut Layout, st: &SafeTensors, key: &str, name: &str) -> Result<()> {
    let (w, cout, ..) = conv_krsc(st, &format!("{name}.weight"), 0)?;
    lay.bytes(&format!("{key}.w"), w);
    lay.bytes(&format!("{key}.b"), bias_pad(st, &format!("{name}.bias"), cout)?);
    Ok(())
}

fn add_linear(lay: &mut Layout, st: &SafeTensors, key: &str, name: &str, (n, k): (usize, usize)) -> Result<()> {
    let shape = &st.info(&format!("{name}.weight"))?.shape;
    if *shape != [n, k] {
        bail!("{name}: {shape:?}, expected {n}x{k}");
    }
    lay.bf16(st, &format!("{key}.w"), &[format!("{name}.weight")])?;
    lay.bf16(st, &format!("{key}.b"), &[format!("{name}.bias")])
}

/// A depthwise 3x3 weight [c, 1, 3, 3] as `gpu_steppe_dwconv3` reads it: bf16 [9, c].
pub(crate) fn depthwise(st: &SafeTensors, name: &str) -> Result<Vec<u8>> {
    let shape = &st.info(name)?.shape;
    if shape[1..] != [1, 3, 3] {
        bail!("{name}: a depthwise weight of shape {shape:?}");
    }
    let c = shape[0];
    let w = st.f32_vec(name, false)?;
    Ok(bf16_bytes(&(0..9 * c).map(|i| w[i % c * 9 + i / c]).collect::<Vec<_>>()))
}

/// Rows of a linear layer's product, `x` [rows, k] to `out` [rows, n].
#[allow(clippy::too_many_arguments)]
pub(crate) fn linear(x: P, w: PM, b: PM, out: PM, rows: usize, n: usize, kk: usize, st: &Stream) -> Result<()> {
    k!(gpu_gemm(x, kk as i64, w, kk as i64, out, n as i64, b, rows as i64, n as i64, kk as i64, 1, DT_BF16, DT_BF16, 1.0, 0.0, s(st)))
}

/// A loaded network with what its file says about it.
pub struct Model {
    pub info: Info,
    task: Task,
    /// Width, heads, feed-forward width, conditioning width.
    dim: usize,
    heads: usize,
    ffn: usize,
    cond: usize,
    /// The source encoder's width and residual blocks.
    enc: usize,
    enc_blocks: usize,
    /// Channels of the network's source and of its result.
    source_ch: usize,
    ch: usize,
    sigma: Projection,
    hff: Projection,
    guidance: Option<Projection>,
    null_hff: Vec<f32>,
    globals: DevBuf,
    gl: Layout,
    pub blocks: WeightSet,
}

/// One image ready for the network.
struct Prepared {
    source: Planes,
    /// The estimate, and as the network sees it.
    base: Planes,
    seen: Option<Planes>,
    /// The target's size without the padding.
    h: usize,
    w: usize,
}

impl Model {
    pub fn load(st: &SafeTensors, block_budget: usize, slots: usize, threads: usize, s0: &Stream) -> Result<Self> {
        let info = Info::read(&st.metadata)?;
        let c = &info.config;
        let int = |key: &str, default: usize| c.get(key).and_then(|v| v.as_u64()).map_or(default, |v| v as usize);
        if int("base_mlp_hidden", 0) != 0 {
            return refuse(format!("{}: Steppe's base_mlp_hidden", info.name));
        }
        let (dim, depth, ffn, cond) = (int("width", 768), int("depth", 18), int("mlp_hidden", 3072), int("condition_dim", 512));
        let (enc, enc_blocks) = (int("source_encoder_width", 512), int("source_encoder_blocks", 2));
        if int("head_dim", HEAD) != HEAD || dim % HEAD != 0 || dim % 8 != 0 || ffn % 8 != 0 || enc % 8 != 0 {
            return refuse(format!("{}: a Steppe network of width {dim}, feed-forward {ffn} and encoder {enc}", info.name));
        }
        let heads = dim / HEAD;
        let ay = info.target.name == "ayvae_v1";
        let input = info.input();
        let ch = if ay && !matches!(input.name, "ayvae_v1" | "ming_image" | "qwen_image_2_1") { AY_RGB } else if ay { AY } else { AY_RGB };
        let source_ch = input.model_channels() * if ay && info.source.is_some() && input.compression == 8 { 4 } else { 1 };
        let v = |name: &str, n: usize| -> Result<Vec<f32>> {
            let v = st.f32_vec(name, false)?;
            if v.len() != n {
                bail!("{name}: {} values, expected {n}", v.len());
            }
            Ok(v)
        };
        let config_std = || -> Result<Vec<f32>> {
            let v: Vec<f32> = c["residual_std"].as_array().context("residual_std")?.iter().filter_map(|v| v.as_f64()).map(|v| v as f32).collect();
            if v.len() != ch {
                bail!("{} residual_std values for {ch} channels", v.len());
            }
            Ok(v)
        };
        let stats = |residual: &str| -> Result<AyStats> {
            Ok(AyStats {
                center: v("stats.center", ch)?,
                scale: v("stats.scale", ch)?,
                residual: v(residual, ch)?,
                rgb_center: v("stats.rgb_center", AY_RGB)?,
                rgb_scale: v("stats.rgb_scale", AY_RGB)?,
            })
        };
        let task = match (ay, info.source.is_some()) {
            (true, false) => Task::AyUpscale(stats("stats.residual")?),
            (true, true) => {
                // FLUX.2's estimate is fitted on its own 1/8 grid, every other on 2x2 patches
                let (o, i) = if input.name == "flux_2" { (ch, AY_RGB) } else { (4 * ch, source_ch) };
                Task::AyTranslate { stats: stats("stats.std")?, kernel: v("stats.kernel", o * i * 9)?, bias: v("stats.bias", o)? }
            }
            (false, false) => Task::Flux { std: config_std()? },
            (false, true) => Task::FluxTranslate {
                kernel: v("linear_base.weight", 4 * ch * source_ch * 9)?,
                bias: v("linear_base.bias", 4 * ch)?,
                mean: v("residual_mean", ch)?,
                std: v("residual_std", ch)?,
            },
        };

        let mut gl = Layout::new();
        add_conv(&mut gl, st, "in", "input_conv")?;
        add_conv(&mut gl, st, "e.in", "source_encoder.input_conv")?;
        let norm = |l: &mut Layout, key: &str, name: &str| -> Result<()> {
            l.bf16(st, &format!("{key}.w"), &[format!("{name}.weight")])?;
            l.bf16(st, &format!("{key}.b"), &[format!("{name}.bias")])
        };
        for i in 0..enc_blocks {
            let p = format!("source_encoder.blocks.{i}");
            norm(&mut gl, &format!("e{i}.n1"), &format!("{p}.norm_first"))?;
            add_conv(&mut gl, st, &format!("e{i}.c1"), &format!("{p}.conv_first"))?;
            norm(&mut gl, &format!("e{i}.n2"), &format!("{p}.norm_second"))?;
            add_conv(&mut gl, st, &format!("e{i}.c2"), &format!("{p}.conv_second"))?;
        }
        norm(&mut gl, "e.un", "source_encoder.upsample_norm")?;
        add_conv(&mut gl, st, "e.up", "source_encoder.upsample")?;
        add_conv(&mut gl, st, "e.out", "source_encoder.output")?;
        add_linear(&mut gl, st, "om", "output_modulation.1", (2 * dim, cond))?;
        add_linear(&mut gl, st, "out", "output", (ch, dim))?;
        if st.info("input_conv.weight")?.shape != [dim, 2 * ch, 3, 3] || st.info("source_encoder.input_conv.weight")?.shape != [enc, source_ch, 3, 3] {
            bail!("{}: its input layers don't match its description", info.name);
        }
        let mut host = vec![0u8; gl.size];
        gl.pack(st, &mut host)?;
        let globals = DevBuf::alloc(gl.size)?;
        globals.upload(0, &host, s0)?;

        let mut layouts = Vec::with_capacity(depth);
        for i in 0..depth {
            let n = |x: &str| format!("blocks.{i}.{x}");
            let mut l = Layout::new();
            add_linear(&mut l, st, "mod", &n("modulation.1"), (6 * dim, cond))?;
            add_linear(&mut l, st, "qkv", &n("qkv"), (3 * dim, dim))?;
            add_linear(&mut l, st, "ao", &n("attention_output"), (dim, dim))?;
            add_linear(&mut l, st, "f1", &n("feed_forward_input"), (ffn, dim))?;
            add_linear(&mut l, st, "f2", &n("feed_forward_output"), (dim, ffn))?;
            for (key, name, len) in [("qn", "query_norm.weight", HEAD), ("kn", "key_norm.weight", HEAD), ("rb", "relative_bias", heads * 225),
                ("dw.b", "feed_forward_conv.bias", ffn)] {
                if st.info(&n(name))?.numel() != len {
                    bail!("{}: {:?}, expected {len} values", n(name), st.info(&n(name))?.shape);
                }
                l.bf16(st, key, &[n(name)])?;
            }
            l.bytes("dw.w", depthwise(st, &n("feed_forward_conv.weight"))?);
            layouts.push(l);
        }
        s0.sync()?;
        let pl = plan(&layouts, block_budget, slots);
        Ok(Model {
            task,
            dim,
            heads,
            ffn,
            cond,
            enc,
            enc_blocks,
            source_ch,
            ch,
            sigma: Projection::load(st, "sigma")?,
            hff: Projection::load(st, "hff")?,
            guidance: if info.guided() { Some(Projection::load(st, "guidance")?) } else { None },
            null_hff: st.f32_vec("conditioning.null_hff", true)?,
            globals,
            gl,
            blocks: WeightSet::load("steppe blocks", st, layouts, pl, threads)?,
            info,
        })
    }

    /// Whether it needs AyVAE's opacity: every upscaler of its latents, and the translators that write opacity.
    pub fn needs_opacity(&self) -> bool {
        match &self.task {
            Task::AyUpscale(_) => true,
            Task::AyTranslate { .. } => self.ch == AY,
            _ => false,
        }
    }

    /// The target's size for an `h` x `w` latent as handed over, in cells of 8 pixels, padded for the windows.
    fn target(&self, h: usize, w: usize) -> (usize, usize) {
        let f = self.info.input().patch * self.factor();
        ((h * f).next_multiple_of(WINDOW), (w * f).next_multiple_of(WINDOW))
    }

    /// Target cells per unpacked source cell along a side.
    fn factor(&self) -> usize {
        if self.info.source.is_some() { self.info.input().compression / 8 } else { 2 }
    }

    /// The result's channels, height and width for an `h` x `w` latent.
    pub fn output_shape(&self, h: usize, w: usize) -> (usize, usize, usize) {
        let t = self.info.target;
        let f = self.info.input().patch * self.factor();
        (t.channels, h * f / t.patch, w * f / t.patch)
    }

    /// Activations (bytes) for an `h` x `w` latent.
    pub fn activation_bytes(&self, h: usize, w: usize) -> usize {
        let (th, tw) = self.target(h, w);
        let n = th * tw;
        let band = self.band(tw) * tw;
        // the tokens, the encoder's output while they form, and a band's hidden rows before and after the convolution
        n * self.dim * 2 * 2 + (n * self.enc * 4).max((band + 2 * tw) * self.ffn * 4 + band * self.dim * 8) + (64 << 20)
    }

    /// Rows of a `w` wide grid through a block at a time, whole windows.
    fn band(&self, w: usize) -> usize {
        (BAND_TOKENS / (w * WINDOW)).max(1) * WINDOW
    }

    /// Evaluations of the network per image.
    pub fn passes(&self, s: &Settings) -> usize {
        if self.info.single_step { 1 } else { s.steps.unwrap_or(self.info.recommended().0) * if s.guidance != 1.0 { 2 } else { 1 } }
    }

    fn g(&self, key: &str) -> PM {
        self.globals.at(self.gl.off(key))
    }

    #[allow(clippy::too_many_arguments)]
    fn conv(&self, key: &str, x: PM, out: PM, h: usize, w: usize, cin: usize, cout: usize, r: usize, st: &Stream) -> Result<()> {
        conv2d(x, self.g(&format!("{key}.w")), self.g(&format!("{key}.b")), out, h, w, cin, cout, r, st)
    }

    /// The source through its encoder: [2h, 2w, dim].
    fn encode_source(&self, source: &Planes, st: &Stream) -> Result<DevBuf> {
        let (h, w, e) = (source.h, source.w, self.enc);
        let p = h * w;
        // as `make_group_norm` picks them
        let groups = (1..=32.min(e)).rev().find(|g| e % g == 0).unwrap_or(1);
        let stats = DevBuf::alloc_async(groups * 8, st)?;
        let alloc = |n: usize| DevBuf::alloc_async(n * 2, st);
        let norm = |key: &str, x: &DevBuf, out: &DevBuf| {
            k!(gpu_group_norm(x.ptr(), out.ptr(), self.g(&format!("{key}.w")), self.g(&format!("{key}.b")), stats.ptr(), p as i64, e as i32,
                groups as i32, EPS, 1, s(st)))
        };
        let input = alloc(p * self.source_ch)?;
        input.upload(0, &Planes::nhwc(&[source]), st)?;
        let mut x = alloc(p * e)?;
        self.conv("e.in", input.ptr(), x.ptr(), h, w, self.source_ch, e, 3, st)?;
        drop(input);
        let (t, u) = (alloc(p * e)?, alloc(p * e)?);
        for i in 0..self.enc_blocks {
            norm(&format!("e{i}.n1"), &x, &t)?;
            self.conv(&format!("e{i}.c1"), t.ptr(), u.ptr(), h, w, e, e, 3, st)?;
            norm(&format!("e{i}.n2"), &u, &t)?;
            let y = alloc(p * e)?;
            let key = format!("e{i}.c2");
            conv2d_residual(t.ptr(), self.g(&format!("{key}.w")), self.g(&format!("{key}.b")), x.ptr(), y.ptr(), h, w, e, e, 3, st)?;
            x = y;
        }
        norm("e.un", &x, &t)?;
        drop((x, u));
        let up = alloc(p * 4 * e)?;
        self.conv("e.up", t.ptr(), up.ptr(), h, w, e, 4 * e, 3, st)?;
        drop(t);
        let wide = alloc(p * 4 * e)?;
        k!(gpu_sn_pixel_shuffle(up.ptr(), wide.ptr(), h as i32, w as i32, e as i32, 2, s(st)))?;
        drop(up);
        let out = alloc(p * 4 * self.dim)?;
        self.conv("e.out", wide.ptr(), out.ptr(), 2 * h, 2 * w, e, self.dim, 1, st)?;
        Ok(out)
    }

    /// The conditioning vector, through the SiLU every modulation starts with: bf16 [cond].
    fn condition(&self, sigma: f32, hff: Option<f32>, guidance: f32) -> Vec<f32> {
        let mut c = self.sigma.run(sigma * 1000.0);
        let h = hff.map_or_else(|| self.null_hff.clone(), |v| self.hff.run(v * 1000.0));
        c.iter_mut().zip(&h).for_each(|(a, b)| *a = bf(*a + b));
        if let Some(g) = &self.guidance {
            c.iter_mut().zip(g.run((guidance - 1.0) * 500.0)).for_each(|(a, b)| *a = bf(*a + b));
        }
        let r = (c.iter().map(|v| v * v).sum::<f32>() / c.len() as f32 + f32::EPSILON).sqrt().recip();
        c.iter().map(|v| silu(bf(v * r))).collect()
    }

    /// The network's velocity for `residual` at `sigma`. `encoded` is [`Self::encode_source`]'s.
    #[allow(clippy::too_many_arguments)]
    fn evaluate(&mut self, residual: &Planes, seen: &Planes, encoded: &DevBuf, sigma: f32, hff: Option<f32>, guidance: f32, st: &Stream) -> Result<Planes> {
        let (h, w, d, f) = (residual.h, residual.w, self.dim, self.ffn);
        let n = h * w;
        let (hi, wi, di) = (h as i32, w as i32, d as i32);
        let alloc = |n: usize| DevBuf::alloc_async(n * 2, st);
        let cond = alloc(self.cond)?;
        cond.upload(0, &bf16_bytes(&self.condition(sigma, hff, guidance)), st)?;
        let x = alloc(n * d)?;
        {
            let input = alloc(n * 2 * self.ch)?;
            input.upload(0, &Planes::nhwc(&[residual, seen]), st)?;
            conv2d_residual(input.ptr(), self.g("in.w"), self.g("in.b"), encoded.ptr(), x.ptr(), h, w, 2 * self.ch, d, 3, st)?;
        }
        let rows = self.band(w).min(h);
        // translators to AyVAE run under torch's autocast, whose norms stay in f32
        let round = if matches!(self.task, Task::AyTranslate { .. }) { 2 } else { 0 };
        let m = alloc(6 * d)?;
        let part = |i: usize| m.at(i * d * 2);
        let t = alloc(rows * w * d)?;
        for b in 0..self.blocks.len() {
            let base = self.blocks.acquire(b, st)?;
            let l = &self.blocks.layouts[b];
            let at = |key: &str| off(base, l.off(key));
            linear(cond.ptr(), at("mod.w"), at("mod.b"), m.ptr(), 1, 6 * d, self.cond, st)?;
            let shift = if b % 2 == 1 { WINDOW / 2 } else { 0 };
            {
                let (qkv, a) = (alloc(rows * w * 3 * d)?, alloc(rows * w * d)?);
                for y0 in (0..h).step_by(rows) {
                    let r = rows.min(h - y0);
                    k!(gpu_steppe_ln(x.ptr(), t.ptr(), null(), null(), part(1), part(0), EPS, hi, wi, di, y0 as i32, r as i32, shift as i32, round, s(st)))?;
                    linear(t.ptr(), at("qkv.w"), at("qkv.b"), qkv.ptr(), r * w, 3 * d, d, st)?;
                    k!(gpu_steppe_window_attn(qkv.ptr(), a.ptr(), at("qn"), at("kn"), at("rb"), EPS, r as i32, wi, self.heads as i32, hi, y0 as i32,
                        (shift != 0) as i32, s(st)))?;
                    linear(a.ptr(), at("ao.w"), at("ao.b"), t.ptr(), r * w, d, d, st)?;
                    k!(gpu_steppe_add_band(x.ptr(), t.ptr(), part(2), hi, wi, di, y0 as i32, r as i32, shift as i32, s(st)))?;
                }
            }
            // the hidden rows [above, band, below]: the convolution reads one row past the band, computed before the band
            // above changed the tokens it comes from
            let row = w * f * 2;
            let (hidden, mixed) = (alloc((rows + 2) * w * f)?, alloc(rows * w * f)?);
            let below = alloc((rows + 1) * w * d)?;
            for y0 in (0..h).step_by(rows) {
                let r = rows.min(h - y0);
                if y0 > 0 {
                    memcpy_d2d(hidden.ptr(), hidden.at(rows * row), row, st)?;
                }
                let read = (y0 + r + 1).min(h) - y0;
                k!(gpu_steppe_ln(x.ptr(), below.ptr(), null(), null(), part(4), part(3), EPS, hi, wi, di, y0 as i32, read as i32, 0, round, s(st)))?;
                linear(below.ptr(), at("f1.w"), at("f1.b"), hidden.at(row), read * w, f, d, st)?;
                let (first, top) = if y0 > 0 { (hidden.ptr(), 1) } else { (hidden.at(row), 0) };
                k!(gpu_steppe_dwconv3(first, at("dw.w"), at("dw.b"), mixed.ptr(), (read + top) as i32, wi, f as i32, top as i32, r as i32, 1, s(st)))?;
                linear(mixed.ptr(), at("f2.w"), at("f2.b"), t.ptr(), r * w, d, f, st)?;
                k!(gpu_steppe_add_band(x.ptr(), t.ptr(), part(5), hi, wi, di, y0 as i32, r as i32, 0, s(st)))?;
            }
            self.blocks.release(b, st)?;
        }
        linear(cond.ptr(), self.g("om.w"), self.g("om.b"), m.ptr(), 1, 2 * d, self.cond, st)?;
        let out = alloc(n * self.ch)?;
        for y0 in (0..h).step_by(rows) {
            let r = rows.min(h - y0);
            k!(gpu_steppe_ln(x.ptr(), t.ptr(), null(), null(), part(1), part(0), EPS, hi, wi, di, y0 as i32, r as i32, 0, round, s(st)))?;
            linear(t.ptr(), self.g("out.w"), self.g("out.b"), out.at(y0 * w * self.ch * 2), r * w, self.ch, d, st)?;
        }
        let mut bytes = vec![0u8; n * self.ch * 2];
        out.download(0, &mut bytes, st)?;
        Ok(Planes::from_nhwc(&bytes, self.ch, h, w))
    }

    /// The network's source and estimate for an unpacked, normalized latent.
    fn prepare(&self, codes: Planes, opacity: &mut Option<Opacity>) -> Result<Prepared> {
        let f = self.factor();
        let (h, w) = (codes.h * f, codes.w * f);
        let mut codes = codes;
        if let Task::AyUpscale(st) = &self.task {
            let o = opacity.as_mut().context("AyVAE's opacity encoder")?;
            let opaque = (o.opaque)(codes.h, codes.w)?;
            let hw = codes.h * codes.w;
            for (c, plane) in codes.data.chunks_exact_mut(hw).enumerate() {
                for (i, v) in plane.iter_mut().enumerate() {
                    let raw = if c < AY_RGB { *v * st.rgb_scale[c] + st.rgb_center[c] } else { *v * o.scale[c - AY_RGB] + opaque[(c - AY_RGB) * hw + i] };
                    *v = (raw - st.center[c]) / st.scale[c];
                }
            }
        }
        let codes = codes.resized(h.next_multiple_of(WINDOW) / f, w.next_multiple_of(WINDOW) / f);
        Ok(match &self.task {
            Task::AyUpscale(_) | Task::Flux { .. } => {
                // the network's own copy of the estimate comes from the source as it holds it, in bf16
                let mut low = codes.clone();
                low.each_channel(|_, v| bf(v));
                Prepared { base: codes.enlarged(), seen: Some(low.enlarged()), source: codes, h, w }
            }
            Task::AyTranslate { kernel, bias, .. } if self.info.input().name == "flux_2" => {
                Prepared { base: codes.conv3(kernel, bias, false), seen: None, source: codes.pixel_unshuffle(), h, w }
            }
            Task::AyTranslate { kernel, bias, .. } => {
                let source = if f == 1 { codes.pixel_unshuffle() } else { codes };
                Prepared { base: source.conv3(kernel, bias, false).pixel_shuffle(), seen: None, source, h, w }
            }
            Task::FluxTranslate { kernel, bias, .. } => {
                Prepared { base: codes.conv3(kernel, bias, true).pixel_shuffle(), seen: None, source: codes, h, w }
            }
        })
    }

    /// One latent, f32 [channels, h, w] as ComfyUI's `LATENT` holds it, through the model: the result as the target's
    /// `LATENT` holds it, of [`Self::output_shape`]. `index` is its place in the batch, which its noise is seeded by.
    /// `pass` hears each evaluation and can stop the run.
    #[allow(clippy::too_many_arguments)]
    pub fn run(&mut self, latent: &[f32], h: usize, w: usize, index: usize, set: &Settings, mut opacity: Option<Opacity>, st: &Stream,
        pass: &mut dyn FnMut() -> Result<()>) -> Result<Vec<f32>> {
        let input = self.info.input();
        if latent.len() != input.channels * h * w || h == 0 || w == 0 {
            bail!("{} takes {}-channel {} latents, not {} values for {h}x{w}", self.info.name, input.channels, input.display, latent.len());
        }
        let codes = input.normalize(latent, h, w);
        // an opaque image stays exactly opaque
        let opaque = matches!(self.task, Task::AyUpscale(_)) && codes.data[AY_RGB * codes.h * codes.w..].iter().all(|v| *v == 0.0);
        let p = self.prepare(codes, &mut opacity)?;
        let (gh, gw) = (p.base.h, p.base.w);
        let mut noise = torch_randn(set.seed.wrapping_add(index as u64), self.ch * gh * gw);
        let ns = set.noise_scale.unwrap_or(1.0);
        noise.iter_mut().for_each(|v| *v *= ns);
        if matches!(self.task, Task::AyTranslate { .. }) {
            noise[AY_RGB * gh * gw..].fill(0.0);
        }
        let mut residual = Planes { c: self.ch, h: gh, w: gw, data: noise };

        let encoded = self.encode_source(&p.source, st)?;
        let seen = p.seen.as_ref().unwrap_or(&p.base);
        let corrected = matches!(self.task, Task::AyUpscale(_) | Task::AyTranslate { .. });
        let (steps, shift) = if self.info.single_step {
            (1, 1.0)
        } else {
            let (steps, shift) = self.info.recommended();
            (set.steps.unwrap_or(steps), set.shift.unwrap_or(shift))
        };
        let times = times(steps, shift);
        let mut previous: Option<(Planes, f32)> = None;
        for t in times.windows(2) {
            let delta = t[1] - t[0];
            let mut v = self.evaluate(&residual, seen, &encoded, t[0], set.hff, set.guidance, st)?;
            pass()?;
            if !self.info.single_step && set.guidance != 1.0 {
                let u = self.evaluate(&residual, seen, &encoded, t[0], set.negative_hff, set.guidance, st)?;
                pass()?;
                v.data.iter_mut().zip(&u.data).for_each(|(v, u)| *v = u + set.guidance * (*v - u));
            }
            match &previous {
                Some((last, d)) if corrected => {
                    let k = CORRECTION * (delta / d);
                    residual.data.iter_mut().zip(v.data.iter().zip(&last.data)).for_each(|(r, (v, l))| *r += delta * (v + k * (v - l)));
                }
                _ => residual.data.iter_mut().zip(&v.data).for_each(|(r, v)| *r += delta * v),
            }
            previous = Some((v, delta));
        }

        let hw = gh * gw;
        let mut out = p.base;
        let r = &residual.data;
        for (c, plane) in out.data.chunks_exact_mut(hw).enumerate() {
            let r = &r[c * hw..][..hw];
            let each = |plane: &mut [f32], f: &dyn Fn(f32, f32) -> f32| plane.iter_mut().zip(r).for_each(|(b, r)| *b = f(*b, *r));
            match &self.task {
                Task::AyUpscale(st) => each(plane, &|b, r| b * st.scale[c] + st.center[c] + r * st.residual[c]),
                Task::AyTranslate { stats: st, .. } => each(plane, &|b, r| (b + st.residual[c] * r) * st.scale[c] + st.center[c]),
                Task::Flux { std } => each(plane, &|b, r| b + std[c] * r),
                Task::FluxTranslate { mean, std, .. } => each(plane, &|b, r| b + mean[c] + std[c] * r),
            }
        }
        let out = out.resized(p.h, p.w);
        match &self.task {
            Task::AyUpscale(stats) | Task::AyTranslate { stats, .. } => public_codes(out, stats, opaque, &mut opacity),
            _ => Ok(out.pixel_unshuffle().data),
        }
    }
}

/// Raw codes [32 or 48, h, w] as AyVAE's latents hold them, 48 channels: opacity is relative to an opaque image's.
fn public_codes(raw: Planes, stats: &AyStats, opaque: bool, opacity: &mut Option<Opacity>) -> Result<Vec<f32>> {
    let hw = raw.h * raw.w;
    let (h, w, c) = (raw.h, raw.w, raw.c);
    let mut data = raw.data;
    for (c, plane) in data[..AY_RGB * hw].chunks_exact_mut(hw).enumerate() {
        plane.iter_mut().for_each(|v| *v = (*v - stats.rgb_center[c]) / stats.rgb_scale[c]);
    }
    if opaque || c == AY_RGB {
        data.truncate(AY_RGB * hw);
        data.resize(AY * hw, 0.0);
        return Ok(data);
    }
    let o = opacity.as_mut().context("AyVAE's opacity encoder")?;
    let e = (o.opaque)(h, w)?;
    for (i, v) in data[AY_RGB * hw..].iter_mut().enumerate() {
        *v = (*v - e[i]) / o.scale[i / hw];
    }
    Ok(data)
}

/// `linspace(1, 0, steps + 1)`, shifted towards 1.
fn times(steps: usize, shift: f32) -> Vec<f32> {
    let d = -1.0 / steps as f32;
    (0..=steps)
        .map(|i| {
            // torch fills the two halves from their own ends
            let t = if i < (steps + 1) / 2 { 1.0 + d * i as f32 } else { -(d * (steps - i) as f32) };
            shift * t / (1.0 + (shift - 1.0) * t)
        })
        .collect()
}

/// Quantiles of [`hff`]'s raw estimate over the images Steppe calibrated it on.
#[rustfmt::skip]
const HFF_QUANTILES: [f32; 101] = [
    0.00000000, 0.00020116, 0.00036722, 0.00045936, 0.00058467, 0.00066617, 0.00073944, 0.00081956, 0.00088596, 0.00095097,
    0.00101954, 0.00107751, 0.00112964, 0.00118689, 0.00124444, 0.00129973, 0.00135998, 0.00142074, 0.00148595, 0.00155106,
    0.00161290, 0.00168215, 0.00174499, 0.00181354, 0.00186737, 0.00193704, 0.00199897, 0.00207116, 0.00212763, 0.00219403,
    0.00225236, 0.00232901, 0.00238967, 0.00244775, 0.00252111, 0.00260088, 0.00267553, 0.00276829, 0.00283433, 0.00291129,
    0.00298126, 0.00305011, 0.00313832, 0.00321171, 0.00330140, 0.00337240, 0.00345847, 0.00355506, 0.00365330, 0.00375433,
    0.00386084, 0.00395091, 0.00405266, 0.00416922, 0.00428589, 0.00439411, 0.00451155, 0.00462194, 0.00477484, 0.00490455,
    0.00505853, 0.00519100, 0.00533937, 0.00548513, 0.00564388, 0.00578612, 0.00592169, 0.00607432, 0.00626565, 0.00647446,
    0.00669298, 0.00689549, 0.00709790, 0.00729320, 0.00755613, 0.00778564, 0.00800775, 0.00827138, 0.00862279, 0.00891582,
    0.00919540, 0.00957094, 0.00995562, 0.01035687, 0.01084383, 0.01131693, 0.01175147, 0.01235478, 0.01285607, 0.01353223,
    0.01422602, 0.01504661, 0.01593244, 0.01703135, 0.01859967, 0.02029203, 0.02264602, 0.02552253, 0.03004623, 0.03913622,
    0.13334534,
];

/// `SteppeMeasureHFF`: the fine detail of pictures (each interleaved f32 [height, width, channels], 0 to 1), as the
/// models' `hff` input takes it. Immerkær's noise estimate of the luminance, averaged over the pictures, as its quantile
/// among ordinary images.
pub fn hff<'a>(frames: impl Iterator<Item = std::borrow::Cow<'a, [f32]>>, h: usize, w: usize, channels: usize) -> Result<f64> {
    if h < 3 || w < 3 || channels < 3 {
        bail!("measuring detail needs an RGB picture of at least 3x3 pixels, not {w}x{h} with {channels} channels");
    }
    let (mut sum, mut count) = (0f64, 0usize);
    for f in frames {
        let y: Vec<f64> = f.chunks_exact(channels).map(|p| 0.299 * p[0] as f64 + 0.587 * p[1] as f64 + 0.114 * p[2] as f64).collect();
        let mut total = 0f64;
        for r in y.windows(3 * w).step_by(w) {
            for x in 0..w - 2 {
                let row = |i: usize| r[i * w + x] - 2.0 * r[i * w + x + 1] + r[i * w + x + 2];
                total += (row(0) - 2.0 * row(1) + row(2)).abs();
            }
        }
        sum += (std::f64::consts::FRAC_PI_2).sqrt() / 6.0 * total / ((h - 2) * (w - 2)) as f64;
        count += 1;
    }
    let v = (sum / count.max(1) as f64) as f32;
    let q = &HFF_QUANTILES;
    let i = q.partition_point(|x| *x <= v).saturating_sub(1).min(q.len() - 2);
    let at = (i as f32 + (v - q[i]) / (q[i + 1] - q[i]).max(1e-12)) / (q.len() - 1) as f32;
    Ok((at.clamp(0.0, 1.0) as f64 * 1000.0).round() / 1000.0)
}

/// Runs `model` (a Steppe network) or, without one, AyVAE at `vae` on a dump of `tools/steppe_ref.py`, and reports how far
/// this engine's results are from PyTorch's, in bf16 and in f32.
pub fn check(model: Option<&std::path::Path>, vae: &std::path::Path, reference: &std::path::Path) -> Result<()> {
    use crate::ayvae::{AyVae, Effort};
    use crate::pixal3d::report;
    crate::cuda::init(0)?;
    crate::ffi::ok(unsafe { crate::ffi::gpu_blas_init(64 << 20) }, "cublasLt init")?;
    let r = SafeTensors::open(reference)?;
    let st = Stream::new()?;
    let against = |name: &str, ours: &[f32]| -> Result<()> {
        for (key, label) in [(name.to_string(), "bf16"), (format!("{name}.f32"), "f32")] {
            if r.has(&key) {
                report(&format!("{name} vs {label}"), ours, &r.f32_vec(&key, false)?);
            }
        }
        if r.has(&format!("{name}.f32")) && r.has(name) {
            report(&format!("{name}: torch bf16 vs f32"), &r.f32_vec(name, false)?, &r.f32_vec(&format!("{name}.f32"), false)?);
        }
        Ok(())
    };
    let budget = crate::cuda::device_free()?.saturating_sub(512 << 20);
    let mut codec = AyVae::open(vae)?;
    let Some(model) = model else {
        let shape = r.info("image")?.shape.clone();
        let (h, w, c) = (shape[0], shape[1], shape[2]);
        let image = r.f32_vec("image", false)?;
        let alpha: Option<Vec<f32>> = (c == 4).then(|| image.chunks_exact(4).map(|p| p[3]).collect());
        for run in 0..2 {
            let t0 = std::time::Instant::now();
            let z = codec.encode(&image, c, h, w, alpha.as_deref(), Some(0), budget, &st, || Ok(()))?;
            eprintln!("encode {w}x{h}: {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
            if run == 1 {
                let n = AY_RGB * h * w / 64;
                against("latent", &z)?;
                if alpha.is_some() {
                    report("latent opacity only", &z[n..], &r.f32_vec("latent", false)?[n..]);
                }
                let t = codec.encode(&image, c, h, w, alpha.as_deref(), Some(128), budget, &st, || Ok(()))?;
                report("encode in 128 pixel tiles vs whole", &t, &z);
            }
        }
        // PyTorch's latent, so that the decoders alone differ
        let z = r.f32_vec("latent", false)?;
        for (name, effort) in [("low", Effort::Low), ("medium", Effort::Medium), ("high", Effort::High)] {
            for with_alpha in [false, true] {
                let key = format!("{name}{}", if with_alpha { ".alpha" } else { "" });
                if !r.has(&key) {
                    continue;
                }
                codec.decode(&z, h / 8, w / 8, effort, with_alpha, Some(0), budget, &st, || Ok(()))?;
                let t0 = std::time::Instant::now();
                let px = codec.decode(&z, h / 8, w / 8, effort, with_alpha, Some(0), budget, &st, || Ok(()))?;
                eprintln!("decode {key}: {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
                against(&key, &px)?;
                let t = codec.decode(&z, h / 8, w / 8, effort, with_alpha, Some(128), budget, &st, || Ok(()))?;
                report("in 128 pixel tiles vs whole", &t, &px);
            }
        }
        return Ok(());
    };
    let mut m = Model::load(&SafeTensors::open(model)?, budget / 2, 2, 6, &st)?;
    let shape = r.info("input")?.shape.clone();
    let (count, h, w) = (shape[0], shape[2], shape[3]);
    let input = r.f32_vec("input", false)?;
    let scale = codec.alpha_scale().to_vec();
    for i in 0.. {
        let Some(set) = r.metadata.get(&format!("case{i}")) else { break };
        let set: serde_json::Value = serde_json::from_str(set)?;
        let f = |k: &str| set[k].as_f64().map(|v| v as f32);
        let set = Settings {
            hff: f("hff"),
            negative_hff: f("negative_hff"),
            guidance: f("guidance").unwrap_or(1.0),
            steps: f("steps").map(|v| v as usize),
            shift: f("shift"),
            noise_scale: f("noise_scale"),
            seed: set["seed"].as_u64().unwrap_or(0),
        };
        let mut out = Vec::new();
        let t0 = std::time::Instant::now();
        for (b, x) in input.chunks_exact(input.len() / count).enumerate() {
            let mut opaque = |h: usize, w: usize| codec.opaque(h, w, &st);
            out.extend(m.run(x, h, w, b, &set, Some(Opacity { scale: &scale, opaque: &mut opaque }), &st, &mut || Ok(()))?);
        }
        eprintln!("{} {set:?}: {:.0} ms", m.info.name, t0.elapsed().as_secs_f64() * 1e3);
        against(&format!("output{i}"), &out)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp(c: usize, h: usize, w: usize) -> Planes {
        Planes { c, h, w, data: (0..c * h * w).map(|i| i as f32).collect() }
    }

    #[test]
    fn shuffles_are_inverse_and_in_torch_order() {
        // F.pixel_shuffle(torch.arange(8.).view(4, 1, 2), 2)
        assert_eq!(ramp(4, 1, 2).pixel_shuffle().data, [0.0, 2.0, 1.0, 3.0, 4.0, 6.0, 5.0, 7.0]);
        let x = ramp(8, 3, 5);
        assert_eq!(x.pixel_shuffle().pixel_unshuffle(), x);
    }

    #[test]
    fn enlarging_is_half_pixel_bilinear() {
        // F.interpolate(torch.tensor([[[[0., 4.]]]]), scale_factor=2, mode="bilinear")
        let p = Planes { c: 1, h: 1, w: 2, data: vec![0.0, 4.0] }.enlarged();
        assert_eq!((p.h, p.w), (2, 4));
        assert_eq!(p.data, [0.0, 1.0, 3.0, 4.0, 0.0, 1.0, 3.0, 4.0]);
    }

    #[test]
    fn padding_repeats_the_edge_and_cutting_undoes_it() {
        let x = ramp(2, 2, 3);
        let p = x.clone().resized(3, 5);
        assert_eq!(p.data[..5], [0.0, 1.0, 2.0, 2.0, 2.0]);
        assert_eq!(p.data[10..15], [3.0, 4.0, 5.0, 5.0, 5.0]);
        assert_eq!(p.resized(2, 3), x);
    }

    #[test]
    fn convolution_pads_with_zeros_or_the_edge() {
        let x = Planes { c: 1, h: 2, w: 2, data: vec![1.0, 2.0, 3.0, 4.0] };
        assert_eq!(x.conv3(&[1.0; 9], &[0.5], false).data, [10.5; 4]);
        // the corner sees 1 1 2 / 1 1 2 / 3 3 4
        assert_eq!(x.conv3(&[1.0; 9], &[0.0], true).data[0], 18.0);
    }

    #[test]
    fn schedule_runs_from_one_to_zero() {
        assert_eq!(times(1, 1.0), [1.0, 0.0]);
        let t = times(4, 1.25);
        assert_eq!((t[0], t[4]), (1.0, 0.0));
        assert!((t[2] - 0.625 / 1.125).abs() < 1e-6);
    }

    #[test]
    fn detail_is_a_quantile() {
        let flat = vec![0.5f32; 16 * 16 * 3];
        assert_eq!(hff([flat.as_slice().into()].into_iter(), 16, 16, 3).unwrap(), 0.0);
        let checks: Vec<f32> = (0..16 * 16).flat_map(|i| [((i / 16 + i % 16) % 2) as f32; 3]).collect();
        assert_eq!(hff([checks.as_slice().into()].into_iter(), 16, 16, 3).unwrap(), 1.0);
    }

    #[test]
    fn video_upscalers_are_refused_by_name() {
        let meta = |space: &str, source: &str, kind: &str| -> HashMap<String, String> {
            [("steppe.format", "1"), ("steppe.name", "x"), ("steppe.latent_space", space), ("steppe.source_latent_space", source), ("steppe.kind", kind),
                ("steppe.model_config", "{}")].into_iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
        };
        for (space, kind) in [("wan_2_1", "single_step"), ("h3_video", "multistep_student"), ("h3_video", "flow")] {
            assert!(Info::read(&meta(space, "", kind)).unwrap_err().is::<Unsupported>(), "{space}");
        }
        let one = Info::read(&meta("ayvae_v1", "sdxl", "single_step")).unwrap();
        assert!(!one.guided() && one.input().name == "sdxl");
        assert!(Info::read(&meta("flux_2", "h3_image", "single_step")).unwrap().guided());
        assert_eq!(Info::read(&meta("ayvae_v1", "", "flow")).unwrap().recommended(), (6, 1.25));
    }
}
