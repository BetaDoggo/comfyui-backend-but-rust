//! DreamLite2 (ByteDance): a 0.39B rectified flow transformer over TAEF2 latents, for text to image and for edits of one
//! or more pictures. ConvNeXt blocks take the latent down to a quarter of its size and back, and twenty transformer
//! blocks between them see it as tokens, sixteen of them with linear attention. An edit's pictures go down the same way
//! and join the tokens. Base takes guidance, Mobile is distilled to a few steps without it; both have the same layers.
//!
//! The text encoder is [`crate::dreamlite2_te`] and the autoencoder [`crate::dreamlite2_vae`]. Everything runs in f32:
//! the model is small enough that its weights and activations fit any supported GPU that way.

use crate::cuda::{memcpy_d2d, DevBuf, Stream, Weights};
use crate::ffi::{k, null, off, s, DT_F32, P, PM, PRO_LAYERNORM, PRO_LN_AFFINE, PRO_RMS, PRO_SILU};
use crate::st::{f32_bytes, Dt, SafeTensors};
use anyhow::{bail, ensure, Result};
use std::collections::HashMap;
use std::path::Path;

/// Latent channels, and pixels a latent position covers.
pub const LAT: usize = 32;
pub const SCALE: usize = 8;
/// Pixels a token covers: a picture's sides are multiples of it.
pub const TOKEN: usize = 32;
/// The text encoder's width.
pub const TEXT: usize = 1024;
/// The model card's settings.
pub const STEPS: usize = 20;
pub const MOBILE_STEPS: usize = 4;
pub const CFG: f32 = 7.5;
pub const EDIT_CFG: f32 = 4.0;
pub const IMAGE_CFG: f32 = 1.5;

const C: usize = 384;
const D: usize = 1152;
const HIDDEN: usize = 1152;
const FF: usize = 2880;
const HEADS: usize = 36;
const HD: usize = 32;
const CROSS_HEADS: usize = 16;
const CROSS_HD: usize = 72;
const FREQ: usize = 256;
const LN_EPS: f32 = 1e-6;
const RMS_EPS: f32 = 1e-5;
const GN_EPS: f32 = 1e-5;
/// The rotation's (cos, sin) pairs by axis: picture, row, column.
const AXES: [usize; 3] = [4, 6, 6];
/// ConvNeXt blocks a level has, on each side.
const LEVEL: usize = 3;
/// An edit's first picture sits at 10 on the rotation's picture axis, the next at 20.
const PICTURE_STEP: usize = 10;

/// The sizes the model was trained at, (height, width).
pub const BUCKETS: [(usize, usize); 17] = [(1024, 1024), (928, 1088), (832, 1184), (768, 1280), (704, 1408), (640, 1536), (608, 1696), (544, 1824),
    (512, 2048), (1088, 928), (1184, 832), (1280, 768), (1408, 704), (1536, 640), (1696, 608), (1824, 544), (2048, 512)];

/// The trained size closest in shape to a `w` x `h` picture, as (width, height), among those `keep` accepts.
fn nearest(w: usize, h: usize, keep: impl Fn(usize, usize) -> bool) -> Option<(usize, usize)> {
    let want = (w as f64 / h as f64).ln();
    let far = |b: &(usize, usize)| ((b.1 as f64 / b.0 as f64).ln() - want).abs();
    BUCKETS.iter().filter(|b| keep(b.1, b.0)).min_by(|a, b| far(a).total_cmp(&far(b))).map(|&(h, w)| (w, h))
}

/// The size an edit of a `w` x `h` picture comes out at when it follows the picture: (width, height).
pub fn edit_size(w: usize, h: usize) -> (usize, usize) {
    nearest(w, h, |_, _| true).unwrap()
}

/// The size picture `i` of an edit is resized to. The model needs as many tokens from each picture as the output has, so
/// the first takes the output's size, and the others the trained size nearest their shape among those with as many.
pub fn picture_size(i: usize, w: usize, h: usize, target: (usize, usize)) -> (usize, usize) {
    if i == 0 {
        return target;
    }
    nearest(w, h, |bw, bh| bw * bh == target.0 * target.1).unwrap_or(target)
}

/// The noise levels of `steps` steps, 1 first, without the final 0: shifted by the picture's size.
pub fn sigmas(steps: usize, width: usize, height: usize) -> Vec<f64> {
    let seq = (width / 16 * (height / 16)) as f64;
    let mu = 0.5 + (seq - 256.0) * (1.15 - 0.5) / (4096.0 - 256.0);
    let e = mu.exp();
    (0..steps)
        .map(|i| {
            let t = if steps == 1 { 1.0 } else { 1.0 + (1.0 / steps as f64 - 1.0) * i as f64 / (steps - 1) as f64 };
            e / (e + (1.0 / t - 1.0))
        })
        .collect()
}

extern "C" {
    fn gpu_scaled_f16_pack(w: P, out: PM, inv: PM, n: i64, k: i64, s: PM) -> i32;
    fn gpu_scaled_f16_gemm(a: P, lda: i64, w: P, ldw: i64, ws: P, d: PM, ldd: i64, bias: P, m: i64, n: i64, k: i64, beta: f32, s: PM) -> i32;
    fn gpu_dl2_attn_f16(qkv: P, out: PM, l: i32, heads: i32, s: PM) -> i32;
    fn gpu_dl2_dwconv7(x: P, w: P, b: P, out: PM, h: i32, wd: i32, c: i32, s: PM) -> i32;
    fn gpu_dl2_add_scaled(x: PM, y: P, mul: P, add: P, one: f32, rows: i64, c: i32, s: PM) -> i32;
    fn gpu_dl2_shuffle2(inp: P, out: PM, h: i32, w: i32, c: i32, s: PM) -> i32;
    fn gpu_dl2_group_norm_scratch(g: i32) -> i64;
    fn gpu_dl2_group_norm(x: PM, p: i64, c: i32, g: i32, w: P, b: P, eps: f32, scratch: PM, s: PM) -> i32;
    fn gpu_dl2_head_norm(x: PM, stride: i64, w: P, eps: f32, rope: P, l: i32, h: i32, d: i32, s: PM) -> i32;
    fn gpu_dl2_linear_attn_scratch(l: i32, heads: i32) -> i64;
    fn gpu_dl2_linear_attn(qkv: P, rope: P, out: PM, l: i32, heads: i32, scratch: PM, s: PM) -> i32;
}

macro_rules! nk {
    ($f:ident ( $($a:expr),* $(,)? )) => {
        crate::ffi::ok(unsafe { $f($($a),*) }, stringify!($f))
    };
}
pub(crate) use nk;

/// How a tensor of the file is kept in VRAM.
#[derive(Clone, Copy)]
pub(crate) enum Keep {
    F32,
    /// f32, plus 1: Qwen3.5's RMS norms.
    PlusOne,
    /// bf16, for the matrices of the text encoder, expanded as each is used.
    Bf16,
    /// Rows of so many values, for [`gemm`]: scaled fp16 where the GPU multiplies it faster (`--fp16-shortcuts`), else f32.
    Matrix(usize),
    /// A convolution's [N, C, taps] as [N, taps, C], which `im2col` rows multiply; its precision as [`Self::Matrix`]'s.
    TapsMatrix(usize),
    /// The same as plain fp16, for the fp16 convolution, or f32.
    Conv(usize),
}

/// A matrix product's weight, [n, k].
#[derive(Clone, Copy)]
pub(crate) enum Mat {
    F32(PM),
    /// Rows scaled by powers of two to fill fp16's range, and the scales that undo it.
    F16(PM, PM),
}

impl Mat {
    /// The matrix from its column `c` on.
    fn from_column(self, c: usize) -> Self {
        match self {
            Mat::F32(w) => Mat::F32(off(w, c * 4)),
            Mat::F16(w, ws) => Mat::F16(off(w, c * 2), ws),
        }
    }
}

/// A model's weights in one allocation, by name. Names given together are one after another, so that one product covers
/// them.
pub(crate) struct Table {
    buf: Weights,
    at: HashMap<String, usize>,
    /// Where the scales of an fp16 matrix are.
    scales: HashMap<String, usize>,
    /// Products run in fp16 (`--fp16-shortcuts`).
    pub(crate) f16: bool,
}

/// (the name it is looked up by, tensors, values in each, how they are kept)
pub(crate) type Entry = (String, Vec<String>, usize, Keep);

impl Table {
    pub(crate) fn load(st: &SafeTensors, entries: &[Entry], s0: &Stream) -> Result<Self> {
        let f16 = unsafe { crate::ffi::gpu_fp16_shortcuts_enabled() } != 0;
        let (mut at, mut scales) = (HashMap::new(), HashMap::new());
        let mut size = 0;
        for (key, names, n, keep) in entries {
            for name in names {
                let shape = &st.info(name)?.shape;
                ensure!(shape.iter().product::<usize>() == *n, "{name} is {shape:?}, expected {n} values");
            }
            at.insert(key.clone(), size);
            let n = names.len() * n;
            let row = match keep {
                Keep::Matrix(k) => Some(*k),
                Keep::TapsMatrix(_) => Some(n / st.info(&names[0])?.shape[0]),
                _ => None,
            };
            if let Some(k) = row.filter(|_| f16) {
                size += (n * 2).next_multiple_of(256);
                scales.insert(key.clone(), (size, k));
                size += (n / k * 4).next_multiple_of(256);
            } else {
                size += (n * if matches!(keep, Keep::Bf16) || (f16 && matches!(keep, Keep::Conv(_))) { 2 } else { 4 }).next_multiple_of(256);
            }
        }
        let buf = DevBuf::alloc(size)?;
        for (key, names, n, keep) in entries {
            let mut o = at[key];
            let packed = scales.get(key).copied();
            let mut row = 0;
            for name in names {
                let bytes = match keep {
                    Keep::Bf16 => st.bf16_bytes(name)?,
                    Keep::F32 | Keep::Matrix(_) => f32_bytes(&st.f32_vec(name, false)?),
                    Keep::PlusOne => f32_bytes(&st.f32_vec(name, false)?.iter().map(|v| v + 1.0).collect::<Vec<_>>()),
                    Keep::TapsMatrix(taps) | Keep::Conv(taps) => {
                        let (v, filters) = (st.f32_vec(name, false)?, st.info(name)?.shape[0]);
                        let c = n / filters / taps;
                        let mut t = Vec::with_capacity(*n);
                        for f in v.chunks_exact(c * taps) {
                            t.extend((0..*taps).flat_map(|i| (0..c).map(move |j| f[j * taps + i])));
                        }
                        if f16 && matches!(keep, Keep::Conv(_)) {
                            t.iter().flat_map(|&v| half::f16::from_f32(v).to_le_bytes()).collect()
                        } else {
                            f32_bytes(&t)
                        }
                    }
                };
                if let Some((ws, k)) = packed {
                    let whole = DevBuf::alloc_async(bytes.len(), s0)?;
                    whole.upload(0, &bytes, s0)?;
                    nk!(gpu_scaled_f16_pack(whole.ptr(), buf.at(o), buf.at(ws + row * 4), (n / k) as i64, k as i64, s(s0)))?;
                    row += n / k;
                    o += bytes.len() / 2;
                    continue;
                }
                buf.upload(o, &bytes, s0)?;
                o += bytes.len();
            }
        }
        let scales = scales.into_iter().map(|(key, (ws, _))| (key, ws)).collect();
        Ok(Table { buf: Weights::new(buf), at, scales, f16 })
    }

    pub(crate) fn p(&self, key: &str) -> PM {
        self.buf.at(*self.at.get(key).unwrap_or_else(|| panic!("no weight {key}")))
    }

    /// A weight kept as [`Keep::Matrix`].
    pub(crate) fn mat(&self, key: &str) -> Mat {
        match self.scales.get(key) {
            Some(&ws) => Mat::F16(self.p(key), self.buf.at(ws)),
            None => Mat::F32(self.p(key)),
        }
    }

    pub(crate) fn park(&mut self, st: &Stream) -> Result<()> {
        self.buf.park(st)
    }

    pub(crate) fn restore(&mut self, st: &Stream) -> Result<()> {
        self.buf.restore(st)
    }
}

/// f32 rows on the device.
pub(crate) fn rows(n: usize, width: usize, st: &Stream) -> Result<DevBuf> {
    DevBuf::alloc_async(n * width * 4, st)
}

/// d[m, n] = a[m, k] w[n, k]^T (+ bias) (+ d with `beta` 1), f32 but for the inputs of an fp16 product.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm(a: PM, lda: usize, w: Mat, ldw: usize, bias: P, d: PM, m: usize, n: usize, kk: usize, beta: f32, st: &Stream) -> Result<()> {
    let (lda, ldw, m, n, kk) = (lda as i64, ldw as i64, m as i64, n as i64, kk as i64);
    match w {
        Mat::F32(w) => k!(gpu_gemm(a, lda, w, ldw, d, n, bias, m, n, kk, 1, DT_F32, DT_F32, 1.0, beta, s(st))),
        Mat::F16(w, ws) => nk!(gpu_scaled_f16_gemm(a, lda, w, ldw, ws, d, n, bias, m, n, kk, beta, s(st))),
    }
}

/// GroupNorm of [pixels, c] in place.
#[allow(clippy::too_many_arguments)]
pub(crate) fn group_norm(x: PM, pixels: usize, c: usize, groups: usize, w: PM, b: PM, st: &Stream) -> Result<()> {
    let tmp = DevBuf::alloc_async(unsafe { gpu_dl2_group_norm_scratch(groups as i32) } as usize, st)?;
    nk!(gpu_dl2_group_norm(x, pixels as i64, c as i32, groups as i32, w, b, GN_EPS, tmp.ptr(), s(st)))
}

/// What every branch of a step shares: the modulation of its noise level.
pub struct Step {
    /// The transformer blocks' [6, D].
    t6: DevBuf,
    /// The ConvNeXt blocks' (scale, shift) [2, C], in [`conv_names`]' order.
    films: DevBuf,
}

/// A latent brought down to the transformer's tokens, [h / 4 * w / 4, D], with what the way up takes from each level.
pub struct Down {
    tokens: DevBuf,
    skips: [Vec<DevBuf>; 2],
}

pub struct Model {
    w: Table,
}

fn conv_names() -> impl Iterator<Item = String> {
    ["down_blocks_L0", "down_blocks_L1", "up_blocks_L1", "up_blocks_L0"].into_iter().flat_map(|g| (0..LEVEL).map(move |i| format!("dl2_{g}.{i}")))
}

/// The transformer blocks in order, and whether each has full attention.
fn block_names() -> impl Iterator<Item = (String, bool)> {
    let of = |g: &'static str, n: usize, full: bool| (0..n).map(move |i| (format!("{g}.{i}"), full));
    of("full_attention_blocks_before", 2, true).chain(of("transformer_blocks", 16, false)).chain(of("full_attention_blocks_after", 2, true))
}

fn entries() -> Vec<Entry> {
    let mut e: Vec<Entry> = Vec::new();
    let one = |e: &mut Vec<Entry>, name: String, n: usize| e.push((name.clone(), vec![name], n, Keep::F32));
    // a linear layer or 1x1 convolution with its bias
    let lin = |e: &mut Vec<Entry>, name: &str, n: usize, kk: usize| {
        one(e, format!("{name}.weight"), n * kk);
        one(e, format!("{name}.bias"), n);
    };
    // one that runs over the picture's rows, where fp16 pays
    let mat = |e: &mut Vec<Entry>, name: &str, n: usize, kk: usize| {
        let w = format!("{name}.weight");
        e.push((w.clone(), vec![w], n * kk, Keep::Matrix(kk)));
        one(e, format!("{name}.bias"), n);
    };
    lin(&mut e, "time_embed.emb.timestep_embedder.linear_1", D, FREQ);
    lin(&mut e, "time_embed.emb.timestep_embedder.linear_2", D, D);
    lin(&mut e, "time_embed.linear", 6 * D, D);
    lin(&mut e, "dl2_time_mlp.1", D, FREQ);
    lin(&mut e, "dl2_time_mlp.3", D, D);
    lin(&mut e, "caption_projection.linear_1", D, TEXT);
    lin(&mut e, "caption_projection.linear_2", D, D);
    one(&mut e, "caption_norm.weight".into(), D);
    mat(&mut e, "dl2_patch_embed", C, LAT);
    mat(&mut e, "dl2_unpatch", LAT, C);
    for (i, out) in [(0, C), (1, D)] {
        lin(&mut e, &format!("dl2_downsample{i}.0"), C, 1);
        let name = format!("dl2_downsample{i}.1");
        e.push((format!("{name}.weight"), vec![format!("{name}.weight")], out * C * 4, Keep::TapsMatrix(4)));
        one(&mut e, format!("{name}.bias"), out);
        mat(&mut e, &format!("dl2_upsample{i}.0"), 4 * C, out);
        for j in 0..LEVEL {
            mat(&mut e, &format!("dl2_skip_fuse_L{i}.{j}"), C, 2 * C);
        }
    }
    for b in conv_names() {
        lin(&mut e, &format!("{b}.dwconv"), C, 49);
        lin(&mut e, &format!("{b}.norm"), C, 1);
        mat(&mut e, &format!("{b}.pw1"), HIDDEN, C);
        mat(&mut e, &format!("{b}.pw2"), C, HIDDEN);
        lin(&mut e, &format!("{b}.film.1"), 2 * C, D);
    }
    for (b, _) in block_names() {
        let names = |of: &[&str], what: &str| of.iter().map(|x| format!("{b}.{x}.{what}")).collect::<Vec<_>>();
        one(&mut e, format!("{b}.scale_shift_table"), 6 * D);
        e.push((format!("{b}.qkv"), names(&["attn1.to_q", "attn1.to_k", "attn1.to_v"], "weight"), D * D, Keep::Matrix(D)));
        e.push((format!("{b}.kv"), names(&["attn2.to_k", "attn2.to_v"], "weight"), D * D, Keep::Matrix(D)));
        e.push((format!("{b}.kv_bias"), names(&["attn2.to_k", "attn2.to_v"], "bias"), D, Keep::F32));
        for (a, d) in [("attn1", HD), ("attn2", CROSS_HD)] {
            one(&mut e, format!("{b}.{a}.norm_q.weight"), d);
            one(&mut e, format!("{b}.{a}.norm_k.weight"), d);
            mat(&mut e, &format!("{b}.{a}.to_out.0"), D, D);
        }
        mat(&mut e, &format!("{b}.attn2.to_q"), D, D);
        mat(&mut e, &format!("{b}.ff.fc1"), FF, D);
        mat(&mut e, &format!("{b}.ff.fc2"), D, FF);
    }
    e
}

/// Whether the file at `st` holds DreamLite2's transformer.
pub fn is_dreamlite2(st: &SafeTensors) -> bool {
    ["dl2_patch_embed.weight", "dl2_time_mlp.1.weight", "full_attention_blocks_before.0.attn1.to_q.weight"].iter().all(|n| st.has(n))
}

/// Whether the diffusion model at `path` is Mobile, which takes no guidance. The two have the same layers, so its name
/// says, and for a renamed file its type: Mobile is published in bf16 and Base in f32.
pub fn is_mobile(path: &Path) -> bool {
    let name = path.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
    if name.contains("mobile") || name.contains("base") {
        return name.contains("mobile");
    }
    SafeTensors::open(path).is_ok_and(|st| st.info("dl2_patch_embed.weight").is_ok_and(|i| i.dtype == Dt::BF16))
}

/// VRAM a step of a `w` x `h` output with `pictures` pictures takes on top of the weights, about.
pub fn step_bytes(w: usize, h: usize, pictures: usize) -> usize {
    let latent = w / SCALE * (h / SCALE);
    let tokens = latent / 16 * (1 + pictures);
    // the skips, a ConvNeXt block's rows, and a transformer block's
    (latent * (6 * C + 2 * HIDDEN) + tokens * (3 * D + 2 * FF)) * 4 + (256 << 20)
}

/// The rotation of `grids`' tokens, one grid after another: [tokens][HD / 2][(cos, sin)]. The output comes first.
fn rope(grids: &[(usize, usize)], st: &Stream) -> Result<DevBuf> {
    let mut v = Vec::new();
    for (i, &(h, w)) in grids.iter().enumerate() {
        for y in 0..h {
            for x in 0..w {
                for (pos, n) in [i * PICTURE_STEP, y, x].into_iter().zip(AXES) {
                    for j in 0..n {
                        let a = pos as f64 / 10000f64.powf(j as f64 / n as f64);
                        v.extend([a.cos() as f32, a.sin() as f32]);
                    }
                }
            }
        }
    }
    let b = DevBuf::alloc_async(v.len() * 4, st)?;
    b.upload(0, &f32_bytes(&v), st)?;
    Ok(b)
}

impl Model {
    pub fn load(path: &Path, s0: &Stream) -> Result<Self> {
        let st = SafeTensors::open(path)?;
        if !is_dreamlite2(&st) {
            bail!("{} isn't a DreamLite2 diffusion model", path.display());
        }
        Ok(Model { w: Table::load(&st, &entries(), s0)? })
    }

    pub fn park(&mut self, st: &Stream) -> Result<()> {
        self.w.park(st)
    }

    pub fn restore(&mut self, st: &Stream) -> Result<()> {
        self.w.restore(st)
    }

    /// d[m, n] = a[m, kk] W^T + b, of a layer with a bias.
    #[allow(clippy::too_many_arguments)]
    fn lin(&self, name: &str, a: PM, d: PM, m: usize, n: usize, kk: usize, beta: f32, st: &Stream) -> Result<()> {
        gemm(a, kk, self.w.mat(&format!("{name}.weight")), kk, self.w.p(&format!("{name}.bias")), d, m, n, kk, beta, st)
    }

    /// The text encoder's rows [len, TEXT] as the cross-attention takes them, [len, D].
    pub fn project_text(&self, text: PM, len: usize, st: &Stream) -> Result<DevBuf> {
        let (a, b, out) = (rows(len, D.max(TEXT), st)?, rows(len, D, st)?, rows(len, D, st)?);
        k!(gpu_prologue_rows(DT_F32, PRO_LAYERNORM, text, TEXT as i64, null(), 0, 0, null(), LN_EPS, null(), null(), a.ptr(), TEXT as i64, len as i32,
            TEXT as i32, s(st)))?;
        self.lin("caption_projection.linear_1", a.ptr(), b.ptr(), len, D, TEXT, 0.0, st)?;
        k!(gpu_gelu_f32(b.ptr(), (len * D) as i64, 1, s(st)))?;
        self.lin("caption_projection.linear_2", b.ptr(), a.ptr(), len, D, D, 0.0, st)?;
        k!(gpu_prologue_rows(DT_F32, PRO_RMS, a.ptr(), D as i64, null(), 0, 0, self.w.p("caption_norm.weight"), RMS_EPS, null(), null(), out.ptr(),
            D as i64, len as i32, D as i32, s(st)))?;
        Ok(out)
    }

    /// The modulation of a step at `t`, 1000 times its noise level.
    pub fn step(&self, t: f32, st: &Stream) -> Result<Step> {
        let half = FREQ / 2;
        let angle = |i: usize| t * (-(10000f32.ln()) * i as f32 / half as f32).exp();
        let wave: Vec<f32> = (0..half).map(|i| angle(i).cos()).chain((0..half).map(|i| angle(i).sin())).collect();
        let (freq, a, b) = (rows(1, FREQ, st)?, rows(1, D, st)?, rows(1, D, st)?);
        freq.upload(0, &f32_bytes(&wave), st)?;
        let silu = |x: &DevBuf, out: &DevBuf| {
            k!(gpu_prologue_rows(DT_F32, PRO_SILU, x.ptr(), D as i64, null(), 0, 0, null(), 0.0, null(), null(), out.ptr(), D as i64, 1, D as i32, s(st)))
        };
        let (t6, films) = (rows(6, D, st)?, rows(4 * LEVEL, 2 * C, st)?);
        self.lin("time_embed.emb.timestep_embedder.linear_1", freq.ptr(), a.ptr(), 1, D, FREQ, 0.0, st)?;
        silu(&a, &b)?;
        self.lin("time_embed.emb.timestep_embedder.linear_2", b.ptr(), a.ptr(), 1, D, D, 0.0, st)?;
        silu(&a, &b)?;
        self.lin("time_embed.linear", b.ptr(), t6.ptr(), 1, 6 * D, D, 0.0, st)?;
        self.lin("dl2_time_mlp.1", freq.ptr(), a.ptr(), 1, D, FREQ, 0.0, st)?;
        silu(&a, &b)?;
        self.lin("dl2_time_mlp.3", b.ptr(), a.ptr(), 1, D, D, 0.0, st)?;
        silu(&a, &b)?;
        for (i, name) in conv_names().enumerate() {
            self.lin(&format!("{name}.film.1"), b.ptr(), films.at(i * 2 * C * 4), 1, 2 * C, D, 0.0, st)?;
        }
        Ok(Step { t6, films })
    }

    /// ConvNeXt block `i` of [`conv_names`] over [h, w, C], to a new buffer: the way up reads what came in.
    fn conv_block(&self, i: usize, x: &DevBuf, h: usize, w: usize, step: &Step, st: &Stream) -> Result<DevBuf> {
        let name = conv_names().nth(i).unwrap();
        let p = |what: &str| self.w.p(&format!("{name}.{what}"));
        let n = h * w;
        let (y, z, out) = (rows(n, C, st)?, rows(n, HIDDEN, st)?, rows(n, C, st)?);
        memcpy_d2d(out.ptr(), x.ptr(), n * C * 4, st)?;
        nk!(gpu_dl2_dwconv7(x.ptr(), p("dwconv.weight"), p("dwconv.bias"), y.ptr(), h as i32, w as i32, C as i32, s(st)))?;
        let normed = rows(n, C, st)?;
        k!(gpu_prologue_rows_b(DT_F32, PRO_LN_AFFINE, y.ptr(), C as i64, p("norm.weight"), p("norm.bias"), LN_EPS, null(), null(), normed.ptr(), C as i64,
            n as i32, C as i32, s(st)))?;
        self.lin(&format!("{name}.pw1"), normed.ptr(), z.ptr(), n, HIDDEN, C, 0.0, st)?;
        k!(gpu_gelu_f32(z.ptr(), (n * HIDDEN) as i64, 0, s(st)))?;
        self.lin(&format!("{name}.pw2"), z.ptr(), y.ptr(), n, C, HIDDEN, 0.0, st)?;
        let film = step.films.at(i * 2 * C * 4);
        nk!(gpu_dl2_add_scaled(out.ptr(), y.ptr(), film, off(film, C * 4), 1.0, n as i64, C as i32, s(st)))?;
        Ok(out)
    }

    /// The latent [h, w, LAT] (channel last) down to the transformer's tokens. `h` and `w` are multiples of 4.
    pub fn down(&self, latent: PM, h: usize, w: usize, step: &Step, st: &Stream) -> Result<Down> {
        let mut x = rows(h * w, C, st)?;
        self.lin("dl2_patch_embed", latent, x.ptr(), h * w, C, LAT, 0.0, st)?;
        let mut skips = [Vec::new(), Vec::new()];
        for (level, out) in [(0, C), (1, D)] {
            let (h, w) = (h >> level, w >> level);
            for i in 0..LEVEL {
                let y = self.conv_block(level * LEVEL + i, &x, h, w, step, st)?;
                x = rows(h * w, C, st)?;
                memcpy_d2d(x.ptr(), y.ptr(), h * w * C * 4, st)?;
                skips[level].push(y);
            }
            let name = format!("dl2_downsample{level}");
            group_norm(x.ptr(), h * w, C, 32, self.w.p(&format!("{name}.0.weight")), self.w.p(&format!("{name}.0.bias")), st)?;
            let (cells, y) = (rows(h * w, C, st)?, rows(h * w / 4, out, st)?);
            k!(gpu_patchify_nhwc(x.ptr(), h as i32, w as i32, C as i32, 2, cells.ptr(), s(st)))?;
            self.lin(&format!("{name}.1"), cells.ptr(), y.ptr(), h * w / 4, out, 4 * C, 0.0, st)?;
            x = y;
        }
        Ok(Down { tokens: x, skips })
    }

    /// The transformer over the output's tokens and `pictures`' (each with its latent size), then the way up: the
    /// prediction [h, w, LAT] into `out`. `text` is [`Self::project_text`]'s, `len` rows.
    #[allow(clippy::too_many_arguments)]
    pub fn predict(&self, target: &Down, h: usize, w: usize, pictures: &[(&Down, (usize, usize))], text: &DevBuf, len: usize, step: &Step, out: PM,
        st: &Stream) -> Result<()> {
        let mut grids = vec![(h / 4, w / 4)];
        grids.extend(pictures.iter().map(|&(_, (h, w))| (h / 4, w / 4)));
        let rope = rope(&grids, st)?;
        let l: usize = grids.iter().map(|g| g.0 * g.1).sum();
        let x = rows(l, D, st)?;
        let mut at = 0;
        for (d, g) in std::iter::once(target).chain(pictures.iter().map(|p| p.0)).zip(&grids) {
            let n = g.0 * g.1 * D * 4;
            memcpy_d2d(x.at(at), d.tokens.ptr(), n, st)?;
            at += n;
        }
        self.blocks(&x, l, &rope, text, len, step, st)?;

        // only the output's tokens go up
        let (mut x, mut wide) = (x, D);
        for level in [1, 0] {
            let (h, w) = (h >> level, w >> level);
            let (cells, mut y) = (rows(h * w / 4, 4 * C, st)?, rows(h * w, C, st)?);
            self.lin(&format!("dl2_upsample{level}.0"), x.ptr(), cells.ptr(), h * w / 4, 4 * C, wide, 0.0, st)?;
            nk!(gpu_dl2_shuffle2(cells.ptr(), y.ptr(), h as i32 / 2, w as i32 / 2, C as i32, s(st)))?;
            for i in 0..LEVEL {
                // a 1x1 convolution of the two together: each half of its weight takes one
                let name = format!("dl2_skip_fuse_L{level}.{i}");
                let (wt, fused) = (self.w.mat(&format!("{name}.weight")), rows(h * w, C, st)?);
                gemm(y.ptr(), C, wt, 2 * C, self.w.p(&format!("{name}.bias")), fused.ptr(), h * w, C, C, 0.0, st)?;
                gemm(target.skips[level][LEVEL - 1 - i].ptr(), C, wt.from_column(C), 2 * C, null(), fused.ptr(), h * w, C, C, 1.0, st)?;
                y = self.conv_block((3 - level) * LEVEL + i, &fused, h, w, step, st)?;
            }
            (x, wide) = (y, C);
        }
        self.lin("dl2_unpatch", x.ptr(), out, h * w, LAT, C, 0.0, st)
    }

    #[allow(clippy::too_many_arguments)]
    fn blocks(&self, x: &DevBuf, l: usize, rope: &DevBuf, text: &DevBuf, len: usize, step: &Step, st: &Stream) -> Result<()> {
        let (n, qkv, y) = (rows(l, D, st)?, rows(l, 3 * D, st)?, rows(l, D, st)?);
        let (f, kv, mods) = (rows(l, FF, st)?, rows(len, 2 * D, st)?, rows(6, D, st)?);
        let scratch = DevBuf::alloc_async(unsafe { gpu_dl2_linear_attn_scratch(l as i32, HEADS as i32) } as usize, st)?;
        let f16 = self.w.f16 && crate::cuda::device_cc()? >= 75;
        let (m, d) = (l as i32, D as i64);
        let row = |i: usize| mods.at(i * D * 4);
        for (b, full) in block_names() {
            let p = |what: &str| self.w.p(&format!("{b}.{what}"));
            let (from, coefs) = ([p("scale_shift_table") as P, step.t6.ptr() as P], [1f32, 1.0]);
            k!(gpu_lincomb(mods.ptr(), 6 * d, 2, from.as_ptr(), coefs.as_ptr(), s(st)))?;
            // rows of `mods`: shift, scale and gate of the attention, then of the feed-forward
            let norm = |shift: usize| {
                k!(gpu_prologue_rows(DT_F32, PRO_LAYERNORM, x.ptr(), d, null(), 0, 0, null(), LN_EPS, row(shift + 1), row(shift), n.ptr(), d, m, D as i32,
                    s(st)))
            };
            let add = |gate: usize| nk!(gpu_dl2_add_scaled(x.ptr(), y.ptr(), row(gate), null(), 0.0, l as i64, D as i32, s(st)));

            norm(0)?;
            gemm(n.ptr(), D, self.w.mat(&format!("{b}.qkv")), D, null(), qkv.ptr(), l, 3 * D, D, 0.0, st)?;
            let turn = if full { rope.ptr() as P } else { null() };
            for (i, w) in ["attn1.norm_q.weight", "attn1.norm_k.weight"].into_iter().enumerate() {
                nk!(gpu_dl2_head_norm(qkv.at(i * D * 4), 3 * d, p(w), RMS_EPS, turn, m, HEADS as i32, HD as i32, s(st)))?;
            }
            if full && f16 {
                nk!(gpu_dl2_attn_f16(qkv.ptr(), n.ptr(), m, HEADS as i32, s(st)))?;
            } else if full {
                k!(gpu_attn_small(DT_F32, qkv.ptr(), 3 * d, qkv.at(D * 4), qkv.at(2 * D * 4), 3 * d, HEADS as i32, HEADS as i32, HD as i32, m, m, n.ptr(), d,
                    1.0 / (HD as f32).sqrt(), 0, s(st)))?;
            } else {
                nk!(gpu_dl2_linear_attn(qkv.ptr(), rope.ptr(), n.ptr(), m, HEADS as i32, scratch.ptr(), s(st)))?;
            }
            self.lin(&format!("{b}.attn1.to_out.0"), n.ptr(), y.ptr(), l, D, D, 0.0, st)?;
            add(2)?;

            // the prompt, with no norm before it and no gate
            self.lin(&format!("{b}.attn2.to_q"), x.ptr(), y.ptr(), l, D, D, 0.0, st)?;
            gemm(text.ptr(), D, self.w.mat(&format!("{b}.kv")), D, p("kv_bias"), kv.ptr(), len, 2 * D, D, 0.0, st)?;
            nk!(gpu_dl2_head_norm(y.ptr(), d, p("attn2.norm_q.weight"), RMS_EPS, null(), m, CROSS_HEADS as i32, CROSS_HD as i32, s(st)))?;
            nk!(gpu_dl2_head_norm(kv.ptr(), 2 * d, p("attn2.norm_k.weight"), RMS_EPS, null(), len as i32, CROSS_HEADS as i32, CROSS_HD as i32, s(st)))?;
            k!(gpu_attn_small(DT_F32, y.ptr(), d, kv.ptr(), kv.at(D * 4), 2 * d, CROSS_HEADS as i32, CROSS_HEADS as i32, CROSS_HD as i32, m, len as i32,
                n.ptr(), d, 1.0 / (CROSS_HD as f32).sqrt(), 0, s(st)))?;
            self.lin(&format!("{b}.attn2.to_out.0"), n.ptr(), x.ptr(), l, D, D, 1.0, st)?;

            norm(3)?;
            self.lin(&format!("{b}.ff.fc1"), n.ptr(), f.ptr(), l, FF, D, 0.0, st)?;
            k!(gpu_gelu_f32(f.ptr(), (l * FF) as i64, 0, s(st)))?;
            self.lin(&format!("{b}.ff.fc2"), f.ptr(), y.ptr(), l, D, FF, 0.0, st)?;
            add(5)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edits_take_the_nearest_trained_size() {
        assert_eq!(edit_size(1000, 1000), (1024, 1024));
        assert_eq!(edit_size(1920, 1080), (1280, 768));
        assert_eq!(edit_size(600, 2400), (512, 2048));
        // the first picture always takes the output's size
        assert_eq!(picture_size(0, 1920, 1080, (1024, 1024)), (1024, 1024));
        // others keep their shape where a trained size has as many tokens
        assert_eq!(picture_size(1, 500, 2000, (1024, 1024)), (512, 2048));
        // and take the output's where none has
        assert_eq!(picture_size(1, 500, 2000, (512, 512)), (512, 512));
    }

    /// The reference's timesteps for 4 steps at 1024x1024, over 1000.
    #[test]
    fn sigmas_are_the_schedulers() {
        for (a, b) in sigmas(4, 1024, 1024).iter().zip([1.0, 0.9045308, 0.7595109, 0.5128441]) {
            assert!((a - b).abs() < 1e-6, "{a} {b}");
        }
    }
}
