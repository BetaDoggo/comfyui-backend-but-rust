//! Wan 2.1 VAE (qwen_image_vae) for single images, NHWC bf16. Ming-Image's is the same with an alpha channel.
//!
//! With one latent frame and no temporal cache, every CausalConv3d sees two zero frames of
//! padding before the current one, so it equals a 2D conv with the kernel's last temporal slice,
//! and the temporal upsampling convs are skipped (as in ComfyUI).

use crate::cuda::{DevBuf, Stream};
use crate::ffi::{k, null, off, s, DT_BF16, PM};
use crate::offload::Layout;
use crate::st::{f32_bytes, SafeTensors};
use anyhow::{bail, Result};
use half::bf16;
use std::path::Path;

/// ComfyUI's `Wan21` latent format: the sampler's latent is `(raw - mean) / std` per channel.
pub const LATENT_MEAN: [f32; 16] = [-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134,
    -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921];
pub const LATENT_STD: [f32; 16] = [2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526,
    2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160];
/// ComfyUI's `MingImage` latent format: the sampler's latent is `raw * 8.0064`.
pub const MING_SCALE: f32 = 8.0064;
const OUT_PAD: usize = 8;
pub(crate) const RGB_PAD: usize = 8;

enum Op {
    Res { pre: String, cin: usize, cout: usize, shortcut: bool },
    Attn { pre: String, c: usize },
    Up { pre: String, cin: usize },
    /// Zero padding on the right and bottom, then a stride 2 conv.
    Down { pre: String, c: usize },
}

pub struct Vae {
    buf: DevBuf,
    lay: Layout,
    ops: Vec<Op>,
    /// Empty when the file has no encoder.
    encoder: Vec<Op>,
    zdim: usize,
    c0: usize,
    /// Channels of its images: 3, or 4 with alpha.
    pub channels: usize,
    mean: [f32; 16],
    std: [f32; 16],
}

/// Compare the VAE at `model` with a dump of `tools/ming_ref.py --vae-only`, for the CLI's `--ming-vae-check`.
pub fn check(model: &Path, reference: &Path) -> Result<()> {
    use crate::pixal3d::report;
    crate::cuda::init(0)?;
    crate::ffi::ok(unsafe { crate::ffi::gpu_blas_init(64 << 20) }, "cublasLt init")?;
    let r = SafeTensors::open(reference)?;
    let st = Stream::new()?;
    let vae = Vae::load(model, &st)?;
    let shape = r.info("vae_pixels")?.shape.clone();
    let (h, w) = (shape[1], shape[2]);
    let z = vae.encode(&r.f32_vec("vae_pixels", false)?, h, w, &st)?;
    let raw: Vec<f32> = z.chunks_exact(z.len() / vae.zdim).enumerate().flat_map(|(c, p)| {
        let (mean, std) = (vae.mean[c], vae.std[c]);
        p.iter().map(move |v| v * std + mean)
    }).collect();
    let theirs = r.f32_vec("vae_latent", false)?;
    report("encode", &raw, &theirs);
    // decode ComfyUI's latent, so that the decoders alone differ
    let scaled: Vec<f32> = theirs.chunks_exact(theirs.len() / vae.zdim).enumerate().flat_map(|(c, p)| {
        let (mean, std) = (vae.mean[c], vae.std[c]);
        p.iter().map(move |v| (v - mean) / std)
    }).collect();
    let d = DevBuf::alloc(scaled.len() * 4)?;
    d.upload(0, &f32_bytes(&scaled), &st)?;
    let px = vae.decode(&d, h / 8, w / 8, &st)?;
    let ours: Vec<f32> = px.iter().map(|v| *v as f32 / 255.0).collect();
    let back: Vec<f32> = r.f32_vec("vae_back", false)?.iter().map(|v| (v * 255.0).clamp(0.0, 255.0).floor() / 255.0).collect();
    report("decode (8 bit)", &ours, &back);
    Ok(())
}

/// Conv weight [Cout, Cin, (T,) R, R] -> KRSC bf16 (last temporal slice), Cout zero-padded to `cout_pad`.
pub(crate) fn conv_krsc(st: &SafeTensors, name: &str, cout_pad: usize) -> Result<(Vec<u8>, usize, usize, usize)> {
    let info = st.info(name)?.clone();
    let v = st.f32_vec(name, false)?;
    let (co, ci) = (info.shape[0], info.shape[1]);
    let (t, r) = match info.shape.len() {
        5 => (info.shape[2], info.shape[3]),
        4 => (1, info.shape[2]),
        _ => bail!("{name}: unexpected conv shape {:?}", info.shape),
    };
    let cop = cout_pad.max(co);
    let mut out = vec![bf16::ZERO; cop * r * r * ci];
    for o in 0..co {
        for c in 0..ci {
            for y in 0..r {
                for x in 0..r {
                    let src = (((o * ci + c) * t + (t - 1)) * r + y) * r + x;
                    out[((o * r + y) * r + x) * ci + c] = bf16::from_f32(v[src]);
                }
            }
        }
    }
    Ok((out.iter().flat_map(|b| b.to_le_bytes()).collect(), cop, ci, r))
}

/// Like [`conv_krsc`] for a 3 or 4 channel input padded to 8, which `gpu_conv2d` needs.
pub(crate) fn conv_krsc_rgb(st: &SafeTensors, name: &str) -> Result<Vec<u8>> {
    let (w, cout, ci, r) = conv_krsc(st, name, 0)?;
    let mut out = vec![0u8; cout * r * r * RGB_PAD * 2];
    for (i, px) in w.chunks_exact(ci * 2).enumerate() {
        out[i * RGB_PAD * 2..][..ci * 2].copy_from_slice(px);
    }
    Ok(out)
}

/// Most elements of a conv's input or output in one `gpu_conv2d` call. CUTLASS refuses a tensor of 2 GB or more.
const CONV_ELEMENTS: usize = 1 << 29;

/// `gpu_conv2d` of one NHWC bf16 image (stride 1, 'same' padding) of any size. Past [`CONV_ELEMENTS`] it goes through
/// in bands of rows, each with `r / 2` rows of halo on either side whose outputs are dropped.
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv2d(x: PM, wk: PM, bk: PM, out: PM, h: usize, w: usize, cin: usize, cout: usize, r: usize, st: &Stream) -> Result<()> {
    let run = |x: PM, out: PM, rows: usize| -> Result<()> {
        k!(gpu_conv2d(x, wk, bk, out, 1, rows as i32, w as i32, cin as i32, cout as i32, r as i32, s(st)))
    };
    let halo = r / 2;
    let band = (CONV_ELEMENTS / (w * cin.max(cout))).saturating_sub(2 * halo).max(1);
    if band >= h {
        return run(x, out, h);
    }
    let tmp = DevBuf::alloc_async((band + 2 * halo) * w * cout * 2, st)?;
    for y0 in (0..h).step_by(band) {
        let y1 = (y0 + band).min(h);
        let (a, b) = (y0.saturating_sub(halo), (y1 + halo).min(h));
        run(off(x, a * w * cin * 2), tmp.ptr(), b - a)?;
        crate::cuda::memcpy_d2d(off(out, y0 * w * cout * 2), off(tmp.ptr(), (y0 - a) * w * cout * 2), (y1 - y0) * w * cout * 2, st)?;
    }
    Ok(())
}

/// [`conv2d`] with `resid` (NHWC [h, w, cout]) added to its output in the conv's epilogue; `out` aliases neither input.
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv2d_residual(x: PM, wk: PM, bk: PM, resid: PM, out: PM, h: usize, w: usize, cin: usize, cout: usize, r: usize,
    st: &Stream) -> Result<()> {
    let run = |x: PM, resid: PM, out: PM, rows: usize| -> Result<()> {
        k!(gpu_conv2d_residual(x, wk, bk, resid, out, 1, rows as i32, w as i32, cin as i32, cout as i32, r as i32, s(st)))
    };
    let halo = r / 2;
    let band = (CONV_ELEMENTS / (w * cin.max(cout))).saturating_sub(2 * halo).max(1);
    if band >= h {
        return run(x, resid, out, h);
    }
    let tmp = DevBuf::alloc_async((band + 2 * halo) * w * cout * 2, st)?;
    for y0 in (0..h).step_by(band) {
        let y1 = (y0 + band).min(h);
        let (a, b) = (y0.saturating_sub(halo), (y1 + halo).min(h));
        run(off(x, a * w * cin * 2), off(resid, a * w * cout * 2), tmp.ptr(), b - a)?;
        crate::cuda::memcpy_d2d(off(out, y0 * w * cout * 2), off(tmp.ptr(), (y0 - a) * w * cout * 2), (y1 - y0) * w * cout * 2, st)?;
    }
    Ok(())
}

pub(crate) fn bias_pad(st: &SafeTensors, name: &str, pad: usize) -> Result<Vec<u8>> {
    let mut v = st.f32_vec(name, false)?;
    v.resize(pad.max(v.len()), 0.0);
    Ok(v.iter().flat_map(|x| bf16::from_f32(*x).to_le_bytes()).collect())
}

/// Single-head spatial self-attention, added to x [p, c] in place. `n` holds the normalized x and is
/// overwritten. `w` is the weight and bias of [q | k | v], then of the output projection.
pub(crate) fn single_head_attention(x: &DevBuf, n: &DevBuf, p: usize, c: usize, w: [PM; 4], st: &Stream) -> Result<()> {
    let qkv = DevBuf::alloc_async(p * 3 * c * 2, st)?;
    let (ci, c3) = (c as i64, 3 * c as i64);
    k!(gpu_gemm(n.ptr(), ci, w[0], ci, qkv.ptr(), c3, w[1], p as i64, c3, ci, 1, DT_BF16, DT_BF16, 1.0, 0.0, s(st)))?;
    // query rows per chunk: keep the f32 scores + bf16 probabilities under ~256 MB
    let chunk = ((256 << 20) / (p * 6)).clamp(64, 4096).min(p);
    let sbuf = DevBuf::alloc_async(chunk * p * 4, st)?;
    let pbuf = DevBuf::alloc_async(chunk * p * 2, st)?;
    let q = qkv.ptr();
    let (kp, vp) = (off(q, c * 2), off(q, 2 * c * 2));
    for r0 in (0..p).step_by(chunk) {
        let rows = chunk.min(p - r0);
        k!(gpu_gemm(off(q, r0 * 3 * c * 2), c3, kp, c3, sbuf.ptr(), p as i64, null(), rows as i64, p as i64, ci, 1, DT_BF16,
            crate::ffi::DT_F32, 1.0, 0.0, s(st)))?;
        k!(gpu_softmax_rows(sbuf.ptr(), pbuf.ptr(), rows as i32, p as i32, 1.0 / (c as f32).sqrt(), s(st)))?;
        k!(gpu_gemm(pbuf.ptr(), p as i64, vp, c3, off(n.ptr(), r0 * c * 2), ci, null(), rows as i64, ci, p as i64, 0, DT_BF16, DT_BF16, 1.0,
            0.0, s(st)))?;
    }
    let y = DevBuf::alloc_async(p * c * 2, st)?;
    k!(gpu_gemm(n.ptr(), ci, w[2], ci, y.ptr(), ci, w[3], p as i64, ci, ci, 1, DT_BF16, DT_BF16, 1.0, 0.0, s(st)))?;
    k!(gpu_add_gated_bf16(x.ptr(), ci, y.ptr(), ci, null(), p as i32, c as i32, s(st)))
}

/// The ops of one stage of blocks, with their weights added to `lay`.
fn stage(st: &SafeTensors, lay: &mut Layout, blocks: &[String], conv: &dyn Fn(&mut Layout, &str, &str, usize) -> Result<usize>) -> Result<Vec<Op>> {
    let mut ops = Vec::new();
    for p in blocks {
        let p = p.clone();
        if st.has(&format!("{p}.residual.2.weight")) {
            let cin = st.info(&format!("{p}.residual.2.weight"))?.shape[1];
            let cout = st.info(&format!("{p}.residual.2.weight"))?.shape[0];
            lay.bf16(st, &format!("{p}.g0"), &[format!("{p}.residual.0.gamma")])?;
            lay.bf16(st, &format!("{p}.g3"), &[format!("{p}.residual.3.gamma")])?;
            conv(lay, &format!("{p}.c2"), &format!("{p}.residual.2"), 0)?;
            conv(lay, &format!("{p}.c6"), &format!("{p}.residual.6"), 0)?;
            let shortcut = st.has(&format!("{p}.shortcut.weight"));
            if shortcut {
                conv(lay, &format!("{p}.sc"), &format!("{p}.shortcut"), 0)?;
            }
            ops.push(Op::Res { pre: p, cin, cout, shortcut });
        } else if st.has(&format!("{p}.to_qkv.weight")) {
            let c = st.info(&format!("{p}.proj.weight"))?.shape[0];
            lay.bf16(st, &format!("{p}.g"), &[format!("{p}.norm.gamma")])?;
            lay.bf16(st, &format!("{p}.qkv.w"), &[format!("{p}.to_qkv.weight")])?;
            lay.bf16(st, &format!("{p}.qkv.b"), &[format!("{p}.to_qkv.bias")])?;
            lay.bf16(st, &format!("{p}.proj.w"), &[format!("{p}.proj.weight")])?;
            lay.bf16(st, &format!("{p}.proj.b"), &[format!("{p}.proj.bias")])?;
            ops.push(Op::Attn { pre: p, c });
        } else {
            let cin = st.info(&format!("{p}.resample.1.weight"))?.shape[1];
            let cout = st.info(&format!("{p}.resample.1.weight"))?.shape[0];
            conv(lay, &format!("{p}.conv"), &format!("{p}.resample.1"), 0)?;
            ops.push(if cout == cin { Op::Down { pre: p, c: cin } } else { Op::Up { pre: p, cin } });
        }
    }
    Ok(ops)
}

impl Vae {
    pub fn load(path: &Path, s0: &Stream) -> Result<Self> {
        let st = SafeTensors::open(path)?;
        let mut lay = Layout::new();
        let conv = |lay: &mut Layout, key: &str, name: &str, pad: usize| -> Result<usize> {
            let (w, cop, _, _) = conv_krsc(&st, &format!("{name}.weight"), pad)?;
            lay.bytes(&format!("{key}.w"), w);
            lay.bytes(&format!("{key}.b"), bias_pad(&st, &format!("{name}.bias"), cop)?);
            Ok(cop)
        };
        let zdim = st.info("decoder.conv1.weight")?.shape[1];
        let c0 = st.info("decoder.conv1.weight")?.shape[0];
        let channels = st.info("decoder.head.2.weight")?.shape[0];
        let (mean, std) = match channels {
            3 => (LATENT_MEAN, LATENT_STD),
            4 => ([0.0; 16], [1.0 / MING_SCALE; 16]),
            n => bail!("{}: a VAE of {n} channel images", path.display()),
        };
        if zdim != mean.len() {
            bail!("{}: {zdim} latent channels, expected {}", path.display(), mean.len());
        }
        conv(&mut lay, "conv2", "conv2", 0)?;
        conv(&mut lay, "conv1", "decoder.conv1", 0)?;
        let mut blocks: Vec<String> = (0..3).map(|i| format!("decoder.middle.{i}")).collect();
        let in_stage = |p: &String| st.has(&format!("{p}.residual.2.weight")) || st.has(&format!("{p}.resample.1.weight"));
        blocks.extend((0..).map(|i| format!("decoder.upsamples.{i}")).take_while(in_stage));
        let ops = stage(&st, &mut lay, &blocks, &conv)?;
        let mut encoder = Vec::new();
        if st.has("encoder.conv1.weight") {
            lay.bytes("encoder.conv1.w", conv_krsc_rgb(&st, "encoder.conv1.weight")?);
            lay.bytes("encoder.conv1.b", bias_pad(&st, "encoder.conv1.bias", 0)?);
            let mut blocks: Vec<String> = (0..).map(|i| format!("encoder.downsamples.{i}")).take_while(in_stage).collect();
            blocks.extend((0..3).map(|i| format!("encoder.middle.{i}")));
            encoder = stage(&st, &mut lay, &blocks, &conv)?;
            lay.bf16(&st, "encoder.head.g", &["encoder.head.0.gamma".to_string()])?;
            conv(&mut lay, "encoder.head", "encoder.head.2", 0)?;
            conv(&mut lay, "quant", "conv1", 0)?;
        }
        lay.bf16(&st, "head.g", &["decoder.head.0.gamma".to_string()])?;
        conv(&mut lay, "head", "decoder.head.2", OUT_PAD)?;
        lay.bytes("mean", f32_bytes(&mean));
        lay.bytes("std", f32_bytes(&std));
        let mut host = vec![0u8; lay.size];
        lay.pack(&st, &mut host)?;
        let buf = DevBuf::alloc(lay.size)?;
        buf.upload(0, &host, s0)?;
        s0.sync()?;
        Ok(Vae { buf, lay, ops, encoder, zdim, c0, channels, mean, std })
    }

    fn w(&self, key: &str) -> PM {
        self.buf.at(self.lay.off(key))
    }

    fn conv(&self, key: &str, x: PM, out: PM, h: usize, w: usize, cin: usize, cout: usize, r: usize, st: &Stream)
        -> Result<()> {
        conv2d(x, self.w(&format!("{key}.w")), self.w(&format!("{key}.b")), out, h, w, cin, cout, r, st)
    }

    /// [`Self::conv`] plus `resid`, into `out`.
    #[allow(clippy::too_many_arguments)]
    fn conv_residual(&self, key: &str, x: PM, resid: PM, out: PM, h: usize, w: usize, cin: usize, cout: usize, r: usize, st: &Stream)
        -> Result<()> {
        conv2d_residual(x, self.w(&format!("{key}.w")), self.w(&format!("{key}.b")), resid, out, h, w, cin, cout, r, st)
    }

    /// Peak activation memory (bytes) for decoding an h x w latent.
    pub fn activation_bytes(h: usize, w: usize) -> usize {
        let full = h * 8 * w * 8;
        // x + h + residual temp at full res (96ch), upsample buffer (192ch at full res), attention chunk
        full * 96 * 2 * 3 + full * 192 * 2 + (512 << 20)
    }

    fn res(&self, pre: &str, x: &DevBuf, h: usize, w: usize, cin: usize, cout: usize, shortcut: bool, st: &Stream) -> Result<DevBuf> {
        let alloc = |c: usize| DevBuf::alloc_async(h * w * c * 2, st);
        let p = (h * w) as i64;
        let t = alloc(cin)?;
        k!(gpu_l2norm_silu(x.ptr(), t.ptr(), self.w(&format!("{pre}.g0")), p, cin as i32, 1, s(st)))?;
        let u = alloc(cout)?;
        self.conv(&format!("{pre}.c2"), t.ptr(), u.ptr(), h, w, cin, cout, 3, st)?;
        drop(t);
        let t2 = alloc(cout)?;
        k!(gpu_l2norm_silu(u.ptr(), t2.ptr(), self.w(&format!("{pre}.g3")), p, cout as i32, 1, s(st)))?;
        // the residual joins in the epilogue of the block's last conv
        if shortcut {
            self.conv(&format!("{pre}.c6"), t2.ptr(), u.ptr(), h, w, cout, cout, 3, st)?;
            drop(t2);
            let y = alloc(cout)?;
            self.conv_residual(&format!("{pre}.sc"), x.ptr(), u.ptr(), y.ptr(), h, w, cin, cout, 1, st)?;
            Ok(y)
        } else {
            drop(u);
            let y = alloc(cout)?;
            self.conv_residual(&format!("{pre}.c6"), t2.ptr(), x.ptr(), y.ptr(), h, w, cout, cout, 3, st)?;
            Ok(y)
        }
    }

    /// Pixels f32 [h, w, channels] (0 to 1, both sides multiples of 8) -> model latent f32 [16, h/8, w/8]:
    /// the encoder's mean, after ComfyUI's `process_latent_in`.
    pub fn encode(&self, pixels: &[f32], h: usize, w: usize, st: &Stream) -> Result<Vec<f32>> {
        if self.encoder.is_empty() {
            bail!("this VAE file has no encoder");
        }
        let alloc = |c: usize, hh: usize, ww: usize| DevBuf::alloc_async(hh * ww * c * 2, st);
        let mut px = vec![bf16::ZERO; h * w * RGB_PAD];
        for (o, v) in px.chunks_exact_mut(RGB_PAD).zip(pixels.chunks_exact(self.channels)) {
            for c in 0..self.channels {
                o[c] = bf16::from_f32(v[c] * 2.0 - 1.0);
            }
        }
        let input = alloc(RGB_PAD, h, w)?;
        input.upload(0, &px.iter().flat_map(|b| b.to_le_bytes()).collect::<Vec<u8>>(), st)?;
        let c0 = self.lay.size_of("encoder.conv1.b") / 2;
        let mut x = alloc(c0, h, w)?;
        self.conv("encoder.conv1", input.ptr(), x.ptr(), h, w, RGB_PAD, c0, 3, st)?;
        drop(input);
        let (mut hh, mut ww, mut c) = (h, w, c0);
        for (i, op) in self.encoder.iter().enumerate() {
            crate::pipeline::feedback::update("encode_image", i, self.encoder.len())?;
            match op {
                Op::Res { pre, cin, cout, shortcut } => {
                    x = self.res(pre, &x, hh, ww, *cin, *cout, *shortcut, st)?;
                    c = *cout;
                }
                Op::Attn { pre, c: ca } => self.attention(pre, &x, hh * ww, *ca, st)?,
                Op::Down { pre, c: cd } => {
                    // a stride 1 conv pads the same zeros, and holds the stride 2 samples at odd positions
                    let full = alloc(*cd, hh, ww)?;
                    self.conv(&format!("{pre}.conv"), x.ptr(), full.ptr(), hh, ww, *cd, *cd, 3, st)?;
                    let y = alloc(*cd, hh / 2, ww / 2)?;
                    k!(gpu_take_odd(full.ptr(), y.ptr(), hh as i32, ww as i32, *cd as i32, s(st)))?;
                    x = y;
                    hh /= 2;
                    ww /= 2;
                }
                Op::Up { .. } => bail!("upsampling in the encoder"),
            }
        }
        let z2 = self.zdim * 2;
        let t = alloc(c, hh, ww)?;
        k!(gpu_l2norm_silu(x.ptr(), t.ptr(), self.w("encoder.head.g"), (hh * ww) as i64, c as i32, 1, s(st)))?;
        let moments = alloc(z2, hh, ww)?;
        self.conv("encoder.head", t.ptr(), moments.ptr(), hh, ww, c, z2, 3, st)?;
        let q = alloc(z2, hh, ww)?;
        self.conv("quant", moments.ptr(), q.ptr(), hh, ww, z2, z2, 1, st)?;
        let mut bytes = vec![0u8; hh * ww * z2 * 2];
        q.download(0, &mut bytes, st)?;
        let value = |i: usize| bf16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]).to_f32();
        let mut out = Vec::with_capacity(self.zdim * hh * ww);
        for ch in 0..self.zdim {
            for p in 0..hh * ww {
                out.push((value(p * z2 + ch) - self.mean[ch]) / self.std[ch]);
            }
        }
        Ok(out)
    }

    /// latent f32 [16, h, w] -> RGB8 or RGBA8 [8h, 8w, channels]
    pub fn decode(&self, latent: &DevBuf, h: usize, w: usize, st: &Stream) -> Result<Vec<u8>> {
        let z = self.zdim;
        let alloc = |c: usize, hh: usize, ww: usize| DevBuf::alloc_async(hh * ww * c * 2, st);
        let zin = alloc(z, h, w)?;
        k!(gpu_vae_latent_in(latent.ptr(), self.w("mean"), self.w("std"), zin.ptr(), z as i32, (h * w) as i32, s(st)))?;
        let z2 = alloc(z, h, w)?;
        self.conv("conv2", zin.ptr(), z2.ptr(), h, w, z, z, 1, st)?;
        let c0 = self.c0;
        let mut x = alloc(c0, h, w)?;
        self.conv("conv1", z2.ptr(), x.ptr(), h, w, z, c0, 3, st)?;
        drop((zin, z2));
        let (mut hh, mut ww, mut c) = (h, w, c0);

        for (i, op) in self.ops.iter().enumerate() {
            crate::pipeline::feedback::update("decode_image", i, self.ops.len())?;
            match op {
                Op::Res { pre, cin, cout, shortcut } => {
                    debug_assert_eq!(*cin, c);
                    x = self.res(pre, &x, hh, ww, *cin, *cout, *shortcut, st)?;
                    c = *cout;
                }
                Op::Attn { pre, c: ca } => {
                    self.attention(pre, &x, hh * ww, *ca, st)?;
                }
                Op::Up { pre, cin } => {
                    let up = alloc(*cin, 2 * hh, 2 * ww)?;
                    k!(gpu_upsample2x(x.ptr(), up.ptr(), hh as i32, ww as i32, *cin as i32, s(st)))?;
                    hh *= 2;
                    ww *= 2;
                    let co = cin / 2;
                    let y = alloc(co, hh, ww)?;
                    drop(x);
                    self.conv(&format!("{pre}.conv"), up.ptr(), y.ptr(), hh, ww, *cin, co, 3, st)?;
                    x = y;
                    c = co;
                }
                Op::Down { .. } => bail!("downsampling in the decoder"),
            }
        }
        let p = hh * ww;
        let t = alloc(c, hh, ww)?;
        k!(gpu_l2norm_silu(x.ptr(), t.ptr(), self.w("head.g"), p as i64, c as i32, 1, s(st)))?;
        let o = alloc(OUT_PAD, hh, ww)?;
        self.conv("head", t.ptr(), o.ptr(), hh, ww, c, OUT_PAD, 3, st)?;
        let px = DevBuf::alloc_async(p * self.channels, st)?;
        if self.channels == 4 {
            k!(gpu_to_rgba8(o.ptr(), OUT_PAD as i32, px.ptr(), p as i64, s(st)))?;
        } else {
            k!(gpu_to_rgb8(o.ptr(), OUT_PAD as i32, px.ptr(), p as i64, s(st)))?;
        }
        let mut out = vec![0u8; p * self.channels];
        px.download(0, &mut out, st)?;
        Ok(out)
    }

    /// Single-head spatial self-attention (in place on x [p, c]).
    fn attention(&self, pre: &str, x: &DevBuf, p: usize, c: usize, st: &Stream) -> Result<()> {
        let n = DevBuf::alloc_async(p * c * 2, st)?;
        k!(gpu_l2norm_silu(x.ptr(), n.ptr(), self.w(&format!("{pre}.g")), p as i64, c as i32, 0, s(st)))?;
        let w = |key: &str| self.w(&format!("{pre}.{key}"));
        single_head_attention(x, &n, p, c, [w("qkv.w"), w("qkv.b"), w("proj.w"), w("proj.b")], st)
    }
}

