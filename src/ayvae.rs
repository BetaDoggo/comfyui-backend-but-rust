//! AyVAE (<https://github.com/tensorforger/ComfyUI-Steppe>, MIT): Steppe's image VAE, 8 pixels a cell, 48 channels, of
//! which 32 hold colour and 16 opacity. Adapted there from KVAE-2D-3.0 (MIT, Copyright Kandinsky Lab).
//!
//! One file holds two encoders of the same shape, colour's and opacity's, and three decoders of one latent
//! ([`Effort`]). Every network sees a bounded neighbourhood, so tiles that each read enough around them give what the
//! whole picture would: the convolutions over pixels go through in small tiles, and the windowed attention at the
//! latent's size, which sees further and costs little, in large ones.
//!
//! A latent's opacity channels are relative to the code of an opaque picture of its size ([`AyVae::opaque`]), so zeros
//! there mean opaque.

use crate::cuda::{memcpy_2d_d2d, DevBuf, Stream};
use crate::ffi::{k, null, off, s, DT_BF16, P, PM};
use crate::offload::Layout;
use crate::st::SafeTensors;
use crate::steppe::{depthwise, AY, AY_RGB};
use crate::vae::{bias_pad, conv2d, conv2d_residual, conv_krsc, conv_krsc_rgb, RGB_PAD};
use anyhow::{bail, Context, Result};
use half::bf16;
use std::collections::HashMap;
use std::path::Path;

/// Pixels a side per latent cell, and the attention windows' side in cells.
pub const CELL: usize = 8;
const ALPHA: usize = AY - AY_RGB;
/// Channels per level of the encoders and of the full decoder, from the pixels down.
const LEVELS: [usize; 4] = [128, 256, 512, 512];
const TOP: usize = 512;
/// The window decoder's widths: its transformer's, then after each pixel shuffle.
const WIT: [usize; 3] = [384, 192, 96];
/// The grey curve of the opacity networks bends this close to its ends.
const JOIN: f32 = 1.0 / 32.0;
/// Cells within this of a border can tell where the border is.
const MARGIN: usize = 32;
/// Most cells a side in a tile of the pixel-size and of the latent-size parts.
const MAX_INNER: usize = 256;
const MAX_OUTER: usize = 512;
/// Pixels a decoded tile is converted at a time per thread.
const ROWS: usize = 64;

/// Which decoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effort {
    /// Five convolutions.
    Low,
    /// A window transformer.
    Medium,
    /// The full decoder.
    High,
}

impl Effort {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "low" => Some(Effort::Low),
            "medium" => Some(Effort::Medium),
            "high" => Some(Effort::High),
            _ => None,
        }
    }

    /// Cells a tile reads around it: in the latent-size part, then in the pixel-size part.
    fn halos(self) -> (usize, usize) {
        match self {
            Effort::Low => (0, 4),
            Effort::Medium => (16, 4),
            Effort::High => (16, 7),
        }
    }

    /// Bytes of activations per output pixel and per cell of the two parts.
    fn cost(self) -> (usize, usize) {
        match self {
            Effort::Low => (160, 1),
            Effort::Medium => (420, 7000),
            Effort::High => (1770, 10700),
        }
    }
}

const ENCODER_HALOS: (usize, usize) = (16, 5);
const ENCODER_COST: (usize, usize) = (1100, 9600);

/// How to cut a picture up: None is in one piece, Some(0) is the largest tiles the memory allows, and Some(n) tiles of
/// n pixels.
pub type TileSize = Option<usize>;

pub fn is_ayvae(metadata: &HashMap<String, String>) -> bool {
    metadata.contains_key("ayvae")
}

/// One network's weights, under their names in the file.
struct Net {
    buf: DevBuf,
    lay: Layout,
}

impl Net {
    fn load(st: &SafeTensors, prefix: &str, s0: &Stream) -> Result<Net> {
        let mut names: Vec<&String> = st.tensors.keys().filter(|n| n.starts_with(prefix) && !n.contains(".log_variance.")).collect();
        names.sort();
        if names.is_empty() {
            bail!("the AyVAE file has no {prefix}");
        }
        let mut lay = Layout::new();
        for n in names {
            let shape = &st.info(n)?.shape;
            match shape[..] {
                [_, 1, 3, 3] => lay.bytes(n, depthwise(st, n)?),
                [_, 3, 3, 3] => lay.bytes(n, conv_krsc_rgb(st, n)?),
                [_, _, 3, 3] => lay.bytes(n, conv_krsc(st, n, RGB_PAD)?.0),
                [_, _, 1, 1] | [_, _] => lay.bf16(st, n, std::slice::from_ref(n))?,
                [_] => lay.bytes(n, bias_pad(st, n, RGB_PAD)?),
                _ => bail!("{n}: unexpected shape {shape:?}"),
            }
        }
        let mut host = vec![0u8; lay.size];
        lay.pack(st, &mut host)?;
        let buf = DevBuf::alloc(lay.size)?;
        buf.upload(0, &host, s0)?;
        s0.sync()?;
        Ok(Net { buf, lay })
    }

    fn at(&self, key: &str) -> PM {
        self.buf.at(self.lay.off(key))
    }

    fn wb(&self, key: &str) -> (PM, PM) {
        (self.at(&format!("{key}.weight")), self.at(&format!("{key}.bias")))
    }

    #[allow(clippy::too_many_arguments)]
    fn conv(&self, key: &str, x: &DevBuf, out: &DevBuf, h: usize, w: usize, cin: usize, cout: usize, st: &Stream) -> Result<()> {
        let (wk, b) = self.wb(key);
        conv2d(x.ptr(), wk, b, out.ptr(), h, w, cin, cout, 3, st)
    }

    /// A linear layer or 1x1 convolution: `rows` rows of `kk` from `x`, `lda` apart, to rows of `n`, `ldd` apart.
    #[allow(clippy::too_many_arguments)]
    fn linear(&self, key: &str, x: P, lda: usize, out: PM, ldd: usize, rows: usize, n: usize, kk: usize, st: &Stream) -> Result<()> {
        let (wk, b) = self.wb(key);
        gemm(x, lda, wk, b, out, ldd, rows, n, kk, st)
    }

    /// `x` [h, w, c] through the norm `key`, and SiLU with `silu`. `z` conditions a decoder's.
    #[allow(clippy::too_many_arguments)]
    fn norm(&self, key: &str, x: &DevBuf, out: &DevBuf, h: usize, w: usize, c: usize, z: Option<&Codes>, silu: bool, st: &Stream) -> Result<()> {
        let (hi, wi, ci, si) = (h as i32, w as i32, c as i32, silu as i32);
        let Some(z) = z else {
            let (wk, b) = self.wb(key);
            return k!(gpu_ayvae_norm(x.ptr(), out.ptr(), wk, b, null(), null(), hi, wi, ci, 1, 0, si, s(st)));
        };
        let n = z.h * z.w;
        let (y, b2) = (floats(n * c, st)?, floats(n * c, st)?);
        self.linear(&format!("{key}.conv_y"), z.buf.ptr(), z.c, y.ptr(), c, n, c, z.c, st)?;
        self.linear(&format!("{key}.conv_b"), z.buf.ptr(), z.c, b2.ptr(), c, n, c, z.c, st)?;
        let (wk, b) = self.wb(&format!("{key}.norm_layer"));
        k!(gpu_ayvae_norm(x.ptr(), out.ptr(), wk, b, y.ptr(), b2.ptr(), hi, wi, ci, (h / z.h) as i32, 0, si, s(st)))
    }

    #[allow(clippy::too_many_arguments)]
    fn res(&self, key: &str, x: DevBuf, h: usize, w: usize, cin: usize, cout: usize, z: Option<&Codes>, st: &Stream) -> Result<DevBuf> {
        let n = h * w;
        let u = floats(n * cout, st)?;
        {
            let t = floats(n * cin, st)?;
            self.norm(&format!("{key}.norm1"), &x, &t, h, w, cin, z, true, st)?;
            self.conv(&format!("{key}.conv1"), &t, &u, h, w, cin, cout, st)?;
        }
        self.norm(&format!("{key}.norm2"), &u, &u, h, w, cout, z, true, st)?;
        let x = if cin == cout {
            x
        } else {
            let short = floats(n * cout, st)?;
            self.linear(&format!("{key}.nin_shortcut"), x.ptr(), cin, short.ptr(), cout, n, cout, cin, st)?;
            short
        };
        let y = floats(n * cout, st)?;
        let (wk, b) = self.wb(&format!("{key}.conv2"));
        conv2d_residual(u.ptr(), wk, b, x.ptr(), y.ptr(), h, w, cout, cout, 3, st)?;
        Ok(y)
    }

    /// The two blocks and the windowed attention between them at the latent's size.
    fn mid(&self, p: &str, x: DevBuf, h: usize, w: usize, st: &Stream) -> Result<DevBuf> {
        let (n, c) = (h * w, TOP);
        let x = self.res(&format!("{p}.mid.block_1"), x, h, w, c, c, None, st)?;
        {
            let t = floats(n * c, st)?;
            self.norm(&format!("{p}.mid.attn_1.norm"), &x, &t, h, w, c, None, false, st)?;
            let qkv = floats(n * 3 * c, st)?;
            for (i, l) in ["q", "k", "v"].iter().enumerate() {
                self.linear(&format!("{p}.mid.attn_1.{l}"), t.ptr(), c, qkv.at(i * c * 2), 3 * c, n, c, c, st)?;
            }
            k!(gpu_ayvae_mid_attn(qkv.ptr(), t.ptr(), h as i32, w as i32, c as i32, s(st)))?;
            drop(qkv);
            let y = floats(n * c, st)?;
            self.linear(&format!("{p}.mid.attn_1.proj_out"), t.ptr(), c, y.ptr(), c, n, c, c, st)?;
            add(&x, &y, n, c, st)?;
        }
        self.res(&format!("{p}.mid.block_2"), x, h, w, c, c, None, st)
    }

    /// An encoder's pixel-size part: `x` bf16 [h, w, RGB_PAD] to [h / 8, w / 8, 512].
    fn stem(&self, p: &str, input: DevBuf, h: usize, w: usize, st: &Stream) -> Result<DevBuf> {
        let (mut h, mut w, mut c) = (h, w, LEVELS[0]);
        let mut x = floats(h * w * c, st)?;
        self.conv(&format!("{p}.conv_in"), &input, &x, h, w, RGB_PAD, c, st)?;
        drop(input);
        for (l, cout) in LEVELS[..3].iter().copied().enumerate() {
            for b in 0..2 {
                x = self.res(&format!("{p}.down.{l}.block.{b}"), x, h, w, c, cout, None, st)?;
                c = cout;
            }
            let full = floats(h * w * c, st)?;
            self.conv(&format!("{p}.down.{l}.downsample.spatial_conv"), &x, &full, h, w, c, c, st)?;
            let half = floats(h * w / 4 * c, st)?;
            k!(gpu_ayvae_down(full.ptr(), x.ptr(), half.ptr(), h as i32, w as i32, c as i32, s(st)))?;
            drop((full, x));
            (h, w) = (h / 2, w / 2);
            x = floats(h * w * c, st)?;
            self.linear(&format!("{p}.down.{l}.downsample.linear"), half.ptr(), c, x.ptr(), c, h * w, c, c, st)?;
        }
        Ok(x)
    }

    /// An encoder's latent-size part: the means and log variances, bf16 [h, w, 64].
    fn tail(&self, p: &str, x: DevBuf, h: usize, w: usize, st: &Stream) -> Result<DevBuf> {
        let mut x = x;
        for b in 0..2 {
            x = self.res(&format!("{p}.down.3.block.{b}"), x, h, w, TOP, TOP, None, st)?;
        }
        let x = self.mid(p, x, h, w, st)?;
        self.norm(&format!("{p}.norm_out"), &x, &x, h, w, TOP, None, true, st)?;
        let out = floats(h * w * 2 * AY_RGB, st)?;
        self.conv(&format!("{p}.conv_out"), &x, &out, h, w, TOP, 2 * AY_RGB, st)?;
        Ok(out)
    }

    /// The opacity networks' `Projection`: rows of `kk`, `lda` apart, to rows of `n`.
    #[allow(clippy::too_many_arguments)]
    fn project(&self, key: &str, x: P, lda: usize, rows: usize, n: usize, kk: usize, st: &Stream) -> Result<DevBuf> {
        const HIDDEN: usize = 64;
        let (out, hidden, r) = (floats(rows * n, st)?, floats(rows * HIDDEN, st)?, floats(rows * n, st)?);
        self.linear(&format!("{key}.linear"), x, lda, out.ptr(), n, rows, n, kk, st)?;
        self.linear(&format!("{key}.residual.0"), x, lda, hidden.ptr(), HIDDEN, rows, HIDDEN, kk, st)?;
        silu(&hidden, rows, HIDDEN, st)?;
        self.linear(&format!("{key}.residual.2"), hidden.ptr(), HIDDEN, r.ptr(), n, rows, n, HIDDEN, st)?;
        add(&out, &r, rows, n, st)?;
        Ok(out)
    }

    /// The full decoder's latent-size part, [h, w, 512].
    fn low(&self, p: &str, z: &Codes, st: &Stream) -> Result<DevBuf> {
        let x = floats(z.h * z.w * TOP, st)?;
        self.conv(&format!("{p}.conv_in"), &z.buf, &x, z.h, z.w, z.c, TOP, st)?;
        let mut x = self.mid(p, x, z.h, z.w, st)?;
        for b in 0..3 {
            x = self.res(&format!("{p}.up.3.block.{b}"), x, z.h, z.w, TOP, TOP, Some(z), st)?;
        }
        Ok(x)
    }

    /// The full decoder's pixel-size part, [8h, 8w, RGB_PAD] of which 3 channels count.
    fn high(&self, p: &str, x: DevBuf, z: &Codes, st: &Stream) -> Result<DevBuf> {
        let (mut h, mut w, mut c, mut x) = (z.h, z.w, TOP, x);
        for l in (0..3).rev() {
            let wide = floats(4 * h * w * c, st)?;
            k!(gpu_upsample2x(x.ptr(), wide.ptr(), h as i32, w as i32, c as i32, s(st)))?;
            (h, w) = (2 * h, 2 * w);
            x = floats(h * w * c, st)?;
            let key = format!("{p}.up.{}.upsample", l + 1);
            let (wk, b) = self.wb(&format!("{key}.spatial_conv"));
            conv2d_residual(wide.ptr(), wk, b, wide.ptr(), x.ptr(), h, w, c, c, 3, st)?;
            self.linear(&format!("{key}.linear"), x.ptr(), c, wide.ptr(), c, h * w, c, c, st)?;
            x = wide;
            for b in 0..3 {
                x = self.res(&format!("{p}.up.{l}.block.{b}"), x, h, w, c, LEVELS[l], Some(z), st)?;
                c = LEVELS[l];
            }
        }
        self.norm(&format!("{p}.norm_out"), &x, &x, h, w, c, Some(z), true, st)?;
        let out = floats(h * w * RGB_PAD, st)?;
        self.conv(&format!("{p}.conv_out"), &x, &out, h, w, c, RGB_PAD, st)?;
        Ok(out)
    }

    /// The window decoder's transformer over the raw codes, [h, w, 384].
    fn trunk(&self, z: &Codes, st: &Stream) -> Result<DevBuf> {
        let (h, w, c) = (z.h, z.w, WIT[0]);
        let n = h * w;
        let (hi, wi, ci) = (h as i32, w as i32, c as i32);
        let x = floats(n * c, st)?;
        self.linear("decoder.wit.0", z.buf.ptr(), z.c, x.ptr(), c, n, c, z.c, st)?;
        for i in 0..4 {
            let key = |k: &str| format!("decoder.wit.1.{i}.{k}");
            let shift = 4 * (i % 2);
            let ln = |k: &str, out: &DevBuf| {
                let (wk, b) = self.wb(&key(k));
                k!(gpu_steppe_ln(x.ptr(), out.ptr(), wk, b, null(), null(), 1e-5, hi, wi, ci, 0, hi, 0, 0, s(st)))
            };
            {
                let (hp, wp) = ((h + shift).next_multiple_of(CELL), (w + shift).next_multiple_of(CELL));
                let np = hp * wp;
                let a = floats(np * c, st)?;
                {
                    let t = floats(n * c, st)?;
                    ln("norm", &t)?;
                    k!(gpu_ayvae_place(t.ptr(), a.ptr(), hi, wi, ci, hp as i32, wp as i32, shift as i32, s(st)))?;
                }
                {
                    let qkv = floats(np * 3 * c, st)?;
                    self.linear(&key("qkv"), a.ptr(), c, qkv.ptr(), 3 * c, np, 3 * c, c, st)?;
                    k!(gpu_steppe_window_attn(qkv.ptr(), a.ptr(), null(), null(), null(), f32::EPSILON, hp as i32, wp as i32, ci / 64, hp as i32, 0, 0,
                        s(st)))?;
                }
                let y = floats(np * c, st)?;
                self.linear(&key("project"), a.ptr(), c, y.ptr(), c, np, c, c, st)?;
                k!(gpu_ayvae_add_placed(x.ptr(), y.ptr(), hi, wi, ci, wp as i32, shift as i32, 0.2, s(st)))?;
            }
            let wide = 3 * c;
            let (t, e) = (floats(n * c, st)?, floats(n * wide, st)?);
            ln("expand.0", &t)?;
            self.linear(&key("expand.1"), t.ptr(), c, e.ptr(), wide, n, wide, c, st)?;
            k!(gpu_sn_gelu(e.ptr(), (n * wide) as i64, s(st)))?;
            let m = floats(n * wide, st)?;
            let (wk, b) = self.wb(&key("spatial"));
            k!(gpu_steppe_dwconv3(e.ptr(), wk, b, m.ptr(), hi, wi, wide as i32, 0, hi, 2, s(st)))?;
            self.linear(&key("reduce"), m.ptr(), wide, t.ptr(), c, n, c, wide, st)?;
            k!(gpu_ayvae_add_placed(x.ptr(), t.ptr(), hi, wi, ci, wi, 0, 0.2, s(st)))?;
        }
        Ok(x)
    }

    /// The window decoder's pixel-size part: [8h, 8w, 4], colour and grey.
    fn head(&self, x: DevBuf, z: &Codes, st: &Stream) -> Result<DevBuf> {
        let cells = z.h * z.w;
        let (cw, cb) = self.wb("decoder.wit.condition");
        let (mut h, mut w, mut x, mut c) = (z.h, z.w, x, WIT[0]);
        let mut row = 0;
        for (i, (conv, residual)) in [(2, 4), (5, 7)].into_iter().enumerate() {
            let cout = WIT[i + 1];
            x = self.shuffled(&format!("decoder.wit.{conv}"), &x, h, w, c, cout, st)?;
            (h, w, c) = (2 * h, 2 * w, cout);
            let (hi, wi, ci) = (h as i32, w as i32, c as i32);
            // a shift and a gain per cell
            let (shift, gain) = (floats(cells * c, st)?, floats(cells * c, st)?);
            for out in [&shift, &gain] {
                gemm(z.buf.ptr(), z.c, off(cw, row * z.c * 2), off(cb, row * 2), out.ptr(), c, cells, c, z.c, st)?;
                row += c;
            }
            k!(gpu_ayvae_norm(x.ptr(), x.ptr(), null(), null(), gain.ptr(), shift.ptr(), hi, wi, ci, (h / z.h) as i32, 1, 0, s(st)))?;
            let (t, u) = (floats(h * w * c, st)?, floats(h * w * c, st)?);
            let key = |k: usize| format!("decoder.wit.{residual}.branch.{k}");
            let ln = |k: usize, from: &DevBuf| {
                let (wk, b) = self.wb(&key(k));
                k!(gpu_steppe_ln(from.ptr(), t.ptr(), wk, b, null(), null(), 1e-5, hi, wi, ci, 0, hi, 0, 1, s(st)))
            };
            ln(0, &x)?;
            self.conv(&key(2), &t, &u, h, w, c, c, st)?;
            ln(3, &u)?;
            self.conv(&key(5), &t, &u, h, w, c, c, st)?;
            k!(gpu_ayvae_add_placed(x.ptr(), u.ptr(), hi, wi, ci, wi, 0, 0.2, s(st)))?;
        }
        self.shuffled("decoder.wit.8", &x, h, w, c, 4, st)
    }

    /// The preview decoder: [8h, 8w, 4], colour and grey.
    fn preview(&self, z: &Codes, st: &Stream) -> Result<DevBuf> {
        let (mut h, mut w) = (z.h, z.w);
        let key = |i: usize| format!("decoder.preview.{i}");
        let mut x = floats(h * w * 128, st)?;
        self.conv(&key(0), &z.buf, &x, h, w, z.c, 128, st)?;
        silu(&x, h * w, 128, st)?;
        let y = floats(h * w * 128, st)?;
        self.conv(&key(2), &x, &y, h, w, 128, 128, st)?;
        silu(&y, h * w, 128, st)?;
        x = y;
        for (i, cin, cout) in [(4, 128, 64), (7, 64, 32), (10, 32, 4)] {
            x = self.shuffled(&key(i), &x, h, w, cin, cout, st)?;
            (h, w) = (2 * h, 2 * w);
            if cout != 4 {
                silu(&x, h * w, cout, st)?;
            }
        }
        Ok(x)
    }

    /// A 3x3 convolution to four times `cout` channels, then a pixel shuffle to twice the size.
    #[allow(clippy::too_many_arguments)]
    fn shuffled(&self, key: &str, x: &DevBuf, h: usize, w: usize, cin: usize, cout: usize, st: &Stream) -> Result<DevBuf> {
        let y = floats(4 * h * w * cout, st)?;
        self.conv(key, x, &y, h, w, cin, 4 * cout, st)?;
        let out = floats(4 * h * w * cout, st)?;
        k!(gpu_sn_pixel_shuffle(y.ptr(), out.ptr(), h as i32, w as i32, cout as i32, 2, s(st)))?;
        Ok(out)
    }
}

/// `n` bf16 values.
fn floats(n: usize, st: &Stream) -> Result<DevBuf> {
    DevBuf::alloc_async(n * 2, st)
}

#[allow(clippy::too_many_arguments)]
fn gemm(x: P, lda: usize, w: PM, b: PM, out: PM, ldd: usize, rows: usize, n: usize, kk: usize, st: &Stream) -> Result<()> {
    k!(gpu_gemm(x, lda as i64, w, kk as i64, out, ldd as i64, b, rows as i64, n as i64, kk as i64, 1, DT_BF16, DT_BF16, 1.0, 0.0, s(st)))
}

/// `x += y`, [rows, c].
fn add(x: &DevBuf, y: &DevBuf, rows: usize, c: usize, st: &Stream) -> Result<()> {
    k!(gpu_add_gated_bf16(x.ptr(), c as i64, y.ptr(), c as i64, null(), rows as i32, c as i32, s(st)))
}

fn silu(x: &DevBuf, rows: usize, c: usize, st: &Stream) -> Result<()> {
    k!(gpu_ayvae_norm(x.ptr(), x.ptr(), null(), null(), null(), null(), 1, rows as i32, c as i32, 1, 0, 1, s(st)))
}

/// Codes of a region on the device, bf16 [h, w, c].
struct Codes {
    buf: DevBuf,
    h: usize,
    w: usize,
    c: usize,
}

/// The rows and columns `[y, y + h)`, `[x, x + w)` of `buf`, bf16 [_, width, c].
#[allow(clippy::too_many_arguments)]
fn cut(buf: &DevBuf, width: usize, c: usize, y: usize, x: usize, h: usize, w: usize, st: &Stream) -> Result<DevBuf> {
    let out = floats(h * w * c, st)?;
    memcpy_2d_d2d(out.ptr(), w * c * 2, buf.at((y * width + x) * c * 2), width * c * 2, w * c * 2, h, st)?;
    Ok(out)
}

/// One side of a tile in cells: the part it makes, and the part it reads.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Span {
    core: (usize, usize),
    read: (usize, usize),
}

/// `[0, n)` in the fewest nearly equal pieces of at most `step`.
fn cores(n: usize, step: usize) -> Vec<(usize, usize)> {
    let size = n.div_ceil(n.div_ceil(step));
    (0..n).step_by(size).map(|a| (a, (a + size).min(n))).collect()
}

/// Tiles of the pixel-size parts: each reads `halo` cells around it, and all read as many, further in at the borders.
fn inner_spans(n: usize, step: usize, halo: usize) -> Vec<Span> {
    let cores = cores(n, step);
    let len = n.min(cores[0].1 + 2 * halo);
    cores.into_iter().map(|c| (c, c.0.saturating_sub(halo).min(n - len))).map(|(core, a)| Span { core, read: (a, a + len) }).collect()
}

/// `[a, b)` with `halo` cells around it, from a window's first cell.
fn around((a, b): (usize, usize), halo: usize, n: usize) -> (usize, usize) {
    (a.saturating_sub(halo) / CELL * CELL, (b + halo).min(n))
}

/// Cells a side of the (outer, inner) tiles for `budget` bytes.
fn tiles(size: TileSize, h: usize, w: usize, halos: (usize, usize), cost: (usize, usize), budget: usize) -> (usize, usize) {
    let longest = h.max(w);
    let Some(size) = size else { return (longest, longest) };
    let inner = if size > 0 {
        (size / CELL).max(CELL)
    } else {
        let mut n = MAX_INNER;
        let bytes = |n: usize| cost.0 * h.min(n + 2 * halos.1) * w.min(n + 2 * halos.1) * CELL * CELL;
        while n > 16 && bytes(n) > budget / 10 * 7 {
            n -= CELL;
        }
        n
    };
    let mut outer = MAX_OUTER.max(inner);
    let around = |n: usize| n + 2 * (halos.0 + halos.1) + CELL;
    while outer > 64.max(inner) && cost.1 * h.min(around(outer)) * w.min(around(outer)) > budget / 10 * 6 {
        outer -= 64.min(outer - 64);
    }
    (outer, inner)
}

fn grey(x: f32) -> f32 {
    let x = x.clamp(-1.0, 1.0);
    if x.abs() <= (1.0 - 2.0 * JOIN) / (1.0 - JOIN) { x * (1.0 - JOIN) } else { x.signum() * (1.0 - 2.0 * (JOIN * (1.0 - JOIN) * (1.0 - x.abs())).sqrt()) }
}

/// [`grey`]'s inverse, as opacity from 0 to 1.
fn opacity(y: f32) -> f32 {
    let y = y.clamp(-1.0, 1.0);
    let a = if y.abs() <= 1.0 - 2.0 * JOIN { y / (1.0 - JOIN) } else { y.signum() * (1.0 - (1.0 - y.abs()).powi(2) / (4.0 * JOIN * (1.0 - JOIN))) };
    ((a + 1.0) * 0.5).clamp(0.0, 1.0)
}

/// The canvas that stands in for a side of `n` cells of a constant picture, and its cell for cell `i`.
fn canvas(n: usize) -> usize {
    if n <= 2 * MARGIN + CELL { n } else { 2 * MARGIN + n % CELL }
}

fn canvas_cell(i: usize, n: usize) -> usize {
    let c = canvas(n);
    if c == n || i < MARGIN {
        i
    } else if i >= n - MARGIN {
        i + c - n
    } else {
        MARGIN
    }
}

fn load16(b: &[u8], i: usize) -> f32 {
    bf16::from_le_bytes([b[2 * i], b[2 * i + 1]]).to_f32()
}

pub struct AyVae {
    file: SafeTensors,
    rgb_center: Vec<f32>,
    rgb_scale: Vec<f32>,
    alpha_scale: Vec<f32>,
    /// The networks used so far, by prefix.
    nets: HashMap<&'static str, Net>,
    /// Opaque pictures' codes, raw [16, h, w], by canvas size.
    canvases: HashMap<(usize, usize), Vec<f32>>,
}

impl AyVae {
    pub fn open(path: &Path) -> Result<Self> {
        let file = SafeTensors::open(path)?;
        let info: serde_json::Value = serde_json::from_str(file.metadata.get("ayvae").context("not an AyVAE file")?).context("ayvae metadata")?;
        if info["format"] != "ayvae" || info["latent_format"] != "ayvae_v1" {
            bail!("AyVAE file of format {} with {} latents", info["format"], info["latent_format"]);
        }
        let v = |key: &str, n: usize| -> Result<Vec<f32>> {
            let v: Vec<f32> = info[key].as_array().with_context(|| format!("AyVAE metadata without {key}"))?.iter().filter_map(|v| v.as_f64()).map(|v| v as f32).collect();
            if v.len() != n {
                bail!("{} values of {key}, expected {n}", v.len());
            }
            Ok(v)
        };
        Ok(AyVae {
            rgb_center: v("rgb_center", AY_RGB)?,
            rgb_scale: v("rgb_scale", AY_RGB)?,
            alpha_scale: v("alpha_scale", ALPHA)?,
            file,
            nets: HashMap::new(),
            canvases: HashMap::new(),
        })
    }

    pub fn alpha_scale(&self) -> &[f32] {
        &self.alpha_scale
    }

    /// The networks out of VRAM; the next use reads them again.
    pub fn release(&mut self) {
        self.nets.clear();
    }

    fn net(&mut self, prefix: &'static str, st: &Stream) -> Result<&Net> {
        if !self.nets.contains_key(prefix) {
            let n = Net::load(&self.file, prefix, st)?;
            self.nets.insert(prefix, n);
        }
        Ok(&self.nets[prefix])
    }

    /// One encoder over a picture of `h` x `w` cells: its raw means, [32 or 16, h, w]. `pixel` gives a pixel's signed
    /// input.
    #[allow(clippy::too_many_arguments)]
    fn encode_plane(&mut self, alpha: bool, pixel: &(dyn Fn(usize, usize) -> [f32; 3] + Sync), h: usize, w: usize, size: TileSize, budget: usize,
        st: &Stream, tick: &mut dyn FnMut() -> Result<()>) -> Result<Vec<f32>> {
        let p = if alpha { "encoder.alpha.0" } else { "encoder.rgb" };
        let net = self.net(if alpha { "encoder.alpha." } else { "encoder.rgb." }, st)?;
        let (outer, inner) = tiles(size, h, w, ENCODER_HALOS, ENCODER_COST, budget);
        // the stem's output for the whole picture, which stays small
        let cell = TOP * 2;
        let mut features = vec![0u8; h * w * cell];
        for ys in inner_spans(h, inner, ENCODER_HALOS.1) {
            for xs in inner_spans(w, inner, ENCODER_HALOS.1) {
                tick()?;
                let (th, tw) = (ys.read.1 - ys.read.0, xs.read.1 - xs.read.0);
                let row = tw * CELL * RGB_PAD * 2;
                let mut px = vec![0u8; th * CELL * row];
                in_parallel(&mut px, row * ROWS, |at, part| {
                    for (y, line) in part.chunks_exact_mut(row).enumerate() {
                        for (x, o) in line.chunks_exact_mut(RGB_PAD * 2).enumerate() {
                            let v = pixel(ys.read.0 * CELL + at * ROWS + y, xs.read.0 * CELL + x);
                            for c in 0..3 {
                                o[2 * c..2 * c + 2].copy_from_slice(&bf16::from_f32(v[c]).to_le_bytes());
                            }
                        }
                    }
                });
                let input = floats(px.len() / 2, st)?;
                input.upload(0, &px, st)?;
                let f = net.stem(p, input, th * CELL, tw * CELL, st)?;
                let (ch, cw) = (ys.core.1 - ys.core.0, xs.core.1 - xs.core.0);
                let f = cut(&f, tw, TOP, ys.core.0 - ys.read.0, xs.core.0 - xs.read.0, ch, cw, st)?;
                let mut part = vec![0u8; ch * cw * cell];
                f.download(0, &mut part, st)?;
                for (y, line) in part.chunks_exact(cw * cell).enumerate() {
                    features[((ys.core.0 + y) * w + xs.core.0) * cell..][..cw * cell].copy_from_slice(line);
                }
            }
        }
        let ch = if alpha { ALPHA } else { AY_RGB };
        let mut out = vec![0f32; ch * h * w];
        for yc in cores(h, outer) {
            for xc in cores(w, outer) {
                let ((y0, y1), (x0, x1)) = (around(yc, ENCODER_HALOS.0, h), around(xc, ENCODER_HALOS.0, w));
                let (rh, rw) = (y1 - y0, x1 - x0);
                let part: Vec<u8> = (y0..y1).flat_map(|y| features[(y * w + x0) * cell..][..rw * cell].iter().copied()).collect();
                let f = floats(part.len() / 2, st)?;
                f.upload(0, &part, st)?;
                let mut z = net.tail(p, f, rh, rw, st)?;
                let mut stride = 2 * AY_RGB;
                if alpha {
                    z = net.project("encoder.alpha.1.mean", z.ptr(), stride, rh * rw, ALPHA, AY_RGB, st)?;
                    stride = ALPHA;
                }
                let mut bytes = vec![0u8; rh * rw * stride * 2];
                z.download(0, &mut bytes, st)?;
                for y in yc.0..yc.1 {
                    for x in xc.0..xc.1 {
                        let at = ((y - y0) * rw + x - x0) * stride;
                        for c in 0..ch {
                            out[(c * h + y) * w + x] = load16(&bytes, at + c);
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// The raw opacity code of an opaque picture of `h` x `w` cells, [16, h, w].
    pub fn opaque(&mut self, h: usize, w: usize, st: &Stream) -> Result<Vec<f32>> {
        let key = (canvas(h), canvas(w));
        if !self.canvases.contains_key(&key) {
            let one = grey(1.0);
            let c = self.encode_plane(true, &|_, _| [one; 3], key.0, key.1, None, 0, st, &mut || Ok(()))?;
            self.canvases.insert(key, c);
        }
        let c = &self.canvases[&key];
        let mut out = Vec::with_capacity(ALPHA * h * w);
        for plane in c.chunks_exact(key.0 * key.1) {
            for y in 0..h {
                let row = &plane[canvas_cell(y, h) * key.1..][..key.1];
                out.extend((0..w).map(|x| row[canvas_cell(x, w)]));
            }
        }
        Ok(out)
    }

    /// A picture, f32 [h, w, channels] from 0 to 1 with both sides multiples of 8, to its latent [48, h / 8, w / 8].
    /// `alpha` is its opacity [h, w]; none, or opaque throughout, leaves those channels zero. `budget` is how much VRAM
    /// automatic tiles may use, and `tick` hears each tile and can stop the run.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(&mut self, pixels: &[f32], channels: usize, h: usize, w: usize, alpha: Option<&[f32]>, size: TileSize, budget: usize, st: &Stream,
        mut tick: impl FnMut() -> Result<()>) -> Result<Vec<f32>> {
        if h == 0 || w == 0 || h % CELL != 0 || w % CELL != 0 || channels < 3 || pixels.len() != h * w * channels || alpha.is_some_and(|a| a.len() != h * w) {
            bail!("AyVAE can't encode {w}x{h} from {} values of {channels} channels", pixels.len());
        }
        let (lh, lw) = (h / CELL, w / CELL);
        let rgb = |y: usize, x: usize| {
            let p = &pixels[(y * w + x) * channels..];
            [p[0] * 2.0 - 1.0, p[1] * 2.0 - 1.0, p[2] * 2.0 - 1.0]
        };
        let mut z = self.encode_plane(false, &rgb, lh, lw, size, budget, st, &mut tick)?;
        let n = lh * lw;
        for (c, plane) in z.chunks_exact_mut(n).enumerate() {
            plane.iter_mut().for_each(|v| *v = (*v - self.rgb_center[c]) / self.rgb_scale[c]);
        }
        z.resize(AY * n, 0.0);
        if let Some(a) = alpha.filter(|a| a.iter().any(|v| *v < 1.0)) {
            // the signed value is rounded before the curve, as the network's own type holds it
            let signed = |y: usize, x: usize| [grey(bf16::from_f32(a[y * w + x].clamp(0.0, 1.0) * 2.0 - 1.0).to_f32()); 3];
            let raw = self.encode_plane(true, &signed, lh, lw, size, budget, st, &mut tick)?;
            let opaque = self.opaque(lh, lw, st)?;
            for (i, v) in z[AY_RGB * n..].iter_mut().enumerate() {
                *v = (raw[i] - opaque[i]) / self.alpha_scale[i / n];
            }
        }
        Ok(z)
    }

    /// A latent [48, h, w] to its picture, f32 [8h, 8w, 3], or 4 channels with `alpha`, from 0 to 1. See [`Self::encode`]
    /// for the rest.
    #[allow(clippy::too_many_arguments)]
    pub fn decode(&mut self, latent: &[f32], h: usize, w: usize, effort: Effort, alpha: bool, size: TileSize, budget: usize, st: &Stream,
        mut tick: impl FnMut() -> Result<()>) -> Result<Vec<f32>> {
        let n = h * w;
        if n == 0 || latent.len() != AY * n {
            bail!("AyVAE decodes 48-channel latents, not {} values for {h}x{w}", latent.len());
        }
        let full = effort == Effort::High;
        // the full decoder's colour half never reads the opacity, and zeros are known to be opaque
        let read_alpha = !full || (alpha && latent[AY_RGB * n..].iter().any(|v| *v != 0.0));
        let mut raw = latent.to_vec();
        for (c, plane) in raw.chunks_exact_mut(n).enumerate() {
            if c < AY_RGB {
                plane.iter_mut().for_each(|v| *v = *v * self.rgb_scale[c] + self.rgb_center[c]);
            } else {
                plane.iter_mut().for_each(|v| *v *= self.alpha_scale[c - AY_RGB]);
            }
        }
        if read_alpha {
            let o = self.opaque(h, w, st)?;
            raw[AY_RGB * n..].iter_mut().zip(&o).for_each(|(v, o)| *v += o);
        }
        let ch = if alpha { 4 } else { 3 };
        let mut out = vec![1f32; n * CELL * CELL * ch];
        let halos = effort.halos();
        let (outer, inner) = tiles(size, h, w, halos, effort.cost(), budget);
        match effort {
            Effort::High => {
                self.net("decoder.teacher.rgb.", st)?;
                if read_alpha {
                    self.net("decoder.teacher.alpha.", st)?;
                }
            }
            Effort::Medium => drop(self.net("decoder.wit.", st)?),
            Effort::Low => drop(self.net("decoder.preview.", st)?),
        }
        let nets = &self.nets;
        // channels [a, b) of a region of the codes
        let codes = |ys: (usize, usize), xs: (usize, usize), (a, b): (usize, usize)| -> Result<Codes> {
            let (rh, rw, c) = (ys.1 - ys.0, xs.1 - xs.0, b - a);
            let mut bytes = Vec::with_capacity(rh * rw * c * 2);
            for y in ys.0..ys.1 {
                for x in xs.0..xs.1 {
                    (a..b).for_each(|c| bytes.extend_from_slice(&bf16::from_f32(raw[(c * h + y) * w + x]).to_le_bytes()));
                }
            }
            let buf = floats(rh * rw * c, st)?;
            buf.upload(0, &bytes, st)?;
            Ok(Codes { buf, h: rh, w: rw, c })
        };
        // the networks to run over a region: the full decoder has one for colour and one for opacity
        let passes: &[(bool, (usize, usize))] = match (full, read_alpha) {
            (true, true) => &[(false, (0, AY_RGB)), (true, (AY_RGB, AY))],
            (true, false) => &[(false, (0, AY_RGB))],
            _ => &[(false, (0, AY))],
        };
        let pass_codes = |is_alpha: bool, ys, xs, part| -> Result<Codes> {
            let z = codes(ys, xs, part)?;
            if !(full && is_alpha) {
                return Ok(z);
            }
            let buf = nets["decoder.teacher.alpha."].project("decoder.teacher.alpha.0", z.buf.ptr(), ALPHA, z.h * z.w, AY_RGB, ALPHA, st)?;
            Ok(Codes { buf, c: AY_RGB, ..z })
        };
        let (rows, columns) = (inner_spans(h, inner, halos.1), inner_spans(w, inner, halos.1));
        let per = (outer / inner).max(1);
        for rows in rows.chunks(per) {
            for columns in columns.chunks(per) {
                let hull = |s: &[Span]| (s[0].read.0, s[s.len() - 1].read.1);
                let (ys, xs) = (around(hull(rows), halos.0, h), around(hull(columns), halos.0, w));
                for (is_alpha, part) in passes {
                    let width = xs.1 - xs.0;
                    let (features, c) = match effort {
                        Effort::Low => (None, 0),
                        Effort::Medium => (Some(nets["decoder.wit."].trunk(&codes(ys, xs, *part)?, st)?), WIT[0]),
                        Effort::High => {
                            let (net, p) = if *is_alpha { ("decoder.teacher.alpha.", "decoder.teacher.alpha.1") } else { ("decoder.teacher.rgb.", "decoder.teacher.rgb") };
                            (Some(nets[net].low(p, &pass_codes(*is_alpha, ys, xs, *part)?, st)?), TOP)
                        }
                    };
                    for ty in rows {
                        for tx in columns {
                            tick()?;
                            let z = pass_codes(*is_alpha, ty.read, tx.read, *part)?;
                            let f = match &features {
                                Some(f) => Some(cut(f, width, c, ty.read.0 - ys.0, tx.read.0 - xs.0, z.h, z.w, st)?),
                                None => None,
                            };
                            let (y, stride) = match (effort, f) {
                                (Effort::High, Some(f)) if *is_alpha => (nets["decoder.teacher.alpha."].high("decoder.teacher.alpha.1", f, &z, st)?, RGB_PAD),
                                (Effort::High, Some(f)) => (nets["decoder.teacher.rgb."].high("decoder.teacher.rgb", f, &z, st)?, RGB_PAD),
                                (Effort::Medium, Some(f)) => (nets["decoder.wit."].head(f, &z, st)?, 4),
                                _ => (nets["decoder.preview."].preview(&z, st)?, 4),
                            };
                            let mut bytes = vec![0u8; z.h * z.w * CELL * CELL * stride * 2];
                            y.download(0, &mut bytes, st)?;
                            let line = w * CELL * ch;
                            let core = (tx.core.0 * CELL, tx.core.1 * CELL);
                            let rows = &mut out[ty.core.0 * CELL * line..ty.core.1 * CELL * line];
                            in_parallel(rows, line * ROWS, |at, part| {
                                for (i, row) in part.chunks_exact_mut(line).enumerate() {
                                    let from = ((ty.core.0 - ty.read.0) * CELL + at * ROWS + i) * z.w * CELL;
                                    for x in core.0..core.1 {
                                        let px = &bytes[(from + x - tx.read.0 * CELL) * stride * 2..][..stride * 2];
                                        let o = &mut row[x * ch..][..ch];
                                        if *is_alpha {
                                            o[3] = opacity((load16(px, 0) + load16(px, 1) + load16(px, 2)) / 3.0);
                                            continue;
                                        }
                                        (0..3).for_each(|c| o[c] = ((load16(px, c) + 1.0) * 0.5).clamp(0.0, 1.0));
                                        if alpha && !full {
                                            o[3] = opacity(load16(px, 3));
                                        }
                                    }
                                }
                            });
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Tiles a run goes through: `tick`'s calls.
    pub fn tile_count(h: usize, w: usize, effort: Option<Effort>, size: TileSize, budget: usize) -> usize {
        let (halos, cost) = effort.map_or((ENCODER_HALOS, ENCODER_COST), |e| (e.halos(), e.cost()));
        let (_, inner) = tiles(size, h, w, halos, cost, budget);
        cores(h, inner).len() * cores(w, inner).len()
    }

    /// VRAM for the activations of a run in the largest tiles.
    pub fn activation_bytes(h: usize, w: usize, effort: Option<Effort>) -> usize {
        let (halos, cost) = effort.map_or((ENCODER_HALOS, ENCODER_COST), |e| (e.halos(), e.cost()));
        let side = |n: usize| n.min(MAX_INNER + 2 * halos.1);
        (cost.0 * side(h) * side(w) * CELL * CELL).max(cost.1 * h.min(MAX_OUTER) * w.min(MAX_OUTER))
    }
}

/// `f` over pieces of `size` elements of `data`, with their index, on every core.
fn in_parallel<T: Send>(data: &mut [T], size: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let jobs = std::sync::Mutex::new(data.chunks_mut(size).enumerate());
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()) {
            scope.spawn(|| loop {
                let next = jobs.lock().unwrap().next();
                let Some((i, part)) = next else { break };
                f(i, part);
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_cover_a_side_and_read_alike() {
        for (n, step, halo) in [(5, 8, 7), (64, 64, 5), (135, 64, 7), (300, 40, 5)] {
            let spans = inner_spans(n, step, halo);
            let len = spans[0].read.1 - spans[0].read.0;
            let mut at = 0;
            for t in &spans {
                assert_eq!(t.core.0, at);
                at = t.core.1;
                assert_eq!(t.read.1 - t.read.0, len);
                assert!(t.read.1 <= n && t.core.1 - t.core.0 <= step);
                assert!(t.read.0 <= t.core.0.saturating_sub(halo) && t.read.1 >= (t.core.1 + halo).min(n));
            }
            assert_eq!(at, n);
        }
    }

    #[test]
    fn regions_start_on_a_window() {
        assert_eq!(around((64, 128), 21, 130), (40, 130));
        assert_eq!(around((0, 10), 16, 200), (0, 26));
    }

    #[test]
    fn opaque_canvas_keeps_borders_and_window_phase() {
        assert_eq!(canvas(72), 72);
        let n = 135;
        assert_eq!(canvas(n), 71);
        assert_eq!((canvas_cell(0, n), canvas_cell(31, n), canvas_cell(60, n), canvas_cell(134, n)), (0, 31, 32, 70));
    }

    #[test]
    fn grey_curve_inverts() {
        for i in 0..=100 {
            let a = i as f32 / 100.0;
            assert!((opacity(grey(a * 2.0 - 1.0)) - a).abs() < 1e-3, "{a}");
        }
    }

    #[test]
    fn tiles_shrink_with_the_budget() {
        let plan = |mb: usize| tiles(Some(0), 512, 512, Effort::High.halos(), Effort::High.cost(), mb << 20);
        assert!(plan(1000).1 < plan(4000).1);
        assert_eq!(tiles(None, 40, 90, (16, 7), (1, 1), 0), (90, 90));
        assert_eq!(tiles(Some(512), 512, 512, (16, 7), (1, 1), 1 << 30).1, 64);
    }
}
