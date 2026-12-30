//! TAEF2, the tiny autoencoder of Flux.2's latents (TAESD's design) that DreamLite2 works in: 3x3 convolutions and ReLUs,
//! with a pooled branch in the blocks next to the latent. Channel last and f32, but for
//! what `--fp16-shortcuts` multiplies in fp16.

use crate::cuda::{DevBuf, Stream};
use crate::dreamlite2::{gemm, group_norm, nk, rows, Entry, Keep, Table, LAT, SCALE};
use crate::ffi::{null, s, P, PM};
use crate::st::{f32_bytes, SafeTensors};
use anyhow::{bail, Result};
use std::path::Path;

/// DreamLite2's latents are the autoencoder's times this.
const LATENT_SCALE: f32 = 1.137;
const C: usize = 64;
const POOL: usize = 256;
/// Neighbourhoods a convolution gathers at a time, at most.
const GATHER: usize = 96 << 20;

extern "C" {
    fn gpu_dl2_im2col3(inp: P, h: i32, w: i32, c: i32, stride: i32, y0: i32, rows: i32, out: PM, s: PM) -> i32;
    fn gpu_dl2_conv3_f16(x: P, w: P, b: P, out: PM, h: i32, w_: i32, c: i32, cout: i32, s: PM) -> i32;
    fn gpu_dl2_upsample2(inp: P, out: PM, h: i32, w: i32, c: i32, s: PM) -> i32;
    fn gpu_dl2_act(x: PM, y: P, n: i64, mode: i32, s: PM) -> i32;
    fn gpu_dl2_latent_layout(inp: P, out: PM, p: i64, c: i32, scale: f32, to_last: i32, s: PM) -> i32;
    fn gpu_dl2_rgb8(x: P, out: PM, n: i64, s: PM) -> i32;
}

#[derive(Clone, Copy)]
enum Act {
    Relu = 0,
    Clamp = 1,
    /// Of the sum with another buffer.
    AddRelu = 2,
}

pub struct Vae {
    w: Table,
}

/// The layers with weights of each half: (index, block?, pooled?, in, out, bias).
type Layer = (usize, bool, bool, usize, usize, bool);

fn layers(encoder: bool) -> Vec<Layer> {
    let conv = |i, cin, cout, bias| (i, false, false, cin, cout, bias);
    let block = |i, pool| (i, true, pool, C, C, true);
    if encoder {
        let mut l = vec![conv(0, 3, C, true), block(1, false)];
        for i in [2, 6, 10] {
            l.push(conv(i, C, C, false));
            l.extend((i + 1..i + 4).map(|j| block(j, i == 10)));
        }
        l.push(conv(14, C, LAT, true));
        l
    } else {
        let mut l = vec![conv(0, LAT, C, true)];
        for i in [2, 7, 12] {
            l.extend((i..i + 3).map(|j| block(j, i == 2)));
            l.push(conv(i + 4, C, C, false));
        }
        l.extend([block(17, false), conv(18, C, 3, true)]);
        l
    }
}

/// Whether a convolution can go to the engine's fp16 one, which takes channels by eight; the rest are matrix products.
fn direct(cin: usize, cout: usize, stride: usize) -> bool {
    cin % 8 == 0 && cout % 8 == 0 && stride == 1
}

fn entries() -> Vec<Entry> {
    let mut e: Vec<Entry> = Vec::new();
    for (half, encoder) in [("encoder", true), ("decoder", false)] {
        for (i, block, pool, cin, cout, bias) in layers(encoder) {
            let name = format!("{half}.layers.{i}");
            // the encoder's convolutions without a bias halve the picture
            let stride = if encoder && !bias { 2 } else { 1 };
            let mut add = |t: String, n: usize, keep: Keep| e.push((t.clone(), vec![t], n, keep));
            let convs: Vec<String> = if block { [0, 2, 4].iter().map(|j| format!("{name}.conv.{j}")).collect() } else { vec![name.clone()] };
            for c in convs {
                add(format!("{c}.weight"), cout * cin * 9, if direct(cin, cout, stride) { Keep::Conv(9) } else { Keep::TapsMatrix(9) });
                if bias {
                    add(format!("{c}.bias"), cout, Keep::F32);
                }
            }
            if pool {
                add(format!("{name}.pool.0.weight"), POOL * C, Keep::Matrix(C));
                add(format!("{name}.pool.1.weight"), POOL, Keep::F32);
                add(format!("{name}.pool.1.bias"), POOL, Keep::F32);
                add(format!("{name}.pool.3.weight"), C * POOL, Keep::Matrix(POOL));
            }
        }
    }
    e
}

/// VRAM a decode or encode of a `w` x `h` picture takes, about.
pub fn work_bytes(w: usize, h: usize) -> usize {
    3 * w * h * C * 4 + GATHER + (64 << 20)
}

impl Vae {
    pub fn load(path: &Path, s0: &Stream) -> Result<Self> {
        let st = SafeTensors::open(path)?;
        if !st.info("decoder.layers.0.weight").is_ok_and(|i| i.shape == [C, LAT, 3, 3]) || !st.has("encoder.layers.14.weight") {
            bail!("{} isn't TAEF2, DreamLite2's autoencoder", path.display());
        }
        Ok(Vae { w: Table::load(&st, &entries(), s0)? })
    }

    pub fn park(&mut self, st: &Stream) -> Result<()> {
        self.w.park(st)
    }

    pub fn restore(&mut self, st: &Stream) -> Result<()> {
        self.w.restore(st)
    }

    #[allow(clippy::too_many_arguments)]
    fn conv(&self, name: &str, x: &DevBuf, h: usize, w: usize, cin: usize, cout: usize, stride: usize, bias: bool, st: &Stream) -> Result<DevBuf> {
        let (oh, ow) = (h / stride, w / stride);
        let out = rows(oh * ow, cout, st)?;
        let b = if bias { self.w.p(&format!("{name}.bias")) as P } else { null() };
        if self.w.f16 && direct(cin, cout, stride) {
            nk!(gpu_dl2_conv3_f16(x.ptr(), self.w.p(&format!("{name}.weight")), b, out.ptr(), h as i32, w as i32, cin as i32, cout as i32, s(st)))?;
            return Ok(out);
        }
        let each = (GATHER / (ow * 9 * cin * 4)).clamp(1, oh);
        let tmp = rows(each * ow, 9 * cin, st)?;
        for y in (0..oh).step_by(each) {
            let n = each.min(oh - y);
            nk!(gpu_dl2_im2col3(x.ptr(), h as i32, w as i32, cin as i32, stride as i32, y as i32, n as i32, tmp.ptr(), s(st)))?;
            gemm(tmp.ptr(), 9 * cin, self.w.mat(&format!("{name}.weight")), 9 * cin, b, out.at(y * ow * cout * 4), n * ow, cout, 9 * cin, 0.0, st)?;
        }
        Ok(out)
    }

    fn act(&self, x: &DevBuf, y: Option<&DevBuf>, n: usize, act: Act, st: &Stream) -> Result<()> {
        nk!(gpu_dl2_act(x.ptr(), y.map_or(null(), |y| y.ptr() as P), n as i64, act as i32, s(st)))
    }

    fn block(&self, name: &str, x: DevBuf, h: usize, w: usize, pool: bool, st: &Stream) -> Result<DevBuf> {
        let n = h * w;
        if pool {
            let p = |what: &str| self.w.p(&format!("{name}.pool.{what}"));
            let y = rows(n, POOL, st)?;
            gemm(x.ptr(), C, self.w.mat(&format!("{name}.pool.0.weight")), C, null(), y.ptr(), n, POOL, C, 0.0, st)?;
            group_norm(y.ptr(), n, POOL, 4, p("1.weight"), p("1.bias"), st)?;
            self.act(&y, None, n * POOL, Act::Relu, st)?;
            gemm(y.ptr(), POOL, self.w.mat(&format!("{name}.pool.3.weight")), POOL, null(), x.ptr(), n, C, POOL, 1.0, st)?;
        }
        let mut y = self.conv(&format!("{name}.conv.0"), &x, h, w, C, C, 1, true, st)?;
        for i in [2, 4] {
            self.act(&y, None, n * C, Act::Relu, st)?;
            y = self.conv(&format!("{name}.conv.{i}"), &y, h, w, C, C, 1, true, st)?;
        }
        self.act(&y, Some(&x), n * C, Act::AddRelu, st)?;
        Ok(y)
    }

    /// A picture, RGB8 [h][w][3] with sides multiples of 8, to DreamLite2's latent, f32 [h / 8, w / 8, LAT].
    pub fn encode(&self, rgb: &[u8], w: usize, h: usize, st: &Stream) -> Result<DevBuf> {
        let mut x = rows(h * w, 3, st)?;
        x.upload(0, &f32_bytes(&rgb.iter().map(|&v| v as f32 / 255.0).collect::<Vec<_>>()), st)?;
        let (mut h, mut w) = (h, w);
        for (i, block, pool, cin, cout, bias) in layers(true) {
            let name = format!("encoder.layers.{i}");
            if block {
                x = self.block(&name, x, h, w, pool, st)?;
                continue;
            }
            // the convolutions without a bias halve the picture
            let stride = if bias { 1 } else { 2 };
            x = self.conv(&name, &x, h, w, cin, cout, stride, bias, st)?;
            (h, w) = (h / stride, w / stride);
        }
        let (from, by, n) = ([x.ptr() as P], [LATENT_SCALE], (h * w * LAT) as i64);
        crate::ffi::k!(gpu_lincomb(x.ptr(), n, 1, from.as_ptr(), by.as_ptr(), s(st)))?;
        Ok(x)
    }

    /// DreamLite2's latent [h, w, LAT] to a picture, RGB8 [8 h][8 w][3].
    pub fn decode(&self, latent: &DevBuf, w: usize, h: usize, st: &Stream) -> Result<Vec<u8>> {
        let mut x = rows(h * w, LAT, st)?;
        let (from, by, n) = ([latent.ptr() as P], [1.0 / LATENT_SCALE], h * w * LAT);
        crate::ffi::k!(gpu_lincomb(x.ptr(), n as i64, 1, from.as_ptr(), by.as_ptr(), s(st)))?;
        self.act(&x, None, n, Act::Clamp, st)?;
        let (mut h, mut w) = (h, w);
        for (i, block, pool, cin, cout, bias) in layers(false) {
            let name = format!("decoder.layers.{i}");
            if block {
                x = self.block(&name, x, h, w, pool, st)?;
                continue;
            }
            if !bias {
                // each follows a doubling of the picture
                let up = rows(4 * h * w, C, st)?;
                nk!(gpu_dl2_upsample2(x.ptr(), up.ptr(), h as i32, w as i32, C as i32, s(st)))?;
                (x, h, w) = (up, 2 * h, 2 * w);
            }
            x = self.conv(&name, &x, h, w, cin, cout, 1, bias, st)?;
            if i == 0 {
                self.act(&x, None, h * w * C, Act::Relu, st)?;
            }
        }
        let n = h * w * 3;
        let out = DevBuf::alloc_async(n, st)?;
        nk!(gpu_dl2_rgb8(x.ptr(), out.ptr(), n as i64, s(st)))?;
        let mut rgb = vec![0u8; n];
        out.download(0, &mut rgb, st)?;
        st.sync()?;
        Ok(rgb)
    }
}

/// A latent's layout, [LAT][h][w] as noise and dumps have it and [h][w][LAT] as the model runs it.
pub fn latent_layout(from: PM, to: PM, positions: usize, to_last: bool, st: &Stream) -> Result<()> {
    nk!(gpu_dl2_latent_layout(from, to, positions as i64, LAT as i32, 1.0, to_last as i32, s(st)))
}

const _: () = assert!(SCALE == 8);
