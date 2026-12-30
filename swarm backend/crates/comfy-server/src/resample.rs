//! ComfyUI's `common_upscale` written out so the results match: torch's `interpolate` in f32, and Pillow's 8-bit
//! Lanczos. Images are interleaved, `[n, h, w, c]`.

use anyhow::{ensure, Result};

/// `[n, h, w, c]`
pub type Shape = [usize; 4];

#[path = "../../../../src/resize_taps.rs"]
mod resize_taps;

struct Filter {
    x: resize_taps::Taps,
    y: resize_taps::Taps,
}

impl Filter {
    fn new(w: usize, h: usize, width: usize, height: usize, method: &str) -> Self {
        Self {
            x: resize_taps::taps(w, width, method),
            y: resize_taps::taps(h, height, method),
        }
    }

    /// Reuse the same weights for all channels and frames. Each vertical
    /// contribution is a weighted horizontal row, just as for host latents.
    fn append(&self, src: &[f32], stride: usize, channels: usize, out: &mut Vec<f32>) {
        for ys in &self.y {
            let start = out.len();
            out.resize(start + self.x.len() * channels, 0.0);
            for &(y, wy) in ys {
                let line = &src[y * stride..];
                for (pixel, xs) in out[start..].chunks_exact_mut(channels).zip(&self.x) {
                    for (c, v) in pixel.iter_mut().enumerate() {
                        *v += wy * xs.iter().map(|&(x, wx)| wx * line[x * channels + c]).sum::<f32>();
                    }
                }
            }
        }
    }
}

/// Pillow's `precompute_coeffs` and `normalize_coeffs_8bpc` for Lanczos: per output index, the first input index and
/// the fixed-point weights.
fn lanczos_taps(input: usize, output: usize) -> Vec<(usize, Vec<i32>)> {
    let sinc = |x: f64| if x == 0.0 { 1.0 } else { (x * std::f64::consts::PI).sin() / (x * std::f64::consts::PI) };
    let filter = |x: f64| if (-3.0..3.0).contains(&x) { sinc(x) * sinc(x / 3.0) } else { 0.0 };
    let scale = input as f64 / output as f64;
    let filterscale = scale.max(1.0);
    let support = 3.0 * filterscale;
    let inverse = 1.0 / filterscale;
    (0..output)
        .map(|i| {
            let center = (i as f64 + 0.5) * scale;
            let first = ((center - support + 0.5) as i64).max(0) as usize;
            let last = ((center + support + 0.5) as i64).min(input as i64) as usize;
            let weights: Vec<f64> = (first..last).map(|x| filter((x as f64 - center + 0.5) * inverse)).collect();
            let sum: f64 = weights.iter().sum();
            let fixed = weights
                .iter()
                .map(|w| {
                    let w = if sum != 0.0 { w / sum } else { *w } * (1 << 22) as f64;
                    (if w < 0.0 { w - 0.5 } else { w + 0.5 }) as i32
                })
                .collect();
            (first, fixed)
        })
        .collect()
}

/// Pillow's `Image.resize(size, LANCZOS)` of one 8-bit image. RGBA is resized with its colours multiplied by alpha.
pub fn pil_lanczos(img: &[u8], [h, w, c]: [usize; 3], ow: usize, oh: usize) -> Vec<u8> {
    Lanczos::new(w, h, ow, oh).resize(img, [h, w, c], ow, oh)
}

type Coefficients = Vec<(usize, Vec<i32>)>;

struct Lanczos {
    x: Coefficients,
    y: Coefficients,
}

impl Lanczos {
    fn new(w: usize, h: usize, ow: usize, oh: usize) -> Self {
        let axis = |src, dst| if src == dst { Vec::new() } else { lanczos_taps(src, dst) };
        Self { x: axis(w, ow), y: axis(h, oh) }
    }

    fn resize(&self, img: &[u8], [h, w, c]: [usize; 3], ow: usize, oh: usize) -> Vec<u8> {
        if (ow, oh) == (w, h) {
            return img.to_vec();
        }
        if c == 4 {
            let premultiplied: Vec<u8> = img
                .chunks_exact(4)
                .flat_map(|p| {
                    let mul = |v: u8| {
                        let t = v as u32 * p[3] as u32 + 128;
                        (((t >> 8) + t) >> 8) as u8
                    };
                    [mul(p[0]), mul(p[1]), mul(p[2]), p[3]]
                })
                .collect();
            let mut out = self.passes(&premultiplied, [h, w, c], ow, oh);
            for p in out.chunks_exact_mut(4).filter(|p| p[3] != 0 && p[3] != 255) {
                for k in 0..3 {
                    p[k] = (255 * p[k] as u32 / p[3] as u32).min(255) as u8;
                }
            }
            return out;
        }
        self.passes(img, [h, w, c], ow, oh)
    }

    fn passes(&self, img: &[u8], [h, w, c]: [usize; 3], ow: usize, oh: usize) -> Vec<u8> {
        let clip = |v: i32| (v >> 22).clamp(0, 255) as u8;
        let horizontal;
        let mid = if ow == w {
            img
        } else {
            let mut mid = Vec::with_capacity(h * ow * c);
            for line in img.chunks_exact(w * c) {
                for (first, weights) in &self.x {
                    for ch in 0..c {
                        mid.push(clip(weights.iter().enumerate().map(|(k, f)| line[(first + k) * c + ch] as i32 * f).sum::<i32>() + (1 << 21)));
                    }
                }
            }
            if oh == h {
                return mid;
            }
            horizontal = mid;
            &horizontal[..]
        };
        let mut out = Vec::with_capacity(oh * ow * c);
        let mut row = vec![0i32; ow * c];
        for (first, weights) in &self.y {
            row.iter_mut().for_each(|v| *v = 1 << 21);
            for (k, f) in weights.iter().enumerate() {
                row.iter_mut().zip(&mid[(first + k) * ow * c..]).for_each(|(o, v)| *o += *v as i32 * f);
            }
            out.extend(row.iter().map(|v| clip(*v)));
        }
        out
    }
}

/// `np.clip(255 * x, 0, 255).astype(np.uint8)`
pub fn to_u8(x: &[f32]) -> Vec<u8> {
    x.iter().map(|v| (v * 255.0).clamp(0.0, 255.0) as u8).collect()
}

pub fn from_u8(x: &[u8]) -> Vec<f32> {
    x.iter().map(|v| *v as f32 / 255.0).collect()
}

enum Interpolation {
    Float(Filter),
    Lanczos(Lanczos),
}

/// A single crop and interpolation plan shared by all the frames of a batch.
pub(crate) struct ResizePlan {
    input_len: usize,
    stride: usize,
    channels: usize,
    offset: usize,
    cropped: [usize; 3],
    output: [usize; 2],
    filter: Interpolation,
}

fn checked_len(shape: Shape) -> Result<usize> {
    shape.into_iter().try_fold(1usize, usize::checked_mul)
        .filter(|&n| n <= isize::MAX as usize / size_of::<f32>())
        .ok_or_else(|| anyhow::anyhow!("resize shape too large: {shape:?}"))
}

impl ResizePlan {
    pub(crate) fn validate_method(method: &str, channels: usize) -> Result<()> {
        match method {
            "nearest-exact" | "bilinear" | "area" | "bicubic" => (),
            "lanczos" => ensure!(matches!(channels, 1 | 3 | 4), "lanczos takes 1, 3 or 4 channels"),
            other => return Err(swarm_engine_api::EngineError::Unsupported(format!("image resize method {other}")).into()),
        }
        Ok(())
    }

    pub(crate) fn new([h, w, c]: [usize; 3], ow: usize, oh: usize, method: &str, center: bool) -> Result<Self> {
        ensure!(ow > 0 && oh > 0 && h > 0 && w > 0 && c > 0, "can't resize {w}x{h} to {ow}x{oh}");
        let input_len = checked_len([1, h, w, c])?;
        checked_len([1, oh, ow, c])?;
        let (mut cx, mut cy) = (0, 0);
        if center {
            let (old, new) = (w as f64 / h as f64, ow as f64 / oh as f64);
            if old > new {
                cx = ((w as f64 - w as f64 * (new / old)) / 2.0).round_ties_even() as usize;
            } else if old < new {
                cy = ((h as f64 - h as f64 * (old / new)) / 2.0).round_ties_even() as usize;
            }
            // Very narrow crops can round away the last two pixels.
            cx = cx.min((w - 1) / 2);
            cy = cy.min((h - 1) / 2);
        }
        let (cw, ch) = (w - 2 * cx, h - 2 * cy);
        Self::validate_method(method, c)?;
        let filter = if method == "lanczos" {
            checked_len([1, ch, ow, c])?;
            Interpolation::Lanczos(Lanczos::new(cw, ch, ow, oh))
        } else {
            Interpolation::Float(Filter::new(cw, ch, ow, oh, method))
        };
        Ok(Self { input_len, stride: w * c, channels: c, offset: (cy * w + cx) * c, cropped: [ch, cw, c], output: [ow, oh], filter })
    }

    pub(crate) fn append(&self, frame: &[f32], out: &mut Vec<f32>) -> Result<()> {
        ensure!(frame.len() == self.input_len, "bad image frame length");
        let src = &frame[self.offset..];
        let filter = match &self.filter {
            Interpolation::Float(filter) => {
                filter.append(src, self.stride, self.channels, out);
                return Ok(());
            }
            Interpolation::Lanczos(filter) => filter,
        };
        let [h, w, c] = self.cropped;
        let [ow, oh] = self.output;
        let mut bytes = Vec::with_capacity(h * w * c);
        for row in src.chunks(self.stride).take(h) {
            bytes.extend(row[..w * c].iter().map(|v| (v * 255.0).clamp(0.0, 255.0) as u8));
        }
        out.extend(filter.resize(&bytes, self.cropped, ow, oh).into_iter().map(|v| v as f32 / 255.0));
        Ok(())
    }
}

/// ComfyUI common_upscale for interleaved images and masks.
pub fn common_upscale(x: &[f32], s: Shape, ow: usize, oh: usize, method: &str, center: bool) -> Result<Vec<f32>> {
    let [n, h, w, c] = s;
    ensure!(x.len() == checked_len(s)?, "image data does not match {s:?}");
    if n == 0 {
        ensure!(ow > 0 && oh > 0 && h > 0 && w > 0 && c > 0, "invalid empty batch dimensions");
        ResizePlan::validate_method(method, c)?;
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    out.try_reserve_exact(checked_len([n, oh, ow, c])?)?;
    let plan = ResizePlan::new([h, w, c], ow, oh, method, center)?;
    for frame in x.chunks_exact(plan.input_len) {
        plan.append(frame, &mut out)?;
    }
    Ok(out)
}
