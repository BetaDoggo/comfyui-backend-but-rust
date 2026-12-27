//! ComfyUI's `common_upscale` written out so the results match: torch's `interpolate` in f32, and Pillow's 8-bit
//! Lanczos. Images are interleaved, `[n, h, w, c]`. (`encode::resize` is the older, approximate one.)

use anyhow::{bail, ensure, Result};

/// `[n, h, w, c]`
pub type Shape = [usize; 4];

/// One axis of a separable resize: for each output index, (input index, weight) pairs.
type Taps = Vec<Vec<(usize, f32)>>;

/// torch's weights without `align_corners`, with the scale in f32 as on the CPU.
fn taps(input: usize, output: usize, method: &str) -> Taps {
    let scale = input as f32 / output as f32;
    let source = |i: usize| scale * (i as f32 + 0.5) - 0.5;
    (0..output)
        .map(|i| match method {
            "nearest-exact" => vec![((((i as f32 + 0.5) * scale).floor() as usize).min(input - 1), 1.0)],
            "bilinear" => {
                let real = source(i).max(0.0);
                let index = (real.floor() as usize).min(input - 1);
                let t = (real - index as f32).clamp(0.0, 1.0);
                vec![(index, 1.0 - t), ((index + 1).min(input - 1), t)]
            }
            "area" => {
                let (start, end) = (i * input / output, ((i + 1) * input).div_ceil(output));
                (start..end).map(|k| (k, 1.0 / (end - start) as f32)).collect()
            }
            _ => {
                let real = source(i);
                let t = real - real.floor();
                const A: f32 = -0.75;
                let near = |x: f32| ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
                let far = |x: f32| ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A;
                let weights = [far(t + 1.0), near(t), near(1.0 - t), far(2.0 - t)];
                (0..4).map(|j| ((real.floor() as i64 - 1 + j as i64).clamp(0, input as i64 - 1) as usize, weights[j])).collect()
            }
        })
        .collect()
}

/// `torch.nn.functional.interpolate` for `nearest-exact`, `bilinear`, `area` and `bicubic`.
fn interpolate(x: &[f32], [n, h, w, c]: Shape, ow: usize, oh: usize, method: &str) -> Vec<f32> {
    if (ow, oh) == (w, h) {
        return x.to_vec();
    }
    let (ty, tx) = (taps(h, oh, method), taps(w, ow, method));
    let mut out = vec![0f32; n * oh * ow * c];
    let mut mid = vec![0f32; h * ow * c];
    for b in 0..n {
        let img = &x[b * h * w * c..][..h * w * c];
        mid.iter_mut().for_each(|v| *v = 0.0);
        for (line, dst) in img.chunks_exact(w * c).zip(mid.chunks_exact_mut(ow * c)) {
            for (t, px) in tx.iter().zip(dst.chunks_exact_mut(c)) {
                for &(k, weight) in t {
                    px.iter_mut().zip(&line[k * c..]).for_each(|(o, v)| *o += weight * v);
                }
            }
        }
        for (t, dst) in ty.iter().zip(out[b * oh * ow * c..].chunks_exact_mut(ow * c)) {
            for &(k, weight) in t {
                dst.iter_mut().zip(&mid[k * ow * c..]).for_each(|(o, v)| *o += weight * v);
            }
        }
    }
    out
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
        let mut out = lanczos_passes(&premultiplied, [h, w, c], ow, oh);
        for p in out.chunks_exact_mut(4).filter(|p| p[3] != 0 && p[3] != 255) {
            for k in 0..3 {
                p[k] = (255 * p[k] as u32 / p[3] as u32).min(255) as u8;
            }
        }
        return out;
    }
    lanczos_passes(img, [h, w, c], ow, oh)
}

fn lanczos_passes(img: &[u8], [h, w, c]: [usize; 3], ow: usize, oh: usize) -> Vec<u8> {
    let clip = |v: i32| (v >> 22).clamp(0, 255) as u8;
    let mut mid = img.to_vec();
    if ow != w {
        let taps = lanczos_taps(w, ow);
        mid = Vec::with_capacity(h * ow * c);
        for line in img.chunks_exact(w * c) {
            for (first, weights) in &taps {
                for ch in 0..c {
                    mid.push(clip(weights.iter().enumerate().map(|(k, f)| line[(first + k) * c + ch] as i32 * f).sum::<i32>() + (1 << 21)));
                }
            }
        }
    }
    if oh == h {
        return mid;
    }
    let mut out = Vec::with_capacity(oh * ow * c);
    let mut row = vec![0i32; ow * c];
    for (first, weights) in lanczos_taps(h, oh) {
        row.iter_mut().for_each(|v| *v = 1 << 21);
        for (k, f) in weights.iter().enumerate() {
            row.iter_mut().zip(&mid[(first + k) * ow * c..]).for_each(|(o, v)| *o += *v as i32 * f);
        }
        out.extend(row.iter().map(|v| clip(*v)));
    }
    out
}

/// `np.clip(255 * x, 0, 255).astype(np.uint8)`
pub fn to_u8(x: &[f32]) -> Vec<u8> {
    x.iter().map(|v| (v * 255.0).clamp(0.0, 255.0) as u8).collect()
}

pub fn from_u8(x: &[u8]) -> Vec<f32> {
    x.iter().map(|v| *v as f32 / 255.0).collect()
}

/// `comfy.utils.common_upscale` to `ow x oh`, with `center` for its `crop = "center"`.
pub fn common_upscale(x: &[f32], s: Shape, ow: usize, oh: usize, method: &str, center: bool) -> Result<Vec<f32>> {
    let [n, h, w, c] = s;
    ensure!(ow > 0 && oh > 0 && h > 0 && w > 0, "can't resize {w}x{h} to {ow}x{oh}");
    let mut cropped = Vec::new();
    let (mut x, mut h, mut w) = (x, h, w);
    if center {
        let (old, new) = (w as f64 / h as f64, ow as f64 / oh as f64);
        let (mut cx, mut cy) = (0, 0);
        if old > new {
            cx = ((w as f64 - w as f64 * (new / old)) / 2.0).round_ties_even() as usize;
        } else if old < new {
            cy = ((h as f64 - h as f64 * (old / new)) / 2.0).round_ties_even() as usize;
        }
        if cx + cy > 0 {
            for img in x.chunks_exact(h * w * c) {
                for y in cy..h - cy {
                    cropped.extend_from_slice(&img[(y * w + cx) * c..((y + 1) * w - cx) * c]);
                }
            }
            (h, w) = (h - 2 * cy, w - 2 * cx);
            x = &cropped;
        }
    }
    Ok(match method {
        "nearest-exact" | "bilinear" | "area" | "bicubic" => interpolate(x, [n, h, w, c], ow, oh, method),
        "lanczos" => {
            ensure!(c != 2, "lanczos takes 1, 3 or 4 channels");
            x.chunks_exact(h * w * c).flat_map(|img| from_u8(&pil_lanczos(&to_u8(img), [h, w, c], ow, oh))).collect()
        }
        other => bail!("unknown upscale method '{other}'"),
    })
}
