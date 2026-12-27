//! `ImageColorSpace`, `ImageSDRToHDR` and `ColorTransfer`, with ComfyUI's formulas and constants
//! (`comfy_extras/nodes_images.py`, `comfy_extras/nodes_post_processing.py` and kornia's Lab).

#![allow(clippy::excessive_precision)]

use super::pixels::{wavelet_blur, Pixels};
use super::{input_err, NodeError};

type Rgb = [f32; 3];
type Matrix = [Rgb; 3];

const REC709_TO_REC2020: Matrix = [
    [0.6274038959346991, 0.3292830383778837, 0.0433130656874172],
    [0.0690972893582320, 0.9195403950754587, 0.0113623155663092],
    [0.0163914388751503, 0.0880133078772259, 0.8955952532476238],
];
const REC2020_TO_REC709: Matrix = [
    [1.6604910021084338, -0.5876411387885494, -0.0728498633198846],
    [-0.1245504745215905, 1.1328998971259600, -0.0083494226043695],
    [-0.0181507633549053, -0.1005788980080076, 1.1187296613629125],
];
const ACESCG_TO_REC2020: Matrix = [
    [1.0258247476660107, -0.0200531908382148, -0.0057715568277955],
    [-0.0022343695199762, 1.0045865018884792, -0.0023521323685036],
    [-0.0050133514680893, -0.0252900718107852, 1.0303034232788744],
];
const REC2020_TO_ACESCG: Matrix = [
    [0.9748949779244186, 0.0195991086370050, 0.0055059134385761],
    [0.0021795627977041, 0.9955354688932213, 0.0022849683090752],
    [0.0047972396837727, 0.0245320166345895, 0.9706707436816380],
];
const RGB_TO_XYZ: Matrix = [[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169], [0.019334, 0.119193, 0.950227]];
const XYZ_TO_RGB: Matrix = [
    [3.2404813432005266, -1.5371515162713185, -0.4985363261688878],
    [-0.9692549499965682, 1.8759900014898907, 0.0415559265582928],
    [0.0556466391351772, -0.2040413383665112, 1.0573110696453443],
];
const REC709_LUMA: Rgb = [0.2126390058715103, 0.7151686787677559, 0.0721923153607337];
const REC2020_LUMA: Rgb = [0.2627, 0.6780, 0.0593];
const SDR_WHITE: f32 = 203.0;
const HLG_PEAK: f32 = 1000.0;
const HLG: Rgb = [0.17883277, 0.28466892, 0.55991072928];
const PQ_M1: f32 = 2610.0 / 16384.0;
const PQ_M2: f32 = 2523.0 / 32.0;
const PQ_C: Rgb = [3424.0 / 4096.0, 2413.0 / 128.0, 2392.0 / 128.0];
const LOGC3: [f32; 6] = [5.555556, 0.052272, 0.247190, 0.385537, 5.367655, 0.092809];
const LOGC3_CUT: f32 = 0.010591;
const ACESCCT: [f32; 4] = [10.5402377416545, 0.0729055341958355, 17.52, 9.72];

fn mul(m: &Matrix, p: Rgb) -> Rgb {
    m.map(|r| p[0] * r[0] + p[1] * r[1] + p[2] * r[2])
}

fn luma(p: Rgb, w: Rgb) -> f32 {
    p[0] * w[0] + p[1] * w[1] + p[2] * w[2]
}

fn srgb_to_linear(t: f32) -> f32 {
    if t <= 0.04045 { t / 12.92 } else { ((t + 0.055) / 1.055).powf(2.4) }
}

fn linear_to_srgb(t: f32) -> f32 {
    if t <= 0.0031308 { t * 12.92 } else { 1.055 * t.powf(1.0 / 2.4) - 0.055 }
}

/// The first three channels of every pixel through `f`.
fn each(p: &mut Pixels, f: impl Fn(Rgb) -> Rgb) {
    let c = p.c;
    p.data.chunks_exact_mut(c).for_each(|px| {
        let v = f([px[0], px[1], px[2]]);
        px[..3].copy_from_slice(&v);
    });
}

/// Extended Reinhard, with one white point for the whole batch.
fn tone_map(p: &mut Pixels, w: Rgb) {
    let y = |px: Rgb| luma(px, w).max(0.0);
    let peak = p.data.chunks_exact(p.c).map(|px| y([px[0], px[1], px[2]])).fold(1.0, f32::max);
    if peak > 1.0001 {
        each(p, |px| px.map(|v| v * ((1.0 + y(px) / (peak * peak)) / (1.0 + y(px)))));
    }
}

fn compress_gamut(px: Rgb, w: Rgb) -> Rgb {
    let y = luma(px, w).clamp(0.0, 1.0);
    let (min, max) = (px[0].min(px[1]).min(px[2]), px[0].max(px[1]).max(px[2]));
    if min >= -1e-5 && max <= 1.00001 {
        return px.map(|v| v.clamp(0.0, 1.0));
    }
    let upper = (1.0 - y) / (max - y).max(f32::MIN_POSITIVE);
    let lower = y / (y - min).max(f32::MIN_POSITIVE);
    let saturation = upper.min(lower).clamp(0.0, 1.0);
    px.map(|v| (y + (v - y) * saturation).clamp(0.0, 1.0))
}

/// `ImageColorSpace`
pub fn convert(mut p: Pixels, source: &str, destination: &str) -> Result<Pixels, NodeError> {
    if source == destination {
        return Ok(p);
    }
    if p.c < 3 {
        return Err(input_err("the image needs three channels"));
    }
    let white = |m: &Matrix, px: Rgb| mul(m, px).map(|v| v * SDR_WHITE);
    let [a, b, c, d, e, f] = LOGC3;
    let [slope, offset, log_scale, log_offset] = ACESCCT;
    // to light in Rec.2020, in cd/m²
    match source {
        "sRGB" => each(&mut p, |px| white(&REC709_TO_REC2020, px.map(srgb_to_linear))),
        "linear" => each(&mut p, |px| white(&REC709_TO_REC2020, px)),
        "linear ACEScg" => each(&mut p, |px| white(&ACESCG_TO_REC2020, px)),
        "HDR LogC3" => each(&mut p, |px| {
            let linear = |v: f32| {
                let v = v.clamp(0.0, 1.0);
                let l = if v >= e * LOGC3_CUT + f { (10f32.powf((v - d) / c) - b) / a } else { (v - f) / e };
                l.max(0.0)
            };
            white(&REC709_TO_REC2020, px.map(linear))
        }),
        "HDR ACEScct" => each(&mut p, |px| {
            white(&ACESCG_TO_REC2020, px.map(|v| if v > 0.155251141552511 { (v * log_scale - log_offset).exp2() } else { (v - offset) / slope }))
        }),
        "HDR" => each(&mut p, |px| {
            let px = px.map(|t| if t <= 0.5 { t * t / 3.0 } else { (((t - HLG[2]) / HLG[0]).exp() + HLG[1]) / 12.0 });
            let y = luma(px, REC2020_LUMA).max(0.0);
            px.map(|v| v * (y.powf(0.2) * HLG_PEAK))
        }),
        "HDR PQ" => each(&mut p, |px| {
            px.map(|v| {
                let q = (v.max(0.0).ln() / PQ_M2).exp_m1();
                ((q + (1.0 - PQ_C[0])).max(0.0) / ((PQ_C[1] - PQ_C[2]) - PQ_C[2] * q)).powf(1.0 / PQ_M1) * 10000.0
            })
        }),
        other => return Err(input_err(format!("Unsupported source color space: {other}"))),
    }
    let to = |m: &Matrix, px: Rgb| mul(m, px.map(|v| v / SDR_WHITE));
    match destination {
        "linear" => each(&mut p, |px| to(&REC2020_TO_REC709, px)),
        "linear ACEScg" => each(&mut p, |px| to(&REC2020_TO_ACESCG, px)),
        "HDR LogC3" => each(&mut p, |px| {
            to(&REC2020_TO_REC709, px).map(|v| {
                let v = v.max(0.0);
                (if v >= LOGC3_CUT { c * (a * v + b).log10() + d } else { e * v + f }).clamp(0.0, 1.0)
            })
        }),
        "HDR ACEScct" => {
            each(&mut p, |px| to(&REC2020_TO_ACESCG, px).map(|v| if v > 0.0078125 { (v.log2() + log_offset) / log_scale } else { slope * v + offset }))
        }
        "sRGB" => {
            each(&mut p, |px| to(&REC2020_TO_REC709, px));
            tone_map(&mut p, REC709_LUMA);
            each(&mut p, |px| compress_gamut(px, REC709_LUMA).map(linear_to_srgb));
        }
        "HDR" => {
            each(&mut p, |px| px.map(|v| (v / HLG_PEAK).max(0.0)));
            if source == "HDR PQ" {
                tone_map(&mut p, REC2020_LUMA);
            }
            each(&mut p, |px| {
                let y = luma(px, REC2020_LUMA).max(f32::MIN_POSITIVE);
                let mut px = px.map(|v| v * y.powf((1.0 / 1.2 - 1.0) as f32));
                if source == "HDR PQ" {
                    px = compress_gamut(px, REC2020_LUMA);
                }
                px.map(|v| if v <= 1.0 / 12.0 { (3.0 * v.max(0.0)).sqrt() } else { HLG[0] * (12.0 * v - HLG[1]).ln() + HLG[2] })
            });
        }
        "HDR PQ" => each(&mut p, |px| {
            px.map(|v| {
                let q = (v.max(0.0) / 10000.0).powf(PQ_M1);
                let q = ((PQ_C[0] - 1.0) + (PQ_C[1] - PQ_C[2]) * q) / (1.0 + PQ_C[2] * q);
                (q.ln_1p() * PQ_M2).exp()
            })
        }),
        other => return Err(input_err(format!("Unsupported destination color space: {other}"))),
    }
    Ok(p)
}

/// `ImageSDRToHDR`'s `lottes`. A target of 0 keeps the calibrated rendering.
pub fn sdr_to_hdr(mut p: Pixels, target: f64) -> Pixels {
    const PARAMETERS: [f32; 22] = [
        -0.1517456472, -1.465687394, -0.2663205862, -1.11367178, -2.938027859, -2.948823929, -2.97376132, -2.978893757,
        -2.991618395, -2.956256151, -2.810376167, -2.666443586, -2.584222317, -2.532898188, -2.458465099, -2.309132099,
        -2.216364861, -2.167824268, -2.096168995, -2.062468767, -2.130614519, 0.5,
    ];
    if p.c < 3 {
        let data = p.data.chunks_exact(p.c).flat_map(|px| [px[0]; 3]).collect();
        p = Pixels::new(p.n, p.h, p.w, 3, data);
    }
    let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());
    let a = 0.7 + 0.6 * sigmoid(PARAMETERS[0]);
    let d = 0.5 + 2.0 * sigmoid(PARAMETERS[1]);
    let peak = 1.0 + 7.0 * sigmoid(PARAMETERS[2]);
    let c = 0.5 + 2.0 * sigmoid(PARAMETERS[3]);
    let mut knots = [0f32; 17];
    let mut sum = 0.0;
    for (k, v) in knots.iter_mut().zip(&PARAMETERS[4..21]) {
        sum += v.exp().ln_1p();
        *k = sum;
    }
    let blend = PARAMETERS[21];
    let whites = (target > 0.0).then(|| {
        let source = (blend * peak.log2().clamp(-1.0, 3.5) + (1.0 - blend) * knots[16]).exp2();
        1.0 / (target / SDR_WHITE as f64) as f32 - 1.0 / source
    });
    let peak_nits = target.max(HLG_PEAK as f64);
    let gamma = 1.2 + 0.42 * (peak_nits / 1000.0).log10();
    each(&mut p, |px| {
        let px = px.map(|v| srgb_to_linear(v.clamp(0.0, 1.0)));
        let y = luma(px, [0.2126, 0.7152, 0.0722]);
        let safe = y.max(1e-6);
        let expanded = safe.powf(a) / ((1.0 / peak - c) * safe.powf(a * d) + c).max(1e-5);
        let rational = (expanded / safe).max(1e-3).log2().clamp(-1.0, 3.5);
        let x = y.clamp(0.0, 1.0).sqrt() * 16.0;
        let k = (x as usize).min(15);
        let curve = knots[k] + (x - k as f32) * (knots[k + 1] - knots[k]);
        let gain = (blend * rational + (1.0 - blend) * curve).exp2();
        let mut hdr = mul(&REC709_TO_REC2020, px).map(|v| v * gain);
        if let Some(w) = whites {
            let by = (1.0 + w * luma(hdr, REC2020_LUMA)).max(1e-6);
            hdr = hdr.map(|v| v / by);
        }
        let display = hdr.map(|v| v.max(0.0) * (SDR_WHITE as f64 / peak_nits) as f32);
        let y = luma(display, REC2020_LUMA).max(1e-12).powf((1.0 / gamma - 1.0) as f32);
        display.map(|v| {
            let scene = (v * y).clamp(0.0, 1.0);
            if scene <= 1.0 / 12.0 { (3.0 * scene).sqrt() } else { HLG[0] * (12.0 * scene - HLG[1]).max(1e-12).ln() + HLG[2] }
        })
    });
    p
}

fn rgb_to_lab(px: Rgb) -> Rgb {
    let xyz = mul(&RGB_TO_XYZ, px.map(srgb_to_linear));
    let f = |v: f32| if v > 0.008856 { v.powf(1.0 / 3.0) } else { 7.787 * v + 4.0 / 29.0 };
    let (x, y, z) = (f(xyz[0] / 0.95047), f(xyz[1]), f(xyz[2] / 1.08883));
    [116.0 * y - 16.0, 500.0 * (x - y), 200.0 * (y - z)]
}

fn lab_to_rgb([l, a, b]: Rgb) -> Rgb {
    let fy = (l + 16.0) / 116.0;
    let f = |v: f32| if v > 0.2068966 { v * v * v } else { (v - 4.0 / 29.0) / 7.787 };
    let xyz = [f(a / 500.0 + fy) * 0.95047, f(fy), f((fy - b / 200.0).max(0.0)) * 1.08883];
    mul(&XYZ_TO_RGB, xyz).map(|v| linear_to_srgb(v).clamp(0.0, 1.0))
}

type M3 = [[f64; 3]; 3];

fn matmul(a: &M3, b: &M3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

fn transpose(a: &M3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| a[j][i]))
}

/// Eigenvalues, and eigenvectors as columns, of a symmetric matrix (Jacobi).
fn eigh(mut a: M3) -> ([f64; 3], M3) {
    let mut v: M3 = std::array::from_fn(|i| std::array::from_fn(|j| (i == j) as u8 as f64));
    for _ in 0..32 {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if a[p][q].abs() < 1e-300 {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let t = if theta >= 0.0 { 1.0 } else { -1.0 } / (theta.abs() + (theta * theta + 1.0).sqrt());
            let c = 1.0 / (t * t + 1.0).sqrt();
            let mut r: M3 = std::array::from_fn(|i| std::array::from_fn(|j| (i == j) as u8 as f64));
            (r[p][p], r[q][q], r[p][q], r[q][p]) = (c, c, t * c, -t * c);
            a = matmul(&transpose(&r), &matmul(&a, &r));
            v = matmul(&v, &r);
        }
    }
    ([a[0][0], a[1][1], a[2][2]], v)
}

/// The mean and covariance of Lab pixels.
#[derive(Clone, Copy)]
struct Stats {
    mean: [f64; 3],
    cov: M3,
}

fn stats(lab: &[Rgb]) -> Stats {
    let n = lab.len() as f64;
    let mean: [f64; 3] = std::array::from_fn(|c| lab.iter().map(|p| p[c] as f64).sum::<f64>() / n);
    let cov = std::array::from_fn(|i| std::array::from_fn(|j| lab.iter().map(|p| (p[i] as f64 - mean[i]) * (p[j] as f64 - mean[j])).sum::<f64>() / n));
    Stats { mean, cov }
}

/// `T` and the offset that take `source`'s statistics to `reference`'s.
fn affine(source: &Stats, reference: &Stats, mkl: bool) -> (M3, [f64; 3]) {
    const EPS: f64 = 1e-6;
    let t: M3 = if mkl {
        let (values, vectors) = eigh(source.cov);
        let root = values.map(|v| v.max(0.0).sqrt().max(EPS));
        let scaled: M3 = std::array::from_fn(|i| std::array::from_fn(|j| vectors[i][j] * root[j]));
        let inverse: M3 = std::array::from_fn(|i| std::array::from_fn(|j| vectors[i][j] / root[j]));
        let (values, vectors) = eigh(matmul(&transpose(&scaled), &matmul(&reference.cov, &scaled)));
        let half: M3 = std::array::from_fn(|i| std::array::from_fn(|j| vectors[i][j] * values[j].max(0.0).sqrt()));
        matmul(&matmul(&inverse, &matmul(&half, &transpose(&vectors))), &transpose(&inverse))
    } else {
        let std = |s: &Stats, c: usize| s.cov[c][c].sqrt().max(EPS);
        std::array::from_fn(|i| std::array::from_fn(|j| if i == j { std(reference, i) / std(source, i) } else { 0.0 }))
    };
    let offset = std::array::from_fn(|i| reference.mean[i] - (0..3).map(|k| t[i][k] * source.mean[k]).sum::<f64>());
    (t, offset)
}

/// Per channel, the share of values up to each of 256 levels.
fn cdf(frames: &[f32]) -> [Vec<f32>; 3] {
    std::array::from_fn(|c| {
        let mut counts = vec![0u64; 256];
        frames.iter().skip(c).step_by(3).for_each(|v| counts[(v * 255.0).clamp(0.0, 255.0) as usize] += 1);
        let total: u64 = counts.iter().sum();
        let mut sum = 0;
        counts
            .iter()
            .map(|n| {
                sum += n;
                sum as f32 / total as f32
            })
            .collect()
    })
}

fn lut(source: &[Vec<f32>; 3], reference: &[Vec<f32>; 3]) -> [Vec<f32>; 3] {
    std::array::from_fn(|c| source[c].iter().map(|v| reference[c].partition_point(|r| r < v).min(255) as f32 / 255.0).collect())
}

/// `ColorTransfer`
pub fn transfer(target: Pixels, reference: &Pixels, method: &str, mode: &str, index: usize, strength: f32) -> Result<Pixels, NodeError> {
    if strength == 0.0 {
        return Ok(target);
    }
    if target.c < 3 || reference.c < 3 {
        return Err(input_err("the images need three channels"));
    }
    let (source, reference) = (target.first(3), reference.first(3));
    let mix = |a: f32, b: f32| if strength == 1.0 { b } else { a + strength * (b - a) };
    let chosen = index.min(source.n - 1);
    let of = |i: usize| i.min(reference.n - 1);
    let mut result = Vec::with_capacity(source.data.len());
    match method {
        "wavelet" => {
            for i in 0..source.n {
                let (content, mut style) = (source.one(i), reference.one(of(i)));
                if (style.h, style.w) != (content.h, content.w) {
                    style = style.upscale(content.w, content.h, "bilinear", false)?;
                }
                let low = |p: &Pixels| (0..5).fold(p.clone(), |p, level| wavelet_blur(&p, 1 << level));
                let (content_low, style_low) = (low(&content), low(&style));
                let matched = content.data.iter().zip(&content_low.data).zip(&style_low.data).map(|((v, l), s)| (v - l + s).clamp(-1.0, 1.0));
                result.extend(content.data.iter().zip(matched).map(|(v, m)| mix(*v, m).clamp(0.0, 1.0)));
            }
        }
        "histogram" => {
            let shared = match mode {
                "per_frame" => None,
                "target_frame" => Some(lut(&cdf(source.frame(chosen)), &cdf(&reference.data))),
                _ => Some(lut(&cdf(&source.data), &cdf(&reference.data))),
            };
            for i in 0..source.n {
                let own;
                let table = match &shared {
                    Some(t) => t,
                    None => {
                        own = lut(&cdf(source.frame(i)), &cdf(reference.frame(of(i))));
                        &own
                    }
                };
                result.extend(source.frame(i).iter().enumerate().map(|(k, v)| mix(*v, table[k % 3][(v * 255.0).clamp(0.0, 255.0) as usize]).clamp(0.0, 1.0)));
            }
        }
        _ => {
            let mkl = method == "mkl_lab";
            let lab = |frames: &[f32]| -> Vec<Rgb> { frames.chunks_exact(3).map(|p| rgb_to_lab([p[0], p[1], p[2]])).collect() };
            let pooled = (reference.n == 1 || mode != "per_frame").then(|| stats(&lab(&reference.data)));
            let shared = match (mode, &pooled) {
                ("target_frame", Some(r)) => Some(affine(&stats(&lab(source.frame(chosen))), r, mkl)),
                ("uniform", Some(r)) => Some(affine(&stats(&lab(&source.data)), r, mkl)),
                _ => None,
            };
            for i in 0..source.n {
                let pixels = lab(source.frame(i));
                let (t, offset) = shared.unwrap_or_else(|| {
                    let r = pooled.unwrap_or_else(|| stats(&lab(reference.frame(of(i)))));
                    affine(&stats(&pixels), &r, mkl)
                });
                for px in pixels {
                    let moved: Rgb = std::array::from_fn(|c| ((0..3).map(|k| t[c][k] * px[k] as f64).sum::<f64>() + offset[c]) as f32);
                    result.extend(lab_to_rgb(std::array::from_fn(|c| mix(px[c], moved[c]))));
                }
            }
        }
    }
    let mut out = target;
    let c = out.c;
    out.data.chunks_exact_mut(c).zip(result.chunks_exact(3)).for_each(|(o, r)| o[..3].copy_from_slice(r));
    Ok(out)
}
