//! ComfyUI's image and mask nodes that are plain maths on the CPU. Each follows ComfyUI's code, in f32, and
//! `tests/simple_nodes.rs` compares the results.

use std::sync::Arc;

use serde_json::{json, Value as Json};
use swarm_engine_api::{ImageBatch, Mask};

use super::stock::{add, read_annotated};
use super::{input_err, NodeError, NodeInputs, NodeOutput, NodeRegistry, NodeResult};
use crate::encode;
use crate::env::{FrameLimit, ServerEnv};
use crate::resample::{common_upscale, from_u8, pil_lanczos, to_u8};
use crate::value::Value;

/// An image batch in f32, `[n, h, w, c]`. A mask is one with a single channel.
#[derive(Clone)]
pub(super) struct Pixels {
    pub n: usize,
    pub h: usize,
    pub w: usize,
    pub c: usize,
    pub data: Vec<f32>,
}

impl Pixels {
    pub fn new(n: usize, h: usize, w: usize, c: usize, data: Vec<f32>) -> Self {
        debug_assert_eq!(data.len(), n * h * w * c);
        Self { n, h, w, c, data }
    }

    pub fn full(n: usize, h: usize, w: usize, px: &[f32]) -> Self {
        Self::new(n, h, w, px.len(), px.repeat(n * h * w))
    }

    pub fn of(b: &ImageBatch) -> Self {
        let mut data = Vec::with_capacity(b.data.len());
        (0..b.count).for_each(|i| data.extend_from_slice(&b.frame_f32(i)));
        Self::new(b.count as usize, b.height as usize, b.width as usize, b.channels as usize, data)
    }

    pub fn of_mask(m: &Mask) -> Self {
        Self::new(m.count as usize, m.height as usize, m.width as usize, 1, m.data.to_vec())
    }

    pub fn batch(self) -> ImageBatch {
        ImageBatch::from_f32(self.n as u32, self.h as u32, self.w as u32, self.c as u32, self.data)
    }

    pub fn image(self) -> Value {
        Value::Image(self.batch())
    }

    pub fn mask(self) -> Value {
        debug_assert_eq!(self.c, 1);
        Value::Mask(Mask { count: self.n as u32, height: self.h as u32, width: self.w as u32, data: Arc::new(self.data) })
    }

    pub fn frame(&self, i: usize) -> &[f32] {
        let len = self.h * self.w * self.c;
        &self.data[i * len..(i + 1) * len]
    }

    /// Frame `i` as a batch of its own.
    pub fn one(&self, i: usize) -> Self {
        Self::new(1, self.h, self.w, self.c, self.frame(i).to_vec())
    }

    /// The colours through `f`, alpha as it was.
    fn colours(mut self, f: impl Fn(f32) -> f32) -> Self {
        let colour = self.c.min(3);
        self.data.chunks_exact_mut(self.c).for_each(|p| p[..colour].iter_mut().for_each(|v| *v = f(*v)));
        self
    }

    /// The first channels of each pixel, up to `c`.
    pub fn first(&self, c: usize) -> Self {
        if self.c <= c {
            return self.clone();
        }
        Self::new(self.n, self.h, self.w, c, self.data.chunks_exact(self.c).flat_map(|p| &p[..c]).copied().collect())
    }

    /// More channels, filled with 1.
    fn padded_channels(&self, c: usize) -> Self {
        if self.c >= c {
            return self.clone();
        }
        let more = vec![1.0; c - self.c];
        Self::new(self.n, self.h, self.w, c, self.data.chunks_exact(self.c).flat_map(|p| p.iter().chain(&more)).copied().collect())
    }

    /// Built pixel by pixel from the source's `(y, x)`, or `None` for `fill`.
    fn gather(&self, h: usize, w: usize, fill: &[f32], at: impl Fn(usize, usize) -> Option<(usize, usize)>) -> Self {
        let mut data = Vec::with_capacity(self.n * h * w * self.c);
        for i in 0..self.n {
            let f = self.frame(i);
            for y in 0..h {
                for x in 0..w {
                    match at(y, x) {
                        Some((sy, sx)) => data.extend_from_slice(&f[(sy * self.w + sx) * self.c..][..self.c]),
                        None => data.extend_from_slice(&fill[..self.c]),
                    }
                }
            }
        }
        Self::new(self.n, h, w, self.c, data)
    }

    /// `image[:, y:y+h, x:x+w]`, cut at the edges as Python does.
    pub fn crop(&self, y: usize, x: usize, h: usize, w: usize) -> Result<Self, NodeError> {
        let (h, w) = (h.min(self.h.saturating_sub(y)), w.min(self.w.saturating_sub(x)));
        if h == 0 || w == 0 {
            return Err(input_err("the crop leaves nothing of the image"));
        }
        Ok(self.gather(h, w, &[], |r, c| Some((r + y, c + x))))
    }

    /// Room around the image, filled with `fill`.
    pub fn pad(&self, [left, top, right, bottom]: [usize; 4], fill: &[f32]) -> Self {
        let inside = |v: usize, before: usize, size: usize| v.checked_sub(before).filter(|v| *v < size);
        self.gather(self.h + top + bottom, self.w + left + right, fill, |y, x| Some((inside(y, top, self.h)?, inside(x, left, self.w)?)))
    }

    pub fn upscale(&self, w: usize, h: usize, method: &str, center: bool) -> Result<Self, NodeError> {
        Ok(Self::new(self.n, h, w, self.c, common_upscale(&self.data, [self.n, self.h, self.w, self.c], w, h, method, center)?))
    }

    /// `tensor_to_pil(image).resize((w, h), LANCZOS)`
    pub fn pil_resize(&self, w: usize, h: usize) -> Result<Self, NodeError> {
        if w == 0 || h == 0 {
            return Err(input_err(format!("can't resize {}x{} to {w}x{h}", self.w, self.h)));
        }
        self.upscale(w, h, "lanczos", false)
    }

    fn check_size(&self, limit: FrameLimit, w: usize, h: usize) -> Result<(), NodeError> {
        limit.elements::<f32>([self.n, h, w, self.c]).map_err(input_err)?;
        Ok(())
    }

    /// Repeats the last frame up to `n`.
    fn extended(mut self, n: usize) -> Result<Self, NodeError> {
        if self.n < n {
            if self.n == 0 {
                return Err(input_err("cannot extend an empty image batch"));
            }
            let len = self.h * self.w * self.c;
            let last = self.data.len() - len;
            self.data.reserve_exact((n - self.n) * len);
            for _ in self.n..n {
                self.data.extend_from_within(last..last + len);
            }
            self.n = n;
        }
        Ok(self)
    }

    /// `torch.cat` over the batch.
    pub fn concat(all: &[Self]) -> Result<Self, NodeError> {
        let first = all.first().ok_or_else(|| input_err("cannot concatenate an empty image list"))?;
        if let Some(b) = all.iter().find(|b| (b.h, b.w, b.c) != (first.h, first.w, first.c)) {
            let size = |p: &Self| format!("{}x{} with {} channels", p.w, p.h, p.c);
            return Err(input_err(format!("can't batch images of different sizes: {} and {}", size(first), size(b))));
        }
        Ok(Self::new(all.iter().map(|b| b.n).sum(), first.h, first.w, first.c, all.iter().flat_map(|b| &b.data).copied().collect()))
    }

    /// Two batches of the same size through `f`, channel by channel. A batch of one repeats.
    fn zip(&self, other: &Self, f: impl Fn(f32, f32) -> f32) -> Result<Self, NodeError> {
        let n = broadcast(self.n, other.n)?;
        if (self.h, self.w, self.c) != (other.h, other.w, other.c) {
            return Err(input_err("the images have different sizes"));
        }
        let data = (0..n).flat_map(|i| self.frame(i % self.n).iter().zip(other.frame(i % other.n))).map(|(a, b)| f(*a, *b)).collect();
        Ok(Self::new(n, self.h, self.w, self.c, data))
    }
}

fn broadcast(a: usize, b: usize) -> Result<usize, NodeError> {
    if a != b && a != 1 && b != 1 {
        return Err(input_err(format!("can't combine batches of {a} and {b}")));
    }
    Ok(a.max(b))
}

fn image(i: &NodeInputs, name: &str) -> Result<Pixels, NodeError> {
    Ok(Pixels::of(i.image(name)?))
}

fn mask(i: &NodeInputs, name: &str) -> Result<Pixels, NodeError> {
    Ok(Pixels::of_mask(i.mask(name)?))
}

/// An `IMAGE,MASK` input, with whether it is a mask.
fn image_or_mask(i: &NodeInputs, name: &str) -> Result<(Pixels, bool), NodeError> {
    match i.get(name) {
        Some(Value::Mask(m)) => Ok((Pixels::of_mask(m), true)),
        _ => Ok((image(i, name)?, false)),
    }
}

fn out(p: Pixels) -> NodeResult {
    Ok(NodeOutput::one(p.image()))
}

fn size(i: &NodeInputs, name: &str) -> Result<usize, NodeError> {
    Ok(i.int(name)?.max(0) as usize)
}

/// `#RRGGBB` in 0..=1.
fn hex(color: &str) -> Option<[f32; 3]> {
    let h = color.trim_start_matches('#').as_bytes();
    let part = |k: usize| std::str::from_utf8(&h[k * 2..k * 2 + 2]).ok().and_then(|s| u8::from_str_radix(s, 16).ok()).map(|v| (v as f64 / 255.0) as f32);
    (h.len() == 6).then(|| Some([part(0)?, part(1)?, part(2)?])).flatten()
}

fn round(v: f64) -> usize {
    v.round_ties_even().max(0.0) as usize
}

/// numpy's and torch's MT19937, seeded with the low 32 bits.
struct Mt {
    state: [u32; 624],
    at: usize,
}

impl Mt {
    fn new(seed: u64) -> Self {
        let mut state = [seed as u32; 624];
        for i in 1..624 {
            state[i] = 1812433253u32.wrapping_mul(state[i - 1] ^ (state[i - 1] >> 30)).wrapping_add(i as u32);
        }
        Self { state, at: 624 }
    }

    fn next(&mut self) -> u32 {
        if self.at == 624 {
            for i in 0..624 {
                let y = (self.state[i] & 0x8000_0000) | (self.state[(i + 1) % 624] & 0x7fff_ffff);
                self.state[i] = self.state[(i + 397) % 624] ^ (y >> 1) ^ if y & 1 == 1 { 0x9908_b0df } else { 0 };
            }
            self.at = 0;
        }
        let mut y = self.state[self.at];
        self.at += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// Legacy `np.random.randint(0, max + 1)`
    fn numpy_up_to(&mut self, max: u32) -> u32 {
        let cover = u32::MAX.checked_shr(max.leading_zeros()).unwrap_or(0);
        loop {
            let v = self.next() & cover;
            if v <= max {
                return v;
            }
        }
    }

    /// `torch.randn` on the CPU, for 16 values or more.
    fn torch_normal(&mut self, n: usize) -> Vec<f32> {
        let mut uniform = |out: &mut [f32]| out.iter_mut().for_each(|v| *v = (self.next() & 0xff_ffff) as f32 / (1 << 24) as f32);
        let fill = |x: &mut [f32]| {
            for j in 0..8 {
                let radius = (-2.0 * (1.0 - x[j]).ln()).sqrt();
                let theta = std::f32::consts::TAU * x[j + 8];
                (x[j], x[j + 8]) = (radius * theta.cos(), radius * theta.sin());
            }
        };
        let mut out = vec![0.0; n.max(16)];
        uniform(&mut out);
        out.chunks_exact_mut(16).for_each(fill);
        if out.len() % 16 != 0 {
            let at = out.len() - 16;
            uniform(&mut out[at..]);
            fill(&mut out[at..]);
        }
        out.truncate(n);
        out
    }
}

/// The largest (or smallest) value in a square window around each pixel, as if nothing were outside the image.
/// `before` is how many pixels of the window come before the middle.
fn extreme(p: &Pixels, k: usize, before: usize, largest: bool) -> Pixels {
    let pick = |a: f32, b: f32| if (a > b) == largest { a } else { b };
    // van Herk: running extremes from both ends of blocks of `k`
    let line = |src: &[f32], dst: &mut [f32]| {
        let n = src.len();
        let (mut ahead, mut behind) = (src.to_vec(), src.to_vec());
        for i in 1..n {
            if i % k != 0 {
                ahead[i] = pick(ahead[i - 1], src[i]);
            }
        }
        for i in (0..n - 1).rev() {
            if (i + 1) % k != 0 {
                behind[i] = pick(behind[i + 1], src[i]);
            }
        }
        for (i, d) in dst.iter_mut().enumerate() {
            let last = (i + k - 1 - before).min(n - 1);
            *d = match i.checked_sub(before) {
                // from the first pixel, which starts a block, the window may still span several
                None if last < k => ahead[last],
                None => src[..=last].iter().copied().reduce(pick).unwrap(),
                Some(first) if last == n - 1 && last - first + 1 < k => {
                    if last / k == first / k { src[first..=last].iter().copied().reduce(pick).unwrap() } else { pick(behind[first], ahead[last]) }
                }
                Some(first) => pick(behind[first], ahead[last]),
            };
        }
    };
    let mut result = p.clone();
    let (mut src, mut dst) = (vec![0.0; p.w], vec![0.0; p.w]);
    for row in result.data.chunks_exact_mut(p.w * p.c) {
        for ch in 0..p.c {
            src.iter_mut().zip(row.iter().skip(ch).step_by(p.c)).for_each(|(s, v)| *s = *v);
            line(&src, &mut dst);
            row.iter_mut().skip(ch).step_by(p.c).zip(&dst).for_each(|(v, d)| *v = *d);
        }
    }
    let (mut src, mut dst) = (vec![0.0; p.h], vec![0.0; p.h]);
    let stride = p.w * p.c;
    for frame in result.data.chunks_exact_mut(p.h * stride) {
        for x in 0..stride {
            src.iter_mut().zip(frame.iter().skip(x).step_by(stride)).for_each(|(s, v)| *s = *v);
            line(&src, &mut dst);
            frame.iter_mut().skip(x).step_by(stride).zip(&dst).for_each(|(v, d)| *v = *d);
        }
    }
    result
}

fn morphology(p: &Pixels, operation: &str, k: usize) -> Result<Pixels, NodeError> {
    let dilate = |p: &Pixels| extreme(p, k, k - 1 - k / 2, true);
    let erode = |p: &Pixels| extreme(p, k, k / 2, false);
    match operation {
        "erode" => Ok(erode(p)),
        "dilate" => Ok(dilate(p)),
        "open" => Ok(dilate(&erode(p))),
        "close" => Ok(erode(&dilate(p))),
        "gradient" => dilate(p).zip(&erode(p), |a, b| a - b),
        "top_hat" => p.zip(&dilate(&erode(p)), |a, b| a - b),
        "bottom_hat" => erode(&dilate(p)).zip(p, |a, b| a - b),
        other => Err(input_err(format!("Invalid operation {other} for morphology"))),
    }
}

/// How a filter reads past the edge.
#[derive(Clone, Copy)]
enum Edge {
    Reflect,
    Replicate,
}

/// The same weights along x, then along y, `dilation` pixels apart, around each pixel.
fn separable(p: &Pixels, weights: &[f32], dilation: usize, edge: Edge) -> Pixels {
    let radius = (weights.len() / 2 * dilation) as i64;
    let pass = |src: &[f32], n: usize, stride: usize, lines: &[usize]| {
        let index = |i: i64| {
            let last = n as i64 - 1;
            match edge {
                Edge::Reflect => if i < 0 { -i } else if i > last { 2 * last - i } else { i },
                Edge::Replicate => i.clamp(0, last),
            }
        };
        let taps: Vec<Vec<usize>> = (0..n as i64).map(|i| (0..weights.len() as i64).map(|k| index(i - radius + k * dilation as i64) as usize * stride).collect()).collect();
        let mut dst = vec![0f32; src.len()];
        for &start in lines {
            for (i, t) in taps.iter().enumerate() {
                dst[start + i * stride] = t.iter().zip(weights).map(|(k, w)| src[start + k] * w).sum();
            }
        }
        dst
    };
    let row = p.w * p.c;
    let mut data = Vec::with_capacity(p.data.len());
    let across: Vec<usize> = (0..p.h).flat_map(|y| (0..p.c).map(move |c| y * row + c)).collect();
    let down: Vec<usize> = (0..row).collect();
    for i in 0..p.n {
        data.extend(pass(&pass(p.frame(i), p.w, p.c, &across), p.h, row, &down));
    }
    Pixels::new(p.n, p.h, p.w, p.c, data)
}

/// ComfyUI's `gaussian_kernel` blur, whose sigma is in half widths of the window.
fn blur(p: &Pixels, radius: usize, sigma: f64) -> Result<Pixels, NodeError> {
    if radius >= p.w || radius >= p.h {
        return Err(input_err(format!("a radius of {radius} is too large for an image of {}x{}", p.w, p.h)));
    }
    let g: Vec<f64> = (0..=2 * radius).map(|i| (i as f64 / radius as f64 - 1.0).powi(2)).map(|d| (-d / (2.0 * sigma * sigma)).exp()).collect();
    let sum: f64 = g.iter().sum();
    Ok(separable(p, &g.iter().map(|v| (v / sum) as f32).collect::<Vec<_>>(), 1, Edge::Reflect))
}

/// kornia's `canny` with its defaults: the edges as 0 and 1.
fn canny(p: &Pixels, low: f32, high: f32) -> Result<Pixels, NodeError> {
    if low > high {
        return Err(input_err("low_threshold must not be above high_threshold"));
    }
    if p.h < 3 || p.w < 3 {
        return Err(input_err("the image is too small to find edges in"));
    }
    let grey = Pixels::new(p.n, p.h, p.w, 1, p.data.chunks_exact(p.c).map(|q| if p.c < 3 { q[0] } else { 0.299 * q[0] + 0.587 * q[1] + 0.114 * q[2] }).collect());
    let g: Vec<f32> = (-2..=2).map(|i| (-(i * i) as f32 / 2.0).exp()).collect();
    let sum: f32 = g.iter().sum();
    let smooth = separable(&grey, &g.iter().map(|v| v / sum).collect::<Vec<_>>(), 1, Edge::Reflect);
    let (h, w) = (p.h, p.w);
    let mut edges = Vec::with_capacity(p.n * h * w * 3);
    for f in 0..p.n {
        let s = smooth.frame(f);
        let at = |y: i64, x: i64| s[y.clamp(0, h as i64 - 1) as usize * w + x.clamp(0, w as i64 - 1) as usize];
        let (mut gx, mut gy) = (vec![0f32; h * w], vec![0f32; h * w]);
        for i in 0..h * w {
            let (y, x) = ((i / w) as i64, (i % w) as i64);
            gx[i] = at(y - 1, x + 1) - at(y - 1, x - 1) + 2.0 * (at(y, x + 1) - at(y, x - 1)) + at(y + 1, x + 1) - at(y + 1, x - 1);
            gy[i] = at(y + 1, x - 1) - at(y - 1, x - 1) + 2.0 * (at(y + 1, x) - at(y - 1, x)) + at(y + 1, x + 1) - at(y - 1, x + 1);
        }
        let zero = 1e-6f32.sqrt();
        let magnitude: Vec<f32> = gx.iter().zip(&gy).map(|(a, b)| (a * a + b * b + 1e-6).sqrt()).collect();
        let near = |i: usize, dy: i64, dx: i64| {
            let (y, x) = ((i / w) as i64 + dy, (i % w) as i64 + dx);
            if y < 0 || x < 0 || y >= h as i64 || x >= w as i64 { zero } else { magnitude[y as usize * w + x as usize] }
        };
        let peak: Vec<f32> = (0..h * w)
            .map(|i| {
                let m = magnitude[i];
                let sector = (gy[i].atan2(gx[i]) * (4.0 / std::f64::consts::PI) as f32).round_ties_even().rem_euclid(4.0);
                let top = match sector as u8 {
                    0 => m > near(i, 0, -1) && m >= near(i, 0, 1),
                    2 => m > near(i, -1, 0) && m >= near(i, 1, 0),
                    1 => m > near(i, -1, -1) && m > near(i, 1, 1),
                    _ => m > near(i, -1, 1) && m > near(i, 1, -1),
                };
                if top && m > zero { m } else { 0.0 }
            })
            .collect();
        let mut strong: Vec<bool> = peak.iter().map(|m| *m > high).collect();
        let mut grow: Vec<usize> = (0..h * w).filter(|i| strong[*i]).collect();
        while let Some(i) = grow.pop() {
            for (dy, dx) in (-1..=1).flat_map(|dy| (-1..=1).map(move |dx| (dy, dx))) {
                let (y, x) = ((i / w) as i64 + dy, (i % w) as i64 + dx);
                if y >= 0 && x >= 0 && y < h as i64 && x < w as i64 {
                    let j = y as usize * w + x as usize;
                    if !strong[j] && peak[j] > low {
                        strong[j] = true;
                        grow.push(j);
                    }
                }
            }
        }
        edges.extend(strong.iter().flat_map(|s| [*s as u8 as f32; 3]));
    }
    Ok(Pixels::new(p.n, h, w, 3, edges))
}

fn blend(i: &NodeInputs) -> NodeResult {
    let (a, mut b) = (image(i, "image1")?, image(i, "image2")?);
    if b.c < 3 && a.c >= 3 {
        let c = b.c;
        b = Pixels::new(b.n, b.h, b.w, c + 2, b.data.chunks_exact(c).flat_map(|p| [&[p[0]; 3], &p[1..]].concat()).collect());
    }
    b = b.first(a.c).padded_channels(a.c);
    b = b.upscale(a.w, a.h, "bicubic", true)?;
    let factor = i.float("blend_factor")?;
    let (keep, factor) = ((1.0 - factor) as f32, factor as f32);
    let curve = |x: f32| if x <= 0.25 { ((16.0 * x - 12.0) * x + 4.0) * x } else { x.sqrt() };
    let mode: Box<dyn Fn(f32, f32) -> f32> = match i.string("blend_mode")? {
        "normal" => Box::new(|_, b| b),
        "multiply" => Box::new(|a, b| a * b),
        "screen" => Box::new(|a, b| 1.0 - (1.0 - a) * (1.0 - b)),
        "overlay" => Box::new(|a, b| if a <= 0.5 { 2.0 * a * b } else { 1.0 - 2.0 * (1.0 - a) * (1.0 - b) }),
        "soft_light" => Box::new(move |a, b| if b <= 0.5 { a - (1.0 - 2.0 * b) * a * (1.0 - a) } else { a + (2.0 * b - 1.0) * (curve(a) - a) }),
        "difference" => Box::new(|a, b| a - b),
        other => return Err(input_err(format!("Unsupported blend mode: {other}"))),
    };
    let mut mixed = a.zip(&b, |x, y| (x * keep + mode(x, y) * factor).clamp(0.0, 1.0))?;
    if a.c == 4 {
        let len = a.data.len();
        mixed.data.iter_mut().enumerate().skip(3).step_by(4).for_each(|(k, v)| *v = a.data[k % len]);
    }
    out(mixed)
}

fn porter_duff(i: &NodeInputs) -> NodeResult {
    let (src, src_mask, dst, dst_mask) = (image(i, "source")?, mask(i, "source_alpha")?, image(i, "destination")?, mask(i, "destination_alpha")?);
    if src.c != dst.c {
        return Err(input_err("source and destination need the same number of channels"));
    }
    let mode = i.string("mode")?;
    let n = src.n.min(src_mask.n).min(dst.n).min(dst_mask.n);
    let fit = |p: Pixels| p.upscale(dst.w, dst.h, "bicubic", true);
    let (src, src_mask, dst_mask) = (fit(src)?, fit(src_mask)?, fit(dst_mask)?);
    let (mut colours, mut masks) = (Vec::with_capacity(n * dst.h * dst.w * dst.c), Vec::with_capacity(n * dst.h * dst.w));
    for k in 0..n * dst.h * dst.w {
        let (sa, da) = (1.0 - src_mask.data[k], 1.0 - dst_mask.data[k]);
        let union = sa + da - sa * da;
        let alpha = match mode {
            "ADD" => (sa + da).clamp(0.0, 1.0),
            "CLEAR" => 0.0,
            "DST" | "SRC_ATOP" => da,
            "SRC" | "DST_ATOP" => sa,
            "DST_IN" | "SRC_IN" => sa * da,
            "DST_OUT" => (1.0 - sa) * da,
            "SRC_OUT" => (1.0 - da) * sa,
            "DST_OVER" => da + (1.0 - da) * sa,
            "SRC_OVER" => sa + (1.0 - sa) * da,
            "XOR" => (1.0 - da) * sa + (1.0 - sa) * da,
            "DARKEN" | "LIGHTEN" | "MULTIPLY" | "OVERLAY" | "SCREEN" => union,
            other => return Err(input_err(format!("unknown mode '{other}'"))),
        };
        for c in 0..dst.c {
            let (s, d) = (src.data[k * dst.c + c] * sa, dst.data[k * dst.c + c] * da);
            let around = (1.0 - da) * s + (1.0 - sa) * d;
            let v = match mode {
                "ADD" => (s + d).clamp(0.0, 1.0),
                "CLEAR" => 0.0,
                "DARKEN" => around + (s * da).min(d * sa),
                "LIGHTEN" => around + (s * da).max(d * sa),
                "MULTIPLY" => around + s * d,
                "OVERLAY" => around + if 2.0 * d < da { 2.0 * s * d } else { sa * da - 2.0 * (sa - s) * (da - d) },
                "SCREEN" => s + d - s * d,
                "DST" => d,
                "DST_ATOP" => sa * d + (1.0 - da) * s,
                "DST_IN" => d * sa,
                "DST_OUT" => (1.0 - sa) * d,
                "DST_OVER" => d + (1.0 - da) * s,
                "SRC" => s,
                "SRC_ATOP" => da * s + (1.0 - sa) * d,
                "SRC_IN" => s * da,
                "SRC_OUT" => (1.0 - da) * s,
                "SRC_OVER" => s + (1.0 - sa) * d,
                _ => around,
            };
            colours.push(if alpha > 1e-5 { (v / alpha).clamp(0.0, 1.0) } else { 0.0 });
        }
        masks.push(1.0 - alpha);
    }
    Ok(NodeOutput::values(vec![Pixels::new(n, dst.h, dst.w, dst.c, colours).image(), Pixels::new(n, dst.h, dst.w, 1, masks).mask()]))
}

fn pad_image(i: &NodeInputs, limit: FrameLimit) -> NodeResult {
    let p = image(i, "image")?;
    let split = |total: usize| (total / 2, total - total / 2);
    let ((left, right), (top, bottom)) = match i.string("padding_type")? {
        "pad dimensions" => ((size(i, "padding_type.left")?, size(i, "padding_type.right")?), (size(i, "padding_type.top")?, size(i, "padding_type.bottom")?)),
        "pad by multiplier" => {
            let by = i.float("padding_type.multiplier")?.max(1.0);
            (split(round(p.w as f64 * by) - p.w), split(round(p.h as f64 * by) - p.h))
        }
        _ => {
            let multiple = size(i, "padding_type.multiple")?.max(1);
            let up = |v: usize| split(v.next_multiple_of(multiple) - v);
            (up(p.w), up(p.h))
        }
    };
    if left + right + top + bottom == 0 {
        return out(p);
    }
    p.check_size(limit, p.w + left + right, p.h + top + bottom)?;
    if i.string("padding_style")? != "color" {
        let mirror = |v: usize, before: usize, size: usize| {
            let period = (2 * (size as i64 - 1)).max(1);
            let k = (v as i64 - before as i64).abs() % period;
            (if k < size as i64 { k } else { period - k }) as usize
        };
        return out(p.gather(p.h + top + bottom, p.w + left + right, &[], |y, x| Some((mirror(y, top, p.h), mirror(x, left, p.w)))));
    }
    let color = i.string("padding_style.color")?;
    let [r, g, b] = hex(color.get(..7).unwrap_or(color)).unwrap_or([1.0; 3]);
    let fill = [r, g, b, 1.0];
    let feathering = size(i, "padding_style.feathering")?;
    let mut padded = p.pad([left, top, right, bottom], &fill);
    if feathering > 0 {
        let weight = |v: usize, size: usize, before: usize, after: usize| {
            let mut d = feathering;
            if before > 0 {
                d = d.min(v);
            }
            if after > 0 {
                d = d.min(size - 1 - v);
            }
            ((feathering - d) as f32 / (feathering + 1) as f32).powi(2)
        };
        let row = padded.w * p.c;
        for f in padded.data.chunks_exact_mut(padded.h * row) {
            for y in 0..p.h {
                let wy = weight(y, p.h, top, bottom);
                for x in 0..p.w {
                    let t = wy.max(weight(x, p.w, left, right));
                    f[(y + top) * row + (x + left) * p.c..][..p.c].iter_mut().zip(&fill).for_each(|(v, c)| *v += t * (c - *v));
                }
            }
        }
    }
    out(padded)
}

fn stitch(i: &NodeInputs, limit: FrameLimit) -> NodeResult {
    let mut a = image(i, "image1")?;
    let Some(b) = i.opt_image("image2")? else { return out(a) };
    let mut b = Pixels::of(b);
    let n = a.n.max(b.n);
    for p in [&a, &b] {
        limit.elements::<f32>([n, p.h, p.w, p.c]).map_err(input_err)?;
    }
    (a, b) = (a.extended(n)?, b.extended(n)?);
    let direction = i.string("direction")?;
    let beside = ["left", "right"].contains(&direction);
    let color = match i.string("spacing_color")? {
        "white" => [1.0; 3],
        "red" => [1.0, 0.0, 0.0],
        "green" => [0.0, 1.0, 0.0],
        "blue" => [0.0, 0.0, 1.0],
        _ => [0.0; 3],
    };
    if i.boolean("match_image_size")? {
        let aspect = b.w as f64 / b.h as f64;
        let (w, h) = if beside { ((a.h as f64 * aspect) as usize, a.h) } else { (a.w, (a.w as f64 / aspect) as usize) };
        b.check_size(limit, w, h)?;
        b = b.upscale(w, h, "lanczos", false)?;
    } else {
        // a coloured spacing doesn't reach the padding, which is black then
        let grey = [if color == [1.0; 3] { 1.0 } else { 0.0 }; 4];
        let (h, w) = (a.h.max(b.h), a.w.max(b.w));
        for p in [&mut a, &mut b] {
            p.check_size(limit, if beside { p.w } else { w }, if beside { h } else { p.h })?;
            let more = if beside { h - p.h } else { w - p.w };
            let (first, last) = (more / 2, more - more / 2);
            *p = p.pad(if beside { [0, first, 0, last] } else { [first, 0, last, 0] }, &grey);
        }
    }
    let c = a.c.max(b.c);
    let spacing = size(i, "spacing_width")?.next_multiple_of(2);
    let (h, w) = if beside { (a.h, a.w + b.w + spacing) } else { (a.h + b.h + spacing, a.w) };
    let len = limit.elements::<f32>([n, h, w, c]).map_err(input_err)?;
    (a, b) = (a.padded_channels(c), b.padded_channels(c));
    let fill = [color[0], color[1], color[2], 1.0];
    let mut parts = if ["left", "up"].contains(&direction) { vec![b, a] } else { vec![a, b] };
    if spacing > 0 {
        let (h, w) = if beside { (parts[0].h, spacing) } else { (spacing, parts[0].w) };
        parts.insert(1, Pixels::full(n, h, w, &fill[..c]));
    }
    if parts.iter().any(|p| if beside { p.h != h } else { p.w != w }) {
        return Err(input_err("the images don't line up"));
    }
    let mut data = Vec::with_capacity(len);
    for f in 0..n {
        if beside {
            for y in 0..h {
                parts.iter().for_each(|p| data.extend_from_slice(&p.frame(f)[y * p.w * c..(y + 1) * p.w * c]));
            }
        } else {
            parts.iter().for_each(|p| data.extend_from_slice(p.frame(f)));
        }
    }
    out(Pixels::new(n, h, w, c, data))
}

fn pad_for_outpaint(i: &NodeInputs, limit: FrameLimit) -> NodeResult {
    let p = image(i, "image")?;
    let [left, top, right, bottom] = [size(i, "left")?, size(i, "top")?, size(i, "right")?, size(i, "bottom")?];
    let f = size(i, "feathering")?;
    limit.elements::<f32>([p.n.max(1), p.h + top + bottom, p.w + left + right, p.c]).map_err(input_err)?;
    let padded = p.pad([left, top, right, bottom], &[0.5; 4]);
    let mut m = Pixels::full(1, padded.h, padded.w, &[1.0]);
    let feathered = f > 0 && f * 2 < p.h && f * 2 < p.w;
    for y in 0..p.h {
        for x in 0..p.w {
            let far = |used: usize, d: usize, size: usize| if used != 0 { d } else { size };
            let d = far(top, y, p.h).min(far(bottom, p.h - y, p.h)).min(far(left, x, p.w)).min(far(right, p.w - x, p.w));
            let v = if feathered && d < f { (f - d) as f64 / f as f64 } else { 0.0 };
            m.data[(y + top) * padded.w + x + left] = (v * v) as f32;
        }
    }
    Ok(NodeOutput::values(vec![padded.image(), m.mask()]))
}

/// `_crop_image_with_mask`, then both to `width x height`.
fn crop_to_mask(i: &NodeInputs, limit: FrameLimit) -> NodeResult {
    let images = image(i, "images")?.first(3);
    let mut masks = mask(i, "masks")?;
    if masks.n != images.n && masks.n != 1 {
        return Err(input_err(format!("Mask batch {} does not match image batch {}", masks.n, images.n)));
    }
    let (width, height) = (size(i, "width")?, size(i, "height")?);
    images.check_size(limit, width, height)?;
    limit.elements::<f32>([images.n, images.h, images.w, 1]).map_err(input_err)?;
    masks = masks.upscale(images.w, images.h, "bilinear", false)?.extended(images.n)?;
    let (pad, grow) = (i.float("pad_factor")?, i.int("grow_mask")?);
    let background = hex(i.string("background")?).unwrap_or([0.0; 3]);
    let clamp = |mut p: Pixels| {
        p.data.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
        p
    };
    let invert = |mut p: Pixels| {
        p.data.iter_mut().for_each(|v| *v = 1.0 - *v);
        p
    };
    let (mut out_images, mut out_masks) = (Vec::new(), Vec::new());
    for b in 0..images.n {
        let (mut img, mut m) = (clamp(images.one(b)), clamp(masks.one(b)));
        let (h, w) = (m.h, m.w);
        let mean = |v: &mut dyn Iterator<Item = f32>| {
            let (n, sum) = v.fold((0, 0.0), |(n, s), v| (n + 1, s + v as f64));
            sum / n as f64
        };
        let border = mean(&mut (0..w).flat_map(|x| [m.data[x], m.data[(h - 1) * w + x]]).chain((0..h).flat_map(|y| [m.data[y * w], m.data[y * w + w - 1]])));
        let center = mean(&mut (h / 4..h - h / 4).flat_map(|y| (w / 4..w - w / 4).map(move |x| y * w + x)).map(|k| m.data[k]));
        if border > 0.5 && center < 0.5 {
            m = invert(m);
        }
        let r = grow.unsigned_abs() as usize;
        if grow != 0 {
            m = extreme(&m, 2 * r + 1, r, grow > 0);
        }
        m.data.iter_mut().filter(|v| **v < 0.05).for_each(|v| *v = 0.0);
        let limit = width.max(height);
        if h.max(w) > limit {
            let scale = limit as f64 / h.max(w) as f64;
            let (w, h) = ((w as f64 * scale) as usize, (h as f64 * scale) as usize);
            (img, m) = (img.upscale(w, h, "lanczos", false)?, m.upscale(w, h, "lanczos", false)?);
        }
        let (h, w) = (m.h, m.w);
        let find = |inverted: bool| {
            let hits = m.data.iter().enumerate().filter(move |(_, v)| (((v.clamp(0.0, 1.0) * 255.0) as u8) ^ if inverted { 255 } else { 0 }) > 204);
            hits.map(|(k, _)| (k / w, k % w)).fold(None, |r: Option<[usize; 4]>, (y, x)| {
                let [y0, x0, y1, x1] = r.unwrap_or([y, x, y, x]);
                Some([y0.min(y), x0.min(x), y1.max(y), x1.max(x)])
            })
        };
        let mut found = find(false);
        if found.is_none() {
            found = find(true);
            if found.is_some() {
                m = invert(m);
            }
        }
        let [x1, y1, x2, y2] = match found {
            None => [0, 0, w as i64, h as i64],
            Some([y0, x0, y1, x1]) => {
                let aspect = width as f64 / height as f64;
                let (bw, bh) = ((x1 - x0 + 1) as f64, (y1 - y0 + 1) as f64);
                let (cw, ch) = if bw / bh >= aspect { ((bw * pad) as i64, (bw / aspect * pad) as i64) } else { ((bh * aspect * pad) as i64, (bh * pad) as i64) };
                let (hw, hh) = ((cw + 1) / 2, (ch + 1) / 2);
                let (x, y) = (((x0 + x1) as f64 / 2.0 - hw as f64) as i64, ((y0 + y1) as f64 / 2.0 - hh as f64) as i64);
                [x, y, x + 2 * hw, y + 2 * hh]
            }
        };
        let cut = |p: &Pixels| {
            let inside = |v: usize, from: i64, size: usize| usize::try_from(v as i64 + from).ok().filter(|v| *v < size);
            p.gather((y2 - y1) as usize, (x2 - x1) as usize, &[0.0; 4], |y, x| Some((inside(y, y1, h)?, inside(x, x1, w)?)))
        };
        let (mut img, m) = (cut(&img), cut(&m));
        for (px, a) in img.data.chunks_exact_mut(3).zip(&m.data) {
            px.iter_mut().zip(background).for_each(|(v, b)| *v = (*v * a + b * (1.0 - a)).clamp(0.0, 1.0));
        }
        out_images.push(img.upscale(width, height, "lanczos", false)?);
        out_masks.push(m.upscale(width, height, "lanczos", false)?);
    }
    Ok(NodeOutput::values(vec![Pixels::concat(&out_images)?.image(), Pixels::concat(&out_masks)?.mask()]))
}

fn histogram(i: &NodeInputs) -> NodeResult {
    let p = image(i, "image")?;
    if p.c < 3 {
        return Err(input_err("the image needs three channels"));
    }
    let bin = |v: f32| (v * 255.0).clamp(0.0, 255.0) as usize;
    let mut counts = vec![[0u64; 256]; 4]; // luminance, then red, green and blue
    for px in p.frame(0).chunks_exact(p.c) {
        (0..3).for_each(|c| counts[c + 1][bin(px[c])] += 1);
        counts[0][bin(0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2])] += 1;
    }
    let rgb: Vec<u64> = (0..256).map(|b| (counts[1][b] + counts[2][b] + counts[3][b]) / 3).collect();
    let all = std::iter::once(rgb).chain(counts.into_iter().map(|c| c.to_vec()));
    Ok(NodeOutput::values(all.map(|c| Value::json("HISTOGRAM", json!(c))).collect()))
}

fn painter(i: &NodeInputs, env: &ServerEnv) -> Result<(Pixels, Pixels), NodeError> {
    let base = match i.opt_image("image")? {
        Some(b) => Pixels::of(b).one(0),
        None => Pixels::full(1, size(i, "height")?, size(i, "width")?, &hex(i.string("bg_color")?).unwrap_or([0.0; 3])),
    };
    let file = i.string("mask")?;
    if file.trim().is_empty() {
        let m = Pixels::full(1, base.h, base.w, &[0.0]);
        return Ok((base, m));
    }
    if base.c != 3 {
        return Err(input_err("Painter takes an image without alpha"));
    }
    let strokes = image::load_from_memory(&read_annotated(env, file)?).map_err(|e| input_err(format!("can't read the painted image: {e}")))?.to_rgba8();
    let strokes = from_u8(&pil_lanczos(&strokes, [strokes.height() as usize, strokes.width() as usize, 4], base.w, base.h));
    let data = strokes.chunks_exact(4).zip(base.data.chunks_exact(3)).flat_map(|(s, b)| [0, 1, 2].map(|c| s[c] * s[3] + b[c] * (1.0 - s[3]))).collect();
    let m = strokes.chunks_exact(4).map(|s| s[3]).collect();
    Ok((Pixels::new(1, base.h, base.w, 3, data), Pixels::new(1, base.h, base.w, 1, m)))
}

/// Pictures for the editor, in the temporary folder: the `ui` entries.
pub(super) fn previews(env: &ServerEnv, images: &ImageBatch) -> Result<Json, NodeError> {
    let prefix = format!("ComfyUI_temp_{}", &uuid::Uuid::new_v4().simple().to_string()[..8]);
    Ok(super::output::save_pngs(&env.temp_dir, "temp", &prefix, images)?.ui.unwrap_or_default())
}

/// A number in a `BOUNDING_BOX`.
pub(super) fn side(b: &Json, name: &str) -> Option<i64> {
    b[name].as_i64().or_else(|| b[name].as_f64().map(|v| v as i64))
}

pub fn register(r: &mut NodeRegistry, env: &ServerEnv) {
    // ------------------------------------------------------------- size and place
    add(r, env, "GetImageSize", |i, _| {
        let b = i.image("image")?;
        Ok(NodeOutput::values([b.width, b.height, b.count].map(|v| Value::Int(v as i64)).to_vec()))
    });
    add(r, env, "ImageScaleBy", |i, ctx| {
        let (p, by) = (image(i, "image")?, i.float("scale_by")?);
        let (w, h) = (round(p.w as f64 * by), round(p.h as f64 * by));
        p.check_size(ctx.env.frame_limit, w, h)?;
        out(p.upscale(w, h, i.string("upscale_method")?, false)?)
    });
    add(r, env, "ImageScaleToTotalPixels", |i, ctx| {
        let p = image(i, "image")?;
        let by = (i.float("megapixels")? * 1024.0 * 1024.0 / (p.w * p.h) as f64).sqrt();
        let step = size(i, "resolution_steps")?.max(1);
        let side = |v: usize| round(v as f64 * by / step as f64) * step;
        let (w, h) = (side(p.w), side(p.h));
        p.check_size(ctx.env.frame_limit, w, h)?;
        out(p.upscale(w, h, i.string("upscale_method")?, false)?)
    });
    add(r, env, "ImageScaleToMaxDimension", |i, ctx| {
        let (p, largest) = (image(i, "image")?, size(i, "largest_size")?);
        let other = |a: usize, b: usize| round(a as f64 / b as f64 * largest as f64);
        let (w, h) = if p.h > p.w { (other(p.w, p.h), largest) } else if p.w > p.h { (largest, other(p.h, p.w)) } else { (largest, largest) };
        p.check_size(ctx.env.frame_limit, w, h)?;
        out(p.upscale(w, h, i.string("upscale_method")?, false)?)
    });
    add(r, env, "FluxKontextImageScale", |i, ctx| {
        const SIZES: [(usize, usize); 17] = [
            (672, 1568), (688, 1504), (720, 1456), (752, 1392), (800, 1328), (832, 1248), (880, 1184), (944, 1104), (1024, 1024),
            (1104, 944), (1184, 880), (1248, 832), (1328, 800), (1392, 752), (1456, 720), (1504, 688), (1568, 672),
        ];
        let p = image(i, "image")?;
        let off = |(w, h): &(usize, usize)| (p.w as f64 / p.h as f64 - *w as f64 / *h as f64).abs();
        let (w, h) = SIZES.into_iter().min_by(|a, b| off(a).total_cmp(&off(b))).unwrap();
        p.check_size(ctx.env.frame_limit, w, h)?;
        out(p.upscale(w, h, "lanczos", true)?)
    });
    add(r, env, "ResizeAndPadImage", |i, ctx| {
        let p = image(i, "image")?;
        let (tw, th) = (size(i, "target_width")?, size(i, "target_height")?);
        p.check_size(ctx.env.frame_limit, tw, th)?;
        let by = (tw as f64 / p.w as f64).min(th as f64 / p.h as f64);
        let q = p.upscale((p.w as f64 * by) as usize, (p.h as f64 * by) as usize, i.string("interpolation")?, false)?;
        let (x, y) = ((tw - q.w) / 2, (th - q.h) / 2);
        out(q.pad([x, y, tw - q.w - x, th - q.h - y], &[if i.string("padding_color")? == "black" { 0.0 } else { 1.0 }; 4]))
    });
    for (class, name, longer) in [("ResizeImagesByShorterEdge", "shorter_edge", false), ("ResizeImagesByLongerEdge", "longer_edge", true)] {
        add(r, env, class, move |i, ctx| {
            let (p, edge) = (image(i, "images")?, size(i, name)?);
            let by_width = if longer { p.w > p.h } else { p.w < p.h };
            let other = |a: usize, b: usize| (a as f64 * (edge as f64 / b as f64)) as usize;
            let (w, h) = if by_width { (edge, other(p.h, p.w)) } else { (other(p.w, p.h), edge) };
            p.check_size(ctx.env.frame_limit, w, h)?;
            out(p.pil_resize(w, h)?)
        });
    }
    add(r, env, "ImageCrop", |i, _| {
        let p = image(i, "image")?;
        out(p.crop(size(i, "y")?.min(p.h - 1), size(i, "x")?.min(p.w - 1), size(i, "height")?, size(i, "width")?)?)
    });
    add(r, env, "ImageCropV2", |i, ctx| {
        let p = image(i, "image")?;
        let region = i.get("crop_region").and_then(Value::as_json).ok_or_else(|| input_err("crop_region must be a bounding box"))?;
        let at = |name: &str, or: i64| side(region, name).unwrap_or(or).max(0) as usize;
        let cropped = p.crop(at("y", 0).min(p.h - 1), at("x", 0).min(p.w - 1), at("height", 512), at("width", 512))?.batch();
        Ok(NodeOutput { ui: Some(previews(ctx.env, &cropped)?), ..NodeOutput::one(Value::Image(cropped)) })
    });
    add(r, env, "CenterCropImages", |i, _| {
        let p = from_8bit(image(i, "images")?);
        let (w, h) = (size(i, "width")?, size(i, "height")?);
        out(p.crop(p.h.saturating_sub(h) / 2, p.w.saturating_sub(w) / 2, h, w)?)
    });
    add(r, env, "RandomCropImages", |i, _| {
        let p = from_8bit(image(i, "images")?);
        let (w, h) = (size(i, "width")?, size(i, "height")?);
        // seeded again for each frame, so they are all cut at the same place
        let mut random = Mt::new(i.int("seed")? as u64 % (u32::MAX as u64));
        let mut within = |room: usize| if room > 0 { random.numpy_up_to(room as u32) as usize } else { 0 };
        let x = within(p.w.saturating_sub(w));
        let y = within(p.h.saturating_sub(h));
        out(p.crop(y, x, h, w)?)
    });
    add(r, env, "ImageFlip", |i, _| {
        let p = image(i, "image")?;
        let down = i.string("flip_method")?.starts_with('x');
        out(p.gather(p.h, p.w, &[], |y, x| Some(if down { (p.h - 1 - y, x) } else { (y, p.w - 1 - x) })))
    });
    add(r, env, "ImageRotate", |i, _| {
        let p = image(i, "image")?;
        let (h, w) = (p.h, p.w);
        out(match i.string("rotation")?.split(' ').next() {
            Some("90") => p.gather(w, h, &[], |y, x| Some((h - 1 - x, y))),
            Some("180") => p.gather(h, w, &[], |y, x| Some((h - 1 - y, w - 1 - x))),
            Some("270") => p.gather(w, h, &[], |y, x| Some((x, w - 1 - y))),
            _ => p,
        })
    });
    add(r, env, "ImageOffset", |i, ctx| {
        let p = image(i, "image")?;
        let by = |name: &str, size: usize| -> Result<usize, NodeError> {
            let v = i.float(name)?;
            let v = if i.string("unit")? == "percent" { (v * size as f64 / 100.0).round_ties_even() } else { v };
            Ok((v as i64).rem_euclid(size as i64) as usize)
        };
        let (dy, dx) = (by("unit.offset_y", p.h)?, by("unit.offset_x", p.w)?);
        let (ry, rx) = (size(i, "repeat_y")?, size(i, "repeat_x")?);
        let w = p.w.checked_mul(rx).ok_or_else(|| input_err("image width overflow"))?;
        let h = p.h.checked_mul(ry).ok_or_else(|| input_err("image height overflow"))?;
        p.check_size(ctx.env.frame_limit, w, h)?;
        out(p.gather(h, w, &[], |y, x| Some(((y + p.h - dy) % p.h, (x + p.w - dx) % p.w))))
    });
    add(r, env, "ImagePadForOutpaint", |i, ctx| pad_for_outpaint(i, ctx.env.frame_limit));
    add(r, env, "PadImageNode", |i, ctx| pad_image(i, ctx.env.frame_limit));
    add(r, env, "ImageStitch", |i, ctx| stitch(i, ctx.env.frame_limit));
    add(r, env, "EmptyImage", |i, ctx| {
        let color = i.int("color")?;
        let px = [16, 8, 0].map(|s| (((color >> s) & 0xff) as f64 / 255.0) as f32);
        let (n, h, w) = (size(i, "batch_size")?, size(i, "height")?, size(i, "width")?);
        ctx.env.frame_limit.elements::<f32>([n, h, w, 3]).map_err(input_err)?;
        out(Pixels::full(n, h, w, &px))
    });
    add(r, env, "RepeatImageBatch", |i, ctx| {
        let b = i.image("image")?;
        let out = super::frames::repeat(b, i.uint("amount")?.max(1), false, ctx.env.frame_limit, || ctx.check_interrupt())?;
        Ok(NodeOutput::one(Value::Image(out)))
    });

    // ------------------------------------------------------------- pixel maths
    add(r, env, "ImageInvert", |i, _| out(image(i, "image")?.colours(|v| 1.0 - v)));
    add(r, env, "AdjustBrightness", |i, _| {
        let f = i.float("factor")? as f32;
        out(image(i, "images")?.colours(|v| (v * f).clamp(0.0, 1.0)))
    });
    add(r, env, "AdjustContrast", |i, _| {
        let f = i.float("factor")? as f32;
        out(image(i, "images")?.colours(|v| ((v - 0.5) * f + 0.5).clamp(0.0, 1.0)))
    });
    add(r, env, "NormalizeImages", |i, _| {
        let (mean, std) = (i.float("mean")? as f32, i.float("std")? as f32);
        out(image(i, "images")?.colours(|v| (v - mean) / std))
    });
    add(r, env, "ImageAddNoise", |i, _| {
        let (p, strength) = (image(i, "image")?, i.float("strength")? as f32);
        let mut noise = Mt::new(i.int("seed")? as u64).torch_normal(p.data.len()).into_iter();
        let c = p.c;
        let mut p = p;
        for (k, v) in p.data.iter_mut().enumerate() {
            let n = noise.next().unwrap();
            if c != 4 || k % 4 != 3 {
                *v = (*v + strength * n).clamp(0.0, 1.0);
            }
        }
        out(p)
    });
    add(r, env, "ImageBlend", |i, _| blend(i));
    add(r, env, "ImageBlur", |i, _| {
        let ((p, is_mask), radius) = (image_or_mask(i, "image")?, size(i, "blur_radius")?);
        let p = if radius == 0 { p } else { blur(&p, radius, i.float("sigma")?)? };
        Ok(NodeOutput::one(if is_mask { p.mask() } else { p.image() }))
    });
    add(r, env, "ImageSharpen", |i, _| {
        let ((mut p, is_mask), radius) = (image_or_mask(i, "image")?, size(i, "sharpen_radius")?);
        if radius > 0 {
            let amount = (i.float("alpha")? * 10.0) as f32;
            let soft = blur(&p, radius, i.float("sigma")?)?;
            p.data.iter_mut().zip(&soft.data).for_each(|(v, s)| *v = (*v + amount * (*v - s)).clamp(0.0, 1.0));
        }
        Ok(NodeOutput::one(if is_mask { p.mask() } else { p.image() }))
    });
    add(r, env, "ImageRGBToYUV", |i, _| {
        let p = image(i, "image")?.first(3);
        let convert = |k: usize| {
            let data = p.data.chunks_exact(3).flat_map(|px| {
                let y = 0.299 * px[0] + 0.587 * px[1] + 0.114 * px[2];
                [[y, (px[2] - y) * 0.564 + 0.5, (px[0] - y) * 0.713 + 0.5][k]; 3]
            });
            Pixels::new(p.n, p.h, p.w, 3, data.collect()).image()
        };
        Ok(NodeOutput::values(vec![convert(0), convert(1), convert(2)]))
    });
    add(r, env, "ImageYUVToRGB", |i, _| {
        let [y, u, v] = [image(i, "Y")?.first(3), image(i, "U")?.first(3), image(i, "V")?.first(3)];
        if [&u, &v].iter().any(|p| (p.n, p.h, p.w) != (y.n, y.h, y.w)) {
            return Err(input_err("Y, U and V must have the same size"));
        }
        let mean = |p: &Pixels, k: usize| p.data[k * p.c..(k + 1) * p.c].iter().sum::<f32>() / p.c as f32;
        let data = (0..y.n * y.h * y.w).flat_map(|k| {
            let (y, u, v) = (mean(&y, k), mean(&u, k) - 0.5, mean(&v, k) - 0.5);
            [y + 1.4025245 * v, y - 0.7144035 * v - 0.34434014 * u, y + 1.7730496 * u].map(|v| v.clamp(0.0, 1.0))
        });
        out(Pixels::new(y.n, y.h, y.w, 3, data.collect()))
    });
    add(r, env, "SplitImageChannels", |i, _| {
        let p = image(i, "image")?;
        let mut parts: Vec<Value> = (0..3).map(|c| Pixels::new(p.n, p.h, p.w, 3, p.data.chunks_exact(p.c).flat_map(|px| [px[c.min(p.c - 1)]; 3]).collect()).image()).collect();
        parts.push(Pixels::new(p.n, p.h, p.w, 1, p.data.chunks_exact(p.c).map(|px| px.get(3).map_or(0.0, |a| 1.0 - a)).collect()).mask());
        Ok(NodeOutput::values(parts))
    });
    add(r, env, "Morphology", |i, _| out(morphology(&image(i, "image")?, i.string("operation")?, size(i, "kernel_size")?.max(1))?));
    add(r, env, "Canny", |i, _| out(canny(&image(i, "image")?, i.float("low_threshold")? as f32, i.float("high_threshold")? as f32)?));
    add(r, env, "PorterDuffImageComposite", |i, _| porter_duff(i));
    add(r, env, "ImageHistogram", |i, _| histogram(i));
    add(r, env, "CurveEditor", |i, _| {
        let curve = i.get("curve").and_then(Value::as_json).ok_or_else(|| input_err("curve must be a list of points"))?;
        let histogram = i.get("histogram").and_then(Value::as_json);
        Ok(NodeOutput { ui: histogram.map(|h| json!({ "histogram": h })), ..NodeOutput::one(Value::json("CURVE", curve.clone())) })
    });
    add(r, env, "ImageColorSpace", |i, _| out(super::colour::convert(image(i, "image")?, i.string("source")?, i.string("destination")?)?));
    add(r, env, "ImageSDRToHDR", |i, _| out(super::colour::sdr_to_hdr(image(i, "image")?, i.float("algorithm.target_luminance")?)));
    add(r, env, "ColorTransfer", |i, _| {
        let index = i.get("source_stats.target_index").map_or(Ok(0), |_| size(i, "source_stats.target_index"))?;
        let (target, reference) = (image(i, "image_target")?, image(i, "image_ref")?);
        out(super::colour::transfer(target, &reference, i.string("method")?, i.string("source_stats")?, index, i.float("strength")? as f32)?)
    });

    // ------------------------------------------------------------- masks
    add(r, env, "LoadImageMask", |i, ctx| {
        let (img, alpha) = encode::decode_image(&read_annotated(ctx.env, i.string("image")?)?)?;
        let c = match i.string("channel")? {
            "red" => 0,
            "green" => 1,
            "blue" => 2,
            _ => return Ok(NodeOutput::one(Value::Mask(alpha))),
        };
        let p = Pixels::of(&img);
        Ok(NodeOutput::one(Pixels::new(p.n, p.h, p.w, 1, p.data.iter().skip(c).step_by(p.c).copied().collect()).mask()))
    });
    for class in ["LoadImageOutput", "WebcamCapture"] {
        add(r, env, class, move |i, ctx| {
            let (img, alpha) = encode::decode_image(&read_annotated(ctx.env, i.string("image")?)?)?;
            Ok(NodeOutput::values(if class == "WebcamCapture" { vec![Value::Image(img)] } else { vec![Value::Image(img), Value::Mask(alpha)] }))
        });
    }
    add(r, env, "FeatherMask", |i, _| {
        let mut m = mask(i, "mask")?;
        let (h, w) = (m.h, m.w);
        let [left, right] = [size(i, "left")?.min(w), size(i, "right")?.min(w)];
        let [top, bottom] = [size(i, "top")?.min(h), size(i, "bottom")?.min(h)];
        for (k, v) in m.data.iter_mut().enumerate() {
            let (y, x) = (k / w % h, k % w);
            for (d, reach) in [(x, left), (w - 1 - x, right), (y, top), (h - 1 - y, bottom)] {
                if d < reach {
                    *v *= ((d + 1) as f64 / reach as f64) as f32;
                }
            }
        }
        Ok(NodeOutput::one(m.mask()))
    });
    add(r, env, "MaskPreview", |i, ctx| {
        let m = mask(i, "mask")?;
        let shown = Pixels::new(m.n, m.h, m.w, 3, m.data.iter().flat_map(|v| [*v; 3]).collect()).batch();
        Ok(NodeOutput { ui: Some(previews(ctx.env, &shown)?), ..NodeOutput::one(m.mask()) })
    });
    add(r, env, "ImageColorToMask", |i, _| {
        let (p, color) = (image(i, "image")?, i.int("color")?);
        if p.c < 3 {
            return Err(input_err("the image needs three channels"));
        }
        let int = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round_ties_even() as i64;
        let data = p.data.chunks_exact(p.c).map(|px| ((int(px[0]) << 16) + (int(px[1]) << 8) + int(px[2]) == color) as u8 as f32).collect();
        Ok(NodeOutput::one(Pixels::new(p.n, p.h, p.w, 1, data).mask()))
    });
    add(r, env, "ImageCropToMask", |i, ctx| crop_to_mask(i, ctx.env.frame_limit));
    add(r, env, "BatchMasksNode", |i, _| {
        let mut all = Vec::new();
        for (_, v) in i.group("masks") {
            let Value::Mask(m) = v else { return Err(input_err("BatchMasksNode takes masks")) };
            all.push(Pixels::of_mask(m));
        }
        let (w, h) = all.first().map(|m| (m.w, m.h)).ok_or_else(|| input_err("no mask is connected"))?;
        let all = all.iter().map(|m| m.upscale(w, h, "bilinear", true)).collect::<Result<Vec<_>, _>>()?;
        Ok(NodeOutput::one(Pixels::concat(&all)?.mask()))
    });

    // ------------------------------------------------------------- the editor's own
    add(r, env, "Painter", |i, ctx| {
        let (img, m) = painter(i, ctx.env)?;
        let img = img.batch();
        Ok(NodeOutput { ui: Some(previews(ctx.env, &img)?), ..NodeOutput::values(vec![Value::Image(img), m.mask()]) })
    });
    add(r, env, "ImageCompare", |i, ctx| {
        let saved = |name: &str| i.opt_image(name)?.map_or(Ok(json!([])), |b| Ok::<_, NodeError>(previews(ctx.env, b)?["images"].take()));
        let ui = json!({ "a_images": saved("image_a")?, "b_images": saved("image_b")? });
        Ok(NodeOutput { ui: Some(ui), ..NodeOutput::empty() })
    });
    add(r, env, "RecordAudio", |i, ctx| {
        let bytes = read_annotated(ctx.env, i.string("audio")?)?;
        Ok(NodeOutput::one(Value::Audio(encode::decode_audio(&ctx.env.ffmpeg, &ctx.env.temp_dir, &bytes)?)))
    });
}

/// The rounding of `pil_to_tensor(tensor_to_pil(image))`.
fn from_8bit(p: Pixels) -> Pixels {
    Pixels { data: from_u8(&to_u8(&p.data)), ..p }
}

/// `wavelet_blur`: 1-2-1, `radius` pixels apart.
pub(super) fn wavelet_blur(p: &Pixels, radius: usize) -> Pixels {
    separable(p, &[0.25, 0.5, 0.25], radius.min((p.w.min(p.h) / 8).max(1)), Edge::Replicate)
}
