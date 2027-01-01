//! ComfyUI's tiled VAE (`comfy.utils.tiled_scale`) for pictures: a latent or a picture in overlapping tiles, each through
//! the VAE alone, blended with linear ramps over the overlaps. SeedVR2's VAE tiles as its own model code does
//! ([`crate::seedvr_vae`]).

use anyhow::Result;

/// `VAEDecodeTiled` and `VAEEncodeTiled`'s tile size and overlap, in pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tiles {
    pub size: usize,
    pub overlap: usize,
}

/// How ComfyUI tiles a VAE.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Passes {
    /// A video VAE's (Qwen Image's and Ming-Image's): square tiles once.
    One,
    /// An image VAE's: the mean of square tiles, tiles half as wide and twice as high, and the other way round.
    Three,
}

impl Passes {
    /// (height, width) of each pass's tiles, for tiles of `t`.
    fn tiles(self, t: usize) -> Vec<(usize, usize)> {
        match self {
            Passes::One => vec![(t, t)],
            Passes::Three => vec![(t, t), (t * 2, t / 2), (t / 2, t * 2)],
        }
    }
}

/// The scale from a tile's input to its output.
#[derive(Clone, Copy)]
enum Scale {
    Up(usize),
    Down(usize),
}

impl Scale {
    fn of(self, v: usize) -> usize {
        match self {
            Scale::Up(s) => v * s,
            Scale::Down(s) => v / s,
        }
    }
}

/// `tiled_scale_multidim`'s tile starts along a side of `n`.
fn starts(n: usize, tile: usize, overlap: usize) -> Vec<usize> {
    if n <= tile { vec![0] } else { (0..n - overlap).step_by(tile - overlap).collect() }
}

/// `tiled_scale_multidim`'s mask along one side of a tile's output.
fn ramp(n: usize, feather: usize) -> Vec<f32> {
    let mut m = vec![1f32; n];
    if feather < n {
        for t in 0..feather {
            let a = (t + 1) as f32 / feather as f32;
            m[t] *= a;
            m[n - 1 - t] *= a;
        }
    }
    m
}

/// One pass over an `h` x `w` input: `run(y, x, h, w)` is a tile's output, [h][w][c] interleaved. Adds the blend to `sum`.
fn pass(h: usize, w: usize, (th, tw): (usize, usize), overlap: usize, scale: Scale, c: usize, sum: &mut [f32],
    run: &mut dyn FnMut(usize, usize, usize, usize) -> Result<Vec<f32>>) -> Result<()> {
    let px = blended(h, w, (th, tw), overlap, scale, c, run)?;
    sum.iter_mut().zip(&px).for_each(|(a, b)| *a += b);
    Ok(())
}

// Single-pass pixel upscalers can return this buffer directly, without a second full-resolution RGB allocation.
fn blended(h: usize, w: usize, (th, tw): (usize, usize), overlap: usize, scale: Scale, c: usize,
    run: &mut dyn FnMut(usize, usize, usize, usize) -> Result<Vec<f32>>) -> Result<Vec<f32>> {
    if h <= th && w <= tw {
        return run(0, 0, h, w);
    }
    let (oh, ow) = (scale.of(h), scale.of(w));
    let mut out = vec![0f32; oh * ow * c];
    let mut div = vec![0f32; oh * ow];
    for &y in &starts(h, th, overlap) {
        for &x in &starts(w, tw, overlap) {
            let (ih, iw) = (th.min(h - y), tw.min(w - x));
            let px = run(y, x, ih, iw)?;
            let (ph, pw, py, px0) = (scale.of(ih), scale.of(iw), scale.of(y), scale.of(x));
            let feather = scale.of(overlap);
            let (my, mx) = (ramp(ph, feather), ramp(pw, feather));
            for r in 0..ph {
                let at = (py + r) * ow + px0;
                for i in 0..pw {
                    let m = my[r] * mx[i];
                    div[at + i] += m;
                    for k in 0..c {
                        out[(at + i) * c + k] += px[(r * pw + i) * c + k] * m;
                    }
                }
            }
        }
    }
    for (pixel, d) in out.chunks_exact_mut(c).zip(div) {
        pixel.iter_mut().for_each(|v| *v /= d);
    }
    Ok(out)
}

const UPSCALE_OVERLAP: usize = 32;

pub(crate) fn upscale_tiles(h: usize, w: usize, tile: usize) -> usize {
    starts(h, tile, UPSCALE_OVERLAP).len() * starts(w, tile, UPSCALE_OVERLAP).len()
}

/// Interleaved RGB, clamped by the upscaler only after blending.
pub(crate) fn upscale(h: usize, w: usize, factor: usize, tile: usize,
    run: &mut dyn FnMut(usize, usize, usize, usize) -> Result<Vec<f32>>) -> Result<Vec<f32>> {
    blended(h, w, (tile, tile), UPSCALE_OVERLAP, Scale::Up(factor), 3, run)
}

/// The tile size and overlap ComfyUI's nodes and VAE use for `t`, in input units, or an error for tiles its passes
/// can't step.
fn check(t: Tiles, unit: usize, passes: Passes) -> Result<(usize, usize)> {
    let (tile, overlap) = (t.size / unit, t.overlap / unit);
    let least = passes.tiles(tile).iter().map(|&(a, b)| a.min(b)).min().unwrap_or(0);
    if overlap >= least {
        return Err(crate::lora::Unsupported(format!("VAE tiles of {} pixels overlapping by {}: this VAE's narrowest tiles are {} pixels",
            t.size, t.overlap, least * unit)).into());
    }
    Ok((tile, overlap))
}

/// `VAEDecodeTiled`: a planar latent [ch][lh][lw] through `run(latent, lh, lw)`, which gives a tile's `out_ch` channel
/// 8-bit picture `scale` times its size.
#[allow(clippy::too_many_arguments)]
pub fn decode(latent: &[f32], ch: usize, lh: usize, lw: usize, scale: usize, out_ch: usize, t: Tiles, passes: Passes,
    run: &mut dyn FnMut(&[f32], usize, usize) -> Result<Vec<u8>>) -> Result<Vec<u8>> {
    // the node's own clamp
    let t = Tiles { overlap: if t.size < t.overlap * 4 { t.size / 4 } else { t.overlap }, ..t };
    let (tile, overlap) = check(t, scale, passes)?;
    let mut sum = vec![0f32; lh * scale * lw * scale * out_ch];
    let shapes = passes.tiles(tile);
    for &shape in &shapes {
        pass(lh, lw, shape, overlap, Scale::Up(scale), out_ch, &mut sum, &mut |y, x, h, w| {
            let mut sub = Vec::with_capacity(ch * h * w);
            for c in 0..ch {
                for r in y..y + h {
                    sub.extend_from_slice(&latent[(c * lh + r) * lw + x..][..w]);
                }
            }
            Ok(run(&sub, h, w)?.into_iter().map(f32::from).collect())
        })?;
    }
    let n = shapes.len() as f32;
    Ok(sum.into_iter().map(|v| (v / n).round() as u8).collect())
}

/// `VAEEncodeTiled`: an interleaved picture [h][w][ch], both sides multiples of `scale`, through `run(pixels, h, w)`,
/// which gives a tile's planar latent of `out_ch` channels.
#[allow(clippy::too_many_arguments)]
pub fn encode(pixels: &[f32], ch: usize, h: usize, w: usize, scale: usize, out_ch: usize, t: Tiles, passes: Passes,
    run: &mut dyn FnMut(&[f32], usize, usize) -> Result<Vec<f32>>) -> Result<Vec<f32>> {
    let (tile, overlap) = check(t, 1, passes)?;
    let shapes = passes.tiles(tile);
    if overlap % scale != 0 || shapes.iter().any(|(a, b)| a % scale != 0 || b % scale != 0) {
        return Err(crate::lora::Unsupported(format!("VAE Encode in tiles of {tile} pixels overlapping by {overlap} (this VAE's tiles are multiples of {scale})")).into());
    }
    let p = (h / scale) * (w / scale);
    let mut sum = vec![0f32; p * out_ch];
    for &shape in &shapes {
        pass(h, w, shape, overlap, Scale::Down(scale), out_ch, &mut sum, &mut |y, x, th, tw| {
            let mut sub = Vec::with_capacity(th * tw * ch);
            for r in y..y + th {
                sub.extend_from_slice(&pixels[(r * w + x) * ch..][..tw * ch]);
            }
            let z = run(&sub, th, tw)?;
            let q = z.len() / out_ch;
            Ok((0..q).flat_map(|i| (0..out_ch).map(move |c| (c, i))).map(|(c, i)| z[c * q + i]).collect())
        })?;
    }
    let n = shapes.len() as f32;
    Ok((0..out_ch).flat_map(|c| (0..p).map(move |i| (c, i))).map(|(c, i)| sum[i * out_ch + c] / n).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tiles that each give what the whole does blend back to the whole, wherever the seams fall.
    #[test]
    fn a_local_function_is_unchanged_by_tiling() {
        let (lh, lw, s) = (37, 53, 8);
        let latent: Vec<f32> = (0..2 * lh * lw).map(|i| (i * 7919 % 256) as f32).collect();
        let nearest = |z: &[f32], h: usize, w: usize| -> Vec<u8> {
            (0..h * s * w * s).flat_map(|i| [0, 1].map(|c| z[(c * h + i / (w * s) / s) * w + i % (w * s) / s] as u8)).collect()
        };
        let whole = nearest(&latent, lh, lw);
        for passes in [Passes::One, Passes::Three] {
            for (size, overlap) in [(64, 0), (128, 32), (128, 64), (256, 64), (4096, 64)] {
                let got = decode(&latent, 2, lh, lw, s, 2, Tiles { size, overlap }, passes, &mut |z, h, w| Ok(nearest(z, h, w))).unwrap();
                assert!(got == whole, "{passes:?} {size} {overlap}");
            }
        }
    }

    #[test]
    fn encoding_in_tiles_matches_the_whole() {
        let (h, w, s) = (304, 432, 16);
        let px: Vec<f32> = (0..h * w * 3).map(|i| (i * 7919 % 1000) as f32 / 1000.0).collect();
        let corner = |p: &[f32], h: usize, w: usize| -> Vec<f32> {
            (0..3).flat_map(|c| (0..h / s).flat_map(move |y| (0..w / s).map(move |x| (c, y, x)))).map(|(c, y, x)| p[(y * s * w + x * s) * 3 + c]).collect()
        };
        let whole = corner(&px, h, w);
        for passes in [Passes::One, Passes::Three] {
            let got = encode(&px, 3, h, w, s, 3, Tiles { size: 128, overlap: 32 }, passes, &mut |p, h, w| Ok(corner(p, h, w))).unwrap();
            assert_eq!(got.len(), whole.len());
            assert!(got.iter().zip(&whole).all(|(a, b)| (a - b).abs() < 1e-5), "{passes:?}");
        }
    }

    /// The numbers `comfy.utils.tiled_scale(x, f, 8, 8, 4, upscale_amount=1, out_channels=1)` gives for a tile function
    /// that depends on the tile, x = 0..12 in one row and f(tile) = tile - tile[0].
    #[test]
    fn overlaps_blend_as_tiled_scale_does() {
        let x: Vec<f32> = (0..12).map(|v| v as f32).collect();
        let mut out = vec![0f32; 12];
        pass(1, 12, (8, 8), 4, Scale::Up(1), 1, &mut out, &mut |_, x0, _, w| Ok((0..w).map(|i| x[x0 + i] - x[x0]).collect())).unwrap();
        // tiles start at 0 and 4; over the overlap (4..8) the first falls 1, .75, .5, .25 as the second rises
        let want = [0.0, 1.0, 2.0, 3.0, 3.2, 3.4, 3.6, 3.8, 4.0, 5.0, 6.0, 7.0];
        for (a, b) in out.iter().zip(want) {
            assert!((a - b).abs() < 1e-5, "{out:?}");
        }
    }

    #[test]
    fn tiles_no_pass_can_step_are_refused() {
        let run = &mut |_: &[f32], _: usize, _: usize| -> Result<Vec<f32>> { unreachable!() };
        assert!(encode(&[0.0; 3 * 128 * 128], 3, 128, 128, 16, 1, Tiles { size: 64, overlap: 64 }, Passes::Three, run).is_err());
        assert!(encode(&[0.0; 3 * 128 * 128], 3, 128, 128, 16, 1, Tiles { size: 64, overlap: 64 }, Passes::One, run).is_err());
    }
}
