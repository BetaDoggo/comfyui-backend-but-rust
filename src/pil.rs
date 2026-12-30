//! PIL's picture resizing, for the models whose own code prepares pictures with it.

/// PIL's `Image.resize` of RGB8 [h][w][3] with `filter`, zero beyond `support`: separable, the filter widened by the
/// scale when shrinking, 22-bit fixed-point weights, rows first and the intermediate kept in 8 bits.
pub fn pil_resize(rgb: &[u8], w: usize, h: usize, ow: usize, oh: usize, support: f64, filter: impl Fn(f64) -> f64) -> Vec<u8> {
    const BITS: u32 = 22;
    // (first input, weights) of each output
    let coeffs = |inp: usize, out: usize| -> Vec<(usize, Vec<i64>)> {
        let scale = inp as f64 / out as f64;
        let fs = scale.max(1.0);
        let support = support * fs;
        (0..out)
            .map(|xx| {
                let center = (xx as f64 + 0.5) * scale;
                let xmin = ((center - support + 0.5) as i64).max(0) as usize;
                let xmax = ((center + support + 0.5) as i64).min(inp as i64) as usize;
                let mut k: Vec<f64> = (xmin..xmax).map(|x| filter((x as f64 - center + 0.5) / fs)).collect();
                let ww: f64 = k.iter().sum();
                if ww != 0.0 {
                    k.iter_mut().for_each(|v| *v /= ww);
                }
                let fixed = k.iter().map(|&v| if v < 0.0 { (-0.5 + v * (1u64 << BITS) as f64) as i64 } else { (0.5 + v * (1u64 << BITS) as f64) as i64 }).collect();
                (xmin, fixed)
            })
            .collect()
    };
    let clip = |ss: i64| -> u8 { (ss >> BITS).clamp(0, 255) as u8 };
    let round = 1i64 << (BITS - 1);
    let mut mid = rgb.to_vec();
    if ow != w {
        let cs = coeffs(w, ow);
        mid = vec![0u8; h * ow * 3];
        for y in 0..h {
            for (x, (x0, k)) in cs.iter().enumerate() {
                for c in 0..3 {
                    let ss: i64 = round + k.iter().enumerate().map(|(i, &kv)| rgb[(y * w + x0 + i) * 3 + c] as i64 * kv).sum::<i64>();
                    mid[(y * ow + x) * 3 + c] = clip(ss);
                }
            }
        }
    }
    if oh == h {
        return mid;
    }
    let cs = coeffs(h, oh);
    let mut out = vec![0u8; oh * ow * 3];
    for (y, (y0, k)) in cs.iter().enumerate() {
        for x in 0..ow {
            for c in 0..3 {
                let ss: i64 = round + k.iter().enumerate().map(|(i, &kv)| mid[((y0 + i) * ow + x) * 3 + c] as i64 * kv).sum::<i64>();
                out[(y * ow + x) * 3 + c] = clip(ss);
            }
        }
    }
    out
}

/// [`pil_resize`] with PIL's `LANCZOS` filter.
pub fn pil_lanczos(rgb: &[u8], w: usize, h: usize, ow: usize, oh: usize) -> Vec<u8> {
    let sinc = |x: f64| if x == 0.0 { 1.0 } else { (x * std::f64::consts::PI).sin() / (x * std::f64::consts::PI) };
    pil_resize(rgb, w, h, ow, oh, 3.0, |x| if (-3.0..3.0).contains(&x) { sinc(x) * sinc(x / 3.0) } else { 0.0 })
}
