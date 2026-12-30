//! Shared host resampling for MiniMax H3 references and AudioConcat.

/// Band-limited sinc interpolation with a Hann window, as in ComfyUI.
pub fn resample(wave: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || from == 0 || wave.is_empty() {
        return wave.to_vec();
    }
    if to == 0 {
        return Vec::new();
    }
    let plan = Plan::new(wave.len(), from, to);
    let mut out = vec![0.; plan.target];
    plan.apply(wave, &mut out);
    out
}

/// H3 expects planar stereo. Write both channels into their final allocation.
#[allow(dead_code)] // Only the native H3 path needs stereo at a fixed rate.
pub(crate) fn stereo_32k(left: &[f32], right: Option<&[f32]>, rate: u32) -> Vec<f32> {
    let plan = Plan::new(left.len(), rate, 32000);
    let mut wave = vec![0.; plan.target * 2];
    let (l, r) = wave.split_at_mut(plan.target);
    plan.apply(left, l);
    match right {
        Some(samples) => plan.apply(samples, r),
        None => r.copy_from_slice(l),
    }
    wave
}

pub(crate) fn output_len(len: usize, from: u32, to: u32) -> usize {
    if from == 0 || from == to || len == 0 {
        return len;
    }
    if to == 0 {
        return 0;
    }
    Plan::new(len, from, to).target
}

struct Plan {
    orig: usize,
    new: usize,
    target: usize,
}

impl Plan {
    fn new(len: usize, from: u32, to: u32) -> Self {
        let (mut a, mut b) = (from, to);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        let (orig, new) = ((from / a) as usize, (to / a) as usize);
        // Match the original f32 rounding of the output length.
        let target = if orig == new { len } else { ((new as f64 * len as f64 / orig as f64) as f32).ceil() as usize };
        Self { orig, new, target }
    }

    fn apply(&self, wave: &[f32], out: &mut [f32]) {
        let Self { orig, new, target } = *self;
        if orig == new {
            out.copy_from_slice(wave);
            return;
        }
        const WIDTH: f64 = 6.0;
        let base = orig.min(new) as f64 * 0.99;
        let width = (WIDTH * orig as f64 / base).ceil() as usize;
        let pi = std::f64::consts::PI;
        let mut row = Vec::new();
        // Each phase repeats every "new" samples. Outside the window the
        // clamped Hann-sinc coefficient rounds to zero in f32. Keep just the
        // active span of one phase, even for relatively prime sample rates.
        for j in 0..new.min(target) {
            let center = (j as u64 * orig as u64 / new as u64) as usize;
            // A phase advances by orig input samples per block. Nothing
            // before the last block's negative offset can reach the input.
            let last_block = (target - 1 - j) / new;
            let start = (center as i64 - width as i64).max(-((last_block * orig) as i64));
            let end = (center + width + 1).min(wave.len());
            row.clear();
            for pos in start..end as i64 {
                let t = (-(j as f64) / new as f64 + pos as f64 / orig as f64) * base;
                let t = t.clamp(-WIDTH, WIDTH);
                let window = (t * pi / WIDTH / 2.0).cos().powi(2);
                let x = t * pi;
                let sinc = if x == 0.0 { 1.0 } else { x.sin() / x };
                row.push((sinc * window * base / orig as f64) as f32);
            }
            let mut offset = start;
            for sample in out[j..].iter_mut().step_by(new) {
                let skip = (-offset).max(0) as usize;
                let first = offset.max(0) as usize;
                *sample = row.iter().skip(skip).zip(wave.iter().skip(first)).map(|(k, v)| v * k).sum();
                offset += orig as i64;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_previous_dense_filter() {
        let samples = [0., 1., -0.5, 0.25, 0., 0., 0., 0., 0., 0., 0., 0.];
        let cases: &[(u32, &[f32])] = &[
            (44100, &[0.31404322, 0.36005047, -0.15280247, 0.14951597, -0.063835025, 0.02591076, -0.0076893102, 0.0011371424, -2.5259384e-5]),
            (48000, &[0.32891503, 0.27349973, -0.08930577, 0.09924174, -0.044354055, 0.017073156, -0.0041484833, 0.00030531298]),
            (96000, &[0.20504831, 0.08187451, -0.01626258, 0.008019705]),
        ];
        for &(rate, expected) in cases {
            let got = resample(&samples, rate, 32000);
            assert_eq!(got.len(), expected.len());
            assert!(got.iter().zip(expected).all(|(x, y)| (x - y).abs() < 1e-6));
        }
    }

    #[test]
    fn coprime_rates_need_only_the_active_filter_window() {
        let out = resample(&[1.; 44101], 44101, 32000);
        assert_eq!(out.len(), 32000);
        assert!(out[20..31980].iter().all(|x| (x - 1.).abs() < 0.002));
    }

    #[test]
    fn stereo_is_planar_and_mono_repeats_the_resampled_channel() {
        assert_eq!(stereo_32k(&[1., 2.], Some(&[3., 4.]), 32000), [1., 2., 3., 4.]);
        let out = stereo_32k(&[0., 1., -0.5, 0.25], None, 16000);
        assert_eq!(out.len(), 16);
        assert!((out[1] - 0.73684174).abs() < 1e-6);
        assert_eq!(out[..8], out[8..]);
    }
}
