//! Shared CPU interpolation weights for channel-first latents and interleaved image batches.

/// torch's `area_pixel_compute_source_index` without `align_corners`, with the scale `in / out`
/// in f32 as on the CPU.
fn source_index(scale: f32, dst: usize, cubic: bool) -> f32 {
    let src = scale * (dst as f32 + 0.5) - 0.5;
    if !cubic && src < 0.0 { 0.0 } else { src }
}

/// One axis of a separable resize: for each output index, (input index, weight) pairs.
pub(super) type Taps = Vec<Vec<(usize, f32)>>;

pub(super) fn taps(input: usize, output: usize, method: &str) -> Taps {
    let scale = input as f32 / output as f32;
    (0..output)
        .map(|i| match method {
            "nearest-exact" => vec![((((i as f32 + 0.5) * scale).floor() as usize).min(input - 1), 1.0)],
            "bilinear" => {
                let real = source_index(scale, i, false);
                let index = (real.floor() as usize).min(input - 1);
                let lambda = (real - index as f32).clamp(0.0, 1.0);
                let next = if index < input - 1 { index + 1 } else { index };
                vec![(index, 1.0 - lambda), (next, lambda)]
            }
            "area" => {
                // adaptive_avg_pool2d
                let (start, end) = (i * input / output, ((i + 1) * input).div_ceil(output));
                let w = 1.0 / (end - start) as f32;
                (start..end).map(|k| (k, w)).collect()
            }
            "bicubic" => {
                let real = source_index(scale, i, true);
                let index = real.floor();
                let t = real - index;
                const A: f32 = -0.75;
                let near = |x: f32| ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
                let far = |x: f32| ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A;
                let weights = [far(t + 1.0), near(t), near(1.0 - t), far(2.0 - t)];
                (0..4).map(|j| ((index as i64 - 1 + j as i64).clamp(0, input as i64 - 1) as usize, weights[j])).collect()
            }
            _ => unreachable!("checked by interpolate"),
        })
        .collect()
}
