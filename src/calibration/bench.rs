//! Small synthetic operations with the same launchers, layouts and scratch allocator as inference.
use super::policy::*;
use crate::cuda::{self, DevBuf, Event, PinnedBuf, Stream};
use crate::ffi::*;
use anyhow::{ensure, Context, Result};
use half::{bf16, f16};

extern "C" {
    fn gpu_default_tile(m: i64, n: i64, k: i64) -> i32;
    fn gpu_calibration_tile(a: P, w: P, xs: P, ws: P, d: PM, m: i64, n: i64, k: i64, config: i32, stream: PM) -> i32;
    fn cudaMemsetAsync(ptr: PM, value: i32, len: usize, stream: PM) -> i32;
}

const ROUNDS: usize = 7;
const REPEATS: usize = 3;

// Rotate the first candidate each round so clock changes don't systematically favour the last tile.
fn time(st: &Stream, variants: &[i32], mut launch: impl FnMut(i32) -> Result<()>) -> Result<Vec<f64>> {
    let (start, end) = (Event::timing()?, Event::timing()?);
    let mut samples = vec![[0.0; ROUNDS]; variants.len()];
    for &v in variants {
        launch(v)?;
        launch(v)?;
    }
    st.sync()?;
    for round in 0..ROUNDS {
        for j in 0..variants.len() {
            let i = (j + round) % variants.len();
            start.record(st)?;
            for _ in 0..REPEATS {
                launch(variants[i])?;
            }
            end.record(st)?;
            end.sync()?;
            samples[i][round] = end.elapsed_ms(&start)? as f64 / REPEATS as f64;
        }
    }
    Ok(samples
        .into_iter()
        .map(|mut a| {
            a.sort_by(f64::total_cmp);
            a[ROUNDS / 2]
        })
        .collect())
}

fn upload(st: &Stream, bytes: &[u8]) -> Result<DevBuf> {
    let b = DevBuf::alloc(bytes.len())?;
    b.upload(0, bytes, st)?;
    Ok(b)
}

fn random(mut seed: u32) -> impl Iterator<Item = u8> {
    std::iter::from_fn(move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        Some(seed as u8)
    })
}

fn floats(st: &Stream, count: usize, seed: u32, dt: i32) -> Result<DevBuf> {
    let bytes: Vec<_> = random(seed)
        .take(count)
        .flat_map(|x| {
            let a = (x as i8) as f32 / 128.;
            if dt == DT_F16 {
                f16::from_f32(a).to_le_bytes()
            } else {
                bf16::from_f32(a).to_le_bytes()
            }
        })
        .collect();
    upload(st, &bytes)
}

fn read(st: &Stream, d: &DevBuf, len: usize) -> Result<Vec<u8>> {
    let mut bytes = vec![0; len];
    d.download(0, &mut bytes, st)?;
    Ok(bytes)
}

fn check_output(st: &Stream, d: &DevBuf, dt: i32) -> Result<()> {
    let bytes = read(st, d, d.size())?;
    let mut nonzero = false;
    for pair in bytes.chunks_exact(2) {
        let bits = [pair[0], pair[1]];
        let v = if dt == DT_F16 { f16::from_le_bytes(bits).to_f32() } else { bf16::from_le_bytes(bits).to_f32() };
        ensure!(v.is_finite(), "non-finite benchmark output");
        nonzero |= v != 0.;
    }
    ensure!(nonzero, "empty benchmark output");
    Ok(())
}

fn dense(st: &Stream, cc: i32) -> Result<(f64, f64, Option<f64>)> {
    const D: i64 = 2048;
    let count = (D * D) as usize;
    let out = DevBuf::alloc(count * 2)?;
    let a = floats(st, count, 1, DT_F16)?;
    let w = floats(st, count, 2, DT_F16)?;
    let gemm = |a: &DevBuf, w: &DevBuf, dt| {
        ok(
            unsafe { gpu_gemm(a.ptr(), D, w.ptr(), D, out.ptr(), D, null(), D, D, D, 1, dt, dt, 1., 0., st.raw()) },
            "dense calibration",
        )
    };
    // Ramp up from idle before recording FP16 throughput. Synchronize in small batches.
    gemm(&a, &w, DT_F16)?;
    st.sync()?;
    let warmup = std::time::Instant::now();
    while warmup.elapsed().as_millis() < 400 {
        for _ in 0..8 {
            gemm(&a, &w, DT_F16)?;
        }
        st.sync()?;
    }
    let fp16 = time(st, &[0], |_| gemm(&a, &w, DT_F16))?[0];
    check_output(st, &out, DT_F16)?;
    let a = floats(st, count, 1, DT_BF16)?;
    let w = floats(st, count, 2, DT_BF16)?;
    let modes: &[i32] = if cc == 75 { &[0, 1] } else { &[0] };
    let run = |shortcut| {
        ok(unsafe { gpu_set_fp16_shortcuts(shortcut) }, "select FP16 shortcuts")?;
        gemm(&a, &w, DT_BF16)
    };
    for &mode in modes {
        run(mode)?;
        check_output(st, &out, DT_BF16)?;
    }
    let ms = time(st, modes, run)?;
    ok(unsafe { gpu_set_fp16_shortcuts(0) }, "reset FP16 shortcuts")?;
    println!(
        "2048³ FP16 with FP32 sums: {fp16:.3} ms ({:.2} TFLOP/s), BF16: {:.3} ms",
        2. * (D as f64).powi(3) / fp16 / 1e9,
        ms[0]
    );
    if let Some(t) = ms.get(1) {
        println!("Scaled FP16 including conversions: {t:.3} ms");
    }
    Ok((fp16, ms[0], ms.get(1).copied()))
}

fn attention(st: &Stream) -> Result<(f64, f64)> {
    let (l, h, d) = (2048i32, 8i32, 128i64);
    let r = h as i64 * d;
    let b = l as i64 * r;
    let scale = 1. / (d as f32).sqrt();
    let q = floats(st, b as usize, 11, DT_BF16)?;
    let k = floats(st, b as usize, 12, DT_BF16)?;
    let v = floats(st, b as usize, 13, DT_BF16)?;
    let out = DevBuf::alloc(2 * b as usize)?;
    let bytes = unsafe { gpu_int8_attn_workspace(1, h, h, l, l) };
    ensure!(bytes > 0, "INT8 attention unavailable");
    let ws = DevBuf::alloc(bytes.max((l * h * 4) as i64) as usize)?;
    let run = |mode| unsafe {
        if mode == 0 {
            ok(
                gpu_flash_attn(
                    q.ptr(),
                    k.ptr(),
                    v.ptr(),
                    out.ptr(),
                    ws.ptr(),
                    1,
                    l,
                    l,
                    h,
                    h,
                    b,
                    r,
                    d,
                    b,
                    r,
                    d,
                    b,
                    r,
                    d,
                    b,
                    r,
                    d,
                    scale,
                    0,
                    st.raw(),
                ),
                "flash attention",
            )
        } else {
            ok(
                gpu_int8_attn(
                    q.ptr(),
                    k.ptr(),
                    v.ptr(),
                    out.ptr(),
                    ws.ptr(),
                    1,
                    l,
                    l,
                    h,
                    h,
                    b,
                    r,
                    d,
                    b,
                    r,
                    d,
                    b,
                    r,
                    d,
                    b,
                    r,
                    d,
                    scale,
                    st.raw(),
                ),
                "INT8 attention",
            )
        }
    };
    for mode in [0, 1] {
        run(mode)?;
        check_output(st, &out, DT_BF16)?;
    }
    let ms = time(st, &[0, 1], run)?;
    println!("2048 tokens, 8 heads × 128: flash {:.3} ms, INT8 {:.3} ms", ms[0], ms[1]);
    Ok((ms[0], ms[1]))
}

fn convolution(st: &Stream) -> Result<f64> {
    let x = floats(st, 64 * 64 * 128, 5, DT_BF16)?;
    let w = floats(st, 128 * 128 * 9, 6, DT_BF16)?;
    let y = DevBuf::alloc(x.size())?;
    let ms = time(st, &[0], |_| {
        ok(unsafe { gpu_conv2d(x.ptr(), w.ptr(), null(), y.ptr(), 1, 64, 64, 128, 128, 3, st.raw()) }, "VAE convolution")
    })?[0];
    check_output(st, &y, DT_BF16)?;
    println!("64×64, 128 channels, 3×3 convolution: {ms:.3} ms");
    Ok(ms)
}

fn transfer(st: &Stream) -> Result<f64> {
    const BYTES: usize = 16 << 20;
    let src = PinnedBuf::alloc(BYTES)?;
    ensure!(src.is_pinned(), "calibration needs 16 MiB of pinned memory");
    let dst = DevBuf::alloc(BYTES)?;
    let ms = time(st, &[0], |_| dst.upload_pinned(0, &src, 0, BYTES, st))?[0];
    println!("16 MiB pinned upload: {ms:.3} ms ({:.2} GB/s)", BYTES as f64 / ms / 1e6);
    Ok(ms)
}

fn projections(st: &Stream, cc: i32) -> Result<Vec<Projection>> {
    let mut results = Vec::new();
    let max_m = *ROWS.iter().max().unwrap() as usize;
    for &(n, k) in PROJECTIONS {
        let a = upload(st, &random(19).take(max_m * k as usize).collect::<Vec<_>>())?;
        let w = upload(st, &random(31).take((n * k) as usize).collect::<Vec<_>>())?;
        let scales = upload(
            st,
            &random(73)
                .take(max_m.max(n as usize))
                .flat_map(|x| ((1. + x as f32) / 32768.).to_le_bytes())
                .collect::<Vec<_>>(),
        )?;
        let out = DevBuf::alloc(2 * max_m * n as usize)?;
        for &m in ROWS {
            let bytes = (m * n * 2) as usize;
            let run = |config| unsafe {
                if config == -1 {
                    gpu_int8_gemm(
                        a.ptr(),
                        w.ptr(),
                        scales.ptr(),
                        scales.ptr(),
                        null(),
                        out.ptr(),
                        m,
                        n,
                        k,
                        DT_BF16,
                        st.raw(),
                    )
                } else {
                    gpu_calibration_tile(a.ptr(), w.ptr(), scales.ptr(), scales.ptr(), out.ptr(), m, n, k, config, st.raw())
                }
            };
            ok(run(-1), "default INT8 projection")?;
            let reference = read(st, &out, bytes)?;
            ensure!(reference.iter().any(|&x| x != 0), "empty INT8 reference");
            let mut variants = vec![-1];
            let mut actual = vec![0; bytes];
            let default = unsafe { gpu_default_tile(m, n, k) };
            ensure!(configs(cc).contains(&default), "missing INT8 kernel for sm_{cc}");
            for &config in configs(cc) {
                if config == default {
                    continue;
                }
                cuda::check(unsafe { cudaMemsetAsync(out.ptr(), 255, bytes, st.raw()) }, "clear projection")?;
                let status = run(config);
                if status == -402 {
                    continue;
                }
                ok(status, "candidate INT8 projection")?;
                out.download(0, &mut actual, st)?;
                ensure!(actual == reference, "INT8 tile {config} differs from default for {m}×{n}×{k}");
                variants.push(config);
            }
            let ms = time(st, &variants, |config| ok(run(config), "time INT8 projection"))?;
            let mut p = Projection { m, n, k, default_ms: ms[0], tiles_ms: variants.into_iter().zip(ms).skip(1).collect() };
            // Confirm the best candidate in a separate head-to-head race. A single noisy sweep
            // (especially one with many candidates) should not change dispatch.
            while let Some(tile) = p.winner() {
                let pair = time(st, &[-1, tile], |config| ok(run(config), "confirm INT8 tile"))?;
                if pair[1] < pair[0] * 0.95 {
                    break;
                }
                p.tiles_ms.retain(|&(id, _)| id != tile);
            }
            if let Some(tile) = p.winner() {
                println!(
                    "INT8 {m}×{n}×{k}: {:.3} ms → {:.3} ms (tile {tile})",
                    p.default_ms,
                    p.tiles_ms.iter().find(|v| v.0 == tile).unwrap().1
                );
            }
            results.push(p);
        }
    }
    Ok(results)
}

pub(super) fn run(device: Device) -> Result<Profile> {
    let st = Stream::new()?;
    ok(unsafe { gpu_blas_init(64 << 20) }, "calibration cuBLASLt")?;
    let (fp16_ms, bf16_ms, shortcut_ms) = dense(&st, device.cc).context("dense projection benchmark")?;
    let (flash_ms, int8_attention_ms) = attention(&st)?;
    let conv_ms = convolution(&st)?;
    let upload_ms = transfer(&st)?;
    let projections = projections(&st, device.cc)?;
    Ok(Profile {
        version: VERSION,
        device,
        fp16_ms,
        bf16_ms,
        shortcut_ms,
        flash_ms,
        int8_attention_ms,
        conv_ms,
        upload_ms,
        projections,
    })
}
