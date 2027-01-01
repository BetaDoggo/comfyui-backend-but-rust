//! Kernels whose tiles depend on the GPU's shared memory (64 KB a block on an RTX 20-series), and the int8 GEMM that
//! runs some rows at a time there. Needs a CUDA GPU.
use diffusion::cuda::{self, DevBuf, Stream};
use diffusion::ffi::*;
use diffusion::lora::Unsupported;
use diffusion::pipeline::{Generator, LoadOptions};
use half::{bf16, f16};
use std::path::{Path, PathBuf};

fn random(n: usize, seed: &mut u32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *seed as i32 as f32 / 2147483648.0
        })
        .collect()
}

fn upload(bytes: &[u8], st: &Stream) -> DevBuf {
    let b = DevBuf::alloc(bytes.len()).unwrap();
    b.upload(0, bytes, st).unwrap();
    b
}

fn bf16_bytes(x: &[f32]) -> Vec<u8> {
    x.iter().flat_map(|&v| bf16::from_f32(v).to_le_bytes()).collect()
}

fn read(buf: &DevBuf, st: &Stream) -> Vec<u8> {
    let mut b = vec![0; buf.size()];
    buf.download(0, &mut b, st).unwrap();
    st.sync().unwrap();
    b
}

fn bf16s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2).map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect()
}

/// More rows than the accumulators hold at once below sm_80 (1024 at this width), against the product worked out here.
#[test]
fn int8_gemm_is_exact_past_one_group_of_rows() {
    cuda::init(0).unwrap();
    let st = Stream::new().unwrap();
    let (m, n, k) = (2300usize, 8192usize, 256usize);
    let mut seed = 5;
    let codes = |x: Vec<f32>| -> Vec<i8> { x.iter().map(|v| (v * 127.0) as i8).collect() };
    let (a, w) = (codes(random(m * k, &mut seed)), codes(random(n * k, &mut seed)));
    let pos = |x: Vec<f32>| -> Vec<f32> { x.iter().map(|v| (v.abs() + 0.1) * 0.01).collect() };
    let (xs, ws) = (pos(random(m, &mut seed)), pos(random(n, &mut seed)));
    let small = |x: Vec<f32>| -> Vec<f32> { x.iter().map(|&v| bf16::from_f32(v).to_f32()).collect() };
    let (bias, gate, resid) = (small(random(n, &mut seed)), small(random(n, &mut seed)), small(random(m * n, &mut seed)));
    let bytes = |x: &[i8]| -> Vec<u8> { x.iter().map(|&v| v as u8).collect() };
    let f32s = |x: &[f32]| -> Vec<u8> { x.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let (da, dw) = (upload(&bytes(&a), &st), upload(&bytes(&w), &st));
    let (dx, ds) = (upload(&f32s(&xs), &st), upload(&f32s(&ws), &st));
    let (db, dg, dr) = (upload(&bf16_bytes(&bias), &st), upload(&bf16_bytes(&gate), &st), upload(&bf16_bytes(&resid), &st));
    let out = DevBuf::alloc(m * n * 2).unwrap();
    for with_resid in [false, true] {
        let rc = unsafe {
            if with_resid {
                gpu_int8_gemm_residual(da.ptr(), dw.ptr(), dx.ptr(), ds.ptr(), db.ptr(), dg.ptr(), dr.ptr(), out.ptr(), m as i64, n as i64,
                    k as i64, DT_BF16, st.raw())
            } else {
                gpu_int8_gemm(da.ptr(), dw.ptr(), dx.ptr(), ds.ptr(), db.ptr(), out.ptr(), m as i64, n as i64, k as i64, DT_BF16, st.raw())
            }
        };
        assert_eq!(rc, 0);
        let got = bf16s(&read(&out, &st));
        // the first and last rows, and both sides of each group's edge
        for r in [0, 1, 1023, 1024, 1025, 2047, 2048, 2049, m - 1] {
            for c in 0..n {
                let acc: i32 = (0..k).map(|j| a[r * k + j] as i32 * w[c * k + j] as i32).sum();
                let mut want = bf16::from_f32(acc as f32 * xs[r] * ws[c] + bias[c]).to_f32();
                if with_resid {
                    want = bf16::from_f32(want * gate[c] + resid[r * n + c]).to_f32();
                }
                assert_eq!(got[r * n + c], want, "row {r}, column {c}, residual {with_resid}");
            }
        }
    }
}

/// Int8 attention past 1024 keys, where head dim 256 takes smaller tiles with 64 KB of shared memory, against exact
/// attention: as close at 256 (Ideogram 4.6) as at 128.
#[test]
fn int8_attention_is_near_exact_at_each_head_width() {
    cuda::init(0).unwrap();
    let st = Stream::new().unwrap();
    let (l, h) = (1500usize, 4usize);
    for d in [128usize, 256] {
        let row = 3 * h * d;
        let mut seed = 11;
        let x: Vec<f32> = random(l * row, &mut seed).iter().map(|v| v * 2.0).collect();
        let x = upload(&bf16_bytes(&x), &st);
        let (q, k, v) = (x.ptr(), x.at(h * d * 2), x.at(2 * h * d * 2));
        let (exact, ours) = (DevBuf::alloc(l * h * d * 2).unwrap(), DevBuf::alloc(l * h * d * 2).unwrap());
        let scale = 1.0 / (d as f32).sqrt();
        let (li, hi, di, r, hs) = (l as i32, h as i32, d as i32, row as i64, d as i64);
        let ws = DevBuf::alloc(unsafe { gpu_int8_attn_workspace_d(1, hi, hi, li, li, di) } as usize).unwrap();
        unsafe {
            assert_eq!(gpu_attn_small(DT_BF16, q, r, k, v, r, hi, hi, di, li, li, exact.ptr(), (h * d) as i64, scale, 0, st.raw()), 0);
            assert_eq!(gpu_int8_attn_d(q, k, v, ours.ptr(), ws.ptr(), 1, li, li, hi, hi, di, 0, r, hs, 0, r, hs, 0, r, hs, 0, (h * d) as i64, hs,
                scale, st.raw()), 0, "head dim {d}");
        }
        let (a, b) = (bf16s(&read(&exact, &st)), bf16s(&read(&ours, &st)));
        let power: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum();
        let error: f64 = a.iter().zip(&b).map(|(&x, &y)| ((x - y) as f64).powi(2)).sum();
        let rel = (error / power).sqrt();
        eprintln!("head dim {d}: {:.2}% from exact attention", rel * 100.0);
        assert!(rel < 0.05, "head dim {d}: {rel}");
    }
}

/// Pixal3D's neighbourhood attention at its own size, on the process' first call: zero queries average the 9x9 window,
/// so values of one come out as the share of the window inside the picture.
#[test]
fn naf_attention_runs_on_its_first_call() {
    cuda::init(0).unwrap();
    let st = Stream::new().unwrap();
    let (h, up, dv) = (12usize, 4usize, 256usize);
    let hh = h * up;
    let q = upload(&vec![0; hh * hh * 256 * 2], &st);
    let k = upload(&vec![0; h * h * 256 * 2], &st);
    let one: Vec<u8> = (0..h * h * 4 * dv).flat_map(|_| f16::ONE.to_le_bytes()).collect();
    let v = upload(&one, &st);
    let out = DevBuf::alloc(hh * hh * 4 * dv * 2).unwrap();
    let rc = unsafe { gpu_naf_attn(q.ptr(), k.ptr(), v.ptr(), out.ptr(), hh as i32, hh as i32, h as i32, h as i32, dv as i32, st.raw()) };
    assert_eq!(rc, 0);
    let got = read(&out, &st);
    let inside = |c: usize| (c + 4).min(h - 1) - c.saturating_sub(4) + 1;
    for y in 0..hh {
        for x in 0..hh {
            let want = (inside(y / up) * inside(x / up)) as f32 / 81.0;
            let at = ((y * hh + x) * 4 * dv + (y * 7 + x) % (4 * dv)) * 2;
            let v = f16::from_le_bytes([got[at], got[at + 1]]).to_f32();
            assert!((v - want).abs() < 2e-3, "pixel {y}, {x}: {v}, not {want}");
        }
    }
}

/// Below sm_80 the sparse attention kernels are empty, so their launchers must refuse.
#[test]
fn sparse_attention_refuses_older_gpus() {
    cuda::init(0).unwrap();
    if cuda::device_cc().unwrap() >= 80 {
        return;
    }
    let st = Stream::new().unwrap();
    let b = DevBuf::alloc(256).unwrap();
    let p = b.ptr();
    unsafe {
        assert_eq!(gpu_sol_attn(p, p, p, p, p, 128, 1, 384, 128, 1.3, 0.088, null(), 0, 0, 0, 0, 0, st.raw()), -402);
        assert_eq!(gpu_sol_topk_threshold(p, p, 384, 128, 128, 1, 1, 0.088, 0, 0, p, p, st.raw()), -402);
    }
}

/// Below sm_80 WeGen2 and RelayVSR are refused before their files are read: these don't exist.
#[test]
fn wegen2_and_relayvsr_refuse_older_gpus() {
    cuda::init(0).unwrap();
    if cuda::device_cc().unwrap() >= 80 {
        return;
    }
    let mut gen = Generator::new(&LoadOptions {
        dit: PathBuf::new(),
        te: PathBuf::new(),
        vae: PathBuf::new(),
        max_width: 1024,
        max_height: 1024,
        reserve_vram_mb: 256,
        resident_blocks: None,
        slots: 2,
        threads: 1,
        attn_variant: 0,
        int8_attn: true,
        int8_weights: true,
        override_attention: false,
        lossy: false,
        fp16_shortcuts: None,
        prune_refs: 0.0,
        ref_kv_refresh: 0,
        h3_compact: None,
        comfy_memory: None,
    })
    .unwrap();
    let missing = Path::new("missing.safetensors");
    for (what, r) in [
        ("WeGen2", gen.ensure_wegen2(missing)),
        ("RelayVSR", gen.ensure_relayvsr(missing)),
        ("RelayVSR", gen.ensure_relayvsr_vae(missing)),
    ] {
        let e = r.unwrap_err();
        let u = e.downcast_ref::<Unsupported>().unwrap_or_else(|| panic!("{what}: {e:#}"));
        assert!(u.0.starts_with(what), "{u}");
    }
}

/// Values past fp16's 65504, which SDXL's VAE has: a GPU without bf16 tensor cores convolves in fp16.
#[test]
fn conv_takes_values_past_fp16() {
    cuda::init(0).unwrap();
    let st = Stream::new().unwrap();
    let (h, w, c) = (12usize, 10usize, 16usize);
    let mut seed = 9;
    for (cout, r) in [(32usize, 3usize), (64, 3), (128, 1)] {
        let round = |x: Vec<f32>, s: f32| -> Vec<f32> { x.iter().map(|v| bf16::from_f32(v * s).to_f32()).collect() };
        let x = round(random(h * w * c, &mut seed), 1e6);
        let k = round(random(cout * r * r * c, &mut seed), 0.1);
        let bias = round(random(cout, &mut seed), 100.0);
        let resid = round(random(h * w * cout, &mut seed), 1e5);
        let (dx, dk, db, dr) = (upload(&bf16_bytes(&x), &st), upload(&bf16_bytes(&k), &st), upload(&bf16_bytes(&bias), &st), upload(&bf16_bytes(&resid), &st));
        let out = DevBuf::alloc(h * w * cout * 2).unwrap();
        for with_resid in [false, true] {
            let dims = (1i32, h as i32, w as i32, c as i32, cout as i32, r as i32);
            let rc = unsafe {
                if with_resid {
                    gpu_conv2d_residual(dx.ptr(), dk.ptr(), db.ptr(), dr.ptr(), out.ptr(), dims.0, dims.1, dims.2, dims.3, dims.4, dims.5, st.raw())
                } else {
                    gpu_conv2d(dx.ptr(), dk.ptr(), db.ptr(), out.ptr(), dims.0, dims.1, dims.2, dims.3, dims.4, dims.5, st.raw())
                }
            };
            assert_eq!(rc, 0);
            let got = bf16s(&read(&out, &st));
            let pad = (r / 2) as isize;
            for (i, &g) in got.iter().enumerate() {
                let (y, xx, o) = (i / cout / w, i / cout % w, i % cout);
                let (mut sum, mut size) = (0f64, 0f64);
                for ky in 0..r {
                    for kx in 0..r {
                        let (sy, sx) = (y as isize + ky as isize - pad, xx as isize + kx as isize - pad);
                        if sy < 0 || sx < 0 || sy >= h as isize || sx >= w as isize {
                            continue;
                        }
                        for ch in 0..c {
                            let p = x[(sy as usize * w + sx as usize) * c + ch] as f64 * k[((o * r + ky) * r + kx) * c + ch] as f64;
                            sum += p;
                            size += p.abs();
                        }
                    }
                }
                let mut want = sum + bias[o] as f64;
                if with_resid {
                    want += resid[i] as f64;
                }
                // two bf16 roundings and float32 accumulation
                assert!((g as f64 - want).abs() <= want.abs() / 120.0 + size / 250.0, "{g} for {want} at {i}, {r}x{r} to {cout}, residual {with_resid}");
            }
        }
    }
}

#[test]
fn turing_query_tiles_cover_unaligned_rows_and_a_partial_tile() {
    cuda::init(0).unwrap();
    if cuda::device_cc().unwrap() != 75 {
        return;
    }
    let st = Stream::new().unwrap();
    for d in [128usize, 256] {
        let (sq, sk) = (137usize, 73usize);
        let stride = d + 1;
        let mut seed = 17;
        let values = random((sq + 2 * sk) * d, &mut seed);
        let packed = upload(&bf16_bytes(&values), &st);
        let padded: Vec<f32> = values.chunks_exact(d).flat_map(|row| std::iter::once(0.0).chain(row.iter().copied())).collect();
        let unaligned = upload(&bf16_bytes(&padded), &st);
        let out = DevBuf::alloc(sq * d * 2).unwrap();
        let lse = DevBuf::alloc(sq * 4).unwrap();
        let run = |input: &DevBuf, pitch: usize, offset: usize| {
            let row = |r: usize| input.at((offset + r * pitch) * 2);
            let (p, h) = (pitch as i64, d as i64);
            assert_eq!(unsafe { gpu_flash_attn_d(row(0), row(sq), row(sq + sk), out.ptr(), lse.ptr(),
                1, sq as i32, sk as i32, 1, 1, d as i32, 0, p, h, 0, p, h, 0, p, h, 0, h, h,
                1.0 / (d as f32).sqrt(), 0, st.raw()) }, 0);
            (read(&out, &st), read(&lse, &st))
        };
        let reference = run(&packed, d, 0);
        assert!(run(&unaligned, stride, 1) == reference, "head width {d}");
    }
}

/// Values past fp16's 65504 in v, which has no norm: Turing's attention reads it in fp16.
#[test]
fn attention_takes_values_past_fp16() {
    cuda::init(0).unwrap();
    let st = Stream::new().unwrap();
    for d in [64usize, 128, 256] {
        let (l, di) = (80usize, d as i64);
        let mut seed = 23;
        let qk = upload(&bf16_bytes(&random(2 * l * d, &mut seed)), &st);
        let v = random(l * d, &mut seed);
        let run = |scale: f32| {
            let v = upload(&bf16_bytes(&v.iter().map(|x| x * scale).collect::<Vec<_>>()), &st);
            let (out, lse) = (DevBuf::alloc(l * d * 2).unwrap(), DevBuf::alloc(l * 4).unwrap());
            assert_eq!(unsafe { gpu_flash_attn_d(qk.ptr(), qk.at(l * d * 2), v.ptr(), out.ptr(), lse.ptr(), 1, l as i32, l as i32, 1, 1, d as i32, 0, di, di,
                0, di, di, 0, di, di, 0, di, di, 1.0 / (d as f32).sqrt(), 0, st.raw()) }, 0);
            bf16s(&read(&out, &st))
        };
        let (small, large) = (run(1.0), run(262144.0));
        for (s, g) in small.iter().zip(&large) {
            assert!((g / 262144.0 - s).abs() < 0.01, "{g} for {s} at head width {d}");
        }
    }
}

/// Qwen-Image's spikes: a channel at hundreds in q and k whose small shortfalls choose the keys. Flash attention over
/// `gpu_qk_norm_rope_spikes` against the attention worked out here in f64, which q and k in bf16 miss by half.
#[test]
fn flash_attention_keeps_what_spiked_channels_say() {
    cuda::init(0).unwrap();
    let st = Stream::new().unwrap();
    let (l, h, d) = (1100usize, 2usize, 128usize);
    let (row, mut seed) = (3 * h * d, 7);
    let x: Vec<f32> = random(l * row, &mut seed);
    // text rows first, next to nothing in that channel, then image rows where it holds nearly all of the row, to a varying degree
    let x: Vec<f32> = x.iter().enumerate().map(|(i, v)| {
        let (t, c) = (i / row, i % row);
        if c < 2 * h * d && c % d == 10 { if t < 100 { v * 0.0001 } else if (c / d) % h == 0 { 40.0 } else { -40.0 } } else { v * (0.2 + (t % 7) as f32 * 0.1) }
    }).collect();
    let x: Vec<f32> = x.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
    let weight = |spike: f32| -> Vec<f32> { (0..d).map(|c| if c == 10 { spike } else { 1.0 }).collect() };
    let (qw, kw) = (weight(64.0), weight(51.0));
    let rope: Vec<f32> = (0..l * d / 2).flat_map(|i| { let a = if i % (d / 2) < 8 { 0.0 } else { (i / (d / 2)) as f32 * 0.01 }; [a.cos(), a.sin()] }).collect();
    let f32s = |x: &[f32]| -> Vec<u8> { x.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let buf = upload(&bf16_bytes(&x), &st);
    let (dq, dk, dr) = (upload(&f32s(&qw), &st), upload(&f32s(&kw), &st), upload(&f32s(&rope), &st));
    let (ext, out, lse) = (DevBuf::alloc(2 * h * d * 8).unwrap(), DevBuf::alloc(l * h * d * 2).unwrap(), DevBuf::alloc(l * h * 4).unwrap());
    let (rs, hs, li, hi, scale) = (row as i64, d as i64, l as i32, h as i32, 1.0 / (d as f32).sqrt());
    let (kv, or) = ((h * d * 2), (h * d) as i64);
    unsafe {
        // in two parts, as a model with two streams
        for (from, n) in [(0usize, 100usize), (100, l - 100)] {
            assert_eq!(gpu_qk_extremes(buf.at(from * row * 2), rs, 0, or as i32, hi, dq.ptr(), dk.ptr(), 1e-6, dr.at(from * d * 4), n as i32, ext.ptr(),
                (from == 0) as i32, st.raw()), 0);
        }
        assert_eq!(gpu_qk_norm_rope_spikes(buf.ptr(), rs, 0, or as i32, hi, dq.ptr(), dk.ptr(), 1e-6, dr.ptr(), li, ext.ptr(), scale, st.raw()), 0);
        assert_eq!(gpu_flash_attn(buf.ptr(), buf.at(kv), buf.at(2 * kv), out.ptr(), lse.ptr(), 1, li, li, hi, hi, 0, rs, hs, 0, rs, hs, 0, rs, hs, 0, or, hs,
            scale, 0, st.raw()), 0);
    }
    let got = bf16s(&read(&out, &st));
    let normed = |t: usize, at: usize, w: &[f32]| -> Vec<f64> {
        let r: Vec<f64> = x[t * row + at..][..d].iter().map(|&v| v as f64).collect();
        let s = (r.iter().map(|v| v * v).sum::<f64>() / d as f64 + 1e-6).sqrt();
        let v: Vec<f64> = r.iter().zip(w).map(|(v, &w)| v / s * w as f64).collect();
        (0..d).map(|c| {
            let (p, o) = (c & !1, t * d);
            let (co, si) = (rope[o + p] as f64, rope[o + p + 1] as f64);
            if c % 2 == 0 { co * v[p] - si * v[p + 1] } else { si * v[p] + co * v[p + 1] }
        }).collect()
    };
    let (mut error, mut power) = (0f64, 0f64);
    for head in 0..h {
        let keys: Vec<Vec<f64>> = (0..l).map(|t| normed(t, (h + head) * d, &kw)).collect();
        for t in (0..l).step_by(13) {
            let q = normed(t, head * d, &qw);
            let logits: Vec<f64> = keys.iter().map(|k| k.iter().zip(&q).map(|(a, b)| a * b).sum::<f64>() * scale as f64).collect();
            let top = logits.iter().cloned().fold(f64::MIN, f64::max);
            let p: Vec<f64> = logits.iter().map(|v| (v - top).exp()).collect();
            let sum: f64 = p.iter().sum();
            for c in 0..d {
                let want = p.iter().enumerate().map(|(j, p)| p * x[j * row + (2 * h + head) * d + c] as f64).sum::<f64>() / sum;
                error += (got[(t * h + head) * d + c] as f64 - want).powi(2);
                power += want * want;
            }
        }
    }
    let rel = (error / power).sqrt();
    eprintln!("spiked channels: {:.2}% from exact attention", rel * 100.0);
    assert!(rel < 0.03, "{rel}");
}
