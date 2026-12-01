//! Text generation's kernels (csrc/textgen.cu): the one-row int8 multiply against the same sums on the host, and the whole
//! token's against the kernels it takes the place of. Needs a CUDA GPU.

use diffusion::cuda::{self, DevBuf, Stream};
use diffusion::ffi;

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[test]
fn one_row_matches_the_host() {
    cuda::init(0).unwrap();
    let st = Stream::new().unwrap();
    let mut state = 1u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 40) as u32
    };
    // widths of the two encoders, and rows that don't fill the last block
    for (n, k) in [(1024, 2560), (37, 4096), (19, 12288), (8, 16)] {
        let q: Vec<u8> = (0..n * k).map(|_| next() as u8).collect();
        let scale: Vec<f32> = (0..n).map(|_| 1e-3 + (next() % 1000) as f32 * 1e-6).collect();
        let x: Vec<f32> = (0..k).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect();
        let before: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let up = |b: &[u8]| {
            let d = DevBuf::alloc_async(b.len(), &st).unwrap();
            d.upload(0, b, &st).unwrap();
            d
        };
        let (qd, sd, xd, out) = (up(&q), up(&bytes(&scale)), up(&bytes(&x)), up(&bytes(&before)));
        let sums: Vec<f64> = (0..n).map(|i| (0..k).map(|j| q[i * k + j] as i8 as f64 * x[j] as f64).sum::<f64>() * scale[i] as f64).collect();
        for (add, round) in [(1, 1.0), (0, 0.0)] {
            let e = unsafe { ffi::gpu_tg_gemv_i8(qd.ptr(), sd.ptr(), xd.ptr(), out.ptr(), n as i32, k as i32, add, st.raw()) };
            assert_eq!(e, 0);
            let mut got = vec![0u8; n * 4];
            out.download(0, &mut got, &st).unwrap();
            for i in 0..n {
                let v = f32::from_le_bytes(got[i * 4..i * 4 + 4].try_into().unwrap()) as f64;
                let want = sums[i] + round * before[i] as f64;
                assert!((v - want).abs() < 1e-4 * (1.0 + want.abs()), "{n}x{k} add {add} row {i}: {v} for {want}");
            }
        }
    }
    // the kernel reads 16 weights at a time
    let d = DevBuf::alloc_async(64, &st).unwrap();
    assert_ne!(unsafe { ffi::gpu_tg_gemv_i8(d.ptr(), d.ptr(), d.ptr(), d.ptr(), 1, 12, 0, st.raw()) }, 0);
}

/// A made-up model of two layers writes three tokens through `gpu_tg_token` and through the separate kernels.
#[test]
fn token_matches_the_separate_kernels() {
    cuda::init(0).unwrap();
    let st = Stream::new().unwrap();
    let s = st.raw();
    let (d, ff, vocab, layers, start, tokens) = (1024usize, 8192usize, 5000usize, 2usize, 70usize, 3usize);
    let (hq, hk, hd) = (32usize, 8usize, 128usize);
    let (qkv_w, kv) = ((hq + 2 * hk) * hd, hk * hd);
    if unsafe { ffi::gpu_tg_can_token(d as i32, ff as i32) } == 0 {
        eprintln!("the device doesn't take cooperative launches");
        return;
    }
    let mut state = 7u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 40) as u32
    };
    let up = |b: &[u8]| {
        let x = DevBuf::alloc(b.len()).unwrap();
        x.upload(0, b, &st).unwrap();
        st.sync().unwrap();
        x
    };
    let mut ints = |n: usize| up(&(0..n).map(|_| next() as u8).collect::<Vec<_>>());
    let weights: Vec<[DevBuf; 4]> = (0..layers).map(|_| [ints(qkv_w * d), ints(d * hq * hd), ints(2 * ff * d), ints(d * ff)]).collect();
    let head = ints(vocab * d);
    let mut state = 9u64;
    let mut floats = |n: usize, scale: f32| -> Vec<f32> {
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((state >> 40) as u32 % 2001) as f32 / 1000.0 * scale
            })
            .collect()
    };
    // row scales as small as keep every activation near one
    let scales: Vec<[DevBuf; 4]> =
        (0..layers).map(|_| [(qkv_w, d), (d, hq * hd), (2 * ff, d), (d, ff)].map(|(n, k)| up(&bytes(&floats(n, 0.01 / (k as f32).sqrt()))))).collect();
    let shead = up(&bytes(&floats(vocab, 0.01 / (d as f32).sqrt())));
    let norms: Vec<[DevBuf; 4]> = (0..layers).map(|_| [d, d, hd, hd].map(|n| up(&bytes(&floats(n, 1.0))))).collect();
    let norm = up(&bytes(&floats(d, 1.0)));
    let rope: Vec<f32> = (0..(start + tokens) * hd / 2).flat_map(|i| [(i as f32 * 0.01).cos(), (i as f32 * 0.01).sin()]).collect();
    let rope = up(&bytes(&rope));
    let embeds: Vec<Vec<u8>> = (0..tokens).map(|_| bytes(&floats(d, 1.0).iter().map(|v| v - 1.0).collect::<Vec<_>>())).collect();
    let cap = start + tokens;
    let caches: Vec<Vec<u8>> = (0..2 * layers).map(|_| bytes(&floats(cap * kv, 1.0).iter().map(|v| v - 1.0).collect::<Vec<_>>())).collect();
    let buf = |n: usize| DevBuf::alloc(n * 4).unwrap();
    let (x, xr, qkv, attn, gu, logits) = (buf(d), buf(ff), buf(qkv_w), buf(hq * hd), buf(2 * ff), buf(vocab));
    let eps = 1e-6f32;
    let ok = |e: i32| assert_eq!(e, 0);
    // what each way leaves: every token's scores, and the caches
    let run = |whole: bool| -> Vec<Vec<f32>> {
        let cache: Vec<DevBuf> = caches.iter().map(|c| up(c)).collect();
        let table: Vec<u8> = (0..layers)
            .flat_map(|i| {
                let (w, sc, n) = (&weights[i], &scales[i], &norms[i]);
                [w[0].ptr(), sc[0].ptr(), w[1].ptr(), sc[1].ptr(), w[2].ptr(), sc[2].ptr(), w[3].ptr(), sc[3].ptr(), n[0].ptr(), n[1].ptr(), n[2].ptr(), n[3].ptr(),
                    cache[2 * i].ptr(), cache[2 * i + 1].ptr()]
            })
            .flat_map(|p| (p as u64).to_le_bytes())
            .collect();
        let table = up(&table);
        let mut out = Vec::new();
        let read = |b: &DevBuf, n: usize| -> Vec<f32> {
            let mut v = vec![0u8; n * 4];
            b.download(0, &mut v, &st).unwrap();
            v.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
        };
        for (t, e) in embeds.iter().enumerate() {
            let pos = start + t;
            x.upload(0, e, &st).unwrap();
            if whole {
                let t = diffusion::textgen::Token {
                    layers: table.ptr(), norm: norm.ptr(), head: head.ptr(), shead: shead.ptr(), rope: rope.at(pos * hd * 4), x: x.ptr(), qkv: qkv.ptr(),
                    attn: attn.ptr(), gu: gu.ptr(), logits: logits.ptr(), nlayers: layers as i32, d: d as i32, ff: ff as i32, vocab: vocab as i32,
                    pos: pos as i32, eps,
                };
                ok(unsafe { ffi::gpu_tg_token(&t as *const _ as *const _, s) });
            } else {
                let gemv = |w: &DevBuf, sc: &DevBuf, o: &DevBuf, n: usize, k: usize, add: i32| {
                    ok(unsafe { ffi::gpu_tg_gemv_i8(w.ptr(), sc.ptr(), xr.ptr(), o.ptr(), n as i32, k as i32, add, s) })
                };
                let rotate = |pro: i32, from: &DevBuf, stride: usize, up: usize, w: ffi::P, k: usize| {
                    ok(unsafe { ffi::gpu_rotate_rows_f32(pro, from.ptr(), stride as i64, up as i64, w, eps, xr.ptr(), 1, k as i32, s) })
                };
                for i in 0..layers {
                    let (w, sc, n) = (&weights[i], &scales[i], &norms[i]);
                    rotate(ffi::PRO_RMS, &x, d, 0, n[0].ptr(), d);
                    gemv(&w[0], &sc[0], &qkv, qkv_w, d, 0);
                    ok(unsafe {
                        ffi::gpu_qk_norm_rope(ffi::DT_F32, hd as i32, qkv.ptr(), qkv_w as i64, 0, (hq * hd) as i32, hq as i32, hk as i32, n[2].ptr(), n[3].ptr(), eps,
                            rope.at(pos * hd * 4), 2, 1, s)
                    });
                    for (c, from) in [(&cache[2 * i], hq * hd), (&cache[2 * i + 1], hq * hd + kv)] {
                        cuda::memcpy_2d_d2d(c.at(pos * kv * 4), kv * 4, qkv.at(from * 4), qkv_w * 4, kv * 4, 1, &st).unwrap();
                    }
                    ok(unsafe {
                        ffi::gpu_nm_attn_rows(qkv.ptr(), qkv_w as i64, cache[2 * i].ptr(), cache[2 * i + 1].ptr(), kv as i64, hq as i32, hk as i32, hd as i32, 1,
                            pos as i32 + 1, attn.ptr(), (hq * hd) as i64, 1.0 / (hd as f32).sqrt(), pos as i32 + 1, s)
                    });
                    rotate(ffi::PRO_PLAIN, &attn, hq * hd, 0, std::ptr::null(), hq * hd);
                    gemv(&w[1], &sc[1], &x, d, hq * hd, 1);
                    rotate(ffi::PRO_RMS, &x, d, 0, n[1].ptr(), d);
                    gemv(&w[2], &sc[2], &gu, 2 * ff, d, 0);
                    rotate(ffi::PRO_SWIGLU, &gu, 2 * ff, ff, std::ptr::null(), ff);
                    gemv(&w[3], &sc[3], &x, d, ff, 1);
                }
                rotate(ffi::PRO_RMS, &x, d, 0, norm.ptr(), d);
                gemv(&head, &shead, &logits, vocab, d, 0);
            }
            st.sync().unwrap();
            out.push(read(&logits, vocab));
        }
        out.extend(cache.iter().map(|c| read(c, cap * kv)));
        out
    };
    let (a, b) = (run(true), run(false));
    for (i, (a, b)) in a.iter().zip(&b).enumerate() {
        let size = (b.iter().map(|v| v * v).sum::<f32>() / b.len() as f32).sqrt();
        assert!(size > 1e-3 && size.is_finite(), "output {i} is {size}");
        let off = a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(off < 2e-5 * size, "output {i}: off by {off} of {size}");
    }
}

/// The same for Qwen3.5's layers (`gpu_tg35_token`): one of linear attention and one of attention.
#[test]
fn qwen35_token_matches_the_separate_kernels() {
    use diffusion::qwen35gen::Token;
    cuda::init(0).unwrap();
    let st = Stream::new().unwrap();
    let s = st.raw();
    assert_eq!(unsafe { ffi::gpu_blas_init(64 << 20) }, 0);
    let (d, ff, vocab, start, tokens) = (1024usize, 8192usize, 3000usize, 70usize, 3usize);
    let (hv, hk, dv, ha, hkv, hd, pairs) = (32usize, 16usize, 128usize, 16usize, 4usize, 256usize, 32usize);
    let (conv, val, kv, qg) = (2 * hk * dv + hv * dv, hv * dv, hkv * hd, 2 * ha * hd);
    if unsafe { ffi::gpu_tg_can_token(d as i32, ff as i32) } == 0 {
        eprintln!("the device doesn't take cooperative launches");
        return;
    }
    let mut state = 11u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 40) as u32
    };
    let up = |b: &[u8]| {
        let x = DevBuf::alloc(b.len()).unwrap();
        x.upload(0, b, &st).unwrap();
        st.sync().unwrap();
        x
    };
    // int8 weights and row scales as small as keep every activation near one
    let mut int8 = |n: usize, k: usize| -> (DevBuf, DevBuf) {
        let w: Vec<u8> = (0..n * k).map(|_| next() as u8).collect();
        let sc: Vec<f32> = (0..n).map(|_| (next() % 2001) as f32 / 1000.0 * 0.01 / (k as f32).sqrt()).collect();
        (up(&w), up(&bytes(&sc)))
    };
    let weights: Vec<[(DevBuf, DevBuf); 5]> = [(conv, val), (qg, 2 * kv)].map(|(a, b)| [int8(a, d), int8(b, d), int8(d, val), int8(2 * ff, d), int8(d, ff)]).into();
    let head = int8(vocab, d);
    let mut state = 13u64;
    let mut floats = |n: usize, scale: f32, shift: f32| -> Vec<f32> {
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((state >> 40) as u32 % 2001) as f32 / 1000.0 * scale - shift
            })
            .collect()
    };
    let bf16 = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| half::bf16::from_f32(*x).to_le_bytes()).collect() };
    let norms: Vec<[DevBuf; 2]> = (0..2).map(|_| [(); 2].map(|_| up(&bytes(&floats(d, 1.0, 0.0))))).collect();
    let (norm, qn, kn) = (up(&bytes(&floats(d, 1.0, 0.0))), up(&bytes(&floats(hd, 1.0, 0.0))), up(&bytes(&floats(hd, 1.0, 0.0))));
    let (wa, wb, wc) = (up(&bf16(&floats(hv * d, 0.05, 0.05))), up(&bf16(&floats(hv * d, 0.05, 0.05))), up(&bf16(&floats(conv * 4, 1.0, 0.8))));
    let (dt, alog, dn) = (up(&bytes(&floats(hv, 1.0, 1.0))), up(&bytes(&floats(hv, 1.0, 2.0))), up(&bytes(&floats(dv, 1.0, 0.0))));
    let rope: Vec<f32> = (0..(start + tokens) * pairs).flat_map(|i| [(i as f32 * 0.01).cos(), (i as f32 * 0.01).sin()]).collect();
    let rope = up(&bytes(&rope));
    let embeds: Vec<Vec<u8>> = (0..tokens).map(|_| bytes(&floats(d, 1.0, 1.0))).collect();
    let cap = start + tokens;
    let sizes = [3 * conv, hv * dv * dv, cap * kv, cap * kv];
    let caches: Vec<Vec<u8>> = sizes.iter().map(|n| bytes(&floats(*n, 1.0, 1.0))).collect();
    let buf = |n: usize| DevBuf::alloc(n * 4).unwrap();
    let (x, xr, qkv, z, gates, attn, gu, logits) = (buf(d), buf(ff), buf(conv + 2 * kv), buf(val), buf(2 * hv), buf(val), buf(2 * ff), buf(vocab));
    let (mix, n, af, keys_out, delta) = (buf(conv), buf(d), buf(hv * d), buf(val), buf(val));
    let eps = 1e-6f32;
    let ok = |e: i32| assert_eq!(e, 0);
    let null = std::ptr::null_mut();
    let run = |whole: bool| -> Vec<Vec<f32>> {
        let cache: Vec<DevBuf> = caches.iter().map(|c| up(c)).collect();
        let both = |i: usize| -> Vec<ffi::PM> {
            let w = &weights[i];
            let mut v: Vec<ffi::PM> = w.iter().flat_map(|(q, sc)| [q.ptr(), sc.ptr()]).collect();
            v.extend(norms[i].iter().map(|b| b.ptr()));
            v
        };
        let mut table = both(0);
        table.extend([null, null, null, null, wa.ptr(), wb.ptr(), wc.ptr(), dt.ptr(), alog.ptr(), dn.ptr(), cache[0].ptr(), cache[1].ptr()]);
        table.extend(both(1));
        table.extend([qn.ptr(), kn.ptr(), cache[2].ptr(), cache[3].ptr()]);
        table.extend([null; 8]);
        let table = up(&table.iter().flat_map(|p| (*p as u64).to_le_bytes()).collect::<Vec<_>>());
        let read = |b: &DevBuf, n: usize| -> Vec<f32> {
            let mut v = vec![0u8; n * 4];
            b.download(0, &mut v, &st).unwrap();
            v.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
        };
        let mut out = Vec::new();
        for (t, e) in embeds.iter().enumerate() {
            let pos = start + t;
            x.upload(0, e, &st).unwrap();
            let rope = rope.at(pos * pairs * 8);
            if whole {
                let t = Token {
                    layers: table.ptr(), norm: norm.ptr(), head: head.0.ptr(), shead: head.1.ptr(), rope, x: x.ptr(), qkv: qkv.ptr(), z: z.ptr(), gates: gates.ptr(),
                    attn: attn.ptr(), gu: gu.ptr(), logits: logits.ptr(), nlayers: 2, d: d as i32, ff: ff as i32, vocab: vocab as i32, pos: pos as i32, eps,
                };
                ok(unsafe { ffi::gpu_tg35_token(&t as *const _ as *const _, s) });
            } else {
                let gemv = |w: &(DevBuf, DevBuf), o: ffi::PM, n: usize, k: usize, add: i32| {
                    ok(unsafe { ffi::gpu_tg_gemv_i8(w.0.ptr(), w.1.ptr(), xr.ptr(), o, n as i32, k as i32, add, s) })
                };
                let rotate = |pro: i32, from: &DevBuf, stride: usize, up: usize, w: ffi::P, k: usize| {
                    ok(unsafe { ffi::gpu_rotate_rows_f32(pro, from.ptr(), stride as i64, up as i64, w, eps, xr.ptr(), 1, k as i32, s) })
                };
                let prologue = |pro: i32, from: ffi::P, g: ffi::P, w: ffi::P, o: &DevBuf, m: usize, k: usize| {
                    ok(unsafe {
                        ffi::gpu_prologue_rows(ffi::DT_F32, pro, from, k as i64, g, k as i64, 0, w, eps, std::ptr::null(), std::ptr::null(), o.ptr(), k as i64, m as i32,
                            k as i32, s)
                    })
                };
                for i in 0..2 {
                    let w = &weights[i];
                    rotate(ffi::PRO_RMS, &x, d, 0, norms[i][0].ptr(), d);
                    if i == 0 {
                        gemv(&w[0], qkv.ptr(), conv, d, 0);
                        gemv(&w[1], z.ptr(), val, d, 0);
                        prologue(ffi::PRO_RMS, x.ptr(), std::ptr::null(), norms[i][0].ptr(), &n, 1, d);
                        for (w, at) in [(&wa, 0), (&wb, hv)] {
                            ok(unsafe { ffi::gpu_bf16_to_f32(w.ptr(), af.ptr(), (hv * d) as i64, s) });
                            ok(unsafe {
                                ffi::gpu_gemm(n.ptr(), d as i64, af.ptr(), d as i64, gates.at(at * 4), hv as i64, std::ptr::null(), 1, hv as i64, d as i64, 1, ffi::DT_F32,
                                    ffi::DT_F32, 1.0, 0.0, s)
                            });
                        }
                        ok(unsafe { ffi::gpu_delta_conv_step(qkv.ptr(), cache[0].ptr(), wc.ptr(), mix.ptr(), conv as i32, s) });
                        ok(unsafe {
                            ffi::gpu_delta_rule(mix.ptr(), gates.ptr(), gates.at(hv * 4), dt.ptr(), alog.ptr(), delta.ptr(), 1, hv as i32, hk as i32, dv as i32,
                                cache[1].ptr(), 1, s)
                        });
                        prologue(ffi::PRO_RMS, delta.ptr(), std::ptr::null(), dn.ptr(), &attn, hv, dv);
                        ok(unsafe { ffi::gpu_mul_silu(attn.ptr(), z.ptr(), val as i64, s) });
                    } else {
                        gemv(&w[0], qkv.ptr(), qg, d, 0);
                        gemv(&w[1], qkv.at(qg * 4), 2 * kv, d, 0);
                        cuda::memcpy_2d_d2d(mix.ptr(), hd * 4, qkv.ptr(), 2 * hd * 4, hd * 4, ha, &st).unwrap();
                        cuda::memcpy_2d_d2d(delta.ptr(), hd * 4, qkv.at(hd * 4), 2 * hd * 4, hd * 4, ha, &st).unwrap();
                        for (v, w, h) in [(mix.ptr(), &qn, ha), (qkv.at(qg * 4), &kn, hkv)] {
                            ok(unsafe { ffi::gpu_partial_rope(v, (h * hd) as i64, w.ptr(), eps, rope, 1, h as i32, hd as i32, pairs as i32, s) });
                        }
                        for (c, from) in [(&cache[2], qg), (&cache[3], qg + kv)] {
                            cuda::memcpy_d2d(c.at(pos * kv * 4), qkv.at(from * 4), kv * 4, &st).unwrap();
                        }
                        ok(unsafe {
                            ffi::gpu_attn_small(ffi::DT_F32, mix.ptr(), val as i64, cache[2].ptr(), cache[3].ptr(), kv as i64, ha as i32, hkv as i32, hd as i32, 1,
                                pos as i32 + 1, keys_out.ptr(), val as i64, 1.0 / (hd as f32).sqrt(), pos as i32 + 1, s)
                        });
                        prologue(ffi::PRO_GATE, keys_out.ptr(), delta.ptr(), std::ptr::null(), &attn, 1, val);
                    }
                    rotate(ffi::PRO_PLAIN, &attn, val, 0, std::ptr::null(), val);
                    gemv(&w[2], x.ptr(), d, val, 1);
                    rotate(ffi::PRO_RMS, &x, d, 0, norms[i][1].ptr(), d);
                    gemv(&w[3], gu.ptr(), 2 * ff, d, 0);
                    rotate(ffi::PRO_SWIGLU, &gu, 2 * ff, ff, std::ptr::null(), ff);
                    gemv(&w[4], x.ptr(), d, ff, 1);
                }
                rotate(ffi::PRO_RMS, &x, d, 0, norm.ptr(), d);
                gemv(&head, logits.ptr(), vocab, d, 0);
            }
            st.sync().unwrap();
            out.push(read(&logits, vocab));
        }
        out.extend(cache.iter().zip(sizes).map(|(c, n)| read(c, n)));
        out
    };
    let (a, b) = (run(true), run(false));
    for (i, (a, b)) in a.iter().zip(&b).enumerate() {
        let size = (b.iter().map(|v| v * v).sum::<f32>() / b.len() as f32).sqrt();
        assert!(size > 1e-3 && size.is_finite(), "output {i} is {size}");
        let off = a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(off < 5e-5 * size, "output {i}: off by {off} of {size}");
    }
}
