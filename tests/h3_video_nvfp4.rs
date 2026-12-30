//! tela H3 stores the low nibble first. Check both tile boundaries, padded
//! activation scales, distinct row factors and a strided bf16 output.
use diffusion::cuda::{self, DevBuf, Stream};
use diffusion::ffi::{gpu_blas_init, gpu_h3_fp4_f16, gpu_h3_fp4_int8, gpu_quant_rows_fp4_smooth};
use half::bf16;

#[test]
fn tiled_fp4_matches_scalar_product() {
    cuda::init(0).unwrap();
    let st = Stream::new().unwrap();
    let upload = |bytes: &[u8]| {
        let buf = DevBuf::alloc(bytes.len()).unwrap();
        buf.upload(0, bytes, &st).unwrap();
        buf
    };
    let (m, n, k) = (4099usize, 2176usize, 256usize);
    let ldd = n + 8;
    let operand = |rows: usize, seed: usize| {
        let stride = rows.next_multiple_of(128);
        let codes: Vec<u8> = (0..rows * k / 2).map(|i| (i * seed + i / 17) as u8).collect();
        let mut scales = vec![0; stride * k / 16];
        for r in 0..rows {
            for g in 0..k / 16 {
                scales[(g / 8 * stride + r) * 8 + g % 8] = 0x38 + ((r + seed * g + g / 8) % 8) as u8;
            }
        }
        let factors: Vec<u8> = (0..rows).flat_map(|r| (1.0 / (1 << (r % 4)) as f32).to_le_bytes()).collect();
        let buffers = (upload(&codes), upload(&scales), upload(&factors));
        let value = move |r: usize, j: usize| {
            let code = (codes[(r * k + j) / 2] >> (4 * (j % 2))) & 15;
            let v = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(code & 7) as usize];
            let g = j / 16;
            let scale = 1.0 + ((r + seed * g + g / 8) % 8) as f32 / 8.0;
            (if code < 8 { v } else { -v }) * scale / (1 << (r % 4)) as f32
        };
        (buffers, value)
    };
    let ((a, sa, xs), x) = operand(m, 37);
    let ((b, sb, ws), w) = operand(n, 73);
    let scratch = DevBuf::alloc(40 << 20).unwrap();
    unsafe { assert_eq!(gpu_blas_init(64 << 20), 0); }

    let mut data = vec![0x55; m * ldd * 2];
    let out = upload(&data);
    unsafe {
        assert_eq!(gpu_h3_fp4_f16(a.ptr(), sa.ptr(), xs.ptr(), b.ptr(), sb.ptr(), ws.ptr(), out.ptr(),
            ldd as i32, m as i32, n as i32, k as i32, scratch.ptr(), scratch.size(), st.raw()), 0);
    }
    out.download(0, &mut data, &st).unwrap();
    for i in [0, 1, 7, 8, 31, 32, 63, 64, 127, 2047, 2048, 4095, 4096, m - 1] {
        for j in [0, 1, 7, 8, 31, 32, 63, 64, 128, 2047, 2048, n - 1] {
            let result = bf16::from_f32((0..k).map(|t| x(i, t) * w(j, t)).sum());
            let start = (i * ldd + j) * 2;
            assert_eq!(&data[start..start + 2], &result.to_le_bytes(), "at {i}, {j}");
        }
        assert!(data[(i * ldd + n) * 2..(i + 1) * ldd * 2].iter().all(|&v| v == 0x55));
    }
}

/// pi-H3's product on sm_75. Its rows, and its weight with the low-rank pairs added, are int8 behind the same rotation, so
/// the product is close to the unrotated one plus its pairs. Covers the split of rows (4,096) and of a weight too wide for
/// the scratch, widths of whole and half groups of tiles, and row scales found and reused.
#[test]
fn int8_product_follows_the_unquantized_one() {
    cuda::init(0).unwrap();
    if cuda::device_cc().unwrap() != 75 {
        return;
    }
    let st = Stream::new().unwrap();
    let upload = |bytes: &[u8]| {
        let buf = DevBuf::alloc(bytes.len()).unwrap();
        buf.upload(0, bytes, &st).unwrap();
        buf
    };
    let bf = |v: &[f32]| v.iter().flat_map(|&v| bf16::from_f32(v).to_le_bytes()).collect::<Vec<u8>>();
    let f32s = |v: &[f32]| v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
    // splitmix64: evenly spaced values would cancel in the products and leave little to measure the error against
    let noise = |i: usize| {
        let mut z = (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 40) as f32 / (1 << 23) as f32 - 1.0
    };
    // (rows, output columns, input columns, scratch): the last splits its weight in 512-column steps
    for (m, n, k, bytes) in [(4163usize, 1280usize, 5376usize, 16usize << 20), (65, 5376, 7168, 48 << 20), (130, 256, 14336, 8 << 20), (257, 2816, 5376, 6 << 20)] {
        // rows with an outlier channel, which the smoothing scales absorb
        let smooth: Vec<f32> = (0..k).map(|j| if j % 97 == 0 { 16.0 } else { 1.0 }).collect();
        let x: Vec<f32> = (0..m * k).map(|i| bf16::from_f32(noise(i) * smooth[i % k] * (1 << (i / k % 4)) as f32).to_f32()).collect();
        // every code under scales 1, 1.125, ..., 1.875, as the engine tiles them
        let codes: Vec<u8> = (0..n * k / 2).map(|i| (noise(i + m * k) * 1e6) as i64 as u8).collect();
        let mut scales = vec![0u8; n * k / 16];
        for r in 0..n {
            for g in 0..k / 16 {
                scales[(g / 8 * n + r) * 8 + g % 8] = 0x38 + ((r * 5 + g * 3) % 8) as u8;
            }
        }
        let row_scale: Vec<f32> = (0..n).map(|r| 1.0 / (1 << (r % 4)) as f32).collect();
        let w = |r: usize, j: usize| {
            let code = (codes[(r * k + j) / 2] >> (4 * (j % 2))) & 15;
            let v = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(code & 7) as usize];
            (if code < 8 { v } else { -v }) * (1.0 + ((r * 5 + j / 16 * 3) % 8) as f32 / 8.0) * row_scale[r]
        };
        // pairs larger than the base product, as in the real model, their downs for the unsmoothed rows
        let small = |len: usize, seed: usize, scale: f32| (0..len).map(|i| bf16::from_f32(noise(i + seed) * scale).to_f32()).collect::<Vec<f32>>();
        let unsmooth = |v: Vec<f32>| v.iter().enumerate().map(|(i, v)| bf16::from_f32(v / smooth[i % k]).to_f32()).collect::<Vec<f32>>();
        let pairs = [32usize, 64].map(|rank| (rank, small(n * rank, rank << 32, 3.0), unsmooth(small(rank * k, rank << 40, 0.4))));
        let (xd, sm) = (upload(&bf(&x)), upload(&bf(&smooth)));
        let (wd, sf, ws) = (upload(&codes), upload(&scales), upload(&f32s(&row_scale)));
        let [(up, down), (adapter, adapter_down)] = pairs.each_ref().map(|(_, u, d)| (upload(&bf(u)), upload(&bf(d))));
        let (q, xs) = (DevBuf::alloc(m * k).unwrap(), DevBuf::alloc(m * 4).unwrap());
        let scratch = upload(&vec![0x55; bytes + 256]);
        let guard = upload(&vec![0x55; m * n * 2 + 256]);
        let found = upload(&vec![0x55; n * 4 + 256]);
        let read = |b: &DevBuf, len: usize| {
            let mut v = vec![0u8; len + 256];
            b.download(0, &mut v, &st).unwrap();
            assert!(v[len..].iter().all(|&v| v == 0x55), "{m}x{n}x{k}: wrote past a buffer");
            v.truncate(len);
            v
        };
        let run = |both: bool, known: bool| {
            let second = |b: &DevBuf| if both { b.ptr().cast_const() } else { std::ptr::null() };
            unsafe {
                assert_eq!(gpu_quant_rows_fp4_smooth(xd.ptr(), k as i64, sm.ptr(), q.ptr(), std::ptr::null_mut(), xs.ptr(), m as i32, k as i32, 0, st.raw()), 0);
                assert_eq!(gpu_h3_fp4_int8(q.ptr(), xs.ptr(), wd.ptr(), sf.ptr(), ws.ptr(), sm.ptr(), up.ptr(), down.ptr(), second(&adapter), second(&adapter_down),
                    found.ptr(), i32::from(known), guard.ptr(), m as i32, n as i32, k as i32, scratch.ptr(), bytes, st.raw()), 0);
            }
            read(&scratch, bytes);
            (read(&guard, m * n * 2), read(&found, n * 4))
        };
        let picks = |len: usize| (0..len).step_by((len / 23).max(1)).chain([63, 64, 127, 128, 255, 4095, 4096, len - 1]).filter(|&i| i < len).collect::<Vec<_>>();
        for both in [false, true] {
            let (out, scales) = run(both, false);
            assert!(run(both, true) == (out.clone(), scales), "{m}x{n}x{k}: another result with the scales known");
            let pairs = &pairs[..1 + usize::from(both)];
            // x . down, by row and rank
            let mids: Vec<Vec<Vec<f64>>> = pairs.iter().map(|(rank, _, down)| picks(m).iter().map(|&i| (0..*rank).map(|t|
                (0..k).map(|c| f64::from(x[i * k + c]) * f64::from(down[t * k + c])).sum()).collect()).collect()).collect();
            let (mut err, mut all, mut low) = (0f64, 0f64, 0f64);
            for (at, i) in picks(m).into_iter().enumerate() {
                for j in picks(n) {
                    let base: f64 = (0..k).map(|t| f64::from(x[i * k + t] / smooth[t]) * f64::from(w(j, t))).sum();
                    let pair: f64 = pairs.iter().zip(&mids).map(|((rank, up, _), mid)| (0..*rank).map(|t| mid[at][t] * f64::from(up[j * rank + t])).sum::<f64>()).sum();
                    let p = (i * n + j) * 2;
                    err += (f64::from(bf16::from_le_bytes([out[p], out[p + 1]]).to_f32()) - base - pair).powi(2);
                    all += (base + pair).powi(2);
                    low += pair * pair;
                }
            }
            let rel = (err / all).sqrt();
            eprintln!("{m}x{n}x{k}: {:.2}% from the unquantized product, pairs {:.0}% of it", rel * 100.0, (low / all).sqrt() * 100.0);
            assert!(rel < 0.02, "{m}x{n}x{k}: {rel} from the unquantized product");
        }
    }
}
