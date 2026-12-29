//! tela H3 stores the low nibble first. Check both tile boundaries, padded
//! activation scales, distinct row factors and a strided bf16 output.
use diffusion::cuda::{self, DevBuf, Stream};
use diffusion::ffi::{gpu_blas_init, gpu_h3_fp4_f16};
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

    // Exact binary fractions with reciprocal scales outside fp16 range. The two
    // ranks can have very different scales even within a single output row.
    let factor = |row: usize, t: usize, rank: usize, left: bool| {
        let shift = if rank == 32 { 24 } else { -24 };
        let value = ((row * 11 + t * 13 + row / 17 + usize::from(left)) % 17) as f32 - 8.0;
        value * 2.0f32.powi(if left { shift } else { -shift }) / 4.0
    };
    let pair = |rows: usize, rank: usize, left: bool| -> Vec<u8> {
        (0..rows * rank).flat_map(|i| bf16::from_f32(factor(i / rank, i % rank, rank, left)).to_le_bytes()).collect()
    };
    let mid = upload(&[pair(m, 32, true), pair(m, 64, true)].concat());
    let up = upload(&pair(n, 32, false));
    let adapter = upload(&pair(n, 64, false));
    for fused in [false, true] {
        if fused && cuda::device_cc().unwrap() != 75 {
            continue;
        }
        let mut data = vec![0x55; m * ldd * 2];
        let out = upload(&data);
        let ptr = |buf: &DevBuf| if fused { buf.ptr().cast_const() } else { std::ptr::null() };
        unsafe {
            assert_eq!(gpu_h3_fp4_f16(a.ptr(), sa.ptr(), xs.ptr(), b.ptr(), sb.ptr(), ws.ptr(), out.ptr(),
                ldd as i32, m as i32, n as i32, k as i32, scratch.ptr(), scratch.size(), ptr(&mid), ptr(&up), ptr(&adapter), st.raw()), 0);
        }
        out.download(0, &mut data, &st).unwrap();
        for i in [0, 1, 7, 8, 31, 32, 63, 64, 127, 2047, 2048, 4095, 4096, m - 1] {
            for j in [0, 1, 7, 8, 31, 32, 63, 64, 128, 2047, 2048, n - 1] {
                let mut result = bf16::from_f32((0..k).map(|t| x(i, t) * w(j, t)).sum());
                if fused {
                    for rank in [32, 64] {
                        let delta = (0..rank).map(|t| factor(i, t, rank, true) * factor(j, t, rank, false)).sum::<f32>();
                        result = bf16::from_f32(result.to_f32() + delta);
                    }
                }
                let start = (i * ldd + j) * 2;
                assert_eq!(&data[start..start + 2], &result.to_le_bytes(), "fused={fused} at {i}, {j}");
            }
            assert!(data[(i * ldd + n) * 2..(i + 1) * ldd * 2].iter().all(|&v| v == 0x55));
        }
    }
}
