//! H3-Image edit encoder. Check the tensor-core path against f32 AWQ dequantization and GEMM,
//! including a residual, a strided output, and an accumulator split with reusable input rows.
use diffusion::cuda::{self, DevBuf, Stream};
use diffusion::ffi::*;
use diffusion::st::f32_bytes;
use half::bf16;

#[test]
fn scaled_edit_projections_track_f32_awq() {
    cuda::init(0).unwrap();
    if cuda::device_cc().unwrap() != 75 {
        return;
    }
    let st = Stream::new().unwrap();
    let upload = |data: &[u8]| {
        let buf = DevBuf::alloc(data.len()).unwrap();
        buf.upload(0, data, &st).unwrap();
        buf
    };
    unsafe {
        assert_eq!(gpu_blas_init(64 << 20), 0);
        assert_eq!(gpu_set_fp16_shortcuts(1), 0);
    }
    let mut seed = 12u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    };
    for (m, n, k, awq) in [(131usize, 384usize, 512usize, false), (1057, 8320, 2048, true), (2083, 3328, 5376, true)] {
        let stride = n + 16;
        let beta = if awq { 1.0 } else { 0.0 };
        let x: Vec<_> = (0..m * k).map(|i| next() as i8 as f32 * [0.01, 0.001, 1000.0][i / k % 3]).collect();
        let a = upload(&f32_bytes(&x));
        let q = upload(&(0..n * k / 2).map(|_| next()).collect::<Vec<_>>());
        let s = upload(&(0..n * k / 16).map(|_| next() % 126).collect::<Vec<_>>());
        let pre = upload(&(0..k).flat_map(|_| bf16::from_f32(0.1 + next() as f32 * 0.013).to_le_bytes()).collect::<Vec<_>>());
        let pre = if awq { pre.ptr() as P } else { null() };
        let scale = 0.000157f32;
        let wf = DevBuf::alloc(n * k * 4).unwrap();
        let mut reference = vec![0.25f32; m * stride];
        let mut actual = reference.clone();
        let f32_out = upload(&f32_bytes(&reference));
        let fast_out = upload(&f32_bytes(&actual));
        unsafe {
            assert_eq!(gpu_nvfp4_dequant(q.ptr(), s.ptr(), scale, pre, wf.ptr(), n as i64, k as i32, st.raw()), 0);
            assert_eq!(gpu_gemm(a.ptr(), k as i64, wf.ptr(), k as i64, f32_out.ptr(), stride as i64, null(),
                m as i64, n as i64, k as i64, 1, DT_F32, DT_F32, 1.0, beta, st.raw()), 0);
            assert_eq!(gpu_h3_edit_gemm(a.ptr(), q.ptr(), s.ptr(), scale, pre, fast_out.ptr(),
                m as i32, n as i32, k as i32, stride as i32, beta, st.raw()), 0);
        }
        for (buf, data) in [(&f32_out, &mut reference), (&fast_out, &mut actual)] {
            let mut bytes = vec![0; buf.size()];
            buf.download(0, &mut bytes, &st).unwrap();
            for (v, b) in data.iter_mut().zip(bytes.chunks_exact(4)) {
                *v = f32::from_le_bytes(b.try_into().unwrap());
            }
        }
        for (expected, got) in reference.chunks_exact(stride).zip(actual.chunks_exact(stride)) {
            assert_eq!(&expected[n..], &got[n..]);
            let err: f32 = expected[..n].iter().zip(got).map(|(a, b)| (a - b).powi(2)).sum();
            let norm: f32 = expected[..n].iter().map(|v| v * v).sum();
            assert!((err / norm).sqrt() < 0.0005, "relative error {}", (err / norm).sqrt());
        }
    }
    assert_eq!(unsafe { gpu_set_fp16_shortcuts(0) }, 0);
}
