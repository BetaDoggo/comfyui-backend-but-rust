//! Qwen3.5 prompt projections on Turing must keep the full f32 product's reduction order.
use diffusion::cuda::{self, DevBuf, Stream};
use diffusion::ffi::*;
use diffusion::st::f32_bytes;

#[test]
fn tiled_weight_expansion_matches_full_gemm() {
    cuda::init(0).unwrap();
    if cuda::device_cc().unwrap() != 75 {
        return;
    }
    let st = Stream::new().unwrap();
    assert_eq!(unsafe { gpu_blas_init(64 << 20) }, 0);
    let upload = |bytes: &[u8]| {
        let buf = DevBuf::alloc(bytes.len()).unwrap();
        buf.upload(0, bytes, &st).unwrap();
        buf
    };
    let mut seed = 42u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    };
    // Gate/up, attention, residual down projection and a projection that needs no tiling.
    for (n, k, beta) in [(24576, 4096, 0.0), (8192, 4096, 0.0), (4096, 12288, 1.0), (2048, 4096, 0.0)] {
        let w = upload(&(0..n * k).map(|_| next()).collect::<Vec<_>>());
        let scales = upload(&f32_bytes(&(0..n).map(|_| (1.0 + next() as f32) * 0.0001).collect::<Vec<_>>()));
        let wf = DevBuf::alloc(n * k * 4).unwrap();
        let (n, k) = (n as i64, k as i64);
        assert_eq!(unsafe { gpu_dequant_i8(w.ptr(), scales.ptr(), wf.ptr(), n, k, st.raw()) }, 0);
        for m in [5, 27, 64, 128, 160, 256] {
            let x = upload(&f32_bytes(&(0..m * k).map(|_| next() as i8 as f32 * 0.013).collect::<Vec<_>>()));
            let mut expected = 0.375f32.to_le_bytes().repeat((m * n) as usize);
            let mut actual = expected.clone();
            let full = upload(&expected);
            let tiled = upload(&actual);
            unsafe {
                assert_eq!(gpu_gemm(x.ptr(), k, wf.ptr(), k, full.ptr(), n, null(), m, n, k, 1,
                    DT_F32, DT_F32, 1.0, beta, st.raw()), 0);
                assert_eq!(gpu_dequant_gemm(x.ptr(), w.ptr(), scales.ptr(), tiled.ptr(), m, n, k, beta, st.raw()), 0);
            }
            full.download(0, &mut expected, &st).unwrap();
            tiled.download(0, &mut actual, &st).unwrap();
            assert!(actual == expected, "m={m} n={n} k={k} beta={beta}");
        }
    }
}
