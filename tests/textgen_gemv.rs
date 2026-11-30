//! The one-row int8 kernel of text generation (csrc/textgen.cu) against the same sums on the host. Needs a CUDA GPU.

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
