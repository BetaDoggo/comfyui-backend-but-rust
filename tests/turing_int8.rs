//! Turing's separate int8 GEMM epilogue, including the last partial chunk and D == residual.
use diffusion::cuda::{self, DevBuf, Stream};
use diffusion::ffi::*;
use half::bf16;

#[test]
fn dequant_and_in_place_residual_match_rounded_products() {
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
    // At MOSS's up/gate width, 512 rows fill the 32 MiB int32 buffer.
    let (m, n, k) = (513usize, 16384usize, 64usize);
    let a = upload(&(0..m).flat_map(|r| vec![(r % 13 + 1) as u8; k]).collect::<Vec<_>>());
    let w = upload(&(0..n).flat_map(|c| vec![(c as i8 % 17) as u8; k]).collect::<Vec<_>>());
    let xs = |r: usize| (r + 1) as f32 * 0.0001;
    let ws = |c: usize| (c % 101 + 1) as f32 * 0.003;
    let x = upload(&(0..m).flat_map(|r| xs(r).to_le_bytes()).collect::<Vec<_>>());
    let scale = upload(&(0..n).flat_map(|c| ws(c).to_le_bytes()).collect::<Vec<_>>());
    let gate = upload(&bf16::from_f32(-0.375).to_le_bytes().repeat(n));
    // Offset the bias by one bf16 to force the scalar fallback even on an aligned matrix.
    let bias = upload(&bf16::from_f32(0.125).to_le_bytes().repeat(n + 1));
    let out = DevBuf::alloc(m * n * 2).unwrap();
    for (residual, biased) in [(false, false), (true, false), (false, true), (true, true)] {
        let b = if biased { bias.at(2) as P } else { null() };
        let rc = unsafe {
            if residual {
                gpu_int8_gemm_residual(a.ptr(), w.ptr(), x.ptr(), scale.ptr(), b, gate.ptr(), out.ptr(), out.ptr(),
                    m as i64, n as i64, k as i64, DT_BF16, st.raw())
            } else {
                gpu_int8_gemm(a.ptr(), w.ptr(), x.ptr(), scale.ptr(), b, out.ptr(), m as i64, n as i64, k as i64, DT_BF16, st.raw())
            }
        };
        assert_eq!(rc, 0);
        let mut row = vec![0; n * 2];
        for r in [0, 511, 512] {
            out.download(r * n * 2, &mut row, &st).unwrap();
            for (c, v) in row.chunks_exact(2).enumerate() {
                let dot = (r % 13 + 1) as i32 * (c as i8 % 17) as i32 * k as i32;
                let y = bf16::from_f32(dot as f32 * xs(r) * ws(c) + if biased { 0.125 } else { 0.0 });
                let want = if residual { bf16::from_f32(y.to_f32() * -0.375 + y.to_f32()) } else { y };
                assert_eq!(v, want.to_le_bytes(), "row {r} column {c}, residual {residual}");
            }
        }
    }
}
