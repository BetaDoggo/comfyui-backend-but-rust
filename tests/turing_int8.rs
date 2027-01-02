//! Turing's fused and separate int8 GEMM epilogues, including the last partial tile and D == residual.
use diffusion::cuda::{self, DevBuf, Stream};
use diffusion::ffi::*;
use half::bf16;

// A zero bias sends the same product through cuBLASLt and the separate epilogue.
// Compare every output bit, including a partial threadblock and both residual roundings.
#[test]
fn fused_projections_match_separate_epilogue() -> anyhow::Result<()> {
    cuda::init(0)?;
    if cuda::device_cc()? != 75 {
        return Ok(());
    }
    let st = Stream::new()?;
    assert_eq!(unsafe { gpu_blas_init(64 << 20) }, 0);
    let upload = |bytes: &[u8]| -> anyhow::Result<DevBuf> {
        let buf = DevBuf::alloc(bytes.len())?;
        buf.upload(0, bytes, &st)?;
        Ok(buf)
    };
    let mut seed = 42u32;
    let mut matrix = |size| -> anyhow::Result<DevBuf> {
        upload(&(0..size).map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        }).collect::<Vec<_>>())
    };
    for (m, n, k) in [
        (1025usize, 2048usize, 2048usize), (1152, 3072, 3072), (1087, 13824, 4608),
        (256, 6144, 2048), (513, 16384, 3072), (385, 4608, 4608),
        (257, 4096, 4096), (512, 12288, 4096), (1024, 24576, 4096),
        (587, 21504, 5376), (257, 28672, 5376), (385, 15360, 6144), (259, 32768, 6144),
        (300, 32768, 512), (1244, 32768, 512), (1244, 512, 16384),
    ] {
        let a = matrix(m * k)?;
        let w = matrix(n * k)?;
        let xs = upload(&(0..m).flat_map(|i| ((i % 131) as f32 * 0.00003).to_le_bytes()).collect::<Vec<_>>())?;
        let ws = upload(&(0..n).flat_map(|i| ((i % 79) as f32 * 0.00005).to_le_bytes()).collect::<Vec<_>>())?;
        let bias = upload(&vec![0; 2 * n])?;
        let gate = upload(&(0..n).flat_map(|i| bf16::from_f32((i % 61) as f32 * 0.013 - 0.4).to_le_bytes()).collect::<Vec<_>>())?;
        let out = DevBuf::alloc(2 * m * n)?;
        let run = |bias: P, residual: bool| -> anyhow::Result<Vec<u8>> {
            let rc = unsafe {
                if residual {
                    gpu_int8_gemm_residual(a.ptr(), w.ptr(), xs.ptr(), ws.ptr(), bias, gate.ptr(), out.ptr(), out.ptr(),
                        m as i64, n as i64, k as i64, DT_BF16, st.raw())
                } else {
                    gpu_int8_gemm(a.ptr(), w.ptr(), xs.ptr(), ws.ptr(), bias, out.ptr(), m as i64, n as i64, k as i64, DT_BF16, st.raw())
                }
            };
            assert_eq!(rc, 0);
            let mut bytes = vec![0; out.size()];
            out.download(0, &mut bytes, &st)?;
            Ok(bytes)
        };
        let reference = run(bias.ptr(), false)?;
        let fused = run(null(), false)?;
        assert!(reference == fused, "plain {m}x{n}x{k}");
        if n == k || n == 12288 {  // both tile widths
            let reference_residual = run(bias.ptr(), true)?;
            out.upload(0, &reference, &st)?;
            assert!(reference_residual == run(null(), true)?, "residual {m}x{n}x{k}");
        }
    }
    Ok(())
}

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

// A wide projection takes column tiles. Check the last, shorter tile, the
// row stride, and both aligned and unaligned bias pointers.
#[test]
fn wide_projection_preserves_output_stride() {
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
    let (m, n, k) = (2051usize, 8192usize, 64usize);
    let x = upload(&(0..m).flat_map(|r| vec![(r % 7 + 1) as u8; k]).collect::<Vec<_>>());
    let w = upload(&(0..n).flat_map(|c| vec![(c % 11 + 1) as u8; k]).collect::<Vec<_>>());
    let xs = upload(&0.125f32.to_le_bytes().repeat(m));
    let ws = upload(&(0..n).flat_map(|c| ((c % 3 + 1) as f32 / 8.0).to_le_bytes()).collect::<Vec<_>>());
    let bias = upload(&(0..=n).flat_map(|c| ((c % 19) as f32).to_le_bytes()).collect::<Vec<_>>());
    let out = DevBuf::alloc(m * n * 4).unwrap();
    for offset in [0, 1] {
        assert_eq!(unsafe { gpu_int8_gemm(x.ptr(), w.ptr(), xs.ptr(), ws.ptr(), bias.at(offset * 4), out.ptr(),
            m as i64, n as i64, k as i64, DT_F32, st.raw()) }, 0);
        let mut row = vec![0; n * 4];
        for r in [0, 1, m - 1] {
            out.download(r * n * 4, &mut row, &st).unwrap();
            for (c, v) in row.chunks_exact(4).enumerate() {
                let want = (r % 7 + 1) * (c % 11 + 1) * (c % 3 + 1) + (c + offset) % 19;
                assert_eq!(v, (want as f32).to_le_bytes(), "row {r} column {c}");
            }
        }
    }
}

// Padding the input forces the generic kernel. Compare every int8 code and
// every f32 scale, including SiTU's second half and the optional lossy path.
#[test]
fn moss_quantization_matches_padded_rows() -> anyhow::Result<()> {
    cuda::init(0)?;
    if cuda::device_cc()? != 75 {
        return Ok(());
    }
    let st = Stream::new()?;
    let rows = 129;
    let mut seed = 42u32;
    let mut values = |n: usize| (0..n).flat_map(|_| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        bf16::from_f32((seed as i32 as f32) / 536870912.).to_le_bytes()
    }).collect::<Vec<_>>();
    for pro in [PRO_ADALN, PRO_PLAIN, PRO_SITU, PRO_SITU_FAST] {
        let (width, offset) = if matches!(pro, PRO_SITU | PRO_SITU_FAST) { (8192, 8192) } else { (3072, 0) };
        let stride = width + offset;
        let mut data = values(rows * stride);
        data[..stride * 2].fill(0);
        let modulation = DevBuf::alloc(width * 4)?;
        modulation.upload(0, &values(width * 2), &st)?;
        let (scale, shift) = if pro == PRO_ADALN {
            (modulation.ptr() as P, modulation.at(width * 2) as P)
        } else {
            (null(), null())
        };
        let run = |padding: usize| -> anyhow::Result<Vec<u8>> {
            let mut input = Vec::new();
            for row in data.chunks_exact(stride * 2) {
                input.extend_from_slice(row);
                input.resize(input.len() + padding * 2, 0);
            }
            let x = DevBuf::alloc(input.len())?;
            x.upload(0, &input, &st)?;
            let out = DevBuf::alloc(rows * (width + 4))?;
            let rc = unsafe {
                gpu_quant_rows(DT_BF16, pro, x.ptr(), (stride + padding) as i64, null(), 0, offset as i64, null(),
                    1e-6, scale, shift, out.ptr(), out.at(rows * width), rows as i32, width as i32, 1, st.raw())
            };
            assert_eq!(rc, 0);
            let mut bytes = vec![0; out.size()];
            out.download(0, &mut bytes, &st)?;
            Ok(bytes)
        };
        assert!(run(0)? == run(8)?, "prologue {pro}");
    }
    Ok(())
}

// H3's compact layout writes the attention output over its own q, k and v rows.
#[test]
fn int8_attention_writes_over_its_inputs() -> anyhow::Result<()> {
    cuda::init(0)?;
    if cuda::device_cc()? != 75 {
        return Ok(());
    }
    let st = Stream::new()?;
    const H: usize = 8;
    const INNER: usize = H * 128;
    for l in [385usize, 9001] {
        let mut seed = 42u32;
        let rows: Vec<u8> = (0..l * 3 * INNER).flat_map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            bf16::from_f32((seed >> 16) as f32 / 32768.0 - 1.0).to_le_bytes()
        }).collect();
        let q = DevBuf::alloc(rows.len())?;
        q.upload(0, &rows, &st)?;
        let (n, row) = (l as i32, (3 * INNER) as i64);
        let ws = DevBuf::alloc(unsafe { gpu_int8_attn_workspace(1, H as i32, H as i32, n, n) } as usize)?;
        let out = DevBuf::alloc(l * INNER * 2)?;
        let run = |to: &DevBuf| -> anyhow::Result<Vec<u8>> {
            let rc = unsafe {
                gpu_int8_attn(q.ptr(), q.at(INNER * 2), q.at(2 * INNER * 2), to.ptr(), ws.ptr(), 1, n, n, H as i32, H as i32,
                    l as i64 * row, row, 128, l as i64 * row, row, 128, l as i64 * row, row, 128, (l * INNER) as i64, INNER as i64, 128,
                    1.0 / 128f32.sqrt(), st.raw())
            };
            assert_eq!(rc, 0);
            let mut bytes = vec![0; l * INNER * 2];
            to.download(0, &mut bytes, &st)?;
            Ok(bytes)
        };
        let apart = run(&out)?;
        assert!(apart.iter().any(|&b| b != 0));
        assert!(apart == run(&q)?, "{l} rows");
    }
    Ok(())
}
