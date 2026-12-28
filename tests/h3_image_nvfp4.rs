//! ComfyUI H3-Image stores the high nibble first, with an E4M3 scale for
//! each group of 16 values. A 128-row scale tile can be decoded independently.
use diffusion::cuda::{self, DevBuf, Stream};
use diffusion::ffi::*;
use half::bf16;

#[test]
fn image_weights_decode_in_independent_tiles() {
    cuda::init(0).unwrap();
    let st = Stream::new().unwrap();
    let upload = |bytes: &[u8]| {
        let buf = DevBuf::alloc(bytes.len()).unwrap();
        buf.upload(0, bytes, &st).unwrap();
        buf
    };
    let (n, k) = (384usize, 192usize);
    let codes: Vec<u8> = (0..n * k / 2).map(|i| (i * 73 + i / k) as u8).collect();
    let mut scales = vec![0; n * k / 16];
    for r in 0..n {
        for c in 0..k / 16 {
            let tile = (r / 128) * (k / 64) + c / 4;
            let idx = tile * 512 + r % 32 * 16 + r % 128 / 32 * 4 + c % 4;
            scales[idx] = 0x38 + ((r + 3 * c) % 8) as u8;
        }
    }
    let scale = 0.00136566162109375f32;
    let (w, s, g) = (upload(&codes), upload(&scales), upload(&scale.to_le_bytes()));
    let out = DevBuf::alloc(n * k * 2).unwrap();
    let mut bytes = vec![0; out.size()];
    for at in (0..n).step_by(128) {
        assert_eq!(unsafe { gpu_h3_image_dequant(w.at(at * k / 2), s.at(at * k / 16), g.ptr(),
            out.at(at * k * 2), 128, k as i32, st.raw()) }, 0);
    }
    out.download(0, &mut bytes, &st).unwrap();
    let values = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    for (i, bytes) in bytes.chunks_exact(2).enumerate() {
        let code = if i % 2 == 0 { codes[i / 2] >> 4 } else { codes[i / 2] & 15 };
        let v = values[(code & 7) as usize] * if code < 8 { 1.0 } else { -1.0 };
        let block = 1.0 + ((i / k + 3 * (i % k / 16)) % 8) as f32 / 8.0;
        let factor = bf16::from_f32(block * scale).to_f32();
        assert_eq!(bytes, bf16::from_f32(v * factor).to_le_bytes(), "element {i}");
    }
}

#[test]
fn direct_fp16_decode_matches_two_stage_gemm() {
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
    // The internal 32 MiB weight split falls in the middle of a scale tile.
    let (m, n, k) = (64usize, 3328usize, 5376usize);
    let w = upload(&(0..n * k / 2).map(|i| (i * 37 + i / 101) as u8).collect::<Vec<_>>());
    let s = upload(&(0..n * k / 16).map(|i| ((i * 79 + 17) % 127) as u8).collect::<Vec<_>>());
    let g = upload(&0.0024871826171875f32.to_le_bytes());
    let x = upload(&(0..m * k).flat_map(|i| bf16::from_f32((i as i8) as f32 * 0.003).to_le_bytes()).collect::<Vec<_>>());
    let expanded = DevBuf::alloc(n * k * 2).unwrap();
    let a = DevBuf::alloc(m * n * 2).unwrap();
    let b = DevBuf::alloc(a.size()).unwrap();
    unsafe {
        assert_eq!(gpu_blas_init(64 << 20), 0);
        assert_eq!(gpu_set_fp16_shortcuts(1), 0);
        assert_eq!(gpu_h3_image_dequant(w.ptr(), s.ptr(), g.ptr(), expanded.ptr(), n as i32, k as i32, st.raw()), 0);
        assert_eq!(gpu_gemm(x.ptr(), k as i64, expanded.ptr(), k as i64, a.ptr(), n as i64, null(),
            m as i64, n as i64, k as i64, 1, DT_BF16, DT_BF16, 1.0, 0.0, st.raw()), 0);
        assert_eq!(gpu_h3_image_gemm(x.ptr(), w.ptr(), s.ptr(), g.ptr(), b.ptr(), expanded.ptr(),
            m as i32, n as i32, k as i32, n as i32, st.raw()), 0);
        assert_eq!(gpu_set_fp16_shortcuts(0), 0);
    }
    let mut expected = vec![0; a.size()];
    let mut actual = vec![0; b.size()];
    a.download(0, &mut expected, &st).unwrap();
    b.download(0, &mut actual, &st).unwrap();
    assert!(actual == expected);
}
