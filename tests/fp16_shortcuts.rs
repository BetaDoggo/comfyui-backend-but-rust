//! `--fp16-shortcuts`' GEMM against the bf16 one: the same product to within bf16's rounding, for values far past
//! fp16's range, with strides, a bias, alpha and beta, whole and in chunks. Skipped on GPUs the option refuses.
use diffusion::cuda::{self, DevBuf, Event, Stream};
use diffusion::ffi::{self, DT_BF16, DT_F32};
use half::bf16;
use std::ptr::null;

struct Rng(u32);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 >> 8) as f32 / (1 << 23) as f32 - 1.0
    }
}

/// bf16 [rows][stride], row r scaled by `scale(r)`
fn rows(rng: &mut Rng, rows: usize, stride: usize, scale: impl Fn(usize) -> f32) -> Vec<u8> {
    (0..rows * stride).flat_map(|i| bf16::from_f32(rng.f() * scale(i / stride)).to_le_bytes()).collect()
}

fn upload(v: &[u8], st: &Stream) -> DevBuf {
    let d = DevBuf::alloc(v.len()).unwrap();
    d.upload(0, v, st).unwrap();
    d
}

fn read(d: &DevBuf, dt: i32, n: usize, st: &Stream) -> Vec<f32> {
    let mut b = vec![0u8; n * if dt == DT_F32 { 4 } else { 2 }];
    d.download(0, &mut b, st).unwrap();
    st.sync().unwrap();
    if dt == DT_F32 {
        b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    } else {
        b.chunks_exact(2).map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect()
    }
}

#[test]
fn matches_the_bf16_gemm() {
    cuda::init(0).unwrap();
    let st = Stream::new().unwrap();
    assert_eq!(unsafe { ffi::gpu_blas_init(64 << 20) }, 0);
    // Exercise startup and reconfiguration in one process. The same switch
    // gates the general GEMM path and pi-H3's fused corrections.
    let turing = cuda::device_cc().unwrap() == 75;
    for (requested, expected) in [(None, turing), (Some(false), false), (None, turing)] {
        assert_eq!(cuda::configure_fp16_shortcuts(requested).unwrap(), expected);
        assert_eq!(unsafe { ffi::gpu_fp16_shortcuts_enabled() }, i32::from(expected));
    }
    if cuda::configure_fp16_shortcuts(Some(true)).is_err() {
        eprintln!("skipped: --fp16-shortcuts isn't for this GPU");
        return;
    }
    if turing {
        packed_rows_match_scalar(&st);
    }
    let mut rng = Rng(12345);
    // (m, n, k, extra stride, bias, output, alpha, beta, largest activation, largest weight)
    let cases: [(usize, usize, usize, usize, bool, i32, f32, f32, f32, f32); 10] = [
        (4096, 2048, 2048, 0, false, DT_BF16, 1.0, 0.0, 3.0, 0.05),
        (4096, 6144, 2048, 0, false, DT_BF16, 1.0, 0.0, 3.0, 0.05),
        (4096, 2048, 8192, 0, false, DT_BF16, 1.0, 0.0, 3.0, 0.05), // rows and columns both in chunks
        (140000, 128, 128, 0, true, DT_BF16, 1.0, 0.0, 3.0, 0.05), // more rows than a grid is high, as Steppe's
        (1003, 1001, 1024, 0, true, DT_BF16, 1.0, 0.0, 3.0, 0.05),
        (512, 3072, 3072, 16, true, DT_BF16, 0.7, 0.0, 3.0, 0.05),
        (512, 2048, 2048, 16, false, DT_F32, 0.7, 1.0, 3.0, 0.05),
        (4096, 128, 2048, 0, false, DT_BF16, 1.0, 0.0, 3.0, 0.001), // a LoRA's first half
        (512, 2048, 2048, 0, false, DT_BF16, 1.0, 0.0, 1e8, 0.05),   // far past fp16's 65504
        (512, 2048, 2048, 0, false, DT_BF16, 1.0, 0.0, 1e-7, 1e-6),  // under its smallest
    ];
    for (m, n, k, pad, bias, out, alpha, beta, amax, wmax) in cases {
        let (lda, ldw, ldd) = (k + pad, k + pad, n + pad);
        // rows of very different sizes, so one scale for the matrix would lose the small ones
        let a = upload(&rows(&mut rng, m, lda, |r| amax * [1.0, 0.1, 1e-3][r % 3]), &st);
        let w = upload(&rows(&mut rng, n, ldw, |r| wmax * [1.0, 0.3][r % 2]), &st);
        let b = bias.then(|| upload(&rows(&mut rng, 1, n, |_| 0.5), &st));
        let start: Vec<u8> = (0..m * ldd).flat_map(|_| if out == DT_F32 { rng.f().to_le_bytes().to_vec() } else { bf16::from_f32(rng.f()).to_le_bytes().to_vec() }).collect();
        let mut got = Vec::new();
        let mut ms = [0f32; 2];
        for on in [0, 1] {
            assert_eq!(unsafe { ffi::gpu_set_fp16_shortcuts(on) }, 0);
            let d = upload(&start, &st);
            let run = || unsafe {
                ffi::gpu_gemm(a.ptr(), lda as i64, w.ptr(), ldw as i64, d.ptr(), ldd as i64, b.as_ref().map_or(null(), |b| b.ptr() as *const _), m as i64,
                    n as i64, k as i64, 1, DT_BF16, out, alpha, beta, st.raw())
            };
            assert_eq!(run(), 0);
            got.push(read(&d, out, m * ldd, &st));
            let (t0, t1) = (Event::timing().unwrap(), Event::timing().unwrap());
            t0.record(&st).unwrap();
            for _ in 0..4 {
                assert_eq!(run(), 0);
            }
            t1.record(&st).unwrap();
            st.sync().unwrap();
            ms[on as usize] = t1.elapsed_ms(&t0).unwrap() / 4.0;
        }
        // by row, as the rows differ in size
        let mut worst = 0f64;
        for (x, y) in got[0].chunks_exact(ldd).zip(got[1].chunks_exact(ldd)) {
            assert_eq!(x[n..], y[n..], "the stride's padding was written");
            assert!(y.iter().all(|v| v.is_finite()));
            let (mut e, mut s) = (0f64, 0f64);
            for (p, q) in x[..n].iter().zip(&y[..n]) {
                e += (*p as f64 - *q as f64).powi(2);
                s += (*p as f64).powi(2);
            }
            worst = worst.max((e / s).sqrt());
        }
        println!("{m}x{n}x{k} amax {amax:e}: bf16 {:.2} ms, fp16 {:.2} ms, worst row {worst:.1e} off", ms[0], ms[1]);
        assert!(worst < 2e-3, "{m}x{n}x{k}: a row is {worst:e} off");
    }
    unsafe { ffi::gpu_set_fp16_shortcuts(0) };
}

// Offset both inputs by one bf16 to force the old scalar conversion. cuBLAS
// sees the same aligned fp16 tiles in both runs, so even f32 outputs must match.
fn packed_rows_match_scalar(st: &Stream) {
    let mut rng = Rng(762);
    let (m, n) = (513usize, 384usize);
    for k in [768usize, 3072, 5376, 14336, 16384] {
        let stride = k + 8;
        let x = rows(&mut rng, m, stride, |r| [0., 1e-12, 1., 1e8][r % 4]);
        let w = rows(&mut rng, n, stride, |r| [0.5, 1e-9, 1e6][r % 3]);
        let a = DevBuf::alloc(x.len() + 2).unwrap();
        let b = DevBuf::alloc(w.len() + 2).unwrap();
        let out = DevBuf::alloc(m * n * 4).unwrap();
        let run = |offset: usize| {
            a.upload(offset, &x, st).unwrap();
            b.upload(offset, &w, st).unwrap();
            let rc = unsafe {
                ffi::gpu_gemm(a.at(offset), stride as i64, b.at(offset), stride as i64, out.ptr(), n as i64, null(),
                    m as i64, n as i64, k as i64, 1, DT_BF16, DT_F32, 1.0, 0.0, st.raw())
            };
            assert_eq!(rc, 0);
            let mut bytes = vec![0; out.size()];
            out.download(0, &mut bytes, st).unwrap();
            bytes
        };
        assert!(run(2) == run(0), "row packing changed the product for k={k}");
    }
}
