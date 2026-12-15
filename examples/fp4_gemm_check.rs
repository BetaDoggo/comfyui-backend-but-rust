//! The NVFP4 GEMM (`gpu_fp4_gemm`, w4a4 with ConvRot) against bf16 cuBLAS and the int8 ConvRot GEMM, on random rows with
//! a few large channels, at Anima's block projection shapes: error relative to bf16, and time per call with its
//! activation quantizer. First it checks the kernel against an exact product of the same FP4 values, decoded on the CPU.
//! Needs a GPU the FP4 kernel runs on (CUDA_ARCH 120 or 121).
//! Usage: fp4_gemm_check [m] [iters]
use diffusion::cuda::{DevBuf, Stream};
use diffusion::ffi::{self, P};
use half::bf16;
use std::time::Instant;

const DT_F32: i32 = 0;
const DT_BF16: i32 = 2;
const PRO_PLAIN: i32 = 0;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 + 0.5) / (1u64 << 24) as f32
    }
    fn normal(&mut self) -> f32 {
        let (a, b) = (self.next(), self.next());
        (-2.0 * a.ln()).sqrt() * (std::f32::consts::TAU * b).cos()
    }
}

fn p(d: &DevBuf) -> P {
    d.ptr() as P
}

fn upload(v: &[f32], s: &Stream) -> DevBuf {
    let d = DevBuf::alloc(v.len() * 2).unwrap();
    d.upload(0, &v.iter().flat_map(|x| bf16::from_f32(*x).to_le_bytes()).collect::<Vec<u8>>(), s).unwrap();
    d
}

fn bytes(d: &DevBuf, n: usize, s: &Stream) -> Vec<u8> {
    let mut b = vec![0u8; n];
    d.download(0, &mut b, s).unwrap();
    s.sync().unwrap();
    b
}

fn download(d: &DevBuf, n: usize, s: &Stream) -> Vec<f32> {
    bytes(d, n * 2, s).chunks(2).map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect()
}

fn compare(a: &[f32], r: &[f32]) -> f64 {
    let (mut e, mut n) = (0f64, 0f64);
    for (&x, &y) in a.iter().zip(r) {
        e += ((x - y) as f64).powi(2);
        n += (y as f64).powi(2);
    }
    (e / n).sqrt()
}

fn e4m3_value(b: u8) -> f32 {
    let (e, m) = ((b >> 3) & 15, b & 7);
    if e == 0 { m as f32 / 8.0 * (-6f32).exp2() } else { (1.0 + m as f32 / 8.0) * (e as f32 - 7.0).exp2() }
}

fn e2m1_value(c: u8) -> f32 {
    const V: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    if c & 8 != 0 { -V[(c & 7) as usize] } else { V[(c & 7) as usize] }
}

/// The first `rows` rows of an NVFP4 matrix decoded: q [rows, k/2], sf [k/128][sf_rows][8], scale [rows].
fn decode(q: &[u8], sf: &[u8], sf_rows: usize, sc: &[f32], rows: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0f32; rows * k];
    for r in 0..rows {
        for c in 0..k {
            let byte = q[r * k / 2 + c / 2];
            let code = if c % 2 == 0 { byte & 15 } else { byte >> 4 };
            out[r * k + c] = e2m1_value(code) * e4m3_value(sf[((c / 128) * sf_rows + r) * 8 + (c % 128) / 16]) * sc[r];
        }
    }
    out
}

struct Fp4 {
    q: DevBuf,
    sf: DevBuf,
    sc: DevBuf,
}

impl Fp4 {
    fn alloc(rows: usize, k: usize) -> Fp4 {
        Fp4 { q: DevBuf::alloc(rows * k / 2).unwrap(), sf: DevBuf::alloc(rows.div_ceil(128) * 128 * k / 16).unwrap(), sc: DevBuf::alloc(rows * 4).unwrap() }
    }
    fn quant(&self, dt: i32, x: P, rows: usize, k: usize, s: &Stream) {
        let r = unsafe {
            ffi::gpu_quant_rows_fp4(dt, PRO_PLAIN, x, k as i64, std::ptr::null(), 0.0, std::ptr::null(), std::ptr::null(),
                self.q.ptr(), self.sf.ptr(), self.sc.ptr(), rows as i32, k as i32, rows.div_ceil(128) as i32 * 128, 1, s.raw())
        };
        assert_eq!(r, 0, "gpu_quant_rows_fp4");
    }
}

#[test]
fn h3_packed_rows() {
    diffusion::cuda::init(0).unwrap();
    let s = Stream::new().unwrap();
    let mut rng = Rng(791);
    let mut values = |n| (0..n).map(|_| rng.normal()).collect::<Vec<_>>();
    let floats = |v: Vec<f32>| {
        let d = DevBuf::alloc(v.len() * 4).unwrap();
        d.upload(0, &v.into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>(), &s).unwrap();
        d
    };
    let rows = 7;
    let stride = 3 * 56 * 128;
    let qkv = values(rows * stride);
    let (a, b) = (upload(&qkv, &s), upload(&qkv, &s));
    let (q, k, table) = (floats(values(128)), floats(values(128)), floats(values(rows * 96)));
    unsafe {
        for (offset, weight) in [(0, &q), (56 * 128, &k)] {
            assert_eq!(ffi::gpu_rope_bf16(a.at(offset * 2), stride as i64, 128, p(weight), 1e-6, p(&table),
                rows as i32, 56, 128, 48, s.raw()), 0);
        }
        assert_eq!(ffi::gpu_h3_qk_rope(b.ptr(), p(&q), p(&k), 1e-6, p(&table), rows as i32, s.raw()), 0);
    }
    assert!(bytes(&a, a.size(), &s) == bytes(&b, b.size(), &s));

    let cols = 5376;
    let y = upload(&values(rows * cols), &s);
    let gates = upload(&values(13 * cols), &s);
    let sel = [6i32, 6, 12, 0, 0, 0, 6];
    let ids = DevBuf::alloc(rows * 4).unwrap();
    ids.upload(0, &sel.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<_>>(), &s).unwrap();
    unsafe {
        for (i, &gate) in sel.iter().enumerate() {
            assert_eq!(ffi::gpu_add_gated_bf16(a.at(i * cols * 2), cols as i64, y.at(i * cols * 2), cols as i64,
                gates.at(gate as usize * cols * 2), 1, cols as i32, s.raw()), 0);
        }
        assert_eq!(ffi::gpu_h3_gated(b.ptr(), p(&y), p(&gates), p(&ids), rows as i32, cols as i32, s.raw()), 0);
    }
    assert!(bytes(&a, a.size(), &s) == bytes(&b, b.size(), &s));
}

// Check both outputs of each fused activation against the two separate kernels.
#[test]
fn h3_activations() {
    diffusion::cuda::init(0).unwrap();
    let s = Stream::new().unwrap();
    let null = std::ptr::null();
    let mut rng = Rng(632);
    let m = 128;
    for (pro, k, stride) in [(ffi::PRO_ADALN, 5376, 5376), (ffi::PRO_SWIGLU, 14336, 28672)] {
        let mut input = |n| upload(&(0..n).map(|_| rng.normal()).collect::<Vec<_>>(), &s);
        let (x, scale, shift) = (input(m * stride), input(k), input(k));
        let smooth = upload(&(0..k).map(|_| 0.5 + rng.next()).collect::<Vec<_>>(), &s);
        let (a, b) = (Fp4::alloc(m, k), Fp4::alloc(m, k));
        let (u, v) = (DevBuf::alloc(m * k * 2).unwrap(), DevBuf::alloc(m * k * 2).unwrap());
        let (sc, sh) = if pro == ffi::PRO_ADALN { (p(&scale), p(&shift)) } else { (null, null) };
        unsafe {
            assert_eq!(ffi::gpu_prologue_rows(DT_BF16, pro, p(&x), stride as i64, null, 0, k as i64, null, 1e-6, sc, sh,
                u.ptr(), k as i64, m as i32, k as i32, s.raw()), 0);
            assert_eq!(ffi::gpu_quant_rows_fp4_smooth(p(&u), k as i64, p(&smooth), a.q.ptr(), a.sf.ptr(), a.sc.ptr(),
                m as i32, k as i32, m as i32, s.raw()), 0);
            assert_eq!(ffi::gpu_h3_quant(pro, p(&x), sc, sh, 1e-6, p(&smooth), v.ptr(), b.q.ptr(), b.sf.ptr(), b.sc.ptr(),
                m as i32, k as i32, m as i32, s.raw()), 0);
        }
        for (old, fused) in [(&u, &v), (&a.q, &b.q), (&a.sf, &b.sf), (&a.sc, &b.sc)] {
            assert!(bytes(old, old.size(), &s) == bytes(fused, fused.size(), &s), "prologue {pro}, {} bytes", old.size());
        }
    }
}

// Exercise both correction paths, including a partial group of row tiles and a single-row tail.
#[test]
fn h3_corrections() {
    diffusion::cuda::init(0).unwrap();
    if unsafe { ffi::gpu_fp4_gemm_supported() } != 1 {
        return;
    }
    let s = Stream::new().unwrap();
    let (m, n, k) = (1281, 256, 256);
    let mut rng = Rng(927);
    let mut values = |len| (0..len).map(|_| (rng.next() * 9.).floor() - 4.).collect::<Vec<_>>();
    let (a, w) = (Fp4::alloc(m, k), Fp4::alloc(n, k));
    a.quant(DT_BF16, p(&upload(&values(m * k), &s)), m, k, &s);
    w.quant(DT_BF16, p(&upload(&values(n * k), &s)), n, k, &s);
    let (mid, up, adapter) = (values(m * 96), values(n * 32), values(n * 64));
    let (dm, du, da) = (upload(&mid, &s), upload(&up, &s), upload(&adapter, &s));
    let out = DevBuf::alloc(m * n * 2).unwrap();
    let null = std::ptr::null();
    let rc = unsafe {
        ffi::gpu_fp4_gemm(p(&a.q), p(&a.sf), p(&a.sc), p(&w.q), p(&w.sf), p(&w.sc), null, null, null,
            out.ptr(), n as i64, m as i64, n as i64, k as i64, s.raw())
    };
    assert_eq!(rc, 0);
    let mut expected = download(&out, m * n, &s);
    for (rank, x, y, branch) in [(32, &mid[..], &up, null), (64, &mid[m * 32..], &adapter, p(&da))] {
        let rc = unsafe {
            ffi::gpu_h3_fp4_gemm(p(&a.q), p(&a.sf), p(&a.sc), p(&w.q), p(&w.sf), p(&w.sc), p(&dm), p(&du), branch,
                out.ptr(), m as i32, n as i32, k as i32, s.raw())
        };
        assert_eq!(rc, 0);
        for (i, got) in download(&out, m * n, &s).into_iter().enumerate() {
            let delta: f32 = (0..rank).map(|j| x[i / n * rank + j] * y[i % n * rank + j]).sum();
            expected[i] = bf16::from_f32(expected[i] + delta).to_f32();
            assert_eq!(got, expected[i], "rank {rank}, element {i}");
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let m: usize = args.get(1).and_then(|a| a.parse().ok()).unwrap_or(4096);
    let iters: usize = args.get(2).and_then(|a| a.parse().ok()).unwrap_or(20);
    diffusion::cuda::init(0).unwrap();
    assert_eq!(unsafe { ffi::gpu_blas_init(64 << 20) }, 0);
    let s = Stream::new().unwrap();
    assert_eq!(unsafe { ffi::gpu_fp4_gemm_supported() }, 1, "no FP4 GEMM in this build or on this GPU");
    let null = std::ptr::null();
    // (n, k): q/k/v, an output projection, the MLP's two layers
    for (name, n, k) in [("qkv", 6144, 2048), ("out", 2048, 2048), ("mlp1", 8192, 2048), ("mlp2", 2048, 8192)] {
        let mut rng = Rng(0x1234_5678 + n as u64 * 31 + k as u64);
        // activations with a few channels 20x the rest, weights with small per-row spread
        let big: Vec<bool> = (0..k).map(|_| rng.next() < 0.01).collect();
        let a: Vec<f32> = (0..m * k).map(|i| rng.normal() * if big[i % k] { 20.0 } else { 1.0 }).collect();
        let w: Vec<f32> = (0..n * k).map(|_| rng.normal() * 0.02).collect();
        let (da, dw) = (upload(&a, &s), upload(&w, &s));
        let wf = DevBuf::alloc(n * k * 4).unwrap();
        unsafe { ffi::gpu_bf16_to_f32(p(&dw), wf.ptr(), (n * k) as i64, s.raw()) };

        // bf16 reference
        let refo = DevBuf::alloc(m * n * 2).unwrap();
        let r = unsafe { ffi::gpu_gemm(p(&da), k as i64, p(&dw), k as i64, refo.ptr(), n as i64, null, m as i64, n as i64, k as i64, 1, DT_BF16, DT_BF16, 1.0, 0.0, s.raw()) };
        assert_eq!(r, 0);
        let want = download(&refo, m * n, &s);

        // int8 ConvRot
        let (a8, as8, w8, ws8, o8) = (DevBuf::alloc(m * k).unwrap(), DevBuf::alloc(m * 4).unwrap(), DevBuf::alloc(n * k).unwrap(),
            DevBuf::alloc(n * 4).unwrap(), DevBuf::alloc(m * n * 2).unwrap());
        unsafe { ffi::gpu_convrot_requant(DT_F32, p(&wf), w8.ptr(), ws8.ptr(), n as i64, k as i32, 0, s.raw()) };
        let int8 = || unsafe {
            assert_eq!(ffi::gpu_quant_rows(DT_BF16, PRO_PLAIN, p(&da), k as i64, null, 0, 0, null, 0.0, null, null, a8.ptr(), as8.ptr(),
                m as i32, k as i32, 1, s.raw()), 0);
            assert_eq!(ffi::gpu_int8_gemm(p(&a8), p(&w8), p(&as8), p(&ws8), null, o8.ptr(), m as i64, n as i64, k as i64, DT_BF16, s.raw()), 0);
        };
        int8();
        let got8 = download(&o8, m * n, &s);

        // NVFP4
        let (fa, fw, o4) = (Fp4::alloc(m, k), Fp4::alloc(n, k), DevBuf::alloc(m * n * 2).unwrap());
        fw.quant(DT_F32, p(&wf), n, k, &s);
        let fp4 = || unsafe {
            fa.quant(DT_BF16, p(&da), m, k, &s);
            let r = ffi::gpu_fp4_gemm(p(&fa.q), p(&fa.sf), p(&fa.sc), p(&fw.q), p(&fw.sf), p(&fw.sc), null, null, null, o4.ptr(),
                n as i64, m as i64, n as i64, k as i64, s.raw());
            assert_eq!(r, 0, "gpu_fp4_gemm");
        };
        fp4();
        let got4 = download(&o4, m * n, &s);

        // the kernel against an exact product of the same FP4 values, on the first 64 rows and every column
        let rows = 64.min(m);
        let fsc = |d: &DevBuf, r: usize| bytes(d, r * 4, &s).chunks(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect::<Vec<_>>();
        let mp = m.div_ceil(128) * 128;
        let ad = decode(&bytes(&fa.q, rows * k / 2, &s), &bytes(&fa.sf, mp * k / 16, &s), mp, &fsc(&fa.sc, rows), rows, k);
        let wd = decode(&bytes(&fw.q, n * k / 2, &s), &bytes(&fw.sf, n * k / 16, &s), n, &fsc(&fw.sc, n), n, k);
        let mut exact = vec![0f32; rows * n];
        for r in 0..rows {
            for c in 0..n {
                let (x, y) = (&ad[r * k..(r + 1) * k], &wd[c * k..(c + 1) * k]);
                exact[r * n + c] = x.iter().zip(y).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32;
            }
        }
        // the decoded operands are rotated, so compare their product with the kernel's, then the rest with bf16
        let kernel_err = compare(&got4[..rows * n], &exact);

        let time = |f: &dyn Fn()| {
            for _ in 0..3 {
                f();
            }
            s.sync().unwrap();
            let t = Instant::now();
            for _ in 0..iters {
                f();
            }
            s.sync().unwrap();
            t.elapsed().as_secs_f64() * 1e6 / iters as f64
        };
        let gemm_only = |f: &dyn Fn()| time(f);
        let t8 = time(&int8);
        let t4 = time(&fp4);
        let g8 = gemm_only(&|| unsafe {
            ffi::gpu_int8_gemm(p(&a8), p(&w8), p(&as8), p(&ws8), null, o8.ptr(), m as i64, n as i64, k as i64, DT_BF16, s.raw());
        });
        let g4 = gemm_only(&|| unsafe {
            ffi::gpu_fp4_gemm(p(&fa.q), p(&fa.sf), p(&fa.sc), p(&fw.q), p(&fw.sf), p(&fw.sc), null, null, null, o4.ptr(), n as i64,
                m as i64, n as i64, k as i64, s.raw());
        });
        // the residual form, in place: d = resid + gate[n] * y, against the plain y
        let gate: Vec<f32> = (0..n).map(|_| rng.normal()).collect();
        let res: Vec<f32> = (0..m * n).map(|_| rng.normal()).collect();
        let (dg, dr) = (upload(&gate, &s), upload(&res, &s));
        let resid = || unsafe {
            ffi::gpu_fp4_gemm(p(&fa.q), p(&fa.sf), p(&fa.sc), p(&fw.q), p(&fw.sf), p(&fw.sc), null, p(&dg), p(&dr), dr.ptr(), n as i64,
                m as i64, n as i64, k as i64, s.raw());
        };
        resid();
        let gotr = download(&dr, m * n, &s);
        let q = |x: f32| bf16::from_f32(x).to_f32();
        let want_r: Vec<f32> = (0..m * n).map(|i| q(q(res[i]) + q(gate[i % n]) * got4[i])).collect();
        let resid_err = compare(&gotr, &want_r);
        let tr = time(&resid);
        let tops = |us: f64| 2.0 * m as f64 * n as f64 * k as f64 / us / 1e6;
        // a hash of the plain and residual outputs, to check a kernel change is bit-identical
        let hash = |v: &[f32]| v.iter().fold(0xcbf29ce484222325u64, |h, x| (h ^ x.to_bits() as u64).wrapping_mul(0x100000001b3));
        println!("{name} {m}x{n}x{k}: kernel vs exact FP4 product {:.5} | vs bf16: int8 {:.4}, fp4 {:.4} | outputs {:016x} {:016x}", kernel_err,
            compare(&got8, &want), compare(&got4, &want), hash(&got4), hash(&gotr));
        println!("    int8 {t8:.0} us ({g8:.0} GEMM, {:.0} TOPS) | fp4 {t4:.0} us ({g4:.0} GEMM, {:.0} TOPS) | fp4 residual GEMM {tr:.0} us, {:.1e} from plain + gate * y",
            tops(g8), tops(g4), resid_err);
    }
}
