//! FP4 attention against bf16 FlashAttention and int8 attention on random q, k and v, at Anima's shapes (16 heads of
//! 128): error relative to flash and time per call. Needs a GPU the FP4 kernel runs on (CUDA_ARCH 120 or 121).
//! Usage: fp4_attn_check [lq] [lk] [batch] [iters]
use diffusion::cuda::{self, DevBuf, Stream};
use diffusion::ffi::{self, P, PM};
use half::bf16;
use std::time::Instant;

const H: usize = 16;
const D: usize = 128;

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

fn upload(v: &[f32], s: &Stream) -> DevBuf {
    let d = DevBuf::alloc(v.len() * 2).unwrap();
    d.upload(0, &v.iter().flat_map(|x| bf16::from_f32(*x).to_le_bytes()).collect::<Vec<u8>>(), s).unwrap();
    d
}

fn download(d: &DevBuf, n: usize, s: &Stream) -> Vec<f32> {
    let mut b = vec![0u8; n * 2];
    d.download(0, &mut b, s).unwrap();
    s.sync().unwrap();
    b.chunks(2).map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect()
}

/// Relative L2 error and cosine similarity of `a` against `r`.
fn compare(a: &[f32], r: &[f32]) -> (f64, f64) {
    let (mut e, mut n, mut ab, mut aa) = (0f64, 0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(r) {
        let (x, y) = (x as f64, y as f64);
        e += (x - y) * (x - y);
        n += y * y;
        ab += x * y;
        aa += x * x;
    }
    ((e / n).sqrt(), ab / (aa.sqrt() * n.sqrt()))
}

/// x >= 0 to e4m3, round to nearest even, saturating at 448.
fn e4m3(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    let e = x.log2().floor().max(-6.0);
    let step = (e - 3.0).exp2();
    let r = x / step;
    let mut n = r.round();
    if (r - r.trunc() - 0.5).abs() < 1e-6 && n % 2.0 != 0.0 {
        n -= 1.0;
    }
    (n * step).min(448.0)
}

/// x to e2m1, round to nearest even, saturating at 6.
fn e2m1(x: f32) -> f32 {
    const V: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let a = x.abs().min(6.0);
    let mut best = 0;
    for i in 1..8 {
        let (d, db) = ((a - V[i]).abs(), (a - V[best]).abs());
        if d < db || (d == db && i % 2 == 0) {
            best = i;
        }
    }
    V[best].copysign(x)
}

/// A block of values quantized as the kernel does against row scale g: e4m3 block scale, e2m1 values.
fn quant_block(x: &mut [f32], g: f32) {
    if std::env::var("EMU_SKIP").is_ok_and(|v| v.contains(EMU_PART.with(|p| p.get()))) {
        return;
    }
    let bm = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let sb = e4m3(bm / (6.0 * g));
    for v in x.iter_mut() {
        *v = if sb > 0.0 { e2m1(*v / (sb * g)) * sb * g } else { 0.0 };
    }
}

thread_local!(static EMU_PART: std::cell::Cell<char> = const { std::cell::Cell::new('x') });

/// The kernel's arithmetic on the CPU for head `h` of batch item 0: [lq, D] out, from [rows, H, D] inputs.
fn emulate(q: &[f32], k: &[f32], v: &[f32], lq: usize, lk: usize, h: usize, sc: f32) -> Vec<f32> {
    const PMAX: f32 = 2688.0;
    let at = |x: &[f32], r: usize, d: usize| x[(r * H + h) * D + d];
    // q's scale per row; k's, given, per head
    let rows = |x: &[f32], n: usize, mean: &[f32], head: Option<f32>| -> Vec<Vec<f32>> {
        (0..n)
            .map(|r| {
                let mut row: Vec<f32> = (0..D).map(|d| at(x, r, d) - mean[d]).collect();
                let am = row.iter().fold(0f32, |m, v| m.max(v.abs()));
                let g = head.unwrap_or(if am > 0.0 { am / PMAX } else { 1.0 });
                row.chunks_mut(16).for_each(|c| quant_block(c, g));
                row
            })
            .collect()
    };
    let mean: Vec<f32> = (0..D).map(|d| (0..lk).map(|r| at(k, r, d)).sum::<f32>() / lk as f32).collect();
    EMU_PART.with(|p| p.set('q'));
    let qq = rows(q, lq, &[0.0; D], None);
    EMU_PART.with(|p| p.set('k'));
    let kam = (0..lk).flat_map(|r| (0..D).map(move |d| (r, d))).fold(0f32, |m, (r, d)| m.max((at(k, r, d) - mean[d]).abs()));
    let kq = rows(k, lk, &mean, Some(if kam > 0.0 { kam / PMAX } else { 1.0 }));
    EMU_PART.with(|p| p.set('v'));
    // v per channel, its blocks of 16 in the kernel's key order within each 32
    let tiles = lk.div_ceil(64);
    let mut vq = vec![vec![0f32; tiles * 64]; D];
    for d in 0..D {
        let am = (0..lk).map(|r| at(v, r, d).abs()).fold(0f32, f32::max);
        let g = if am > 0.0 { am / PMAX } else { 1.0 };
        for t in 0..tiles {
            for i in 0..4 {
                let (h2, t0a) = (i / 2, (i % 2) * 2);
                let keys: Vec<usize> = (0..16).map(|j| {
                    let (tt, jj, e) = (j / 8, (j % 8) / 2, j % 2);
                    t * 64 + 32 * h2 + 8 * jj + 2 * (t0a + tt) + e
                }).collect();
                let mut x: Vec<f32> = keys.iter().map(|&key| if key < lk { at(v, key, d) } else { 0.0 }).collect();
                quant_block(&mut x, g);
                for (j, &key) in keys.iter().enumerate() {
                    vq[d][key] = x[j];
                }
            }
        }
    }
    let l2e = std::f32::consts::LOG2_E;
    let mut out = vec![0f32; lq * D];
    for i in 0..lq {
        let (mut m, mut l) = (f32::NEG_INFINITY, 0f32);
        let mut acc = vec![0f32; D];
        for t in 0..tiles {
            let s: Vec<f32> = (0..64).map(|c| {
                let key = t * 64 + c;
                if key < lk { (0..D).map(|d| qq[i][d] * kq[key][d]).sum::<f32>() * sc * l2e } else { f32::NEG_INFINITY }
            }).collect();
            let n = s.iter().fold(m, |a, &b| a.max(b));
            let alpha = (m - n).exp2();
            m = n;
            let p: Vec<f32> = s.iter().map(|&x| (x - n).exp2()).collect();
            // the sum is of P as rounded
            l *= alpha;
            acc.iter_mut().for_each(|a| *a *= alpha);
            // P's blocks: keys 8 jj + 2 t0 + e of each 32, t0 in a pair
            for h2 in 0..2 {
                for pair in 0..2 {
                    let keys: Vec<usize> = (0..16).map(|j| {
                        let (tt, jj, e) = (j / 8, (j % 8) / 2, j % 2);
                        32 * h2 + 8 * jj + 2 * (2 * pair + tt) + e
                    }).collect();
                    let bm = keys.iter().fold(0f32, |a, &c| a.max(p[c]));
                    let sb = e4m3(bm * 448.0);
                    let skip_p = std::env::var("EMU_SKIP").is_ok_and(|v| v.contains('p'));
                    for &c in &keys {
                        let pq = if skip_p { p[c] * PMAX } else if sb > 0.0 { e2m1(p[c] * PMAX / sb) * sb } else { 0.0 };
                        l += pq;
                        for d in 0..D {
                            acc[d] += pq * vq[d][t * 64 + c];
                        }
                    }
                }
            }
        }
        for d in 0..D {
            out[i * D + d] = acc[d] / l;
        }
    }
    out
}

/// The kernel against its own arithmetic on the CPU, and both against exact attention, on a few heads.
fn check_emulation(lq: usize, lk: usize, s: &Stream) {
    let mut rng = Rng(12345);
    let q: Vec<f32> = (0..lq * H * D).map(|_| rng.normal() * 1.7).collect();
    let k: Vec<f32> = (0..lk * H * D).map(|i| rng.normal() * 1.7 + (i % 7) as f32 * 0.3).collect();
    let v: Vec<f32> = (0..lk * H * D).map(|i| rng.normal() + (i % 5) as f32 * 0.2).collect();
    // what the GPU sees: bf16
    let rt = |x: &[f32]| x.iter().map(|v| bf16::from_f32(*v).to_f32()).collect::<Vec<f32>>();
    let (q, k, v) = (rt(&q), rt(&k), rt(&v));
    let (qd, kd, vd) = (upload(&q, s), upload(&k, s), upload(&v, s));
    let o = DevBuf::alloc(lq * H * D * 2).unwrap();
    let ws = DevBuf::alloc(unsafe { ffi::gpu_fp4_attn_workspace(1, H as i32, H as i32, lq as i32, lk as i32) } as usize).unwrap();
    let (fi, hs, sc) = ((H * D) as i64, D as i64, 1.0 / (D as f32).sqrt());
    let rc = unsafe {
        ffi::gpu_fp4_attn(qd.ptr(), kd.ptr(), vd.ptr(), o.ptr(), ws.ptr(), 1, lq as i32, lk as i32, H as i32, H as i32, 0, fi, hs, 0, fi,
            hs, 0, fi, hs, 0, fi, hs, sc, s.raw())
    };
    assert_eq!(rc, 0);
    let got = download(&o, lq * H * D, s);
    for h in [0, 5, 15] {
        let emu = emulate(&q, &k, &v, lq, lk, h, sc);
        let mine: Vec<f32> = (0..lq * D).map(|i| got[((i / D) * H + h) * D + i % D]).collect();
        let exact: Vec<f32> = (0..lq)
            .flat_map(|i| {
                let s: Vec<f64> = (0..lk).map(|j| (0..D).map(|d| (q[(i * H + h) * D + d] * k[(j * H + h) * D + d]) as f64).sum::<f64>() * sc as f64).collect();
                let mx = s.iter().cloned().fold(f64::MIN, f64::max);
                let p: Vec<f64> = s.iter().map(|x| (x - mx).exp()).collect();
                let l: f64 = p.iter().sum();
                (0..D).map(|d| (0..lk).map(|j| p[j] * v[(j * H + h) * D + d] as f64).sum::<f64>() / l).map(|x| x as f32).collect::<Vec<_>>()
            })
            .collect();
        let (ee, ce) = compare(&mine, &emu);
        let (ex, _) = compare(&mine, &exact);
        let (ue, _) = compare(&emu, &exact);
        println!("head {h}: kernel vs emulation rel err {ee:.5} (cos {ce:.6}); vs exact: kernel {ex:.4}, emulation {ue:.4}");
    }
}

/// The fused q/k norm and RoPE against gpu_qk_norm_rope run first, on an Anima-shaped [l, q | k | v] buffer.
fn check_fused(l: usize, s: &Stream) {
    let row = 3 * H * D;
    let mut rng = Rng(99);
    let x: Vec<f32> = (0..l * row).map(|i| rng.normal() * 3.0 + (i % 11) as f32 * 0.1).collect();
    let w: Vec<f32> = (0..2 * D).map(|_| 0.5 + rng.next()).collect();
    // split-half RoPE over a 64x64 grid's rows and columns, as a table [l][64] x (cos, sin)
    let rope: Vec<f32> = (0..l).flat_map(|t| (0..D / 2).flat_map(move |j| {
        let pos = if j < 32 { t / 64 } else { t % 64 } as f32;
        let a = pos / 10000f32.powf((j % 32) as f32 / 32.0);
        [a.cos(), a.sin()]
    })).collect();
    let f32_up = |v: &[f32]| { let d = DevBuf::alloc(v.len() * 4).unwrap(); d.upload(0, &diffusion::st::f32_bytes(v), s).unwrap(); d };
    let (wd, rd) = (f32_up(&w), f32_up(&rope));
    let (raw, normed) = (upload(&x, s), upload(&x, s));
    let qw = wd.ptr() as P;
    let kw = unsafe { (wd.ptr() as *const u8).add(D * 4) } as P;
    unsafe {
        assert_eq!(ffi::gpu_qk_norm_rope(2, D as i32, normed.ptr(), row as i64, 0, (H * D) as i32, H as i32, H as i32, qw, kw, 1e-6,
            rd.ptr(), 2, l as i32, s.raw()), 0);
    }
    let n = l * H * D;
    let (o1, o2) = (DevBuf::alloc(n * 2).unwrap(), DevBuf::alloc(n * 2).unwrap());
    let ws = DevBuf::alloc(unsafe { ffi::gpu_fp4_attn_workspace(1, H as i32, H as i32, l as i32, l as i32) } as usize).unwrap();
    let (rs, hs, sc, fi) = (row as i64, D as i64, 1.0 / (D as f32).sqrt(), (H * D) as i64);
    let at = |b: &DevBuf, o: usize| unsafe { (b.ptr() as *const u8).add(o * 2) } as P;
    unsafe {
        assert_eq!(ffi::gpu_fp4_attn_norm_rope(at(&raw, 0), at(&raw, H * D), at(&raw, 2 * H * D), o1.ptr(), ws.ptr(), 1, l as i32, l as i32,
            H as i32, H as i32, 0, rs, hs, 0, rs, hs, 0, rs, hs, 0, fi, hs, sc, qw, kw, 1e-6, rd.ptr(), s.raw()), 0);
        assert_eq!(ffi::gpu_fp4_attn(at(&normed, 0), at(&normed, H * D), at(&normed, 2 * H * D), o2.ptr(), ws.ptr(), 1, l as i32, l as i32,
            H as i32, H as i32, 0, rs, hs, 0, rs, hs, 0, rs, hs, 0, fi, hs, sc, s.raw()), 0);
    }
    let (a, b) = (download(&o1, n, s), download(&o2, n, s));
    let same = a.iter().zip(&b).filter(|(x, y)| x == y).count();
    let (e, c) = compare(&a, &b);
    println!("fused norm+rope vs norm first: {same} of {n} values identical, rel err {e:.2e}, cos {c:.7}");
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.get(1).map(String::as_str) == Some("fused") {
        cuda::init(0).unwrap();
        let s = Stream::new().unwrap();
        check_fused(4096, &s);
        return;
    }
    if a.get(1).map(String::as_str) == Some("emulate") {
        cuda::init(0).unwrap();
        let s = Stream::new().unwrap();
        check_emulation(200, 333, &s);
        return;
    }
    let arg = |i: usize, d: usize| a.get(i).map_or(d, |v| v.parse().unwrap());
    let (lq, lk, b, iters) = (arg(1, 4096), arg(2, 4096), arg(3, 1), arg(4, 20));
    cuda::init(0).unwrap();
    if unsafe { ffi::gpu_fp4_attn_supported() } == 0 {
        eprintln!("FP4 attention isn't built for this GPU");
        std::process::exit(1);
    }
    let s = Stream::new().unwrap();
    let sc = 1.0 / (D as f32).sqrt();
    let (fi, hs) = ((H * D) as i64, D as i64);
    let (qb, kb) = ((lq * H * D) as i64, (lk * H * D) as i64);

    // sharpness: how far the logits spread; offset: a mean every key shares, which smoothing takes off
    for (sharp, offset) in [(1.0f32, 0.0f32), (3.0, 0.0), (3.0, 4.0), (6.0, 2.0)] {
        let mut rng = Rng(0x9e3779b97f4a7c15);
        let chan: Vec<f32> = (0..D).map(|_| offset * rng.normal()).collect();
        let q: Vec<f32> = (0..b * lq * H * D).map(|_| rng.normal() * sharp.sqrt()).collect();
        let k: Vec<f32> = (0..b * lk * H * D).map(|i| rng.normal() * sharp.sqrt() + chan[i % D]).collect();
        let v: Vec<f32> = (0..b * lk * H * D).map(|i| rng.normal() + 0.5 * chan[i % D]).collect();
        let (qd, kd, vd) = (upload(&q, &s), upload(&k, &s), upload(&v, &s));
        let n = b * lq * H * D;
        let (o_ref, o_fp4, o_i8) = (DevBuf::alloc(n * 2).unwrap(), DevBuf::alloc(n * 2).unwrap(), DevBuf::alloc(n * 2).unwrap());
        let lse = DevBuf::alloc(b * H * lq * 4).unwrap();
        let ws4 = DevBuf::alloc(unsafe { ffi::gpu_fp4_attn_workspace(b as i32, H as i32, H as i32, lq as i32, lk as i32) } as usize).unwrap();
        let ws8 = DevBuf::alloc(unsafe { ffi::gpu_int8_attn_workspace(b as i32, H as i32, H as i32, lq as i32, lk as i32) } as usize).unwrap();
        let (qp, kp, vp) = (qd.ptr() as P, kd.ptr() as P, vd.ptr() as P);
        let flash = |o: PM| unsafe {
            ffi::gpu_flash_attn(qp, kp, vp, o, lse.ptr(), b as i32, lq as i32, lk as i32, H as i32, H as i32, qb, fi, hs, kb, fi, hs, kb, fi,
                hs, qb, fi, hs, sc, 0, s.raw())
        };
        let fp4 = |o: PM| unsafe {
            ffi::gpu_fp4_attn(qp, kp, vp, o, ws4.ptr(), b as i32, lq as i32, lk as i32, H as i32, H as i32, qb, fi, hs, kb, fi, hs, kb, fi, hs,
                qb, fi, hs, sc, s.raw())
        };
        let int8 = |o: PM| unsafe {
            ffi::gpu_int8_attn(qp, kp, vp, o, ws8.ptr(), b as i32, lq as i32, lk as i32, H as i32, H as i32, qb, fi, hs, kb, fi, hs, kb, fi, hs,
                qb, fi, hs, sc, s.raw())
        };
        assert_eq!(flash(o_ref.ptr()), 0);
        assert_eq!(fp4(o_fp4.ptr()), 0);
        assert_eq!(int8(o_i8.ptr()), 0);
        let r = download(&o_ref, n, &s);
        let (e4, c4) = compare(&download(&o_fp4, n, &s), &r);
        let (e8, c8) = compare(&download(&o_i8, n, &s), &r);
        println!("sharp {sharp} offset {offset}: fp4 rel err {e4:.4} cos {c4:.5} | int8 rel err {e8:.4} cos {c8:.5}");
    }

    // timing, on the last inputs' shapes
    let n = b * lq * H * D;
    let (qd, kd, vd, o) = (DevBuf::alloc(b * lq * H * D * 2).unwrap(), DevBuf::alloc(b * lk * H * D * 2).unwrap(),
        DevBuf::alloc(b * lk * H * D * 2).unwrap(), DevBuf::alloc(n * 2).unwrap());
    let mut rng = Rng(7);
    let fill: Vec<f32> = (0..b * lk.max(lq) * H * D).map(|_| rng.normal()).collect();
    qd.upload(0, &fill[..b * lq * H * D].iter().flat_map(|x| bf16::from_f32(*x).to_le_bytes()).collect::<Vec<u8>>(), &s).unwrap();
    for d in [&kd, &vd] {
        d.upload(0, &fill[..b * lk * H * D].iter().flat_map(|x| bf16::from_f32(*x).to_le_bytes()).collect::<Vec<u8>>(), &s).unwrap();
    }
    let lse = DevBuf::alloc(b * H * lq * 4).unwrap();
    let ws4 = DevBuf::alloc(unsafe { ffi::gpu_fp4_attn_workspace(b as i32, H as i32, H as i32, lq as i32, lk as i32) } as usize).unwrap();
    let ws8 = DevBuf::alloc(unsafe { ffi::gpu_int8_attn_workspace(b as i32, H as i32, H as i32, lq as i32, lk as i32) } as usize).unwrap();
    let (qp, kp, vp, op) = (qd.ptr() as P, kd.ptr() as P, vd.ptr() as P, o.ptr());
    let time = |name: &str, f: &dyn Fn() -> i32| {
        for _ in 0..3 {
            assert_eq!(f(), 0);
        }
        s.sync().unwrap();
        let t = Instant::now();
        for _ in 0..iters {
            f();
        }
        s.sync().unwrap();
        let ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
        let tops = 4.0 * (b * H * lq * lk * D) as f64 / (ms * 1e-3) / 1e12;
        println!("{name}: {ms:.3} ms ({tops:.0} TOPS)");
    };
    time("flash", &|| unsafe {
        ffi::gpu_flash_attn(qp, kp, vp, op, lse.ptr(), b as i32, lq as i32, lk as i32, H as i32, H as i32, qb, fi, hs, kb, fi, hs, kb, fi, hs, qb,
            fi, hs, sc, 0, s.raw())
    });
    time("int8", &|| unsafe {
        ffi::gpu_int8_attn(qp, kp, vp, op, ws8.ptr(), b as i32, lq as i32, lk as i32, H as i32, H as i32, qb, fi, hs, kb, fi, hs, kb, fi, hs, qb,
            fi, hs, sc, s.raw())
    });
    time("fp4", &|| unsafe {
        ffi::gpu_fp4_attn(qp, kp, vp, op, ws4.ptr(), b as i32, lq as i32, lk as i32, H as i32, H as i32, qb, fi, hs, kb, fi, hs, kb, fi, hs, qb,
            fi, hs, sc, s.raw())
    });
}
