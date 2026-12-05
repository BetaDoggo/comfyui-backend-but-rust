//! Sparse attention timings at H3's shape (56 heads of 128, q, k and v interleaved as H3's qkv rows): Sol-Attn, its
//! top-k routing, Sol³ in int8 and dense int8 attention, on synthetic rows where blocks of 64 share part of their content
//! (as `tests/sol3_attn_match.rs` builds them). Prints each call's time and a hash of its output, so a kernel change can
//! be checked for bit-identical output.
//! Usage: sparse_bench [tokens] [iters]
use diffusion::cuda::{self, DevBuf, Stream};
use diffusion::ffi::{self, P};
use std::time::Instant;

const H: usize = 56;
const HD: usize = 128;

fn hash_unit(idx: u64, salt: u64) -> f32 {
    let mut u = (idx.wrapping_mul(2654435761).wrapping_add(salt) & 0xFFFF_FFFF) as u32;
    u ^= u >> 15;
    u = u.wrapping_mul(2246822519);
    u ^= u >> 13;
    u = u.wrapping_mul(3266489917);
    u ^= u >> 16;
    (u as f64 / 4294967296.0 - 0.5) as f32
}

/// [T, 3, H, 128] bf16: each row a block-shared part (one of 11 patterns) plus its own noise.
fn qkv(t: usize) -> Vec<u8> {
    let mut out = vec![0u8; t * 3 * H * HD * 2];
    for (j, salt) in [1u64, 2, 3].into_iter().enumerate() {
        for r in 0..t {
            let group = ((r / 64) % 11) as u64;
            for h in 0..H {
                for d in 0..HD {
                    let shared = hash_unit((group * H as u64 + h as u64) * HD as u64 + d as u64, salt);
                    let own = hash_unit(((r * H + h) * HD + d) as u64, salt + 7919);
                    let v = half::bf16::from_f32(4.0 * shared + own).to_bits();
                    let at = ((r * 3 + j) * H * HD + h * HD + d) * 2;
                    out[at..at + 2].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
    }
    out
}

fn digest(d: &DevBuf, n: usize, st: &Stream) -> u64 {
    let mut b = vec![0u8; n];
    d.download(0, &mut b, st).unwrap();
    st.sync().unwrap();
    b.iter().fold(0xcbf29ce484222325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100000001b3))
}

fn time(name: &str, iters: usize, out: &DevBuf, n: usize, st: &Stream, mut f: impl FnMut()) {
    f();
    st.sync().unwrap();
    let t0 = Instant::now();
    for _ in 0..iters {
        f();
    }
    st.sync().unwrap();
    let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
    println!("{name:<22} {ms:8.2} ms   output {:016x}", digest(out, n, st));
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let t: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(14_592);
    let iters: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(10);
    cuda::init(0).unwrap();
    let st = Stream::new().unwrap();
    let input = DevBuf::alloc(t * 3 * H * HD * 2).unwrap();
    input.upload(0, &qkv(t), &st).unwrap();
    let (q, k, v) = (input.ptr() as P, input.at(H * HD * 2) as P, input.at(2 * H * HD * 2) as P);
    let (rs, hs) = ((3 * H * HD) as i64, HD as i64);
    let n = t * H * HD * 2;
    let out = DevBuf::alloc(n).unwrap();
    let sc = 1.0 / (HD as f32).sqrt();
    // H3's sinks: the first block's keys exact for everyone
    let (s0, s1) = (0, 1);
    println!("{t} tokens, {H} heads, {iters} iterations");

    let ws = DevBuf::alloc(unsafe { ffi::gpu_int8_attn_workspace(1, H as i32, H as i32, t as i32, t as i32) } as usize).unwrap();
    let (bs, ors) = (t as i64 * rs, (H * HD) as i64);
    time("int8 dense", iters, &out, n, &st, || {
        let c = unsafe {
            ffi::gpu_int8_attn(q, k, v, out.ptr(), ws.ptr(), 1, t as i32, t as i32, H as i32, H as i32, bs, rs, hs, bs, rs, hs, bs, rs, hs,
                t as i64 * ors, ors, HD as i64, sc, st.raw())
        };
        assert_eq!(c, 0);
    });
    drop(ws);

    let sw = DevBuf::alloc(unsafe { ffi::gpu_sol_attn_workspace(t as i32, H as i32, 0) } as usize).unwrap();
    time("sol-attn tau 1.3", iters, &out, n, &st, || {
        let c = unsafe { ffi::gpu_sol_attn(q, k, v, out.ptr(), sw.ptr(), t as i32, H as i32, rs, hs, 1.3, sc, std::ptr::null(), s0, s1, 0, 0, 0, st.raw()) };
        assert_eq!(c, 0);
    });
    let nb = t.div_ceil(64);
    let thr = DevBuf::alloc(H * nb * 4).unwrap();
    let scratch = DevBuf::alloc(unsafe { ffi::gpu_sol_topk_workspace(t as i32, H as i32) } as usize).unwrap();
    let kk = ((nb - 1) as f32 * 0.2).round() as i32;
    time("top-k 20%", iters, &out, n, &st, || {
        let c = unsafe {
            ffi::gpu_sol_topk_threshold(q, k, rs, hs, t as i32, H as i32, kk, sc, s0, s1, thr.ptr(), scratch.ptr(), st.raw())
        };
        assert_eq!(c, 0);
        let c = unsafe { ffi::gpu_sol_attn(q, k, v, out.ptr(), sw.ptr(), t as i32, H as i32, rs, hs, 1.3, sc, thr.ptr() as P, s0, s1, 0, 0, 0, st.raw()) };
        assert_eq!(c, 0);
    });
    drop((sw, thr, scratch));

    let w3 = DevBuf::alloc(unsafe { ffi::gpu_sol3_workspace(t as i32, H as i32, H as i32, 1) } as usize).unwrap();
    time("sol3 int8", iters, &out, n, &st, || {
        let c = unsafe { ffi::gpu_sol3_attn(q, k, v, out.ptr(), w3.ptr(), t as i32, H as i32, H as i32, rs, hs, ors, 0, 1, st.raw()) };
        assert_eq!(c, 0);
    });
    println!("sol3 keeps {:.1}% of pairs exact", 100.0 * sol3_exact_share(&w3, t, &st));
}

/// The share of query-key pairs Sol³'s route attends exactly, from its flags (first head chunk).
#[allow(dead_code)]
fn sol3_exact_share(ws: &DevBuf, t: usize, st: &Stream) -> f64 {
    let n = t.div_ceil(64);
    let mut offs = [0i64; 3];
    assert_eq!(unsafe { ffi::gpu_sol3_route_offsets(t as i32, H as i32, H as i32, 1, offs.as_mut_ptr()) }, 0);
    let mut flags = vec![0u8; H * n * n];
    ws.download(offs[0] as usize, &mut flags, st).unwrap();
    st.sync().unwrap();
    let exact: i64 = flags.iter().map(|&b| match b as i8 { -1 => 64, -2 => 0, c => c as i64 }).sum();
    exact as f64 / (H * n * n * 64) as f64
}
