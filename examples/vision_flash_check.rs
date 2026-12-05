//! The Qwen3-VL vision tower with `--lossy`'s bf16 flash attention against its default f32 attention, on one text
//! encoder file: the merged tokens' and DeepStack features' error and cosine similarity, and the time per picture. The
//! picture is a synthetic landscape (sky, hills, a lake) at the given size.
//! Usage: vision_flash_check <text encoder .safetensors> [side]
use diffusion::cuda::{self, DevBuf, Stream};
use diffusion::st::SafeTensors;
use diffusion::vision::{PromptImage, Vision};
use std::path::Path;
use std::time::Instant;

fn landscape(side: usize) -> PromptImage {
    let mut rgb = Vec::with_capacity(side * side * 3);
    for y in 0..side {
        for x in 0..side {
            let (u, v) = (x as f32 / side as f32, y as f32 / side as f32);
            let hill = 0.55 + 0.08 * (u * 9.0).sin() + 0.04 * (u * 23.0).cos();
            let px = if v < hill - 0.1 {
                [0.45 + 0.3 * v, 0.6 + 0.25 * v, 0.95]
            } else if v < hill {
                [0.25, 0.45 + 0.2 * (u * 40.0).sin().abs(), 0.2]
            } else {
                let ripple = 0.05 * ((v * 120.0).sin() * (u * 15.0).cos());
                [0.15 + ripple, 0.3 + ripple, 0.5 + ripple]
            };
            rgb.extend_from_slice(&px);
        }
    }
    PromptImage { width: side, height: side, rgb }
}

fn get(b: &DevBuf, st: &Stream) -> Vec<f32> {
    let mut raw = vec![0u8; b.size()];
    b.download(0, &mut raw, st).unwrap();
    st.sync().unwrap();
    raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn compare(name: &str, a: &[f32], b: &[f32]) {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
    let (na, nb) = (a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt(), b.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt());
    let err = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>().sqrt() / na;
    println!("  {name:<12} relative error {err:.2e}, cosine {:.6}", dot / (na * nb));
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: vision_flash_check <text encoder> [side]");
    let side: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1024);
    cuda::init(0).unwrap();
    assert_eq!(unsafe { diffusion::ffi::gpu_blas_init(64 << 20) }, 0);
    let st = Stream::new().unwrap();
    let mut tower = Vision::load(SafeTensors::open(Path::new(path)).unwrap(), 6, &st).unwrap();
    let img = landscape(side);
    let mut run = |flash: bool| {
        tower.flash = flash;
        tower.encode(&img, &st, None).unwrap();
        st.sync().unwrap();
        let t = Instant::now();
        let e = tower.encode(&img, &st, None).unwrap();
        st.sync().unwrap();
        (e, t.elapsed().as_secs_f64() * 1e3)
    };
    let (a, ta) = run(false);
    let (b, tb) = run(true);
    println!("{side}x{side}, {} tokens: f32 attention {ta:.0} ms, bf16 flash {tb:.0} ms", a.tokens);
    compare("merged", &get(&a.merged, &st), &get(&b.merged, &st));
    for i in 0..3 {
        compare(&format!("deepstack {i}"), &get(&a.deepstack[i], &st), &get(&b.deepstack[i], &st));
    }
}
