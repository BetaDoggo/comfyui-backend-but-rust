//! LTX 2.5's parts against ComfyUI's, on the inputs and results tools/ltx_ref.py saved.
//! Usage: ltx_check <folder of .ref.safetensors> [dit=file] [te=file] [vae=file] [audio_vae=file]
//!                   [sample=transformer,text encoder]
//!        ltx_check speed <width> <height> <frames> [dit=file] [vae=file] [audio_vae=file]: times noise of that size instead
use anyhow::Result;
use diffusion::cuda::{self, Stream};
use diffusion::ltx::{Context, Dit, Mask, Shape};
use diffusion::ltxte::TextEncoder;
use diffusion::ltxvae::{AudioVae, VideoVae};
use diffusion::pipeline;
use diffusion::st::SafeTensors;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// The cosine of two results, and the size of their difference against the reference's.
fn compare(name: &str, ours: &[f32], reference: &[f32]) {
    assert_eq!(ours.len(), reference.len(), "{name}: other sizes");
    let (mut dot, mut a, mut b, mut d) = (0f64, 0f64, 0f64, 0f64);
    for (x, y) in ours.iter().zip(reference) {
        let (x, y) = (*x as f64, *y as f64);
        dot += x * y;
        a += x * x;
        b += y * y;
        d += (x - y) * (x - y);
    }
    println!("{name:<28} cosine {:.6}, error {:.3}% of {:.4}", dot / (a * b).sqrt(), (d / b).sqrt() * 100.0, (b / reference.len() as f64).sqrt());
}

fn speed(args: &[String], st: &Stream) -> Result<()> {
    let [width, height, frames] = [0, 1, 2].map(|i| args[i].parse::<usize>().expect("a size"));
    let shape = Shape::new(width, height, frames, 24.0)?;
    let noise = diffusion::sampling::torch_randn_streams(1, &[shape.video_len(), shape.audio_len()]);
    for a in &args[3..] {
        let (part, file) = a.split_once('=').expect("part=file");
        let (file, t0) = (Path::new(file), Instant::now());
        match part {
            "vae" => {
                let v = VideoVae::load(file)?;
                let mut last = Instant::now();
                let out = v.decode(&noise[0], (shape.t, shape.h, shape.w), |i, n| {
                    println!("  latent frame {i} of {n}: {:.2}s", last.elapsed().as_secs_f64());
                    last = Instant::now();
                    true
                }, st)?;
                println!("{} frames", out.len());
            }
            "audio_vae" => println!("{} samples", AudioVae::load(file)?.decode(&noise[1], st)?[0].len()),
            "dit" => {
                let mut m = Dit::load(file, 8, st)?;
                let bytes = m.connect(&vec![0.5; 40 * 6144], st)?;
                println!("  prompt: {:.2}s", t0.elapsed().as_secs_f64());
                let text = Context::new(&bytes, st)?;
                for _ in 0..3 {
                    let t = Instant::now();
                    m.forward(&noise.concat(), &shape, None, 0.725, &text, st)?;
                    println!("  evaluation: {:.3}s", t.elapsed().as_secs_f64());
                }
            }
            p => panic!("unknown part {p}"),
        }
        println!("{part}: {:.1}s, {:.2} GB of VRAM free", t0.elapsed().as_secs_f64(), cuda::mem_info()?.0 as f64 / 1e9);
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    cuda::init(0)?;
    unsafe { diffusion::ffi::gpu_blas_init(64 << 20) };
    let st = Stream::new()?;
    if args[0] == "speed" {
        return speed(&args[1..], &st);
    }
    let dir = PathBuf::from(&args[0]);
    for a in &args[1..] {
        let (part, file) = a.split_once('=').expect("part=file");
        let (r, file) = (SafeTensors::open(&dir.join(format!("{part}.ref.safetensors")))?, Path::new(file));
        let get = |name: &str| r.f32_vec(name, false).unwrap();
        let t0 = Instant::now();
        match part {
            "vae" => {
                let v = VideoVae::load(file)?;
                let s = r.info("latent")?.shape.clone();
                let frames = v.decode(&get("latent"), (s[1], s[2], s[3]), |_, _| true, &st)?;
                let ours: Vec<f32> = frames.concat().iter().map(|b| *b as f32 / 255.0 - 0.5).collect();
                compare("video decoded", &ours, &get("frames").iter().map(|v| v - 0.5).collect::<Vec<_>>());
                println!("decoded after {:.1}s", t0.elapsed().as_secs_f64());
                let p = r.info("pixels")?.shape.clone();
                let pixels = get("pixels");
                let z = v.encode(&pixels.chunks_exact(p[1] * p[2] * 3).collect::<Vec<_>>(), p[2], p[1], &st)?;
                compare("video encoded", &z, &get("encoded"));
            }
            "audio_vae" => {
                let sound = AudioVae::load(file)?.decode(&get("latent"), &st)?;
                compare("sound decoded", &sound.concat(), &get("sound"));
            }
            "te" => {
                let prompt = String::from_utf8(get("prompt").iter().map(|b| *b as u8).collect())?;
                let mut te = TextEncoder::load(file, 8)?;
                let ids: Vec<u32> = get("ids").iter().map(|v| *v as u32).collect();
                println!("{} tokens, the same: {}", ids.len(), te.tokens(&prompt)? == ids);
                // after the embeddings, every layer with its root mean square taken out
                let (states, reference) = (te.states(&ids, |_, _| true, &st)?, get("states"));
                let (l, d, n) = (ids.len(), 3840, 49);
                for i in 0..n {
                    let ours: Vec<f32> = (0..l * d).map(|j| states[j * n + i].to_f32()).collect();
                    let theirs: Vec<f32> = reference[i * l * d..][..l * d].chunks_exact(d).flat_map(|r| {
                        let m = (r.iter().map(|v| v * v).sum::<f32>() / d as f32 + 1e-6).sqrt();
                        r.iter().map(move |v| v / m)
                    }).collect();
                    if i == 0 || i + 1 == n || [0, 5, 30].contains(&(i - 1)) {
                        compare(&format!("state {i}"), &ours, &theirs);
                    }
                }
                let ours = te.encode(&prompt, |_, _| true, &st)?;
                let reference = get("features");
                let part = |v: &[f32], from: usize, to: usize| -> Vec<f32> { v.chunks_exact(6144).flat_map(|r| r[from..to].to_vec()).collect() };
                compare("prompt's video features", &part(&ours, 0, 4096), &part(&reference, 0, 4096));
                compare("prompt's audio features", &part(&ours, 4096, 6144), &part(&reference, 4096, 6144));
            }
            "dit" => {
                let s = r.info("video")?.shape.clone();
                let shape = Shape { t: s[1], h: s[2], w: s[3], audio: r.info("audio")?.shape[1], fps: 24.0 };
                let x = [get("video"), get("audio")].concat();
                let mask = Mask { frames: vec![0.1, 1.0, 1.0], audio: 0.5 };
                for int8 in [true, false] {
                    println!("{} attention", if int8 { "int8" } else { "flash" });
                    let mut m = Dit::load(file, 8, &st)?;
                    m.int8_attention = int8;
                    let bytes = m.connect(&get("features"), &st)?;
                    let ours: Vec<f32> = bytes.chunks_exact(2).map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32()).collect();
                    let reference = get("context");
                    let part = |from: usize, to: usize| -> Vec<f32> { reference.chunks_exact(6144).flat_map(|r| r[from..to].to_vec()).collect() };
                    let split = ours.len() / 6144 * 4096;
                    compare("prompt for the video", &ours[..split], &part(0, 4096));
                    compare("prompt for the sound", &ours[split..], &part(4096, 6144));
                    let text = Context::new(&bytes, &st)?;
                    for (name, mask) in [("plain", None), ("masked", Some(&mask))] {
                        let v = m.forward(&x, &shape, mask, 0.725, &text, &st)?;
                        let (video, audio) = v.split_at(shape.video_len());
                        compare(&format!("{name} video"), video, &get(&format!("{name}_video")));
                        compare(&format!("{name} sound"), audio, &get(&format!("{name}_audio")));
                    }
                }
            }
            "sample" => {
                let (dit, te) = file.to_str().and_then(|f| f.split_once(',')).expect("sample=transformer,text encoder");
                let prompt = String::from_utf8(get("prompt").iter().map(|b| *b as u8).collect())?;
                let shape = Shape { t: 3, h: 4, w: 6, audio: 18, fps: 24.0 };
                // as the CLI has them
                let mut gen = pipeline::Generator::new(&pipeline::LoadOptions {
                    dit: dit.into(),
                    te: te.into(),
                    vae: PathBuf::new(),
                    max_width: 192,
                    max_height: 128,
                    reserve_vram_mb: 512,
                    resident_blocks: None,
                    slots: 2,
                    threads: 8,
                    attn_variant: 0,
                    int8_attn: true,
                    int8_weights: true,
                    override_attention: false,
                    lossy: false,
                    fp16_shortcuts: None,
                    prune_refs: 0.0,
                    ref_kv_refresh: 0,
                    h3_compact: None,
                    comfy_memory: Some(diffusion::comfy_memory::DEFAULT_HEADROOM_MB),
                })?;
                gen.ensure_ltx(Path::new(dit))?;
                for name in ["euler", "euler_ancestral", "kept"] {
                    let mut sampling = pipeline::ltx_sampling(Some(if name == "kept" { "euler" } else { name }), None, None, 1.0, 5, (6, 4))?;
                    if name == "kept" {
                        let (latent, mask) = diffusion::ltx::start_from(&shape, &get("first"), 1.0)?;
                        sampling.latent = Some(latent);
                        sampling.inpaint = Some(diffusion::samplers::Inpaint { mask, differential: None });
                    }
                    let request = pipeline::LtxRequest {
                        positive: vec![pipeline::Cond::plain(pipeline::Prompt::text(&prompt))],
                        negative: Vec::new(),
                        shape,
                        sampling,
                        noise: diffusion::sampling::torch_randn_streams(5, &[shape.video_len(), shape.audio_len()]).concat(),
                        te: te.into(),
                    };
                    let (x, _) = gen.sample_ltx(&request, |_| true)?;
                    compare(&format!("sampled, {name}"), &x, &get(name));
                    if name == "kept" {
                        let first: Vec<f32> = (0..128).flat_map(|c| x[c * 72..][..24].to_vec()).collect();
                        compare("its first frame", &first, &get("first"));
                    }
                }
            }
            p => panic!("unknown part {p}"),
        }
        println!("{part}: {:.1}s", t0.elapsed().as_secs_f64());
    }
    Ok(())
}
