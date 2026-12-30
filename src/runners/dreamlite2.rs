use crate::cli::{Args, Jobs};
use crate::cli_io::read_png;
use anyhow::{Context, Result};
use diffusion::{dreamlite2, families, pipeline};
use std::time::Instant;

pub(crate) fn run_dreamlite2(args: &Args, jobs: &Jobs, load: pipeline::LoadOptions) -> Result<()> {
    let pictures = args.image.iter().map(|p| {
        let img = read_png(p)?;
        Ok(pipeline::DreamLite2Picture { rgb: img.rgb.iter().map(|v| (v * 255.0).round() as u8).collect(), width: img.width, height: img.height })
    }).collect::<Result<Vec<_>>>()?;
    let reference = args.dreamlite2_ref.as_ref().map(|p| diffusion::st::SafeTensors::open(p)).transpose()?;
    // the dump's size, steps, cfg, image cfg and seed
    let settings = match &reference {
        Some(r) => Some(r.f32_vec("settings", false)?),
        None => None,
    };
    let dit = args.model(&args.dit, families::DREAMLITE2.dit);
    let mobile = dreamlite2::is_mobile(&dit);
    let (steps, cfg, image_cfg) = if mobile {
        (dreamlite2::MOBILE_STEPS, 1.0, 1.0)
    } else {
        (dreamlite2::STEPS, if pictures.is_empty() { dreamlite2::CFG } else { dreamlite2::EDIT_CFG }, dreamlite2::IMAGE_CFG)
    };
    let (width, height) = match &settings {
        Some(v) => (v[0] as usize, v[1] as usize),
        None => (args.width, args.height),
    };
    let mut gen = pipeline::Generator::new(&load)?;
    gen.ensure_dreamlite2(&dit, &args.model(&args.te, families::DREAMLITE2.te), &args.model(&args.vae, families::DREAMLITE2_VAE))?;
    let t_start = Instant::now();
    for batch in jobs.iter() {
        let mut req = pipeline::DreamLite2Request {
            prompt: batch.prompt.to_owned(),
            negative: args.negative.clone(),
            width,
            height,
            seed: batch.seed,
            images: batch.len,
            steps: args.steps.unwrap_or(steps),
            cfg: args.cfg.map_or(cfg, |c| c as f32),
            image_cfg: args.image_cfg.unwrap_or(image_cfg),
            pictures: pictures.clone(),
        };
        if let (Some(r), Some(v)) = (&reference, &settings) {
            (req.steps, req.cfg, req.image_cfg, req.seed) = (v[2] as usize, v[3], v[4], v[5] as u64);
            let text = |key: &str| r.metadata.get(key).cloned().with_context(|| format!("the dump has no {key}"));
            (req.prompt, req.negative) = (text("prompt")?, text("negative")?);
        }
        let stream = diffusion::cuda::Stream::new()?;
        let mut probe = |name: &str, buf: &diffusion::cuda::DevBuf, n: usize| {
            let Some(r) = &reference else { return };
            let Ok(want) = r.f32_vec(name, false) else {
                eprintln!("  {name:>13}: not in the dump");
                return;
            };
            let mut raw = vec![0u8; n * 4];
            if diffusion::cuda::device_sync().and_then(|_| buf.download(0, &mut raw, &stream)).and_then(|_| stream.sync()).is_err() {
                eprintln!("  {name:>13}: download failed");
                return;
            }
            if want.len() != n {
                eprintln!("  {name:>13}: {} values in the dump, {n} here", want.len());
                return;
            }
            let (mut num, mut den, mut max) = (0f64, 0f64, 0f64);
            for (c, b) in raw.chunks_exact(4).zip(&want) {
                let d = (f32::from_le_bytes([c[0], c[1], c[2], c[3]]) - b) as f64;
                num += d * d;
                den += (*b as f64).powi(2);
                max = max.max(d.abs());
            }
            eprintln!("  {name:>13}: relative error {:.3e}, largest difference {max:.3e}", (num / den.max(1e-30)).sqrt());
        };
        let t0 = Instant::now();
        let images = gen.generate_dreamlite2(&req, |done, of| {
            if done == of {
                eprintln!("  step {done} / {of}, {:.2}s", t0.elapsed().as_secs_f64());
            }
            true
        }, reference.as_ref().map(|_| &mut probe as pipeline::DreamLite2Probe))?;
        if let Some(r) = &reference {
            let want = r.f32_vec("image", false)?;
            let se: f64 = images[0].iter().zip(&want).map(|(a, b)| (*a as f64 - *b as f64).powi(2)).sum();
            eprintln!("image: {:.2} dB PSNR against the model's own code", 10.0 * (255.0 * 255.0 / (se / want.len() as f64)).log10());
        }
        for (j, rgb) in images.iter().enumerate() {
            let img_i = batch.index + j;
            let path = jobs.output(args.out(), img_i);
            std::fs::write(&path, pipeline::encode_png(width, height, rgb)?).with_context(|| format!("writing {}", path.display()))?;
            eprintln!("[{img_i}] saved {} (seed {}) after {:.2}s", path.display(), batch.seed_at(j), t0.elapsed().as_secs_f64());
        }
    }
    eprintln!("total {:.1}s", t_start.elapsed().as_secs_f64());
    Ok(())
}
