use crate::cli::{Args, Jobs};
use crate::cli_io::read_png;
use anyhow::{Context, Result};
use diffusion::{families, pipeline};
use std::time::Instant;

pub(crate) fn run_beers(args: &Args, jobs: &Jobs, load: pipeline::LoadOptions) -> Result<()> {
    use diffusion::beers;
    let pictures = args.image.iter().map(|p| {
        let img = read_png(p)?;
        beers::Picture::new(&img.rgb, img.width, img.height)
    }).collect::<Result<Vec<_>>>()?;
    let defaults = if pictures.is_empty() { beers::GENERATE } else { beers::EDIT };
    let reference = args.beers_ref.as_ref().map(|p| diffusion::st::SafeTensors::open(p)).transpose()?;
    // the dump's grid, steps, shift, cfg, kappa and image cfg
    let settings = match &reference {
        Some(r) => r.f32_vec("settings", false)?,
        None => Vec::new(),
    };
    let (width, height) = match &reference {
        Some(_) => (settings[1] as usize * beers::PATCH, settings[0] as usize * beers::PATCH),
        None => (args.width, args.height),
    };
    let mut gen = pipeline::Generator::new(&load)?;
    gen.ensure_beers(&args.model(&args.dit, families::BEERS))?;
    let t_start = Instant::now();
    for batch in jobs.iter() {
        let mut req = pipeline::BeersRequest {
            prompt: batch.prompt.to_owned(),
            negative: args.negative.clone(),
            width,
            height,
            seed: batch.seed,
            images: batch.len,
            steps: args.steps.unwrap_or(beers::STEPS),
            shift: args.shift.unwrap_or(defaults.shift),
            cfg: args.cfg.map_or(defaults.cfg, |c| c as f32),
            image_cfg: args.image_cfg.unwrap_or(beers::IMAGE_CFG),
            kappa: args.kappa.unwrap_or(beers::KAPPA),
            pictures: pictures.clone(),
            noise: None,
        };
        if let Some(r) = &reference {
            req.steps = settings[2] as usize;
            req.shift = settings[3] as f64;
            req.cfg = settings[4];
            req.kappa = settings[5] as f64;
            req.image_cfg = settings[6];
            req.noise = Some(r.f32_vec("noise", false)?);
        }
        let stream = diffusion::cuda::Stream::new()?;
        let mut probe = |name: &str, buf: &diffusion::cuda::DevBuf, n: usize, bf: bool| {
            let Some(r) = &reference else { return };
            let Ok(want) = r.f32_vec(name, false) else {
                eprintln!("  {name:>12}: not in the dump");
                return;
            };
            let mut raw = vec![0u8; n * if bf { 2 } else { 4 }];
            if diffusion::cuda::device_sync().and_then(|_| buf.download(0, &mut raw, &stream)).and_then(|_| stream.sync()).is_err() {
                eprintln!("  {name:>12}: download failed");
                return;
            }
            let got: Vec<f32> = if bf {
                raw.chunks_exact(2).map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect()
            } else {
                raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
            };
            if want.len() < n {
                eprintln!("  {name:>12}: {} values in the dump, {n} here", want.len());
            }
            let (mut num, mut den, mut max) = (0f64, 0f64, 0f64);
            for (a, b) in got.iter().zip(&want) {
                num += ((a - b) as f64).powi(2);
                den += (*b as f64).powi(2);
                max = max.max((a - b).abs() as f64);
            }
            eprintln!("  {name:>12}: relative error {:.3e}, largest difference {max:.3e}", (num / den.max(1e-30)).sqrt());
        };
        let t0 = Instant::now();
        let mut last = Instant::now();
        let images = gen.generate_beers(&req, |done, of| {
            if last.elapsed().as_secs_f64() >= 5.0 || done == of {
                eprintln!("  step {done} / {of}, {:.1}s", t0.elapsed().as_secs_f64());
                last = Instant::now();
            }
            true
        }, reference.as_ref().map(|_| &mut probe as pipeline::BeersProbe))?;
        if let Some(r) = &reference {
            // the dump's picture as save_image writes it
            let want = r.f32_vec("image", false)?;
            let (w, h) = (width, height);
            let mut se = 0f64;
            for y in 0..h {
                for x in 0..w {
                    for c in 0..3 {
                        let a = images[0][(y * w + x) * 3 + c] as f64;
                        let b = (want[(c * h + y) * w + x] as f64 * 255.0 + 0.5).floor().clamp(0.0, 255.0);
                        se += ((a - b) / 255.0).powi(2);
                    }
                }
            }
            eprintln!("image: {:.2} dB PSNR against the model's own code", 10.0 * (1.0 / (se / (w * h * 3) as f64)).log10());
        }
        for (j, rgb) in images.iter().enumerate() {
            let img_i = batch.index + j;
            let path = jobs.output(args.out(), img_i);
            std::fs::write(&path, pipeline::encode_png(width, height, rgb)?).with_context(|| format!("writing {}", path.display()))?;
            eprintln!("[{img_i}] saved {} (seed {}) after {:.1}s", path.display(), batch.seed_at(j), t0.elapsed().as_secs_f64());
        }
    }
    eprintln!("total {:.1}s", t_start.elapsed().as_secs_f64());
    Ok(())
}
