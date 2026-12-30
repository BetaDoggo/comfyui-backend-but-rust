use crate::cli::{Args, Jobs};
use crate::cli_io::read_png;
use anyhow::{Context, Result};
use diffusion::{pipeline, families};
use std::time::Instant;

pub(crate) fn run_wegen2(args: &Args, jobs: &Jobs, load: pipeline::LoadOptions) -> Result<()> {
    use diffusion::wegen2;
    let pictures = args.image.iter().map(|p| {
        let img = read_png(p)?;
        let rgb: Vec<u8> = img.rgb.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect();
        wegen2::Picture::reference(&rgb, img.width, img.height, wegen2::REFERENCE_PIXELS)
    }).collect::<Result<Vec<_>>>()?;
    let mut gen = pipeline::Generator::new(&load)?;
    gen.ensure_wegen2(&args.model(&args.dit, families::WEGEN2))?;
    let t_start = Instant::now();
    for batch in jobs.iter() {
        let req = pipeline::WegenRequest {
            prompt: batch.prompt.to_owned(),
            width: args.width,
            height: args.height,
            seed: batch.seed,
            images: batch.len,
            steps: args.steps.unwrap_or(wegen2::STEPS),
            text_guidance: args.cfg.map_or(wegen2::TEXT_GUIDANCE, |c| c as f32),
            image_guidance: args.image_cfg.unwrap_or(wegen2::IMAGE_GUIDANCE),
            rescale: None,
            pictures: pictures.clone(),
            // flash unless int8 is asked for by name
            int8_attention: args.attention.is_some() && args.int8_attention()?,
        };
        let t0 = Instant::now();
        let mut last = Instant::now();
        let images = gen.generate_wegen2(&req, |done, of| {
            if last.elapsed().as_secs_f64() >= 5.0 || done == of {
                eprintln!("  step {done} / {of}, {:.1}s", t0.elapsed().as_secs_f64());
                last = Instant::now();
            }
            true
        })?;
        for (j, rgb) in images.iter().enumerate() {
            let img_i = batch.index + j;
            let path = jobs.output(args.out(), img_i);
            std::fs::write(&path, pipeline::encode_png(args.width, args.height, rgb)?).with_context(|| format!("writing {}", path.display()))?;
            eprintln!("[{img_i}] saved {} (seed {}) after {:.1}s", path.display(), batch.seed_at(j), t0.elapsed().as_secs_f64());
        }
    }
    eprintln!("total {:.1}s", t_start.elapsed().as_secs_f64());
    Ok(())
}
