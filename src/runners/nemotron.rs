use crate::cli::{Args, Jobs};
use anyhow::{Context, Result};
use diffusion::{pipeline, families};
use std::time::Instant;

pub(crate) fn run_nemotron(args: &Args, jobs: &Jobs, load: pipeline::LoadOptions) -> Result<()> {
    let t_start = Instant::now();
    let mut gen = pipeline::Generator::new(&load)?;
    gen.ensure_nemotron(&args.model(&args.dit, families::NEMOTRON))?;
    for batch in jobs.iter() {
        let req = pipeline::NemotronRequest {
            prompt: batch.prompt.to_owned(),
            width: args.width,
            height: args.height,
            seed: batch.seed,
            images: batch.len,
            temperature: args.temperature.unwrap_or(0.9),
        };
        let t0 = Instant::now();
        let mut last = Instant::now();
        let images = gen.generate_nemotron(&req, |done, of| {
            if last.elapsed().as_secs_f64() >= 5.0 || done == of {
                eprintln!("  {done} / {of} tokens");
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
