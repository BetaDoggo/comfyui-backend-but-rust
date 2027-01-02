use crate::cli::video::write_video;
use crate::cli::{Args, Jobs};
use crate::cli_io::read_png;
use anyhow::Result;
use diffusion::samplers::Inpaint;
use diffusion::{families, ltx, ltxvae, pipeline, sampling};
use std::io::Write;
use std::time::Instant;

pub(crate) fn run_ltx(args: &Args, jobs: &Jobs, load: pipeline::LoadOptions) -> Result<()> {
    let files = families::LTX;
    let output = args.video_out()?;
    let fps = args.fps.unwrap_or(ltx::FPS);
    let shape = ltx::Shape::new(args.width, args.height, args.frames.unwrap_or(97), fps)?;
    let (vae, audio_vae) = (args.model(&args.vae, files.vae), args.model(&None, files.audio_vae));
    let mut sampling = pipeline::ltx_sampling(args.sampler.as_deref(), args.scheduler.as_deref(), args.steps, args.cfg.map_or(1.0, |c| c as f64), args.seed, (shape.w, shape.h))?;
    let mut gen = pipeline::Generator::new(&load)?;
    gen.ensure_ltx(&args.model(&args.dit, files.dit))?;
    if let Some(path) = &args.first_frame {
        let p = read_png(path)?;
        let picture = ltx::fill(&p.rgb, (p.width, p.height), args.width, args.height)?;
        let first = gen.encode_ltx(&vae, &[&picture], args.width, args.height)?;
        let (latent, mask) = ltx::start_from(&shape, &first, 1.0)?;
        sampling.latent = Some(latent);
        sampling.inpaint = Some(Inpaint { mask, differential: None });
    }
    // clips one after another, each prompt with seed, seed + 1, ..., with the model loaded once
    for batch in jobs.iter() {
        let t0 = Instant::now();
        sampling.seed = batch.seed;
        let r = pipeline::LtxRequest {
            positive: vec![pipeline::Cond::plain(pipeline::Prompt::text(batch.prompt))],
            negative: vec![pipeline::Cond::plain(pipeline::Prompt::text(&args.negative))],
            shape,
            sampling: sampling.clone(),
            noise: sampling::torch_randn_streams(batch.seed, &[shape.video_len(), shape.audio_len()]).concat(),
            te: args.model(&args.te, files.te),
        };
        let (mut video, _) = gen.sample_ltx(&r, |step| {
            eprintln!("  step {} / {}, {:.1}s", step.index, step.total, t0.elapsed().as_secs_f64());
            true
        })?;
        let sound = video.split_off(shape.video_len());
        let t1 = Instant::now();
        let stereo = ltxvae::fit(gen.decode_ltx_audio(&audio_vae, &sound)?, &shape);
        let frames = gen.decode_ltx(&vae, &video, (shape.t, shape.h, shape.w), |_, _| true)?;
        eprintln!("decoded in {:.1}s", t1.elapsed().as_secs_f64());
        let out = jobs.output(output, batch.index);
        let stereo: Vec<f32> = stereo[0].iter().zip(&stereo[1]).flat_map(|(l, r)| [*l, *r]).collect();
        write_video(&out, (args.width, args.height), fps, |mut pipe| frames.iter().try_for_each(|f| pipe.write_all(f)), &stereo, ltx::AUDIO_RATE)?;
        eprintln!("saved {} ({} frames, seed {}) after {:.1}s", out.display(), frames.len(), batch.seed, t0.elapsed().as_secs_f64());
    }
    Ok(())
}
