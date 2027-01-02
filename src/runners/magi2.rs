use crate::cli::video::write_video;
use crate::cli::{Args, Jobs};
use anyhow::Result;
use diffusion::{families, magi2, pipeline};
use std::io::Write;
use std::time::Instant;

pub(crate) fn run_magi2(args: &Args, jobs: &Jobs, load: pipeline::LoadOptions) -> Result<()> {
    magi2::check_unlocked()?;
    let files = families::MAGI2;
    let output = args.video_out()?;
    let fps = args.fps.unwrap_or(12.5);
    let mut gen = pipeline::Generator::new(&load)?;
    gen.ensure_magi2(&args.model(&args.dit, files.dit))?;
    gen.set_loras(&args.model_loras())?;
    // clips one after another, each prompt with seed, seed + 1, ..., with the model loaded once
    for batch in jobs.iter() {
        let t0 = Instant::now();
        let clip = gen.generate_magi2(&pipeline::Magi2Request {
            prompt: batch.prompt.to_owned(),
            width: args.width,
            height: args.height,
            frames: args.frames.unwrap_or(5),
            fps,
            seed: batch.seed,
            steps: args.steps,
            shifts: (magi2::SHIFT_VIDEO, magi2::SHIFT_AUDIO),
            te: args.model(&args.te, files.te),
            vae: args.model(&args.vae, files.vae),
            audio_vae: args.model(&None, files.audio_vae),
        }, |done, of| {
            eprintln!("  step {done} / {of}, {:.1}s", t0.elapsed().as_secs_f64());
            true
        })?;
        let out = jobs.output(output, batch.index);
        let stereo: Vec<f32> = clip.sound[0].iter().zip(&clip.sound[1]).flat_map(|(l, r)| [*l, *r]).collect();
        write_video(&out, (args.width, args.height), fps, |mut pipe| clip.frames.iter().try_for_each(|f| pipe.write_all(f)), &stereo, magi2::AUDIO_RATE)?;
        eprintln!("saved {} ({} frames, seed {}) after {:.1}s", out.display(), clip.frames.len(), batch.seed, t0.elapsed().as_secs_f64());
    }
    Ok(())
}
