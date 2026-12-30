use crate::cli::{Args, Jobs};
use crate::cli::dump::write_safetensors;
use crate::cli_io::write_rgba_png;
use crate::apply_loras;
use anyhow::Result;
use diffusion::{pipeline, families};
use diffusion::pipeline::Prompt;
use std::time::Instant;

pub(crate) fn run_ming(args: &Args, jobs: &Jobs, load: pipeline::LoadOptions) -> Result<()> {
    let fam = &families::MING;
    let (dit, te, vae) = (args.model(&args.dit, fam.dit), args.te_of(fam), args.vae_of(fam));
    let ms = args.model_sampling(fam)?;
    let mut gen = pipeline::Generator::new(&load)?;
    gen.ensure_ming(&dit)?;
    gen.ensure_ming_te(&te)?;
    gen.ensure_ming_vae(&vae)?;
    apply_loras(&mut gen, args)?;
    let (lw, lh) = (args.width / 8, args.height / 8);
    let n = diffusion::ming::CH * lh * lw;
    for batch in jobs.iter() {
        let r = pipeline::MingRequest {
            positive: vec![pipeline::Cond::plain(Prompt::text(batch.prompt.trim()))],
            negative: vec![pipeline::Cond::plain(Prompt::text(args.negative.trim()))],
            width: args.width,
            height: args.height,
            sampling: args.batch_sampling(fam.sampler, ms, batch, (lw, lh))?,
            noise: args.noise(batch, n)?,
        };
        let mut dump = pipeline::Dump::new();
        let t0 = Instant::now();
        let (latents, _) = gen.sample_ming(&r, |_| true, args.dump.as_ref().map(|_| &mut dump))?;
        for (j, latent) in latents.chunks_exact(n).enumerate() {
            let i = batch.index + j;
            let t1 = Instant::now();
            let rgba = gen.decode_ming(latent, args.width, args.height, None)?;
            eprintln!("VAE decode {:.0} ms", t1.elapsed().as_secs_f64() * 1e3);
            let path = jobs.output(args.out(), i);
            write_rgba_png(&path, &rgba, args.width, args.height)?;
            eprintln!("[{i}] saved {} (seed {})", path.display(), batch.seed_at(j));
        }
        eprintln!("{} image(s) done in {:.2}s", batch.len, t0.elapsed().as_secs_f64());
        if let Some(d) = &args.dump {
            write_safetensors(&jobs.dump(d, batch), &dump)?;
        }
    }
    Ok(())
}
