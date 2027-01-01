use crate::cli::{Args, Jobs};
use crate::cli::dump::write_safetensors;
use crate::cli_io::read_png;
use crate::apply_loras;
use anyhow::{Context, Result};
use diffusion::{pipeline, families};
use diffusion::pipeline::Prompt;
use std::time::Instant;

pub(crate) fn run_ideogram(args: &Args, jobs: &Jobs, load: pipeline::LoadOptions) -> Result<()> {
    let fam = &families::IDEOGRAM;
    let (dit, te, vae) = (args.model(&args.dit, fam.dit), args.te_of(fam), args.vae_of(fam));
    let ms = args.model_sampling(fam)?;
    let mut gen = pipeline::Generator::new(&load)?;
    gen.ensure_ideogram(&dit)?;
    gen.ensure_te(&te)?;
    gen.ensure_flux2_vae(&vae)?;
    apply_loras(&mut gen, args)?;
    // the pictures to edit, VAE-encoded at their own size (to a multiple of 16) as ReferenceLatent takes them
    let mut references = Vec::new();
    for p in &args.image {
        let img = read_png(p)?;
        references.push(gen.encode_ideogram(&img.rgb, img.width, img.height)?);
    }
    let pictures = args.prompt_image.iter().map(|p| read_png(p)).collect::<Result<Vec<_>>>()?;
    let (lw, lh) = (args.width / 16, args.height / 16);
    let n = diffusion::ideogram::CH * lh * lw;
    for batch in jobs.iter() {
        let r = pipeline::IdeogramRequest {
            positive: vec![pipeline::Cond::plain(Prompt::text(batch.prompt))],
            negative: vec![pipeline::Cond::plain(Prompt::text(&args.negative))],
            width: args.width,
            height: args.height,
            sampling: args.batch_sampling(fam.sampler, ms, batch, (lw, lh))?,
            noise: args.noise(batch, n)?,
            references: [vec![references.clone()], vec![references.clone()]],
            pictures: [vec![pictures.clone()], vec![pictures.clone()]],
        };
        let mut dump = pipeline::Dump::new();
        let t0 = Instant::now();
        let (latents, _) = gen.sample_ideogram(&r, |_| true, args.dump.as_ref().map(|_| &mut dump))?;
        for (j, latent) in latents.chunks_exact(n).enumerate() {
            let i = batch.index + j;
            let t1 = Instant::now();
            let rgb = gen.decode_ideogram(latent, args.width, args.height, None)?;
            eprintln!("VAE decode {:.0} ms", t1.elapsed().as_secs_f64() * 1e3);
            let path = jobs.output(args.out(), i);
            std::fs::write(&path, pipeline::encode_png(args.width, args.height, &rgb)?)
                .with_context(|| format!("writing {}", path.display()))?;
            eprintln!("[{i}] saved {} (seed {})", path.display(), batch.seed_at(j));
        }
        eprintln!("{} image(s) done in {:.2}s", batch.len, t0.elapsed().as_secs_f64());
        if let Some(d) = &args.dump {
            write_safetensors(&jobs.dump(d, batch), &dump)?;
        }
    }
    Ok(())
}
