use crate::cli::{Args, Jobs};
use crate::cli::dump::write_safetensors;
use crate::apply_loras;
use anyhow::{bail, Context, Result};
use diffusion::pipeline;
use diffusion::pipeline::Prompt;
use diffusion::samplers::ModelSampling;
use std::time::Instant;

pub(crate) fn run_sd(args: &Args, jobs: &Jobs, load: pipeline::LoadOptions) -> Result<()> {
    let fam = args.family();
    let dit = args.model(&args.dit, fam.dit);
    let ms = args.model_sampling(fam)?;
    let mut gen = pipeline::Generator::new(&load)?;
    gen.ensure_sd(&dit)?;
    if let Some(vae) = &args.vae {
        gen.ensure_sd_vae(vae)?;
    }
    if gen.sd_is_xl() != args.sdxl {
        bail!("{} is {}", dit.display(), if gen.sd_is_xl() { "SDXL: use --sdxl" } else { "not SDXL: use --sd" });
    }
    let ms = match ms {
        ModelSampling::Discrete { .. } => ModelSampling::Discrete { zsnr: gen.sd_prediction().zsnr },
        other => other,
    };
    apply_loras(&mut gen, args)?;
    let (lw, lh) = (args.width / 8, args.height / 8);
    let n = 4 * lh * lw;
    for batch in jobs.iter() {
        let size = pipeline::SizeCond::of(args.width, args.height);
        let r = pipeline::SdRequest {
            positive: vec![pipeline::Cond::plain(Prompt::new(diffusion::tokenizer::token_weights(batch.prompt.trim(), 1.0)))],
            negative: vec![pipeline::Cond::plain(Prompt::new(diffusion::tokenizer::token_weights(args.negative.trim(), 1.0)))],
            width: args.width,
            height: args.height,
            positive_size: vec![size],
            negative_size: vec![size],
            clip_layer: args.clip_layer,
            v_pred: None,
            sampling: args.batch_sampling(fam.sampler, ms, batch, (lw, lh))?,
            noise: args.noise(batch, n)?,
        };
        let mut dump = pipeline::Dump::new();
        let t0 = Instant::now();
        let (latents, _) = gen.sample_sd(&r, |_| true, args.dump.as_ref().map(|_| &mut dump))?;
        for (j, latent) in latents.chunks_exact(n).enumerate() {
            let i = batch.index + j;
            let t1 = Instant::now();
            let rgb = gen.decode_sd(latent, args.width, args.height, None)?;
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
