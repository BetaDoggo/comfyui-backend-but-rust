use crate::apply_loras;
use crate::cli::{Args, Jobs};
use crate::cli::dump::write_safetensors;
use crate::cli_io::read_png;
use anyhow::{Context, Result};
use diffusion::families;
use diffusion::pipeline::{self, Prompt, QwenImageEntry, QwenPicture, QwenTemplate};
use std::time::Instant;

/// Qwen-Image and Qwen-Image-Edit.
pub(crate) fn run_qwen_image(args: &Args, jobs: &Jobs, load: pipeline::LoadOptions) -> Result<()> {
    let fam = &families::QWEN_IMAGE;
    let ms = args.model_sampling(fam)?;
    let mut gen = pipeline::Generator::new(&load)?;
    // full attention unless int8 is asked for, as its codes can't hold this model's spikes in q and k
    gen.set_int8_attention(args.attention.is_some() && args.int8_attention()?);
    gen.ensure_qwen_image(&args.model(&args.dit, fam.dit))?;
    gen.ensure_qwen_image_te(&args.te_of(fam))?;
    gen.ensure_vae(&args.vae_of(fam))?;
    apply_loras(&mut gen, args)?;
    // as TextEncodeQwenImageEditPlus: each picture small for the text encoder, and larger as a reference latent
    let (mut pictures, mut references) = (Vec::new(), Vec::new());
    for (i, p) in args.image.iter().enumerate() {
        let img = read_png(p)?;
        pictures.push(QwenPicture { number: i + 1, image: pipeline::qwen_picture(&img, 384, 1)? });
        let large = pipeline::qwen_picture(&img, 1024, 8)?;
        references.push(gen.encode_image(&large.rgb, large.width, large.height, None)?);
    }
    let entry = |text: &str| QwenImageEntry {
        template: if pictures.is_empty() { QwenTemplate::Plain } else { QwenTemplate::EditPlus },
        pictures: pictures.clone(),
        references: references.clone(),
        ..QwenImageEntry::plain(Prompt::text(text))
    };
    let (lw, lh) = (args.width / 8, args.height / 8);
    let n = diffusion::qwenimage::CH * lh * lw;
    for batch in jobs.iter() {
        let r = pipeline::QwenImageRequest {
            positive: vec![entry(batch.prompt)],
            negative: vec![entry(&args.negative)],
            width: args.width,
            height: args.height,
            sampling: args.batch_sampling(fam.sampler, ms, batch, (lw, lh))?,
            noise: args.noise(batch, n)?,
        };
        let mut dump = pipeline::Dump::new();
        let t0 = Instant::now();
        let (latents, _) = gen.sample_qwen_image(&r, |_| true, args.dump.as_ref().map(|_| &mut dump))?;
        for (j, latent) in latents.chunks_exact(n).enumerate() {
            let i = batch.index + j;
            let t1 = Instant::now();
            let rgb = gen.decode_latent(latent, args.width, args.height, None)?;
            eprintln!("VAE decode {:.0} ms", t1.elapsed().as_secs_f64() * 1e3);
            let path = jobs.output(args.out(), i);
            std::fs::write(&path, pipeline::encode_png(args.width, args.height, &rgb)?).with_context(|| format!("writing {}", path.display()))?;
            eprintln!("[{i}] saved {} (seed {})", path.display(), batch.seed_at(j));
        }
        eprintln!("{} image(s) done in {:.2}s", batch.len, t0.elapsed().as_secs_f64());
        if let Some(d) = &args.dump {
            write_safetensors(&jobs.dump(d, batch), &dump)?;
        }
    }
    Ok(())
}
