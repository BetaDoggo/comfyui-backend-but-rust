use crate::cli::{Args, Jobs};
use crate::cli::dump::write_safetensors;
use crate::cli_io::{read_rgba, write_rgba_png};
use crate::apply_loras;
use anyhow::Result;
use diffusion::{pipeline, families};
use diffusion::pipeline::Prompt;
use std::time::Instant;

pub(crate) fn run_qwen21(args: &Args, jobs: &Jobs, load: pipeline::LoadOptions) -> Result<()> {
    let fam = &families::QWEN21;
    let (dit, te, vae) = (args.model(&args.dit, fam.dit), args.te_of(fam), args.vae_of(fam));
    // ComfyUI's value for 1024x1024, whatever the size
    let ms = args.model_sampling(fam)?;
    let mut gen = pipeline::Generator::new(&load)?;
    gen.ensure_qwen21(&dit)?;
    gen.ensure_te(&te)?;
    gen.ensure_vae21(&vae)?;
    apply_loras(&mut gen, args)?;
    // each image is shown to the text encoder over white, and goes into the sequence as a reference latent
    let mut images = Vec::new();
    let mut references = Vec::new();
    for p in args.image.iter().chain(&args.ref_image) {
        let (rgba, w, h) = read_rgba(p)?;
        let f: Vec<f32> = rgba.iter().map(|v| *v as f32 / 255.0).collect();
        images.push(diffusion::vision::PromptImage {
            width: w,
            height: h,
            rgb: f.chunks_exact(4).flat_map(|px| [px[0], px[1], px[2]].map(|c| c * px[3] + 1.0 - px[3])).collect(),
        });
        references.push(gen.encode_image21(&f, w, h, None)?);
    }
    let n = 64 * (args.height / 16) * (args.width / 16);
    for batch in jobs.iter() {
        let r = pipeline::Qwen21Request {
            positive: vec![pipeline::Cond::plain(Prompt::text(batch.prompt.trim()))],
            negative: vec![pipeline::Cond::plain(Prompt::text(args.negative.trim()))],
            width: args.width,
            height: args.height,
            sampling: args.batch_sampling(fam.sampler, ms, batch, (args.width / 16, args.height / 16))?,
            noise: args.noise(batch, n)?,
            images: [vec![images.clone()], vec![images.clone()]],
            references: [vec![references.clone()], vec![references.clone()]],
            attn_token_weights: None,
        };
        let mut dump = pipeline::Dump::new();
        let t0 = Instant::now();
        let (latents, _) = gen.sample_qwen21(&r, |_| true, args.dump.as_ref().map(|_| &mut dump))?;
        for (j, latent) in latents.chunks_exact(n).enumerate() {
            let i = batch.index + j;
            let t1 = Instant::now();
            let rgba = gen.decode_qwen21(latent, args.width, args.height, None)?;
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
