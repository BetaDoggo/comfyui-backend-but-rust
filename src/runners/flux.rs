use crate::cli::{Args, Jobs};
use crate::cli::dump::write_safetensors;
use crate::cli_io::read_png;
use crate::apply_loras;
use anyhow::{bail, Context, Result};
use diffusion::pipeline::{self, FluxArch, FluxEntry, Prompt};
use diffusion::st::SafeTensors;
use diffusion::{families, sdvae, tokenizer};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// SD 3's text encoders, CLIP-L, CLIP-G and T5-XXL: from --te2, --te3 and --te, from the checkpoint, or from the models folder.
/// Without --sd3-te, a checkpoint that holds some runs with those and the ones given.
fn sd3_files(args: &Args, dit: &Path) -> Result<[Option<PathBuf>; 3]> {
    let held = pipeline::sd3_encoders(&SafeTensors::open(dit)?);
    let given = [&args.te2, &args.te3, &args.te];
    let files = [families::CLIP_L, families::CLIP_G, families::SD3.te.unwrap()];
    Ok(std::array::from_fn(|i| {
        let chosen = match &args.sd3_te[..] {
            [] => given[i].is_some() || held[i] || held == [false; 3],
            names => names.iter().any(|n| n == ["clip_l", "clip_g", "t5"][i]),
        };
        let own = given[i].is_none() && held[i];
        chosen.then(|| if own { dit.to_path_buf() } else { args.model(given[i], files[i]) })
    }))
}

/// FLUX.1, Chroma, FLUX.2, FLUX.3, Z-Image and SD 3.
pub(crate) fn run_flux(args: &Args, jobs: &Jobs, load: pipeline::LoadOptions) -> Result<()> {
    let picked = args.family();
    let dit = args.model(&args.dit, picked.dit);
    let mut gen = pipeline::Generator::new(&load)?;
    let arch = gen.ensure_flux(&dit)?;
    // schnell is run by --flux, and FLUX.2 dev by --flux2
    let fam = arch.defaults();
    let flag = match arch {
        FluxArch::Schnell => families::FLUX1.name,
        FluxArch::Flux2Dev => families::FLUX2.name,
        _ => fam.name,
    };
    if flag != picked.name {
        bail!("{} is {}, not {}", dit.display(), fam.name, picked.name);
    }
    args.model_steps.set(fam.steps);
    if args.guidance.is_some() && !arch.takes_guidance() {
        bail!("{} doesn't take --guidance", fam.name);
    }
    if !args.image.is_empty() && !arch.takes_references() {
        bail!("{} doesn't take --image", fam.name);
    }
    let ms = args.model_sampling(fam)?;
    if arch == FluxArch::Sd3 {
        let files = sd3_files(args, &dit)?;
        gen.ensure_sd3_te(files.each_ref().map(Option::as_deref))?;
    } else if arch.t5() {
        let clip = arch.clip_l().then(|| args.model(&args.te2, families::CLIP_L));
        gen.ensure_flux_te(&args.te_of(fam), clip.as_deref())?;
    } else {
        gen.ensure_te(&args.te_of(fam))?;
    }
    if arch.flux2_vae() {
        gen.ensure_flux2_vae(&args.vae_of(fam))?;
    } else {
        // a checkpoint of SD 3 can hold its VAE
        let own = arch == FluxArch::Sd3 && args.vae.is_none() && {
            let st = SafeTensors::open(&dit)?;
            sdvae::key_prefix(|k| st.has(k)).is_some()
        };
        gen.ensure_flux_vae(&if own { dit.clone() } else { args.vae_of(fam) })?;
    }
    apply_loras(&mut gen, args)?;
    let mut references = Vec::new();
    for p in &args.image {
        let img = read_png(p)?;
        references.push(if arch.flux2_vae() { gen.encode_moss(&img.rgb, img.width, img.height, None)? } else { gen.encode_flux(&img.rgb, img.width, img.height, None)? });
    }
    let pictures = args.prompt_image.iter().map(|p| read_png(p)).collect::<Result<Vec<_>>>()?;
    let entry = |text: &str| FluxEntry {
        guidance: args.guidance,
        references: references.clone(),
        pictures: pictures.clone(),
        // T5's and CLIP's tokenizers read ComfyUI's (word:1.2)
        ..FluxEntry::plain(if arch.t5() { Prompt::new(tokenizer::token_weights(text, 1.0)) } else { Prompt::text(text) })
    };
    let (ch, scale) = arch.latent();
    let (lw, lh) = (args.width / scale, args.height / scale);
    let n = ch * lh * lw;
    for batch in jobs.iter() {
        let r = pipeline::FluxRequest {
            positive: vec![entry(batch.prompt)],
            negative: vec![entry(&args.negative)],
            width: args.width,
            height: args.height,
            sampling: args.batch_sampling(fam.sampler, ms, batch, (lw, lh))?,
            noise: args.noise(batch, n)?,
        };
        let mut dump = pipeline::Dump::new();
        let t0 = Instant::now();
        let (latents, _) = gen.sample_flux(&r, |_| true, args.dump.as_ref().map(|_| &mut dump))?;
        for (j, latent) in latents.chunks_exact(n).enumerate() {
            let i = batch.index + j;
            let t1 = Instant::now();
            let rgb = if arch.flux2_vae() { gen.decode_moss(latent, args.width, args.height, None)? } else { gen.decode_flux(latent, args.width, args.height, None)? };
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
