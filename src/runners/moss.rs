use crate::cli::{Args, Jobs};
use crate::cli::dump::write_safetensors;
use crate::cli_io::read_png_alpha;
use crate::apply_loras;
use anyhow::{bail, Context, Result};
use diffusion::{families, pipeline};
use diffusion::pipeline::Prompt;
use std::path::Path;
use std::time::Instant;

/// SnapRef Moss's request from --snapref and its --image pictures, as the node's `_apply` settles them.
fn moss_snapref(gen: &mut pipeline::Generator, args: &Args, adapter: &Path) -> Result<Option<pipeline::SnapRefMossRequest>> {
    use diffusion::snapref_moss as srm;
    if args.image.is_empty() || args.image.len() > srm::MAX_REFERENCES {
        bail!("SnapRef Moss takes 1 to {} --image pictures", srm::MAX_REFERENCES);
    }
    if args.snapref_megapixels != 1.0 {
        bail!("SnapRef Moss reads every picture at up to 0.5 megapixels: --snapref-megapixels is Anima's");
    }
    if !(0.0..=2.0).contains(&args.snapref_strength) || !(0.0..=1.0).contains(&args.snapref_fidelity) {
        bail!("--snapref-strength is 0 to 2 and --snapref-fidelity 0 to 1");
    }
    let mode = match args.snapref_mode.as_str() {
        "cs" => "Character & Style",
        "char" => "Character",
        "style" => "Style",
        "mix" => "Mix",
        m => bail!("--snapref-mode: {m} (cs, char, style or mix)"),
    };
    if args.snapref_roles.is_some() && args.snapref_mode != "mix" {
        bail!("--snapref-roles needs --snapref-mode mix");
    }
    // the node's roles: cs, char or style for each picture; a picture past the end (or all, without roles) by the node's default
    let roles = match &args.snapref_roles {
        Some(r) => r.split(',').map(|v| v.trim().to_string()).collect::<Vec<_>>(),
        None => Vec::new(),
    };
    if roles.iter().any(|r| !["cs", "char", "style"].contains(&r.as_str())) || roles.len() > args.image.len() {
        bail!("--snapref-roles: cs, char or style per --image at most");
    }
    let mix_roles = if args.snapref_mode == "mix" { Some(roles.iter().map(String::as_str).collect::<Vec<_>>().join(",")) } else { None };
    let given: Vec<f32> = match &args.snapref_weights {
        Some(w) => w.split(',').map(|v| v.trim().parse::<f32>().with_context(|| format!("--snapref-weights: {v:?}"))).collect::<Result<_>>()?,
        None => Vec::new(),
    };
    if given.len() > args.image.len() || given.iter().any(|w| !(0.0..=2.0).contains(w)) {
        bail!("--snapref-weights: one weight from 0 to 2 per --image at most");
    }
    let weights: Vec<f64> = (0..args.image.len()).map(|i| given.get(i).copied().unwrap_or(1.0) as f64).collect();
    // the node's mix_roles, sent as the Advanced node sends it (its default outside Mix): the largest weight then scales
    let roles_given = Some(mix_roles.as_deref().unwrap_or(srm::DEFAULT_ROLES));
    let what = srm::contents(adapter)?;
    let (character, style, branch) = srm::readings(mode, None, roles_given, args.snapref_two_characters, Some(args.snapref_character_strength as f64),
        Some(args.snapref_style_strength as f64), args.snapref_strength as f64, &(1..=args.image.len()).zip(&weights).map(|(i, w)| (i, *w)).collect::<Vec<_>>(), what.style, what.multi)?;
    if character.is_none() && style.is_none() {
        // no picture, or a read of strength 0: the model alone, as the node passes it through
        return Ok(None);
    }
    let background = srm::Background::parse(&args.snapref_background)?;
    let (mut references, mut keep) = (Vec::new(), Vec::new());
    let mut matte = diffusion::isnetis::Matte::new(Some(args.model(&None, families::ISNETIS)));
    for (i, p) in args.image.iter().enumerate() {
        let weight = weights[i] as f32;
        if weight == 0.0 {
            continue;
        }
        let as_character = character.as_ref().is_some_and(|c| c.pictures.iter().any(|(s, _)| *s == i + 1));
        let (rgb, alpha, w, h) = read_png_alpha(p)?;
        // only a picture the character read takes has its background seen to; a style read takes the whole picture
        let background = if as_character { background } else { srm::Background::Keep };
        let (latent, pic) = gen.snapref_moss_picture(&rgb, w, h, alpha.as_deref(), background, &mut matte)?;
        let total = (pic.width / 16) * (pic.height / 16);
        eprintln!("SnapRef Moss: {} {}x{}, keys {}/{total} ({}), weight {weight}", p.display(), pic.width, pic.height,
            pic.keep.as_ref().map_or(total, |k| k.len()), pic.source);
        references.push(latent);
        keep.push((i, pic.keep));
    }
    // the character read takes the foreground it found, the style read every key
    let found = |r: &srm::Reading| r.pictures.iter().map(|&(s, w)| (keep.iter().position(|(i, _)| *i + 1 == s).unwrap(), keep.iter().find(|(i, _)| *i + 1 == s).unwrap().1.clone(), w)).collect();
    let whole = |r: &srm::Reading| r.pictures.iter().map(|&(s, w)| (keep.iter().position(|(i, _)| *i + 1 == s).unwrap(), None, w)).collect();
    let mut reads = Vec::new();
    if let Some(c) = character {
        reads.push(pipeline::RefRead { branch, pictures: found(&c), strength: c.strength });
    }
    if let Some(st) = style {
        reads.push(pipeline::RefRead { branch: srm::Branch::Whole, pictures: whole(&st), strength: st.strength });
    }
    Ok(Some(pipeline::SnapRefMossRequest { adapter: adapter.to_path_buf(), references, reads, uncond_share: 1.0 - args.snapref_fidelity }))
}

pub(crate) fn run_moss(args: &Args, jobs: &Jobs, load: pipeline::LoadOptions) -> Result<()> {
    let fam = &families::MOSS;
    let (dit, te, vae) = (args.model(&args.dit, fam.dit), args.te_of(fam), args.vae_of(fam));
    let ms = args.model_sampling(fam)?;
    let mut gen = pipeline::Generator::new(&load)?;
    gen.ensure_moss(&dit)?;
    let tard = diffusion::moss_tard::Options {
        table: args.moss_tard_table.clone(),
        strength: args.moss_tard_strength.unwrap_or(1.0),
        blend: args.moss_tard_blend,
        ..Default::default()
    };
    if (args.moss_tard_blend || args.moss_tard_strength.is_some()) && tard.table.is_none() && !gen.moss_has_engrams() {
        bail!("MOSS-TARD settings need a checkpoint with embedded engrams or --moss-tard-table");
    }
    gen.ensure_qwen35(&te)?;
    gen.ensure_flux2_vae(&vae)?;
    apply_loras(&mut gen, args)?;
    let snapref = match &args.snapref {
        Some(adapter) => {
            moss_snapref(&mut gen, args, adapter)?
        }
        None => None,
    };
    let skip_layers = match &args.skip_layers {
        Some(list) => {
            let blocks = list.split(',').map(|v| v.trim().parse::<usize>().with_context(|| format!("--skip-layers: {v:?}"))).collect::<Result<Vec<_>>>()?;
            let (start, end) = (args.skip_layers_percent[0], args.skip_layers_percent[1]);
            Some(pipeline::SkipLayers { blocks, sigma_start: ms.percent_to_sigma(start), sigma_end: ms.percent_to_sigma(end) })
        }
        None => None,
    };
    let n = 128 * (args.height / 16) * (args.width / 16);
    for batch in jobs.iter() {
        let r = pipeline::MossRequest {
            positive: vec![pipeline::Cond::plain(Prompt::text(batch.prompt.trim()))],
            negative: vec![pipeline::Cond::plain(Prompt::text(args.negative.trim()))],
            width: args.width,
            height: args.height,
            sampling: args.batch_sampling(fam.sampler, ms, batch, (args.width / 16, args.height / 16))?,
            noise: args.noise(batch, n)?,
            snapref: snapref.clone(),
            skip_layers: skip_layers.clone(),
            tard: tard.clone(),
        };
        let mut dump = pipeline::Dump::new();
        let t0 = Instant::now();
        let (latents, _) = gen.sample_moss(&r, |_| true, args.dump.as_ref().map(|_| &mut dump))?;
        for (j, latent) in latents.chunks_exact(n).enumerate() {
            let i = batch.index + j;
            let t1 = Instant::now();
            let rgb = gen.decode_moss(latent, args.width, args.height, None)?;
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
