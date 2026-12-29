//! The `diffusion` CLI: every model family the library runs, from the command line. docs/USAGE.md lists the flags.

use anyhow::{bail, Context, Result};
use clap::Parser;
use diffusion::samplers::ModelSampling;
use diffusion::pipeline::Prompt;
use diffusion::families;
use diffusion::{pipeline, st};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

mod cli;
mod cli_io;
use cli::{video::write_video, Args};
use cli_io::{out_path, read_audio, read_png, read_png_alpha, read_rgba, read_video, write_rgba_png, write_safetensors};

/// `path`, `path:strength` or `path:strength:clip_strength`, as in `--lora`: the LoRAs for the
/// diffusion model and for the text encoder.
fn parse_loras(args: &Args) -> Result<(Vec<diffusion::lora::Lora>, Vec<diffusion::lora::Lora>)> {
    let (mut model, mut clip) = (Vec::new(), Vec::new());
    for l in &args.lora {
        let (mut path, mut values) = (l.as_str(), Vec::new());
        while values.len() < 2 {
            match path.rsplit_once(':').map(|(p, v)| (p, v.parse::<f32>())) {
                Some((p, Ok(v))) => {
                    values.insert(0, v);
                    path = p;
                }
                _ => break,
            }
        }
        if !std::path::Path::new(path).exists() {
            bail!("no LoRA at {path}");
        }
        let strength = values.first().copied().unwrap_or(1.0);
        model.push(diffusion::lora::Lora { path: PathBuf::from(path), strength });
        clip.push(diffusion::lora::Lora { path: PathBuf::from(path), strength: values.get(1).copied().unwrap_or(strength) });
    }
    Ok((model, clip))
}

fn apply_loras(gen: &mut pipeline::Generator, args: &Args) -> Result<()> {
    let (model, clip) = parse_loras(args)?;
    gen.set_loras(&model)?;
    gen.set_text_encoder_loras(&clip)
}

impl Args {
    // Standalone CUDA tools start without Generator::new.
    fn standalone(&self, run: impl FnOnce() -> Result<()>) -> Result<()> {
        diffusion::cuda::configure_fp16_shortcuts(self.fp16_shortcuts())?;
        run()
    }

    fn sampling(&self, default: &str, ms: ModelSampling, seed: u64, latent: (usize, usize)) -> Result<pipeline::Sampling> {
        pipeline::Sampling::new(self.sampler.as_deref().unwrap_or(default), self.scheduler(), ms, self.steps(), self.cfg(), seed, latent)
    }

    /// The sampling of images `first..first + k` of a prompt, sampled together.
    fn batch_sampling(&self, default: &str, ms: ModelSampling, (first, k): (usize, usize), latent: (usize, usize)) -> Result<pipeline::Sampling> {
        let mut s = self.sampling(default, ms, self.seed + first as u64, latent)?;
        (s.batch_size, s.images) = (k, k);
        Ok(s)
    }

    /// The noise of images `first..first + k`, `n` values each: each its seed's, or the reference dump's.
    fn noise(&self, (first, k): (usize, usize), n: usize) -> Result<Vec<f32>> {
        match &self.ref_noise {
            Some(p) if k == 1 => st::SafeTensors::open(p)?.f32_vec("noise", false),
            Some(_) => bail!("--ref-noise takes --batch 1"),
            None => Ok((first..first + k).flat_map(|i| diffusion::sampling::torch_randn(self.seed + i as u64, n)).collect()),
        }
    }
}

/// Refrain's settings from its flags, None without one: the `RefrainImages` and `RefrainPlacement` nodes' inputs.
fn refrain_request(args: &Args, gen: &mut pipeline::Generator) -> Result<Option<pipeline::RefrainRequest>> {
    let pictures = !args.image.is_empty() && args.snapref.is_none();
    if args.refrain_passes.is_none() && !pictures {
        return Ok(None);
    }
    let pictures = if pictures {
        let mut references = Vec::new();
        for p in &args.image {
            let img = read_png(p)?;
            let (rgb, w, h) = diffusion::snapref::shrink(&img.rgb, img.width, img.height, diffusion::refrain::MEGAPIXELS);
            references.push(gen.encode_image(&rgb, w, h, None)?);
        }
        let list = |s: &Option<String>| -> Vec<String> { s.as_deref().map_or(Vec::new(), |s| s.split(',').map(|x| x.trim().to_string()).collect()) };
        let (given, strengths) = (list(&args.refrain_roles), list(&args.refrain_strengths));
        if given.len() > references.len() || strengths.len() > references.len() {
            bail!("--refrain-roles and --refrain-strengths take one entry per --image");
        }
        let mode = args.refrain_mode.as_str();
        if mode != "mix" && !given.is_empty() {
            bail!("--refrain-roles needs --refrain-mode mix");
        }
        let roles: Vec<&str> = (0..references.len()).map(|i| match (mode, given.get(i)) {
            ("mix", Some(r)) => r.as_str(),
            ("mix", None) => if i == 0 { "char" } else { "style" },
            _ => mode,
        }).collect();
        let strengths = (0..references.len()).map(|i| strengths.get(i).map_or(Ok(1.0), |s| s.parse::<f32>())).collect::<Result<Vec<_>, _>>()?;
        let p = pipeline::RefrainPictures::new(references, &roles, &strengths, mode, args.refrain_two_characters, args.refrain_fidelity)?;
        Some(match args.refrain_layout.as_deref() {
            None | Some("free") => p,
            Some(side @ ("left" | "right")) => p.with_placement(diffusion::refrain::Placement {
                first_right: side == "right",
                divider: args.refrain_divider,
                all_blocks: args.refrain_all_blocks,
            })?,
            Some(x) => bail!("--refrain-layout {x} (left, right or free)"),
        })
    } else {
        None
    };
    Ok(Some(pipeline::RefrainRequest { passes: args.refrain_passes.unwrap_or(diffusion::refrain::DEFAULT_PASSES), pictures }))
}

fn run_anima(args: &Args, load: pipeline::LoadOptions) -> Result<()> {
    let fam = &families::ANIMA;
    let (dit, te) = (args.model(&args.dit, fam.dit), args.te_of(fam));
    let ms = args.model_sampling(fam)?;
    let mut gen = pipeline::Generator::new(&load)?;
    gen.ensure_vae(&args.vae_of(fam))?;
    gen.set_anima_fp4_weights(args.fp4_weights()?);
    gen.ensure_anima(&dit)?;
    gen.set_anima_fp4_attention(args.fp4_attention())?;
    gen.ensure_qwen3(&te)?;
    apply_loras(&mut gen, args)?;
    let snapref = match &args.snapref {
        Some(adapter) => {
            let mut references = Vec::new();
            for p in &args.image {
                let img = read_png(p)?;
                let (rgb, w, h) = diffusion::snapref::shrink(&img.rgb, img.width, img.height, args.snapref_megapixels);
                references.push(gen.encode_image(&rgb, w, h, None)?);
            }
            let (strength, style_strength) = (args.snapref_strength, args.snapref_style_strength);
            let mix = args.snapref_mode == "mix";
            let modes: Vec<String> = if mix {
                let given: Vec<&str> = args.snapref_roles.as_deref().map_or(Vec::new(), |r| r.split(',').map(str::trim).collect());
                if given.len() > references.len() {
                    bail!("--snapref-roles has {} entries for {} pictures", given.len(), references.len());
                }
                if references.len() > diffusion::snapref::MIX_PICTURES {
                    bail!("SnapRef Mix takes at most {} pictures", diffusion::snapref::MIX_PICTURES);
                }
                (0..references.len()).map(|i| match given.get(i) {
                    Some(m) if diffusion::snapref::MODES[..3].contains(m) => Ok(m.to_string()),
                    Some(m) => bail!("--snapref-roles: unknown mode {m} (cs, char or style)"),
                    None => Ok(if i == 0 { "char" } else { "style" }.to_string()),
                }).collect::<Result<_>>()?
            } else {
                if args.snapref_roles.is_some() || style_strength != 1.0 {
                    bail!("--snapref-roles and --snapref-style-strength need --snapref-mode mix");
                }
                vec![args.snapref_mode.clone(); references.len()]
            };
            let modes: Vec<String> = if args.snapref_two_characters {
                let characters = modes.iter().filter(|m| *m != "style").count();
                diffusion::snapref::check_duo(characters, &args.snapref_mode)?;
                modes.iter().map(|m| diffusion::snapref::duo_mode(m).to_string()).collect()
            } else {
                modes
            };
            let biases = modes.iter().map(|m| if mix && m == "style" { style_strength.ln() } else { strength.ln() }).collect();
            let fidelity = args.snapref_fidelity;
            Some(pipeline::SnapRefRequest {
                adapter: adapter.clone(),
                biases,
                references,
                modes,
                mix,
                caption: Prompt::new(diffusion::tokenizer::token_weights("", 1.0)),
                in_uncond: false,
                uncond_bias: (fidelity < 1.0).then(|| (1.0 - fidelity).max(1e-6).ln()),
            })
        }
        None => None,
    };
    let refrain = refrain_request(args, &mut gen)?;
    if args.steer_record.is_some() {
        gen.record_anima(args.steps())?;
    }
    if args.steer_tokens.is_some() {
        let blocks = args.steer_token_blocks.split(',').map(|b| b.trim().parse::<usize>()).collect::<Result<Vec<_>, _>>()?;
        gen.sample_anima_tokens(blocks, diffusion::steer::parse_range(&args.steer_token_steps)?, args.steer_token_stride)?;
    }
    if let Some(p) = &args.style_image {
        let img = read_png(p)?;
        let (rgb, w, h) = diffusion::snapref::shrink(&img.rgb, img.width, img.height, args.style_megapixels);
        let reference = gen.encode_image(&rgb, w, h, None)?;
        if args.style_strength <= 0.0 {
            bail!("--style-strength must be above 0");
        }
        let steps = diffusion::steer::parse_range(&args.style_steps)?;
        let blocks = args.style_blocks.as_deref().map(diffusion::steer::parse_range).transpose()?.unwrap_or((0, usize::MAX));
        eprintln!("style reference {} at {}x{}, strength {}, steps {steps:?}, blocks {blocks:?}, frame {}", p.display(), w, h,
            args.style_strength, args.style_frame);
        gen.style_anima(Some(pipeline::StyleRequest {
            reference,
            caption: Prompt::new(diffusion::tokenizer::token_weights(
                args.style_caption.as_deref().unwrap_or(pipeline::StyleRequest::NODE_CAPTION), 1.0)),
            bias: args.style_strength.ln(),
            steps,
            blocks,
            frame: args.style_frame,
            seed: args.seed ^ 0x5eed,
            attention: !args.style_no_attention,
            adain: args.style_adain,
            shuffle: args.style_shuffle / 8,
            adain_blocks: args.style_adain_blocks.as_deref().map(diffusion::steer::parse_range).transpose()?.unwrap_or((0, usize::MAX)),
        }))?;
    }
    if let Some(c) = &args.concept {
        let p = |t: &str| Prompt::new(diffusion::tokenizer::token_weights(t, 1.0));
        let steps = diffusion::steer::parse_range(&args.concept_steps)?;
        let blocks = args.concept_blocks.as_deref().map(diffusion::steer::parse_range).transpose()?;
        gen.concept_anima(&p(c), &p(&args.concept_null), args.concept_alpha, steps, blocks)?;
        eprintln!("concept steering towards {c:?} at alpha {} over steps {steps:?}, blocks {blocks:?}", args.concept_alpha);
    }
    for spec in &args.steer {
        // FILE[:ALPHA[:STEPS[:BLOCKS]]]; a drive letter's colon stays in the file
        let (file, rest) = match spec.find(".safetensors") {
            Some(i) => spec.split_at(i + ".safetensors".len()),
            None => (spec.as_str(), ""),
        };
        let parts: Vec<&str> = rest.split(':').skip(1).collect();
        let alpha = match parts.first() {
            Some(a) => a.parse::<f32>()?,
            None => args.steer_alpha,
        };
        let steps = diffusion::steer::parse_range(parts.get(1).copied().unwrap_or(&args.steer_steps))?;
        let blocks = parts.get(2).copied().or(args.steer_blocks.as_deref()).map(diffusion::steer::parse_range).transpose()?;
        gen.steer_anima(Path::new(file), alpha, blocks, steps, !args.steer_no_preserve)?;
        eprintln!("steering with {file} at alpha {alpha} over blocks {blocks:?}, steps {steps:?}");
    }
    let n = 16 * (args.height / 8) * (args.width / 8);
    let init = match &args.init_image {
        Some(p) => {
            let img = read_png(p)?;
            let rgb = diffusion::pixal3d::lanczos_f32(&img.rgb, img.width, img.height, 3, args.width, args.height);
            Some(gen.encode_image(&rgb, args.width, args.height, None)?.latent)
        }
        None => None,
    };
    let prompts = args.prompts()?;
    let total = prompts.len() * args.count;
    for (pi, prompt) in prompts.iter().enumerate() {
    for group in args.batches() {
        let r = pipeline::AnimaRequest {
            positive: vec![pipeline::Cond::plain(Prompt::new(diffusion::tokenizer::token_weights(prompt, 1.0)))],
            negative: vec![pipeline::Cond::plain(Prompt::new(diffusion::tokenizer::token_weights(&args.negative, 1.0)))],
            width: args.width,
            height: args.height,
            sampling: {
                let mut s = args.batch_sampling(fam.sampler, ms, group, (args.width / 8, args.height / 8))?;
                if let Some(l) = &init {
                    let (sampler, sched, lat) = (s.sampler.clone(), args.scheduler().to_string(), (args.width / 8, args.height / 8));
                    let schedule = |k| diffusion::samplers::sigmas(ms, &sampler, &sched, k, lat, None);
                    s.sigmas = diffusion::samplers::ksampler_sigmas(args.steps(), args.denoise, 0, args.steps(), false, schedule)?
                        .context("--denoise leaves no step")?;
                    s.latent = Some(l.repeat(group.1));
                }
                s
            },
            noise: args.noise(group, n)?,
            snapref: snapref.clone(),
            style: None,
            refrain: refrain.clone(),
        };
        let mut dump = pipeline::Dump::new();
        let t0 = Instant::now();
        let (latents, _) = gen.sample_anima(&r, |_| true, args.dump.as_ref().map(|_| &mut dump))?;
        for (j, latent) in latents.chunks_exact(n).enumerate() {
            let i = group.0 + j;
            let rgb = gen.decode_latent(latent, args.width, args.height, None)?;
            let path = out_path(&args.out, pi * args.count + i, total);
            std::fs::write(&path, pipeline::encode_png(args.width, args.height, &rgb)?)
                .with_context(|| format!("writing {}", path.display()))?;
            eprintln!("[{}] saved {} (seed {})", pi * args.count + i, path.display(), args.seed + i as u64);
        }
        eprintln!("{} image(s) done in {:.2}s", group.1, t0.elapsed().as_secs_f64());
        if let Some(d) = &args.dump {
            write_safetensors(d, &dump)?;
        }
    }
    }
    if let Some(p) = &args.steer_record {
        gen.save_anima_record(p)?;
        eprintln!("steering statistics written to {}", p.display());
    }
    if let Some(p) = &args.steer_tokens {
        gen.save_anima_tokens(p)?;
        eprintln!("tokens written to {}", p.display());
    }
    Ok(())
}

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

fn run_moss(args: &Args, load: pipeline::LoadOptions) -> Result<()> {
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
        None if args.snapref_weights.is_some() || args.snapref_background != "auto" => bail!("--snapref-weights and --snapref-background need --snapref"),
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
    let prompts = args.prompts()?;
    for (p, prompt) in prompts.iter().enumerate() {
        for group in args.batches() {
            let r = pipeline::MossRequest {
                positive: vec![pipeline::Cond::plain(Prompt::text(prompt.trim()))],
                negative: vec![pipeline::Cond::plain(Prompt::text(args.negative.trim()))],
                width: args.width,
                height: args.height,
                sampling: args.batch_sampling(fam.sampler, ms, group, (args.width / 16, args.height / 16))?,
                noise: args.noise(group, n)?,
                snapref: snapref.clone(),
                skip_layers: skip_layers.clone(),
                tard: tard.clone(),
            };
            let mut dump = pipeline::Dump::new();
            let t0 = Instant::now();
            let (latents, _) = gen.sample_moss(&r, |_| true, args.dump.as_ref().map(|_| &mut dump))?;
            for (j, latent) in latents.chunks_exact(n).enumerate() {
                let i = p * args.count + group.0 + j;
                let t1 = Instant::now();
                let rgb = gen.decode_moss(latent, args.width, args.height, None)?;
                eprintln!("VAE decode {:.0} ms", t1.elapsed().as_secs_f64() * 1e3);
                let path = out_path(&args.out, i, prompts.len() * args.count);
                std::fs::write(&path, pipeline::encode_png(args.width, args.height, &rgb)?)
                    .with_context(|| format!("writing {}", path.display()))?;
                eprintln!("[{i}] saved {} (seed {})", path.display(), args.seed + (group.0 + j) as u64);
            }
            eprintln!("{} image(s) done in {:.2}s", group.1, t0.elapsed().as_secs_f64());
            if let Some(d) = &args.dump {
                write_safetensors(d, &dump)?;
            }
        }
    }
    Ok(())
}

fn run_sd(args: &Args, load: pipeline::LoadOptions) -> Result<()> {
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
    apply_loras(&mut gen, args)?;
    let (lw, lh) = (args.width / 8, args.height / 8);
    let n = 4 * lh * lw;
    let prompts = args.prompts()?;
    for (p, prompt) in prompts.iter().enumerate() {
        for group in args.batches() {
            let size = pipeline::SizeCond::of(args.width, args.height);
            let r = pipeline::SdRequest {
                positive: vec![pipeline::Cond::plain(Prompt::new(diffusion::tokenizer::token_weights(prompt.trim(), 1.0)))],
                negative: vec![pipeline::Cond::plain(Prompt::new(diffusion::tokenizer::token_weights(args.negative.trim(), 1.0)))],
                width: args.width,
                height: args.height,
                positive_size: vec![size],
                negative_size: vec![size],
                clip_layer: args.clip_layer,
                v_pred: None,
                sampling: args.batch_sampling(fam.sampler, ms, group, (lw, lh))?,
                noise: args.noise(group, n)?,
            };
            let mut dump = pipeline::Dump::new();
            let t0 = Instant::now();
            let (latents, _) = gen.sample_sd(&r, |_| true, args.dump.as_ref().map(|_| &mut dump))?;
            for (j, latent) in latents.chunks_exact(n).enumerate() {
                let i = p * args.count + group.0 + j;
                let t1 = Instant::now();
                let rgb = gen.decode_sd(latent, args.width, args.height, None)?;
                eprintln!("VAE decode {:.0} ms", t1.elapsed().as_secs_f64() * 1e3);
                let path = out_path(&args.out, i, prompts.len() * args.count);
                std::fs::write(&path, pipeline::encode_png(args.width, args.height, &rgb)?)
                    .with_context(|| format!("writing {}", path.display()))?;
                eprintln!("[{i}] saved {} (seed {})", path.display(), args.seed + (group.0 + j) as u64);
            }
            eprintln!("{} image(s) done in {:.2}s", group.1, t0.elapsed().as_secs_f64());
            if let Some(d) = &args.dump {
                write_safetensors(d, &dump)?;
            }
        }
    }
    Ok(())
}

fn run_qwen21(args: &Args, load: pipeline::LoadOptions) -> Result<()> {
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
    for group in args.batches() {
        let r = pipeline::Qwen21Request {
            positive: vec![pipeline::Cond::plain(Prompt::text(args.prompt.trim()))],
            negative: vec![pipeline::Cond::plain(Prompt::text(args.negative.trim()))],
            width: args.width,
            height: args.height,
            sampling: args.batch_sampling(fam.sampler, ms, group, (args.width / 16, args.height / 16))?,
            noise: args.noise(group, n)?,
            images: [vec![images.clone()], vec![images.clone()]],
            references: [vec![references.clone()], vec![references.clone()]],
            attn_token_weights: None,
        };
        let mut dump = pipeline::Dump::new();
        let t0 = Instant::now();
        let (latents, _) = gen.sample_qwen21(&r, |_| true, args.dump.as_ref().map(|_| &mut dump))?;
        for (j, latent) in latents.chunks_exact(n).enumerate() {
            let i = group.0 + j;
            let t1 = Instant::now();
            let rgba = gen.decode_qwen21(latent, args.width, args.height, None)?;
            eprintln!("VAE decode {:.0} ms", t1.elapsed().as_secs_f64() * 1e3);
            let path = out_path(&args.out, i, args.count);
            write_rgba_png(&path, &rgba, args.width, args.height)?;
            eprintln!("[{i}] saved {} (seed {})", path.display(), args.seed + i as u64);
        }
        eprintln!("{} image(s) done in {:.2}s", group.1, t0.elapsed().as_secs_f64());
        if let Some(d) = &args.dump {
            write_safetensors(d, &dump)?;
        }
    }
    Ok(())
}

fn run_ming(args: &Args, load: pipeline::LoadOptions) -> Result<()> {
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
    let prompts = args.prompts()?;
    for (p, prompt) in prompts.iter().enumerate() {
        for group in args.batches() {
            let r = pipeline::MingRequest {
                positive: vec![pipeline::Cond::plain(Prompt::text(prompt.trim()))],
                negative: vec![pipeline::Cond::plain(Prompt::text(args.negative.trim()))],
                width: args.width,
                height: args.height,
                sampling: args.batch_sampling(fam.sampler, ms, group, (lw, lh))?,
                noise: args.noise(group, n)?,
            };
            let mut dump = pipeline::Dump::new();
            let t0 = Instant::now();
            let (latents, _) = gen.sample_ming(&r, |_| true, args.dump.as_ref().map(|_| &mut dump))?;
            for (j, latent) in latents.chunks_exact(n).enumerate() {
                let i = p * args.count + group.0 + j;
                let t1 = Instant::now();
                let rgba = gen.decode_ming(latent, args.width, args.height, None)?;
                eprintln!("VAE decode {:.0} ms", t1.elapsed().as_secs_f64() * 1e3);
                let path = out_path(&args.out, i, prompts.len() * args.count);
                write_rgba_png(&path, &rgba, args.width, args.height)?;
                eprintln!("[{i}] saved {} (seed {})", path.display(), args.seed + (group.0 + j) as u64);
            }
            eprintln!("{} image(s) done in {:.2}s", group.1, t0.elapsed().as_secs_f64());
            if let Some(d) = &args.dump {
                write_safetensors(d, &dump)?;
            }
        }
    }
    Ok(())
}

fn run_ideogram(args: &Args, load: pipeline::LoadOptions) -> Result<()> {
    let fam = &families::IDEOGRAM;
    let unused = [
        (!args.lora.is_empty(), "--lora"),
        (!args.ref_image.is_empty() || args.init_image.is_some(), "--ref-image / --init-image (give pictures to edit with --image)"),
        (args.style_image.is_some() || args.snapref.is_some(), "--style-image / --snapref"),
    ];
    if let Some((_, flag)) = unused.iter().find(|(set, _)| *set) {
        bail!("Ideogram 4.6 doesn't take {flag}");
    }
    let (dit, te, vae) = (args.model(&args.dit, fam.dit), args.te_of(fam), args.vae_of(fam));
    let ms = args.model_sampling(fam)?;
    let mut gen = pipeline::Generator::new(&load)?;
    gen.ensure_ideogram(&dit)?;
    gen.ensure_te(&te)?;
    gen.ensure_flux2_vae(&vae)?;
    // the pictures to edit, VAE-encoded at their own size (to a multiple of 16) as ReferenceLatent takes them
    let mut references = Vec::new();
    for p in &args.image {
        let img = read_png(p)?;
        references.push(gen.encode_ideogram(&img.rgb, img.width, img.height)?);
    }
    let pictures = args.prompt_image.iter().map(|p| read_png(p)).collect::<Result<Vec<_>>>()?;
    let (lw, lh) = (args.width / 16, args.height / 16);
    let n = diffusion::ideogram::CH * lh * lw;
    let prompts = args.prompts()?;
    for (p, prompt) in prompts.iter().enumerate() {
        for group in args.batches() {
            let r = pipeline::IdeogramRequest {
                positive: vec![pipeline::Cond::plain(Prompt::text(prompt.trim()))],
                negative: vec![pipeline::Cond::plain(Prompt::text(args.negative.trim()))],
                width: args.width,
                height: args.height,
                sampling: args.batch_sampling(fam.sampler, ms, group, (lw, lh))?,
                noise: args.noise(group, n)?,
                references: [vec![references.clone()], vec![references.clone()]],
                pictures: [vec![pictures.clone()], vec![pictures.clone()]],
            };
            let mut dump = pipeline::Dump::new();
            let t0 = Instant::now();
            let (latents, _) = gen.sample_ideogram(&r, |_| true, args.dump.as_ref().map(|_| &mut dump))?;
            for (j, latent) in latents.chunks_exact(n).enumerate() {
                let i = p * args.count + group.0 + j;
                let t1 = Instant::now();
                let rgb = gen.decode_ideogram(latent, args.width, args.height, None)?;
                eprintln!("VAE decode {:.0} ms", t1.elapsed().as_secs_f64() * 1e3);
                let path = out_path(&args.out, i, prompts.len() * args.count);
                std::fs::write(&path, pipeline::encode_png(args.width, args.height, &rgb)?)
                    .with_context(|| format!("writing {}", path.display()))?;
                eprintln!("[{i}] saved {} (seed {})", path.display(), args.seed + (group.0 + j) as u64);
            }
            eprintln!("{} image(s) done in {:.2}s", group.1, t0.elapsed().as_secs_f64());
            if let Some(d) = &args.dump {
                write_safetensors(d, &dump)?;
            }
        }
    }
    Ok(())
}

/// MiniMax-H3-Image: one image from H3's transformer without its audio, on the sigma grid its heads were distilled on.
fn run_h3_image(args: &Args, load: pipeline::LoadOptions, dit: PathBuf, te: PathBuf) -> Result<()> {
    use diffusion::h3;
    let t_all = Instant::now();
    if args.width % 32 != 0 || args.height % 32 != 0 {
        bail!("MiniMax-H3-Image needs a width and height in multiples of 32");
    }
    let grid: Vec<f32> = h3::image_sigmas(&st::SafeTensors::open(&dit)?)?.iter().map(|g| *g as f32).collect();
    let ms = ModelSampling::Grid(diffusion::samplers::SigmaGrid::new(&grid)?);
    let shape = h3::Shape::image(args.width, args.height);
    let mut gen = pipeline::Generator::new(&load)?;
    let t0 = Instant::now();
    gen.ensure_h3(&dit)?;
    gen.ensure_h3_te(&te)?;
    eprintln!("MiniMax-H3-Image ready in {:.1}s", t0.elapsed().as_secs_f64());
    let (model, _) = parse_loras(args)?;
    gen.set_loras(&model)?;
    let noise = match &args.ref_noise {
        Some(p) => st::SafeTensors::open(p)?.f32_vec("noise", false)?,
        None => diffusion::sampling::torch_randn(args.seed, shape.video_len()),
    };
    // the heads are distilled for their grid's steps: --steps left at its default takes them
    let steps = args.steps.unwrap_or(grid.len() - 1);
    let sampling = pipeline::Sampling::new(args.sampler.as_deref().unwrap_or(families::H3_IMAGE.sampler), args.scheduler(), ms, steps, args.cfg(), args.seed, (args.width / 16, args.height / 16))?;
    // MiniMaxH3ImageConditioning's edit pictures, through the image VAE
    let images = args.image.iter().map(|p| read_png(p)).collect::<Result<Vec<_>>>()?;
    if !args.ref_video.is_empty() || !args.ref_audio.is_empty() {
        bail!("--ref-video and --ref-audio on MiniMax-H3-Image");
    }
    let conds = pipeline::H3Conds {
        label: "Picture {}: ".into(),
        pictures: pipeline::image_pictures(&images, true),
        vae: Some(args.vae_of(&families::H3_IMAGE)),
        ..pipeline::H3Conds::default()
    };
    let prompts = args.prompts()?;
    for (i, prompt) in prompts.iter().enumerate() {
        let r = pipeline::H3Request {
            positive: vec![pipeline::Cond::plain(Prompt::text(prompt))],
            negative: vec![pipeline::Cond::plain(Prompt::text(&args.negative))],
            shape,
            sampling: sampling.clone(),
            shifts: (h3::SHIFT_VIDEO, h3::SHIFT_AUDIO),
            noise: noise.clone(),
            sparse: None,
            windows: None,
            riflex: None,
            conds: vec![conds.clone()],
            seed: args.seed,
        };
        let mut dump = pipeline::Dump::new();
        let t0 = Instant::now();
        let (latent, _) = gen.sample_h3(&r, |_| true, &mut |_, _, _| {}, args.dump.as_ref().map(|_| &mut dump))?;
        eprintln!("sampled in {:.2}s", t0.elapsed().as_secs_f64());
        dump.insert("samples".into(), ("F32".into(), vec![latent.len()], st::f32_bytes(&latent).to_vec()));
        let t1 = Instant::now();
        let img = gen.decode_h3(&args.vae_of(&families::H3_IMAGE), &latent, shape, 1, &mut |_, _| {})?;
        eprintln!("decoded in {:.2}s", t1.elapsed().as_secs_f64());
        let (h, w) = (img.h, img.w);
        let mut rgb = vec![0u8; h * w * 3];
        let mut hwc = vec![0f32; h * w * 3];
        for c in 0..3 {
            for i in 0..h * w {
                let v = img.data[c * h * w + i];
                hwc[i * 3 + c] = v;
                rgb[i * 3 + c] = (v * 255.0).round() as u8;
            }
        }
        dump.insert("image".into(), ("F32".into(), vec![1, h, w, 3], st::f32_bytes(&hwc).to_vec()));
        if let Some(d) = &args.dump {
            write_safetensors(&out_path(d, i, prompts.len()), &dump)?;
        }
        let out = out_path(&args.out, i, prompts.len());
        std::fs::write(&out, pipeline::encode_png(w, h, &rgb)?)?;
        eprintln!("saved {} (seed {}), {:.1}s in all", out.display(), args.seed, t_all.elapsed().as_secs_f64());
    }
    Ok(())
}

fn run_nemotron(args: &Args, load: pipeline::LoadOptions) -> Result<()> {
    let t_start = Instant::now();
    let mut gen = pipeline::Generator::new(&load)?;
    gen.ensure_nemotron(&args.model(&args.dit, families::NEMOTRON))?;
    let prompts = args.prompts()?;
    let n_jobs = prompts.len() * args.count;
    for (p, prompt) in prompts.iter().enumerate() {
        for (first, k) in args.batches() {
            let req = pipeline::NemotronRequest {
                prompt: prompt.clone(),
                width: args.width,
                height: args.height,
                seed: args.seed + first as u64,
                images: k,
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
                let img_i = p * args.count + first + j;
                let path = out_path(&args.out, img_i, n_jobs);
                std::fs::write(&path, pipeline::encode_png(args.width, args.height, rgb)?).with_context(|| format!("writing {}", path.display()))?;
                eprintln!("[{img_i}] saved {} (seed {}) after {:.1}s", path.display(), req.seed + j as u64, t0.elapsed().as_secs_f64());
            }
        }
    }
    eprintln!("total {:.1}s", t_start.elapsed().as_secs_f64());
    Ok(())
}

fn run_beers(args: &Args, load: pipeline::LoadOptions) -> Result<()> {
    use diffusion::beers;
    let pictures = args.image.iter().map(|p| {
        let img = read_png(p)?;
        beers::Picture::new(&img.rgb, img.width, img.height)
    }).collect::<Result<Vec<_>>>()?;
    let defaults = if pictures.is_empty() { beers::GENERATE } else { beers::EDIT };
    let reference = args.beers_ref.as_ref().map(|p| diffusion::st::SafeTensors::open(p)).transpose()?;
    // the dump's grid, steps, shift, cfg, kappa and image cfg
    let settings = match &reference {
        Some(r) => r.f32_vec("settings", false)?,
        None => Vec::new(),
    };
    let (width, height) = match &reference {
        Some(_) => (settings[1] as usize * beers::PATCH, settings[0] as usize * beers::PATCH),
        None => (args.width, args.height),
    };
    let mut gen = pipeline::Generator::new(&load)?;
    gen.ensure_beers(&args.model(&args.dit, families::BEERS))?;
    let prompts = args.prompts()?;
    let n_jobs = prompts.len() * args.count;
    let t_start = Instant::now();
    for (p, prompt) in prompts.iter().enumerate() {
        for (first, k) in args.batches() {
            let mut req = pipeline::BeersRequest {
                prompt: prompt.clone(),
                negative: args.negative.clone(),
                width,
                height,
                seed: args.seed + first as u64,
                images: k,
                steps: args.steps.unwrap_or(beers::STEPS),
                shift: args.shift.unwrap_or(defaults.shift),
                cfg: args.cfg.map_or(defaults.cfg, |c| c as f32),
                image_cfg: args.image_cfg.unwrap_or(beers::IMAGE_CFG),
                kappa: args.kappa.unwrap_or(beers::KAPPA),
                pictures: pictures.clone(),
                noise: None,
            };
            if let Some(r) = &reference {
                req.steps = settings[2] as usize;
                req.shift = settings[3] as f64;
                req.cfg = settings[4];
                req.kappa = settings[5] as f64;
                req.image_cfg = settings[6];
                req.noise = Some(r.f32_vec("noise", false)?);
            }
            let stream = diffusion::cuda::Stream::new()?;
            let mut probe = |name: &str, buf: &diffusion::cuda::DevBuf, n: usize, bf: bool| {
                let Some(r) = &reference else { return };
                let Ok(want) = r.f32_vec(name, false) else {
                    eprintln!("  {name:>12}: not in the dump");
                    return;
                };
                let mut raw = vec![0u8; n * if bf { 2 } else { 4 }];
                if diffusion::cuda::device_sync().and_then(|_| buf.download(0, &mut raw, &stream)).and_then(|_| stream.sync()).is_err() {
                    eprintln!("  {name:>12}: download failed");
                    return;
                }
                let got: Vec<f32> = if bf {
                    raw.chunks_exact(2).map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect()
                } else {
                    raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
                };
                if want.len() < n {
                    eprintln!("  {name:>12}: {} values in the dump, {n} here", want.len());
                }
                let (mut num, mut den, mut max) = (0f64, 0f64, 0f64);
                for (a, b) in got.iter().zip(&want) {
                    num += ((a - b) as f64).powi(2);
                    den += (*b as f64).powi(2);
                    max = max.max((a - b).abs() as f64);
                }
                eprintln!("  {name:>12}: relative error {:.3e}, largest difference {max:.3e}", (num / den.max(1e-30)).sqrt());
            };
            let t0 = Instant::now();
            let mut last = Instant::now();
            let images = gen.generate_beers(&req, |done, of| {
                if last.elapsed().as_secs_f64() >= 5.0 || done == of {
                    eprintln!("  step {done} / {of}, {:.1}s", t0.elapsed().as_secs_f64());
                    last = Instant::now();
                }
                true
            }, reference.as_ref().map(|_| &mut probe as pipeline::BeersProbe))?;
            if let Some(r) = &reference {
                // the dump's picture as save_image writes it
                let want = r.f32_vec("image", false)?;
                let (w, h) = (width, height);
                let mut se = 0f64;
                for y in 0..h {
                    for x in 0..w {
                        for c in 0..3 {
                            let a = images[0][(y * w + x) * 3 + c] as f64;
                            let b = (want[(c * h + y) * w + x] as f64 * 255.0 + 0.5).floor().clamp(0.0, 255.0);
                            se += ((a - b) / 255.0).powi(2);
                        }
                    }
                }
                eprintln!("image: {:.2} dB PSNR against the model's own code", 10.0 * (1.0 / (se / (w * h * 3) as f64)).log10());
            }
            for (j, rgb) in images.iter().enumerate() {
                let img_i = p * args.count + first + j;
                let path = out_path(&args.out, img_i, n_jobs);
                std::fs::write(&path, pipeline::encode_png(width, height, rgb)?).with_context(|| format!("writing {}", path.display()))?;
                eprintln!("[{img_i}] saved {} (seed {}) after {:.1}s", path.display(), req.seed + j as u64, t0.elapsed().as_secs_f64());
            }
        }
    }
    eprintln!("total {:.1}s", t_start.elapsed().as_secs_f64());
    Ok(())
}

fn run_wegen2(args: &Args, load: pipeline::LoadOptions) -> Result<()> {
    use diffusion::wegen2;
    let pictures = args.image.iter().map(|p| {
        let img = read_png(p)?;
        let rgb: Vec<u8> = img.rgb.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect();
        wegen2::Picture::reference(&rgb, img.width, img.height, wegen2::REFERENCE_PIXELS)
    }).collect::<Result<Vec<_>>>()?;
    let mut gen = pipeline::Generator::new(&load)?;
    gen.ensure_wegen2(&args.model(&args.dit, families::WEGEN2))?;
    let prompts = args.prompts()?;
    let n_jobs = prompts.len() * args.count;
    let t_start = Instant::now();
    for (p, prompt) in prompts.iter().enumerate() {
        for (first, k) in args.batches() {
            let req = pipeline::WegenRequest {
                prompt: prompt.clone(),
                width: args.width,
                height: args.height,
                seed: args.seed + first as u64,
                images: k,
                steps: args.steps.unwrap_or(wegen2::STEPS),
                text_guidance: args.cfg.map_or(wegen2::TEXT_GUIDANCE, |c| c as f32),
                image_guidance: args.image_cfg.unwrap_or(wegen2::IMAGE_GUIDANCE),
                rescale: None,
                pictures: pictures.clone(),
                // flash unless int8 is asked for by name
                int8_attention: args.attention.is_some() && args.int8_attention()?,
            };
            let t0 = Instant::now();
            let mut last = Instant::now();
            let images = gen.generate_wegen2(&req, |done, of| {
                if last.elapsed().as_secs_f64() >= 5.0 || done == of {
                    eprintln!("  step {done} / {of}, {:.1}s", t0.elapsed().as_secs_f64());
                    last = Instant::now();
                }
                true
            })?;
            for (j, rgb) in images.iter().enumerate() {
                let img_i = p * args.count + first + j;
                let path = out_path(&args.out, img_i, n_jobs);
                std::fs::write(&path, pipeline::encode_png(args.width, args.height, rgb)?).with_context(|| format!("writing {}", path.display()))?;
                eprintln!("[{img_i}] saved {} (seed {}) after {:.1}s", path.display(), req.seed + j as u64, t0.elapsed().as_secs_f64());
            }
        }
    }
    eprintln!("total {:.1}s", t_start.elapsed().as_secs_f64());
    Ok(())
}

fn run_generate_text(args: &Args, load: pipeline::LoadOptions) -> Result<()> {
    use diffusion::textgen::{Role, Sampling, EXPAND};
    let d = Sampling::default();
    let sampling = Sampling {
        temperature: args.temperature.unwrap_or(d.temperature),
        top_k: args.top_k.unwrap_or(d.top_k),
        top_p: args.top_p.unwrap_or(d.top_p),
        min_p: args.min_p.unwrap_or(d.min_p),
        repetition_penalty: args.repetition_penalty.unwrap_or(d.repetition_penalty),
        presence_penalty: args.presence_penalty.unwrap_or(d.presence_penalty),
        seed: args.seed,
    };
    let system = args.system.as_deref().unwrap_or(EXPAND);
    // a LoRA's clip strength, on the encoder that writes
    let loras = parse_loras(args)?.1;
    let mut gen = pipeline::Generator::new(&load)?;
    for prompt in args.prompts()? {
        for i in 0..args.count {
            let mut turns = Vec::new();
            if !system.is_empty() {
                turns.push((Role::System, system.to_string()));
            }
            turns.push((Role::User, prompt.clone()));
            let req = pipeline::TextRequest {
                text_encoder: load.te.clone(),
                turns,
                max_tokens: args.max_tokens.unwrap_or(if args.thinking { 6144 } else { 512 }),
                thinking: args.thinking,
                sampling: Sampling { seed: args.seed.wrapping_add(i as u64), ..sampling },
                loras: loras.clone(),
                images: Vec::new(),
                drafts: args.drafts,
            };
            let mut dump = pipeline::Dump::new();
            let r = gen.generate_text(&req, args.dump.as_ref().map(|_| &mut dump), |_, _| true)?;
            println!("{}", r.text.trim());
            if !r.ended {
                eprintln!("cut short{} at {} tokens (--max-tokens)", if args.thinking && r.text.is_empty() { " while thinking" } else { "" }, r.tokens);
            }
            if let Some(p) = &args.dump {
                write_safetensors(p, &dump)?;
                eprintln!("dump written to {}", p.display());
            }
        }
    }
    Ok(())
}

fn run_tipo(args: &Args, load: pipeline::LoadOptions) -> Result<()> {
    use diffusion::tipo;
    let length = tipo::Length::parse(&args.tipo_length).with_context(|| format!("--tipo-length is one of {}", tipo::Length::NAMES.join(", ")))?;
    let d = tipo::sampling(args.seed);
    let sampling = diffusion::textgen::Sampling {
        temperature: args.temperature.unwrap_or(d.temperature),
        top_k: args.top_k.unwrap_or(d.top_k),
        top_p: args.top_p.unwrap_or(d.top_p),
        min_p: args.min_p.unwrap_or(d.min_p),
        repetition_penalty: args.repetition_penalty.unwrap_or(d.repetition_penalty),
        presence_penalty: args.presence_penalty.unwrap_or(d.presence_penalty),
        seed: args.seed,
    };
    let mut gen = pipeline::Generator::new(&load)?;
    for prompt in args.prompts()? {
        for i in 0..args.count {
            let req = tipo::Request {
                prompt: prompt.clone(),
                caption: args.tipo_caption,
                length,
                aspect_ratio: Some(args.width as f64 / args.height as f64),
                sampling: diffusion::textgen::Sampling { seed: args.seed.wrapping_add(i as u64), ..sampling },
                max_tokens: args.max_tokens.unwrap_or(tipo::MAX_TOKENS),
            };
            if let Some(p) = &args.dump {
                let (text, ids, scores) = gen.tipo_scores(&load.te, &req)?;
                let mut dump = pipeline::Dump::new();
                dump.insert("prompt".into(), ("U8".into(), vec![text.len()], text.into_bytes()));
                dump.insert("ids".into(), ("I32".into(), vec![ids.len()], ids.iter().flat_map(|t| (*t as i32).to_le_bytes()).collect()));
                let flat: Vec<u8> = scores.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
                dump.insert("logits".into(), ("F32".into(), vec![scores.len(), scores[0].len()], flat));
                write_safetensors(p, &dump)?;
                eprintln!("{} prompt tokens' scores written to {}", ids.len(), p.display());
                return Ok(());
            }
            let r = gen.tipo(&load.te, &req, |_| true)?;
            eprintln!("--- written:{}", r.raw);
            println!("{}", r.text);
            if !r.ended {
                eprintln!("cut short at {} tokens (--max-tokens)", r.tokens);
            }
        }
    }
    Ok(())
}

fn run_h3(args: &Args, load: pipeline::LoadOptions) -> Result<()> {
    use diffusion::h3;
    let t_all = Instant::now();
    let fam = &families::H3;
    let (dit, te) = (args.model(&args.dit, fam.dit), args.te_of(fam));
    args.check_shift(fam)?;
    if args.h3_image || h3::is_h3_image(|k| st::SafeTensors::open(&dit).is_ok_and(|f| f.has(k))) {
        let dit = if args.h3_image { args.model(&args.dit, families::H3_IMAGE.dit) } else { dit };
        return run_h3_image(args, load, dit, te);
    }
    if args.batch > 1 {
        bail!("--batch on MiniMax H3: use --count for several clips, one after another");
    }
    if args.count > 1 && args.ref_noise.is_some() {
        bail!("--ref-noise takes --count 1");
    }
    let frames = h3::align_frames(args.frames);
    if args.width % 32 != 0 || args.height % 32 != 0 {
        bail!("MiniMax H3 needs a width and height in multiples of 32");
    }
    let shape = h3::Shape::new(args.width, args.height, frames);
    let mut gen = pipeline::Generator::new(&load)?;
    let t0 = Instant::now();
    gen.ensure_h3(&dit)?;
    gen.ensure_h3_te(&te)?;
    eprintln!("MiniMax H3 ready in {:.1}s", t0.elapsed().as_secs_f64());
    let (model, _) = parse_loras(args)?;
    gen.set_loras(&model)?;
    let windows = match args.context_windows.as_deref() {
        None => None,
        Some(s) => {
            let (l, o) = s.split_once(',').context("--context-windows takes LENGTH,OVERLAP in frames")?;
            Some(diffusion::h3window::ContextWindows::from_frames(l.trim().parse()?, o.trim().parse()?, diffusion::h3window::Fuse::Pyramid, true)?)
        }
    };
    // HyperFlow H3 Flash was distilled with euler; res_multistep also runs on it
    let default = if h3::hyperflow_config(&dit).is_some() { "euler" } else { fam.sampler };
    let ms = args.model_sampling(fam)?;
    let method = match args.sparse.as_deref() {
        None => None,
        Some("sol") => Some(h3::SparseMethod::Sol { tau: args.sparse_tau.unwrap_or(1.3) }),
        Some("sla") => Some(h3::SparseMethod::TopK { ratio: args.sparse_keep.unwrap_or(10.0) / 100.0 }),
        Some("sol3") => {
            let sol_only = [("--sparse-tau", args.sparse_tau.is_some()), ("--sparse-keep", args.sparse_keep.is_some()),
                ("--sparse-start", args.sparse_start.is_some()), ("--sparse-extra-tokens", args.sparse_extra_tokens.is_some())];
            if let Some((flag, _)) = sol_only.iter().find(|(_, set)| *set) {
                bail!("{flag} doesn't apply to --sparse sol3; its window is --sol3-dense-steps");
            }
            Some(h3::SparseMethod::Sol3 { dense_steps: args.sol3_dense_steps.unwrap_or(1), dense_first_blocks: args.sol3_dense_blocks.unwrap_or(1) })
        }
        Some("spark") => {
            let sol_only = [("--sparse-tau", args.sparse_tau.is_some()), ("--sparse-start", args.sparse_start.is_some()),
                ("--sparse-extra-tokens", args.sparse_extra_tokens.is_some())];
            if let Some((flag, _)) = sol_only.iter().find(|(_, set)| *set) {
                bail!("{flag} doesn't apply to --sparse spark; its window is --spark-warmup");
            }
            let keep = args.sparse_keep.unwrap_or(20.0);
            let warmup = args.spark_warmup.unwrap_or(20.0);
            if !(keep > 0.0 && keep <= 100.0) || !(0.0..=100.0).contains(&warmup) {
                bail!("--sparse-keep takes a percent above 0 up to 100, and --spark-warmup one from 0 to 100");
            }
            Some(h3::SparseMethod::Spark { keep: keep / 100.0, warmup: warmup / 100.0, reblock: !args.spark_no_reblock, reweight: !args.spark_no_reweight })
        }
        Some(m) => bail!("--sparse takes sol, sla, sol3 or spark, not {m}"),
    };
    if !matches!(method, Some(h3::SparseMethod::Sol3 { .. })) && (args.sol3_dense_steps.is_some() || args.sol3_dense_blocks.is_some()) {
        bail!("--sol3-dense-steps and --sol3-dense-blocks need --sparse sol3");
    }
    if !matches!(method, Some(h3::SparseMethod::Spark { .. })) && (args.spark_warmup.is_some() || args.spark_no_reblock || args.spark_no_reweight) {
        bail!("--spark-warmup, --spark-no-reblock and --spark-no-reweight need --sparse spark");
    }
    let sol3 = matches!(method, Some(h3::SparseMethod::Sol3 { .. }));
    let own_prefix = matches!(method, Some(h3::SparseMethod::Sol3 { .. } | h3::SparseMethod::Spark { .. }));
    let sparse = method.map(|method| h3::SparseAttn {
        method,
        sigma_start: ms.percent_to_sigma(args.sparse_start.unwrap_or(0.2)),
        sigma_end: ms.percent_to_sigma(1.0),
        min_tokens: args.sparse_min_tokens.unwrap_or(if sol3 { 4096 } else { 12288 }),
        dense_blocks: Vec::new(),
        sinks: h3::SparseSinks::ExactKvAndRows,
        extra_tokens: if own_prefix { 0 } else { args.sparse_extra_tokens.unwrap_or(256) },
        verbose: true,
    });
    // reference pictures as MiniMaxH3ReferenceToVideo's "match" sizes them, and keyframes as SwarmUI's node stretches
    // them, all through the video VAE
    let vae = args.vae_of(fam);
    let images = args.image.iter().map(|p| read_png(p)).collect::<Result<Vec<_>>>()?;
    let mut keyframes = Vec::new();
    for (path, index) in [(&args.first_frame, 0), (&args.last_frame, frames - 1)] {
        if let Some(p) = path {
            let img = pipeline::h3_resize(&read_png(p)?, args.width, args.height);
            keyframes.push((index, gen.encode_h3(&vae, &img)?));
        }
    }
    let mut videos = Vec::new();
    for p in &args.ref_video {
        let mut v = pipeline::ref2va_video(&read_video(p)?, frames, true)?;
        if args.ref_video_sound {
            v.soundtrack = Some(Arc::new(read_audio(p)?));
        }
        videos.push(v);
    }
    let audios = args.ref_audio.iter().map(|p| Ok(Arc::new(read_audio(p)?))).collect::<Result<Vec<_>>>()?;
    let conds = pipeline::H3Conds {
        label: "<Picture {}>: ".into(),
        pictures: pipeline::ref2va_pictures(&images, (args.width, args.height), false, true),
        videos,
        audios,
        vae: Some(vae),
        audio_vae: Some(args.model(&None, families::H3_AUDIO_VAE)),
        keyframes,
    };
    // clips one after another, each prompt with seed, seed + 1, ..., with the models loaded once
    let prompts = args.prompts()?;
    let total = prompts.len() * args.count;
    for (pi, prompt) in prompts.iter().enumerate() {
        for i in 0..args.count {
            let seed = args.seed + i as u64;
            let out = out_path(&args.out, pi * args.count + i, total);
            let mut noise = match &args.ref_noise {
                Some(p) => {
                    let st = st::SafeTensors::open(p)?;
                    let mut v = st.f32_vec("noise0", false)?;
                    v.extend(st.f32_vec("noise1", false)?);
                    v
                }
                None => diffusion::sampling::torch_randn_streams(seed, &[shape.video_len(), shape.audio_len()]).concat(),
            };
            if let Some(w) = &windows {
                w.freenoise(&mut noise, &shape, seed);
            }
            let sampling = args.sampling(default, ms, seed, (args.width / 16, args.height / 16))?;
            let r = pipeline::H3Request {
                positive: vec![pipeline::Cond::plain(Prompt::text(prompt))],
                negative: vec![pipeline::Cond::plain(Prompt::text(&args.negative))],
                shape,
                sampling,
                shifts: (h3::SHIFT_VIDEO, h3::SHIFT_AUDIO),
                noise,
                sparse: sparse.clone(),
                windows: windows.clone(),
                riflex: args.riflex,
                conds: vec![conds.clone()],
                seed,
            };
            let mut dump = pipeline::Dump::new();
            let t0 = Instant::now();
            let (latent, _) = gen.sample_h3(&r, |_| true, &mut |_, _, _| {}, args.dump.as_ref().map(|_| &mut dump))?;
            eprintln!("sampled in {:.2}s", t0.elapsed().as_secs_f64());
            dump.insert("samples".into(), ("F32".into(), vec![latent.len()], st::f32_bytes(&latent).to_vec()));
            if let Some(d) = &args.dump {
                write_safetensors(d, &dump)?;
            }
            let t1 = Instant::now();
            // a DWD adapter's pixel head already decoded the frames, in place of the VAE
            let clip = match gen.take_h3_dwd_pixels() {
                Some(c) => {
                    eprintln!("video from the DWD adapter's pixel head (no VAE decode)");
                    c
                }
                None => {
                    let c = gen.decode_h3(&args.vae_of(fam), &latent, shape, frames, &mut |_, _| {})?;
                    eprintln!("video decoded in {:.2}s", t1.elapsed().as_secs_f64());
                    c
                }
            };
            let t1 = Instant::now();
            let wave = gen.decode_h3_audio(&args.model(&None, families::H3_AUDIO_VAE), &latent[shape.video_len()..], shape.audio_t)?;
            eprintln!("audio decoded in {:.2}s", t1.elapsed().as_secs_f64());
            let (h, w) = (clip.h, clip.w);
            let mut frames_hwc = vec![0f32; frames * h * w * 3];
            let mut rgb = vec![0u8; frames * h * w * 3];
            for c in 0..3 {
                for f in 0..frames {
                    for i in 0..h * w {
                        let v = clip.data[((c * frames + f) * h) * w + i];
                        frames_hwc[(f * h * w + i) * 3 + c] = v;
                        rgb[(f * h * w + i) * 3 + c] = (v * 255.0).round() as u8;
                    }
                }
            }
            let samples = wave.len() / 2;
            let stereo: Vec<f32> = (0..samples).flat_map(|i| [wave[i], wave[samples + i]]).collect();
            dump.insert("frames".into(), ("F32".into(), vec![1, frames, h, w, 3], st::f32_bytes(&frames_hwc).to_vec()));
            dump.insert("wave".into(), ("F32".into(), vec![1, samples, 2], st::f32_bytes(&stereo).to_vec()));
            if let Some(d) = &args.dump {
                write_safetensors(d, &dump)?;
            }
            write_video(&out, &rgb, w, h, &stereo)?;
            eprintln!("saved {} ({frames} frames at 24 fps, seed {seed}), {:.1}s in all", out.display(), t_all.elapsed().as_secs_f64());
        }
    }
    Ok(())
}

/// An RGBA image whose alpha is BiRefNet's foreground mask.
fn cut_out(model: &Path, rgba: &[u8], w: usize, h: usize) -> Result<Vec<u8>> {
    let (rgb, _) = diffusion::pixal3d::split_rgba(rgba);
    let mask = diffusion::birefnet::remove_background(model, &rgb, w, h)?;
    Ok(rgba.chunks_exact(4).zip(&mask).flat_map(|(px, m)| [px[0], px[1], px[2], (m * 255.0).round() as u8]).collect())
}

fn run_remove_background(args: &Args, image: &Path) -> Result<()> {
    diffusion::cuda::init(0)?;
    let model = args.model(&args.birefnet, families::BIREFNET);
    if let Some(r) = &args.birefnet_check {
        return diffusion::birefnet::check(&model, r);
    }
    let (rgba, w, h) = read_rgba(image)?;
    let out = if args.out.extension().is_some_and(|e| e == "png") { args.out.clone() } else { args.out.with_extension("png") };
    write_rgba_png(&out, &cut_out(&model, &rgba, w, h)?, w, h)?;
    eprintln!("saved {}", out.display());
    Ok(())
}

fn run_super_res(args: &Args, image: &Path) -> Result<()> {
    use diffusion::nvvfx::{self, Frame, Mode};
    let model = args.model(&args.vsr, families::NVIDIA_VSR);
    let mode = Mode::from_name(&args.vsr_mode).with_context(|| format!("unknown --vsr-mode {}", args.vsr_mode))?;
    if !mode.same_size() && !(1.0..=4.0).contains(&args.vsr_scale) {
        bail!("--vsr-scale is 1 to 4, got {}", args.vsr_scale);
    }
    let (rgba, w, h) = read_rgba(image)?;
    let rgb: Vec<u8> = rgba.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
    let out_size = if mode.same_size() { (w, h) } else { nvvfx::node_output_size(w, h, args.vsr_scale) };
    let t = Instant::now();
    let mut sr = nvvfx::SuperRes::new(&model, mode, (w, h), out_size)?;
    eprintln!("[vsr] loaded {} {} in {:.0} ms", model.display(), mode.name(), t.elapsed().as_secs_f64() * 1e3);
    let t = Instant::now();
    let out = sr.run(Frame::U8(&rgb))?;
    eprintln!("[vsr] {w}x{h} to {}x{} in {:.1} ms", out_size.0, out_size.1, t.elapsed().as_secs_f64() * 1e3);
    let rgba: Vec<u8> = out.chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], 255]).collect();
    let path = if args.out.extension().is_some_and(|e| e == "png") { args.out.clone() } else { args.out.with_extension("png") };
    write_rgba_png(&path, &rgba, out_size.0, out_size.1)?;
    eprintln!("saved {}", path.display());
    Ok(())
}

fn run_pixal3d(args: &Args, image: &Path) -> Result<()> {
    diffusion::cuda::init(0)?;
    let paths = diffusion::pixal3d::Paths {
        dit: args.model(&args.dit, families::PIXAL3D_DIT),
        dino: args.model(&args.clip_vision, families::PIXAL3D_DINO),
        shape_vae: args.model(&args.vae, families::PIXAL3D_SHAPE_VAE),
        texture_vae: args.model(&args.texture_vae, families::PIXAL3D_TEXTURE_VAE),
    };
    let (rgba, w, h) = read_rgba(image)?;
    if let Some(r) = &args.pixal3d_check {
        return diffusion::pixal3d::check(&paths, &rgba, w, h, r, args.threads, args.int8_attention()?);
    }
    let mut p = diffusion::pixal3d::Params::example(args.seed);
    p.fov = args.fov;
    p.resolution = args.resolution;
    p.texture_enabled = !args.no_texture;
    p.max_faces = args.max_faces;
    p.int8_attn = args.int8_attention()?;
    if let Some(seeds) = &args.pixal3d_seeds {
        let v = seeds.split(',').map(|s| s.trim().parse::<u64>()).collect::<Result<Vec<_>, _>>()?;
        let [a, b, c, d] = v[..] else { bail!("--pixal3d-seeds takes four seeds") };
        (p.structure.seed, p.shape.seed, p.refine.seed, p.texture.seed) = (a, b, c, d);
    }
    let mut last = String::new();
    let mut progress = |stage: &str, i: usize, n: usize| -> Result<()> {
        if stage != last {
            eprintln!("[pixal3d] {stage}");
            last = stage.to_string();
        }
        let _ = (i, n);
        Ok(())
    };
    let mut rgba = rgba;
    if rgba.chunks_exact(4).all(|px| px[3] == 255) {
        // nothing to mask with: cut the object out first, as the example workflow's RemoveBackground does
        let model = args.model(&args.birefnet, families::BIREFNET);
        if !model.exists() {
            bail!("{} has no transparency: give --pixal3d an RGBA PNG, or --birefnet the background removal model ({} not found)", image.display(), model.display());
        }
        eprintln!("[pixal3d] removing the background with {}", model.display());
        rgba = cut_out(&model, &rgba, w, h)?;
    }
    let (rgb, mask) = diffusion::pixal3d::split_rgba(&rgba);
    let mesh = diffusion::pixal3d::run(&paths, &rgb, &mask, w, h, &p, args.threads, &mut progress)?;
    let out = if args.out.extension().is_some_and(|e| e == "glb") { args.out.clone() } else { args.out.with_extension("glb") };
    std::fs::write(&out, diffusion::pixal3d::glb(&mesh))?;
    eprintln!("saved {}", out.display());
    Ok(())
}

fn run_triposplat(args: &Args, image: &Path) -> Result<()> {
    diffusion::cuda::init(0)?;
    let paths = diffusion::triposplat::Paths {
        dit: args.model(&args.dit, families::IDOL_DIT),
        dino: args.model(&args.clip_vision, families::IDOL_DINO),
        flux_vae: args.model(&args.vae, families::FLUX2_VAE),
        decoder: args.model(&args.splat_decoder, families::IDOL_DECODER),
    };
    let (mut rgba, w, h) = read_rgba(image)?;
    let mut p = diffusion::triposplat::Params::example(args.seed);
    (p.steps, p.cfg, p.num_gaussians) = (args.splat_steps, args.splat_cfg, args.gaussians);
    p.decode_seed = args.decode_seed.unwrap_or(args.seed);
    if let Some(r) = &args.triposplat_check {
        return diffusion::triposplat::check(&paths, &rgba, w, h, r, &p, args.threads);
    }
    let mut last = String::new();
    let mut progress = |stage: &str, _i: usize, _n: usize| -> Result<()> {
        if stage != last {
            eprintln!("[triposplat] {stage}");
            last = stage.to_string();
        }
        Ok(())
    };
    if rgba.chunks_exact(4).all(|px| px[3] == 255) {
        let model = args.model(&args.birefnet, families::BIREFNET);
        if !model.exists() {
            bail!("{} has no transparency: give --triposplat an RGBA PNG, or --birefnet the background removal model ({} not found)", image.display(), model.display());
        }
        eprintln!("[triposplat] removing the background with {}", model.display());
        rgba = cut_out(&model, &rgba, w, h)?;
    }
    let (rgb, mask) = diffusion::pixal3d::split_rgba(&rgba);
    let splat = diffusion::triposplat::run(&paths, &rgb, &mask, w, h, &p, args.threads, &mut progress)?;
    let out = if args.out.extension().is_some_and(|e| e == "ply") { args.out.clone() } else { args.out.with_extension("ply") };
    std::fs::write(&out, diffusion::triposplat::ply(&splat))?;
    eprintln!("saved {}", out.display());
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    if let Some(mib) = args.max_pinned_ram {
        diffusion::cuda::set_max_pinned_ram(mib)?;
        let result = run(args);
        let (_, peak) = diffusion::cuda::pinned_usage();
        eprintln!("Peak pinned host RAM: {:.2} MiB of {mib} MiB", peak as f64 / 1048576.);
        return result;
    }
    run(args)
}

fn run(args: Args) -> Result<()> {
    if let Some(image) = &args.triposplat {
        return args.standalone(|| run_triposplat(&args, image));
    }
    if let Some(image) = &args.pixal3d {
        return args.standalone(|| run_pixal3d(&args, image));
    }
    if let Some(image) = &args.remove_background {
        return args.standalone(|| run_remove_background(&args, image));
    }
    if let Some(image) = &args.super_res {
        return run_super_res(&args, image);
    }
    if let Some(reference) = &args.qwen21_vae_check {
        return args.standalone(|| diffusion::vae21::check(&args.vae_of(&families::QWEN21), reference));
    }
    if let Some(reference) = &args.ming_vae_check {
        return args.standalone(|| diffusion::vae::check(&args.vae_of(&families::MING), reference));
    }
    if let Some(reference) = &args.seedvr_check {
        return args.standalone(|| diffusion::seedvr::check(&args.model(&args.dit, families::SEEDVR2_DIT), &args.model(&args.vae, families::SEEDVR2_VAE), reference));
    }
    if let Some(reference) = &args.relayvsr_check {
        return args.standalone(|| diffusion::relayvsr::check(&args.model(&args.dit, families::RELAYVSR_DIT), &args.model(&args.vae, families::RELAYVSR_VAE), reference));
    }
    if let Some(reference) = &args.steppe_check {
        return args.standalone(|| diffusion::steppe::check(args.dit.as_deref(), &args.model(&args.vae, families::AYVAE), reference));
    }
    if let Some(reference) = &args.flux2_vae_check {
        return args.standalone(|| diffusion::flux2vae::check(&args.model(&args.vae, families::FLUX2_VAE), reference));
    }
    if let Some(reference) = &args.isnetis_check {
        diffusion::cuda::init(0)?;
        return args.standalone(|| diffusion::isnetis::check(&args.model(&None, families::ISNETIS), reference));
    }
    if args.birefnet_check.is_some() {
        diffusion::cuda::init(0)?;
        return args.standalone(|| diffusion::birefnet::check(&args.model(&args.birefnet, families::BIREFNET), args.birefnet_check.as_ref().unwrap()));
    }
    args.validate_generation()?;
    let load = pipeline::LoadOptions {
        dit: args.model(&args.dit, families::KREA2.dit),
        te: args.te_of(&families::KREA2),
        vae: args.vae_of(&families::KREA2),
        max_width: args.width,
        max_height: args.height,
        max_pixels: args.width.checked_mul(args.height).context("image area is too large")?,
        reserve_vram_mb: args.reserve_vram.unwrap_or(512),
        // comfy_memory_mode is the default, so only --legacy-offload changes anything
        resident_blocks: args.resident_blocks,
        slots: args.slots,
        threads: args.threads,
        attn_variant: args.attn_variant,
        int8_attn: args.int8_attention()?,
        int8_weights: !args.no_quant,
        override_attention: args.override_attention,
        lossy: args.lossy,
        fp16_shortcuts: args.fp16_shortcuts(),
        prune_refs: args.prune_refs.unwrap_or(0.0),
        ref_kv_refresh: args.ref_kv_refresh.unwrap_or(0),
        comfy_memory: (!args.legacy_offload).then(|| args.reserve_vram.unwrap_or(diffusion::comfy_memory::DEFAULT_HEADROOM_MB)),
    };
    if args.h3 || args.h3_image {
        return run_h3(&args, load);
    }
    if args.generate_text {
        return run_generate_text(&args, load);
    }
    if args.tipo {
        return run_tipo(&args, load);
    }
    if args.nemotron {
        return run_nemotron(&args, load);
    }
    if args.beers {
        return run_beers(&args, load);
    }
    if args.wegen2 {
        return run_wegen2(&args, load);
    }
    if args.anima {
        return run_anima(&args, load);
    }
    if args.moss {
        return run_moss(&args, load);
    }
    if args.qwen21 {
        return run_qwen21(&args, load);
    }
    if args.ming {
        return run_ming(&args, load);
    }
    if args.ideogram {
        return run_ideogram(&args, load);
    }
    if args.sd || args.sdxl {
        return run_sd(&args, load);
    }
    run_krea(&args, load)
}

fn run_krea(args: &Args, load: pipeline::LoadOptions) -> Result<()> {
    let t_start = Instant::now();
    let mut gen = pipeline::Generator::load_krea(&load)?;
    apply_loras(&mut gen, args)?;
    let prompts = args.prompts()?;
    let jobs: Vec<(usize, &String, (usize, usize))> = prompts.iter().enumerate().flat_map(|(p, prompt)| args.batches().into_iter().map(move |g| (p, prompt, g))).collect();
    let n_jobs = prompts.len() * args.count;
    let n = 16 * (args.height / 8) * (args.width / 8);
    let timestep_zero = match args.ref_method.as_str() {
        "index" => false,
        "index_timestep_zero" => true,
        m => bail!("unknown --ref-method {m} (index | index_timestep_zero)"),
    };
    let images = args.image.iter().map(|p| read_png(p)).collect::<Result<Vec<_>>>()?;
    let references = args.ref_image.iter().map(|p| {
        let i = read_png(p)?;
        gen.encode_image(&i.rgb, i.width, i.height, None)
    }).collect::<Result<Vec<_>>>()?;
    let style = match &args.style_image {
        Some(p) => {
            if args.style_adain <= 0.0 {
                bail!("--style-image on Krea 2 needs --style-adain above 0 (the node's default is 0.6)");
            }
            let img = read_png(p)?;
            let (rgb, w, h) = diffusion::snapref::shrink(&img.rgb, img.width, img.height, args.style_megapixels);
            let mut s = pipeline::StyleRequest::node(gen.encode_image(&rgb, w, h, None)?, args.style_adain, false, args.steps());
            s.steps = diffusion::steer::parse_range(&args.style_steps)?;
            s.adain_blocks = args.style_adain_blocks.as_deref().map(diffusion::steer::parse_range).transpose()?.unwrap_or((0, usize::MAX));
            s.caption = Prompt::text(args.style_caption.as_deref().unwrap_or(pipeline::StyleRequest::KREA2_NODE_CAPTION));
            eprintln!("style reference {} at {w}x{h}, AdaIN {}, steps {:?}", p.display(), args.style_adain, s.steps);
            Some(s)
        }
        None => None,
    };
    for (p, prompt, group) in jobs {
        let mut positive = pipeline::KreaEntry::new(Prompt::text(prompt), images.clone());
        (positive.references, positive.timestep_zero) = (references.clone(), timestep_zero);
        let req = pipeline::KreaRequest {
            positive: vec![positive],
            negative: vec![pipeline::KreaEntry::new(Prompt::text(&args.negative), images.clone())],
            seed: args.seed + group.0 as u64,
            width: args.width,
            height: args.height,
            sampling: args.batch_sampling(families::KREA2.sampler, args.model_sampling(&families::KREA2)?, group, (args.width / 8, args.height / 8))?,
            noise: Some(args.noise(group, n)?),
            attn_token_weights: None,
            style: style.clone(),
        };
        let mut dump = pipeline::Dump::new();
        if let Some(r) = references.first() {
            dump.insert("ref0".into(), ("F32".into(), vec![16, r.height, r.width], st::f32_bytes(&r.latent).to_vec()));
        }
        let (rgb, _) = gen.generate_krea(&req, |_| true, args.dump.as_ref().map(|_| &mut dump))?;
        for (j, rgb) in rgb.chunks_exact(args.width * args.height * 3).enumerate() {
            let img_i = p * args.count + group.0 + j;
            let path = out_path(&args.out, img_i, n_jobs);
            std::fs::write(&path, pipeline::encode_png(args.width, args.height, rgb)?)
                .with_context(|| format!("writing {}", path.display()))?;
            eprintln!("[{img_i}] saved {} (seed {})", path.display(), args.seed + (group.0 + j) as u64);
        }
        if let Some(d) = &args.dump {
            write_safetensors(d, &dump)?;
            eprintln!("dump written to {}", d.display());
        }
    }
    eprintln!("total {:.1}s", t_start.elapsed().as_secs_f64());
    Ok(())
}
