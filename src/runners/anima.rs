use crate::cli::{Args, Jobs};
use crate::cli::dump::write_safetensors;
use crate::cli_io::read_png;
use crate::apply_loras;
use anyhow::{bail, Context, Result};
use diffusion::{pipeline, families};
use diffusion::pipeline::Prompt;
use std::path::Path;
use std::time::Instant;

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

pub(crate) fn run_anima(args: &Args, jobs: &Jobs, load: pipeline::LoadOptions) -> Result<()> {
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
    for batch in jobs.iter() {
        let r = pipeline::AnimaRequest {
            positive: vec![pipeline::Cond::plain(Prompt::new(diffusion::tokenizer::token_weights(batch.prompt, 1.0)))],
            negative: vec![pipeline::Cond::plain(Prompt::new(diffusion::tokenizer::token_weights(&args.negative, 1.0)))],
            width: args.width,
            height: args.height,
            sampling: {
                let mut s = args.batch_sampling(fam.sampler, ms, batch, (args.width / 8, args.height / 8))?;
                if let Some(l) = &init {
                    let (sampler, sched, lat) = (s.sampler.clone(), args.scheduler().to_string(), (args.width / 8, args.height / 8));
                    let schedule = |k| diffusion::samplers::sigmas(ms, &sampler, &sched, k, lat, None);
                    s.sigmas = diffusion::samplers::ksampler_sigmas(args.steps(), args.denoise, 0, args.steps(), false, schedule)?
                        .context("--denoise leaves no step")?;
                    s.latent = Some(l.repeat(batch.len));
                }
                s
            },
            noise: args.noise(batch, n)?,
            snapref: snapref.clone(),
            style: None,
            refrain: refrain.clone(),
        };
        let mut dump = pipeline::Dump::new();
        let t0 = Instant::now();
        let (latents, _) = gen.sample_anima(&r, |_| true, args.dump.as_ref().map(|_| &mut dump))?;
        for (j, latent) in latents.chunks_exact(n).enumerate() {
            let i = batch.index + j;
            let rgb = gen.decode_latent(latent, args.width, args.height, None)?;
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
