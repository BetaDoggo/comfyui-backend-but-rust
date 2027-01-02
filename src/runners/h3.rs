use crate::cli::{Args, Jobs};
use crate::cli::dump::write_safetensors;
use crate::cli::video::{write_video, PlanarFrames};
use crate::cli_io::{read_audio, read_png, read_video};
use anyhow::{bail, Result};
use diffusion::{pipeline, st, families};
use diffusion::samplers::ModelSampling;
use diffusion::pipeline::Prompt;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

/// MiniMax-H3-Image: one image from H3's transformer without its audio, on the sigma grid its heads were distilled on.
fn run_h3_image(args: &Args, jobs: &Jobs, load: pipeline::LoadOptions, dit: PathBuf, te: PathBuf) -> Result<()> {
    use diffusion::h3;
    let t_all = Instant::now();
    if args.width % 32 != 0 || args.height % 32 != 0 {
        bail!("MiniMax-H3-Image needs a width and height in multiples of 32");
    }
    let grid: Vec<f32> = h3::image_sigmas(&st::SafeTensors::open(&dit)?)?.iter().map(|g| *g as f32).collect();
    let ms = ModelSampling::Grid(diffusion::samplers::SigmaGrid::new(&grid)?);
    let shape = h3::Shape::image(args.width, args.height);
    let reference_noise = match &args.ref_noise {
        Some(p) => {
            let file = st::SafeTensors::open(p)?;
            shape.check_noise(&file.info("noise")?.shape, None)?;
            Some(file.f32_vec("noise", false)?)
        }
        None => None,
    };
    let mut gen = pipeline::Generator::new(&load)?;
    let t0 = Instant::now();
    gen.ensure_h3(&dit)?;
    gen.ensure_h3_te(&te)?;
    eprintln!("MiniMax-H3-Image ready in {:.1}s", t0.elapsed().as_secs_f64());
    gen.set_loras(&args.model_loras())?;
    // the heads are distilled for their grid's steps: --steps left at its default takes them
    let steps = args.steps.unwrap_or(grid.len() - 1);
    let mut sampling = pipeline::Sampling::new(args.sampler.as_deref().unwrap_or(families::H3_IMAGE.sampler), args.scheduler(), ms, steps, args.cfg(), args.seed, (args.width / 16, args.height / 16))?;
    // MiniMaxH3ImageConditioning's edit pictures, through the image VAE
    let images = args.image.iter().map(|p| read_png(p)).collect::<Result<Vec<_>>>()?;
    let conds = pipeline::H3Conds {
        label: "Picture {}: ".into(),
        pictures: pipeline::image_pictures(&images, true),
        vae: Some(args.vae_of(&families::H3_IMAGE)),
        ..pipeline::H3Conds::default()
    };
    for batch in jobs.iter() {
        sampling.seed = batch.seed;
        let r = pipeline::H3Request {
            positive: vec![pipeline::Cond::plain(Prompt::text(batch.prompt))],
            negative: vec![pipeline::Cond::plain(Prompt::text(&args.negative))],
            shape,
            sampling: sampling.clone(),
            shifts: (h3::SHIFT_VIDEO, h3::SHIFT_AUDIO),
            noise: reference_noise.clone().unwrap_or_else(|| diffusion::sampling::torch_randn(batch.seed, shape.video_len())),
            sparse: None,
            windows: None,
            riflex: None,
            conds: vec![conds.clone()],
            seed: batch.seed,
        };
        let mut dump = pipeline::Dump::new();
        let t0 = Instant::now();
        let (latent, _) = gen.sample_h3(&r, |_| true, &mut |_, _, _| {}, args.dump.as_ref().map(|_| &mut dump))?;
        eprintln!("sampled in {:.2}s", t0.elapsed().as_secs_f64());
        let t1 = Instant::now();
        let img = gen.decode_h3(&args.vae_of(&families::H3_IMAGE), &latent, shape, 1, &mut |_, _| {})?;
        eprintln!("decoded in {:.2}s", t1.elapsed().as_secs_f64());
        let (h, w) = (img.h, img.w);
        let pixels = PlanarFrames::new(&img.data, 1, w, h)?;
        let mut rgb = Vec::with_capacity(img.data.len());
        pixels.write_rgb(&mut rgb)?;
        if let Some(d) = &args.dump {
            dump.insert("samples".into(), ("F32".into(), vec![latent.len()], st::f32_bytes(&latent).to_vec()));
            dump.insert("image".into(), ("F32".into(), vec![1, h, w, 3], pixels.dump_bytes()));
            write_safetensors(&jobs.dump(d, batch), &dump)?;
        }
        let out = jobs.output(args.out(), batch.index);
        std::fs::write(&out, pipeline::encode_png(w, h, &rgb)?)?;
        eprintln!("saved {} (seed {}), {:.1}s in all", out.display(), batch.seed, t_all.elapsed().as_secs_f64());
    }
    Ok(())
}

pub(crate) fn run_h3(args: &Args, jobs: &Jobs, load: pipeline::LoadOptions) -> Result<()> {
    use diffusion::h3;
    let t_all = Instant::now();
    let fam = args.family();
    let (dit, te) = (args.model(&args.dit, fam.dit), args.te_of(fam));
    args.check_shift(fam)?;
    if args.h3_image {
        return run_h3_image(args, jobs, load, dit, te);
    }
    let header = st::SafeTensors::open(&dit)?;
    if h3::is_h3_image(|k| header.has(k)) {
        bail!("{} is MiniMax-H3-Image. Use --h3-image or omit --h3", dit.display());
    }
    drop(header);
    let ms = args.model_sampling(fam)?;
    let sparse = args.sparse_attention(ms)?;
    let output = args.video_out()?;
    let frames = args.video_frames()?;
    if args.width % 32 != 0 || args.height % 32 != 0 {
        bail!("MiniMax H3 needs a width and height in multiples of 32");
    }
    let shape = h3::Shape::new(args.width, args.height, frames);
    let reference = args.ref_noise.as_deref().map(st::SafeTensors::open).transpose()?;
    if let Some(st) = &reference {
        shape.check_noise(&st.info("noise0")?.shape, Some(&st.info("noise1")?.shape))?;
    }
    let mut gen = pipeline::Generator::new(&load)?;
    let t0 = Instant::now();
    gen.ensure_h3(&dit)?;
    gen.ensure_h3_te(&te)?;
    eprintln!("MiniMax H3 ready in {:.1}s", t0.elapsed().as_secs_f64());
    gen.set_loras(&args.model_loras())?;
    // HyperFlow H3 Flash was distilled with euler; res_multistep also runs on it
    let default = if h3::hyperflow_config(&dit).is_some() { "euler" } else { fam.sampler };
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
        let mut v = read_video(p, frames)?;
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
    for batch in jobs.iter() {
        let seed = batch.seed;
        let out = jobs.output(output, batch.index);
        let mut noise = match &reference {
            Some(st) => {
                let mut v = st.f32_vec("noise0", false)?;
                v.extend(st.f32_vec("noise1", false)?);
                v
            }
            None => diffusion::sampling::torch_randn_streams(seed, &[shape.video_len(), shape.audio_len()]).concat(),
        };
        if let Some(w) = &args.context_windows {
            w.freenoise(&mut noise, &shape, seed);
        }
        let sampling = args.sampling(default, ms, seed, (args.width / 16, args.height / 16))?;
        let r = pipeline::H3Request {
            positive: vec![pipeline::Cond::plain(Prompt::text(batch.prompt))],
            negative: vec![pipeline::Cond::plain(Prompt::text(&args.negative))],
            shape,
            sampling,
            shifts: (h3::SHIFT_VIDEO, h3::SHIFT_AUDIO),
            noise,
            sparse: sparse.clone(),
            windows: args.context_windows.clone(),
            riflex: args.riflex,
            conds: vec![conds.clone()],
            seed,
        };
        let mut dump = pipeline::Dump::new();
        let t0 = Instant::now();
        let (latent, _) = gen.sample_h3(&r, |_| true, &mut |_, _, _| {}, args.dump.as_ref().map(|_| &mut dump))?;
        eprintln!("sampled in {:.2}s", t0.elapsed().as_secs_f64());
        if let Some(d) = &args.dump {
            dump.insert("samples".into(), ("F32".into(), vec![latent.len()], st::f32_bytes(&latent).to_vec()));
            write_safetensors(&jobs.dump(d, batch), &dump)?;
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
        let pixels = PlanarFrames::new(&clip.data, frames, w, h)?;
        let samples = wave.len() / 2;
        let stereo: Vec<f32> = (0..samples).flat_map(|i| [wave[i], wave[samples + i]]).collect();
        if let Some(d) = &args.dump {
            dump.insert("frames".into(), ("F32".into(), vec![1, frames, h, w, 3], pixels.dump_bytes()));
            dump.insert("wave".into(), ("F32".into(), vec![1, samples, 2], st::f32_bytes(&stereo).to_vec()));
            write_safetensors(&jobs.dump(d, batch), &dump)?;
        }
        drop(dump);
        write_video(&out, (w, h), 24.0, |pipe| pixels.write_rgb(pipe), &stereo, 32000)?;
        eprintln!("saved {} ({frames} frames at 24 fps, seed {seed}), {:.1}s in all", out.display(), t_all.elapsed().as_secs_f64());
    }
    Ok(())
}
