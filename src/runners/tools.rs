use crate::cli::Args;
use crate::cli_io::{read_rgba, write_rgba_png};
use anyhow::{bail, Context, Result};
use diffusion::families;
use std::path::Path;
use std::time::Instant;

/// An RGBA image whose alpha is BiRefNet's foreground mask.
fn cut_out(model: &Path, rgba: &[u8], w: usize, h: usize) -> Result<Vec<u8>> {
    let (rgb, _) = diffusion::pixal3d::split_rgba(rgba);
    let mask = diffusion::birefnet::remove_background(model, &rgb, w, h)?;
    Ok(rgba.chunks_exact(4).zip(&mask).flat_map(|(px, m)| [px[0], px[1], px[2], (m * 255.0).round() as u8]).collect())
}

pub(crate) fn run_remove_background(args: &Args, image: &Path) -> Result<()> {
    diffusion::cuda::init(0)?;
    let model = args.model(&args.birefnet, families::BIREFNET);
    if let Some(r) = &args.birefnet_check {
        return diffusion::birefnet::check(&model, r);
    }
    let (rgba, w, h) = read_rgba(image)?;
    let out = if args.out().extension().is_some_and(|e| e == "png") { args.out().to_owned() } else { args.out().with_extension("png") };
    write_rgba_png(&out, &cut_out(&model, &rgba, w, h)?, w, h)?;
    eprintln!("saved {}", out.display());
    Ok(())
}

pub(crate) fn run_super_res(args: &Args, image: &Path) -> Result<()> {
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
    let path = if args.out().extension().is_some_and(|e| e == "png") { args.out().to_owned() } else { args.out().with_extension("png") };
    write_rgba_png(&path, &rgba, out_size.0, out_size.1)?;
    eprintln!("saved {}", path.display());
    Ok(())
}

pub(crate) fn run_pixal3d(args: &Args, image: &Path) -> Result<()> {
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
    let out = if args.out().extension().is_some_and(|e| e == "glb") { args.out().to_owned() } else { args.out().with_extension("glb") };
    std::fs::write(&out, diffusion::pixal3d::glb(&mesh))?;
    eprintln!("saved {}", out.display());
    Ok(())
}

pub(crate) fn run_triposplat(args: &Args, image: &Path) -> Result<()> {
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
    let out = if args.out().extension().is_some_and(|e| e == "ply") { args.out().to_owned() } else { args.out().with_extension("ply") };
    std::fs::write(&out, diffusion::triposplat::ply(&splat))?;
    eprintln!("saved {}", out.display());
    Ok(())
}
