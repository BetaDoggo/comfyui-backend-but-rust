use crate::cli::{Args, Jobs};
use crate::cli::dump::write_safetensors;
use crate::cli_io::read_png;
use crate::apply_loras;
use anyhow::{bail, Context, Result};
use diffusion::{pipeline, st, families};
use diffusion::pipeline::Prompt;
use std::time::Instant;

pub(crate) fn run_krea(args: &Args, jobs: &Jobs, load: pipeline::LoadOptions) -> Result<()> {
    let t_start = Instant::now();
    let mut gen = pipeline::Generator::load_krea(&load)?;
    apply_loras(&mut gen, args)?;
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
    for batch in jobs.iter() {
        let mut positive = pipeline::KreaEntry::new(Prompt::text(batch.prompt), images.clone());
        (positive.references, positive.timestep_zero) = (references.clone(), timestep_zero);
        let req = pipeline::KreaRequest {
            positive: vec![positive],
            negative: vec![pipeline::KreaEntry::new(Prompt::text(&args.negative), images.clone())],
            seed: batch.seed,
            width: args.width,
            height: args.height,
            sampling: args.batch_sampling(families::KREA2.sampler, args.model_sampling(&families::KREA2)?, batch, (args.width / 8, args.height / 8))?,
            noise: Some(args.noise(batch, n)?),
            attn_token_weights: None,
            style: style.clone(),
        };
        let mut dump = pipeline::Dump::new();
        if let Some(r) = references.first().filter(|_| args.dump.is_some()) {
            dump.insert("ref0".into(), ("F32".into(), vec![16, r.height, r.width], st::f32_bytes(&r.latent).to_vec()));
        }
        let (rgb, _) = gen.generate_krea(&req, |_| true, args.dump.as_ref().map(|_| &mut dump))?;
        for (j, rgb) in rgb.chunks_exact(args.width * args.height * 3).enumerate() {
            let img_i = batch.index + j;
            let path = jobs.output(args.out(), img_i);
            std::fs::write(&path, pipeline::encode_png(args.width, args.height, rgb)?)
                .with_context(|| format!("writing {}", path.display()))?;
            eprintln!("[{img_i}] saved {} (seed {})", path.display(), batch.seed_at(j));
        }
        if let Some(d) = args.dump.as_ref().map(|d| jobs.dump(d, batch)) {
            write_safetensors(&d, &dump)?;
            eprintln!("dump written to {}", d.display());
        }
    }
    eprintln!("total {:.1}s", t_start.elapsed().as_secs_f64());
    Ok(())
}
