//! The `diffusion` CLI: every model family the library runs, from the command line. docs/USAGE.md lists the flags.

mod cli;
mod cli_io;
mod detect;
mod runners;

use clap::CommandFactory;
use crate::cli::{Args, Jobs, Batch};
use anyhow::{bail, Context, Result};
use diffusion::{pipeline, st, families};
use diffusion::samplers::ModelSampling;

fn apply_loras(gen: &mut pipeline::Generator, args: &Args) -> Result<()> {
    gen.set_loras(&args.model_loras())?;
    gen.set_text_encoder_loras(&args.encoder_loras())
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

    /// Sampling uses the first seed of the group for the sampler noise.
    fn batch_sampling(&self, default: &str, ms: ModelSampling, batch: Batch<'_>, latent: (usize, usize)) -> Result<pipeline::Sampling> {
        let mut s = self.sampling(default, ms, batch.seed, latent)?;
        (s.batch_size, s.images) = (batch.len, batch.len);
        Ok(s)
    }

    /// Initial noise for the batch, each its seed's, or the reference dump's.
    fn noise(&self, batch: Batch<'_>, n: usize) -> Result<Vec<f32>> {
        match &self.ref_noise {
            Some(p) if batch.len == 1 => st::SafeTensors::open(p)?.f32_vec("noise", false),
            Some(_) => bail!("--ref-noise takes --batch 1"),
            None => Ok((0..batch.len).flat_map(|i| diffusion::sampling::torch_randn(batch.seed_at(i), n)).collect()),
        }
    }
}

fn main() -> Result<()> {
    let mut args = detect::resolve(Args::command().get_matches())?;
    if let Some(path) = &args.benchmark_gpu {
        return diffusion::calibration::benchmark(path);
    }
    if let Some(path) = &args.gpu_profile {
        let choices = diffusion::calibration::install(path)?;
        if args.auto_fp16_shortcuts {
            args.fp16_shortcuts = choices.fp16_shortcuts.context("--auto-fp16-shortcuts requires sm_75")?;
            args.no_fp16_shortcuts = !args.fp16_shortcuts;
        }
        if args.auto_attention {
            eprintln!("GPU profile selected --attention {}", choices.attention);
            args.attention = Some(choices.attention.into());
        }
    }
    let _report = diffusion::cuda::profile::report("cli");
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
        return args.standalone(|| runners::run_triposplat(&args, image));
    }
    if let Some(image) = &args.pixal3d {
        return args.standalone(|| runners::run_pixal3d(&args, image));
    }
    if let Some(image) = &args.remove_background {
        return args.standalone(|| runners::run_remove_background(&args, image));
    }
    if let Some(image) = &args.super_res {
        return runners::run_super_res(&args, image);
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
    args.check_lora_files()?;
    let jobs = Jobs::new(&args)?;
    let load = pipeline::LoadOptions {
        dit: args.model(&args.dit, families::KREA2.dit),
        te: args.te_of(&families::KREA2),
        vae: args.vae_of(&families::KREA2),
        max_width: args.width,
        max_height: args.height,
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
        h3_compact: args.h3_compact(),
        comfy_memory: (!args.legacy_offload).then(|| args.reserve_vram.unwrap_or(diffusion::comfy_memory::DEFAULT_HEADROOM_MB)),
    };
    if args.h3 || args.h3_image {
        return runners::run_h3(&args, &jobs, load);
    }
    if args.generate_text {
        return runners::run_generate_text(&args, &jobs, load);
    }
    if args.tipo {
        return runners::run_tipo(&args, &jobs, load);
    }
    if args.nemotron {
        return runners::run_nemotron(&args, &jobs, load);
    }
    if args.beers {
        return runners::run_beers(&args, &jobs, load);
    }
    if args.dreamlite2 {
        return runners::run_dreamlite2(&args, &jobs, load);
    }
    if args.wegen2 {
        return runners::run_wegen2(&args, &jobs, load);
    }
    if args.magi2 {
        return runners::run_magi2(&args, &jobs, load);
    }
    if args.ltx {
        return runners::run_ltx(&args, &jobs, load);
    }
    if args.anima {
        return runners::run_anima(&args, &jobs, load);
    }
    if args.moss {
        return runners::run_moss(&args, &jobs, load);
    }
    if args.qwen21 {
        return runners::run_qwen21(&args, &jobs, load);
    }
    if args.qwen_image {
        return runners::run_qwen_image(&args, &jobs, load);
    }
    if args.ming {
        return runners::run_ming(&args, &jobs, load);
    }
    if args.flux_family() {
        return runners::run_flux(&args, &jobs, load);
    }
    if args.ideogram {
        return runners::run_ideogram(&args, &jobs, load);
    }
    if args.sd || args.sdxl {
        return runners::run_sd(&args, &jobs, load);
    }
    runners::run_krea(&args, &jobs, load)
}
