//! Generator construction, panic recovery and checkpoint loading.
use std::path::PathBuf;
use diffusion::pipeline::{FluxArch, LoadOptions};
use super::*;

impl NativeEngine {
    pub fn new(o: &NativeOptions) -> anyhow::Result<Self> {
        o.check()?;
        let load = LoadOptions {
            dit: PathBuf::new(),
            te: PathBuf::new(),
            vae: PathBuf::new(),
            max_width: 1024,
            max_height: 1024,
            reserve_vram_mb: o.reserve_vram_mb,
            resident_blocks: None,
            slots: 2,
            threads: o.threads,
            attn_variant: 0,
            int8_attn: o.default_int8_attention,
            int8_weights: o.int8_weights,
            override_attention: o.override_attention,
            lossy: o.lossy,
            fp16_shortcuts: o.fp16_shortcuts,
            prune_refs: o.prune_refs,
            ref_kv_refresh: o.ref_kv_refresh,
            h3_compact: o.h3_compact,
            comfy_memory: o.comfy_memory,
        };
        let mut gen = Generator::new(&load)?;
        gen.set_anima_fp4_weights(o.fp4_yolo);
        Ok(Self {
            gen: Mutex::new(gen),
            live_previews: o.live_previews,
            threads: o.threads,
            always_sparse: o.sol3.map(|s| (s.sparse(), "Sol³ (--sol3)")).or(o.spark.map(|s| (s.sparse(), "Spark (--spark)"))),
            vsr: Mutex::new(None),
            int8_weights: o.int8_weights,
            default_int8_attention: o.default_int8_attention,
            fp4_yolo: o.fp4_yolo,
        })
    }

    /// SwarmUI always asks for previews, so the server's option decides.
    pub(super) fn preview_mode(&self, req: &SampleRequest) -> PreviewMode {
        if self.live_previews { req.previews } else { PreviewMode::None }
    }

    pub(super) fn gen(&self) -> std::sync::MutexGuard<'_, Generator> {
        self.gen.lock().unwrap_or_else(|e| {
            // A job panicked while it held the generator, possibly halfway through updating a cache (modulation,
            // cross-attention k and v, baked LoRAs). Trust none of it: unload every model, and the next job loads
            // them fresh.
            let mut gen = e.into_inner();
            if let Err(e) = gen.unload() {
                tracing::warn!("native: unloading after a panic failed: {e:#}");
            }
            self.gen.clear_poison();
            gen
        })
    }

    pub(super) fn load_model(&self, file: &ModelFile) -> EngineResult<ModelHandle> {
        self.load_known_model(file, check_dit(file)?)
    }

    pub(super) fn load_known_model(&self, file: &ModelFile, detected: Family) -> EngineResult<ModelHandle> {
        let _report = diffusion::cuda::profile::report("load_model");
        // int8 weights are used as stored; `load_diffusion_model` refuses an fp8 cast of bf16 ones.
        let (family, name) = match detected {
            Family::Krea2 => (self.gen().ensure_krea(&file.path), "krea-2"),
            Family::Anima => (self.gen().ensure_anima(&file.path), "anima"),
            Family::Moss => (self.gen().ensure_moss(&file.path), "moss-image"),
            Family::H3 => (self.gen().ensure_h3(&file.path), "minimax-h3"),
            Family::Ltx => (self.gen().ensure_ltx(&file.path), "ltx-video-2.5"),
            Family::H3Image => (self.gen().ensure_h3(&file.path), "minimax-h3-image"),
            Family::Qwen21 => (self.gen().ensure_qwen21(&file.path), "qwen-image-2.1"),
            Family::QwenImage => (self.gen().ensure_qwen_image(&file.path), "qwen-image"),
            Family::Ming => (self.gen().ensure_ming(&file.path), "ming-image"),
            Family::Ideogram => (self.gen().ensure_ideogram(&file.path), "ideogram-4.6"),
            Family::Flux(arch) => (self.gen().ensure_flux(&file.path).map(|_| ()), match arch {
                FluxArch::ZImage => "z-image",
                FluxArch::Flux1 => "flux-1",
                FluxArch::Schnell => "flux-1-schnell",
                FluxArch::Chroma => "chroma",
                FluxArch::Klein | FluxArch::Flux2Dev => "flux-2",
                FluxArch::Flux3 => "flux-3",
                FluxArch::Sd3 => "stable-diffusion-3",
            }),
            Family::SenseNova => (self.gen().ensure_sensenova(&file.path), "sensenova-u1.5"),
            Family::SeedVr2 => (self.gen().ensure_seedvr(&file.path), "seedvr2"),
            Family::RelayVsr => (self.gen().ensure_relayvsr(&file.path), "relayvsr"),
            Family::Sd if sd_file_is_xl(file)? => (self.gen().ensure_sd(&file.path), "stable-diffusion-xl-v1-base"),
            Family::Sd => (self.gen().ensure_sd(&file.path), "stable-diffusion-v1"),
        };
        family.map_err(internal)?;
        Ok(ModelHandle::new(Some(file.clone()), Some(name.into()), Opaque::none()))
    }
}
