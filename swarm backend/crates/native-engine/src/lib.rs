//! [`Engine`] implementation on the diffusion library: text-to-image for int8 ConvRot checkpoints of
//! Krea 2, Anima, MOSS Image, Qwen-Image, Qwen Image 2.1, Z-Image, FLUX.3 and SenseNova U1.6, FLUX.1, Chroma and FLUX.2 klein and dev, fp16 SD 1.x and SDXL checkpoints, and text-to-video with audio for MiniMax H3, with every ComfyUI
//! sampler and scheduler, any CFG and LoRAs, plus the prompt images and reference
//! latents of Krea 2 and of Qwen-Image's and Qwen Image 2.1's edits, and MiniMax H3's reference pictures and keyframes. The image models also sample partially, from
//! a latent and with a noise mask: init images, refiners and inpainting. Each
//! file's architecture is read from its keys, so one backend serves them all.
//!
//! Text encoding is deferred to `sample`, so the negative prompt SwarmUI always sends costs nothing
//! at CFG 1. Everything the pipeline can't do is refused with [`EngineError::Unsupported`], which
//! SwarmUI shows to the user, instead of being ignored and producing a different image.
//!
//! This file dispatches. `detect` tells what a file is, `prompts` and `conds` read the prompts, `settings` the model's
//! patches, and `sampling` has what every family shares. Each family's own code is in `families`, and what runs beside
//! them in `tools`.

mod conds;
mod detect;
mod families;
mod latent;
mod lifecycle;
mod noise;
mod options;
mod pixels;
mod prompts;
mod refused;
mod sampling;
mod settings;
mod tools;

use diffusion::tiled::Tiles;
use std::sync::Mutex;

use diffusion::h3;
use diffusion::lora::{self, Lora};
use diffusion::nvvfx;
pub use diffusion::cuda::{is_out_of_memory, mem_info as gpu_memory, set_max_pinned_ram};
pub use diffusion::pipeline::feedback::observe;
pub use diffusion::calibration::install as install_gpu_profile;
pub use options::{NativeOptions, Sol3Options, SparkOptions, COMFY_HEADROOM_MB};
use diffusion::pipeline::{Cancelled, FluxArch, Generator, QwenTemplate};
use swarm_engine_api::*;

use conds::DeferredCond;
use detect::*;
use families::ming::ming_text_encoder;
use pixels::prompt_images;
use prompts::encode_request;
use sampling::{check_sample, schedule, Plan};
use settings::model_settings;

/// Attention backends, default first. SwarmUI's "pytorch attention" maps to the first entry. `fp4` is Anima's alone.
const ATTENTION: [&str; 3] = ["int8", "flash", "fp4"];

pub struct NativeEngine {
    gen: Mutex<Generator>,
    live_previews: bool,
    threads: usize,
    /// `--sol3` or `--spark`: the sparse attention every MiniMax H3 generation runs, and its name for messages.
    always_sparse: Option<(h3::SparseAttn, &'static str)>,
    /// The last RTX Video Super Resolution effect, kept while its mode and sizes repeat: loading takes most of a second.
    vsr: Mutex<Option<nvvfx::SuperRes>>,
    /// MOSS Image and Anima bf16 files are quantized to int8 as they load (off with the server's `--no-quant`).
    int8_weights: bool,
    default_int8_attention: bool,
    /// `--fp4-yolo`
    fp4_yolo: bool,
}

/// Sampled latents, `[B, 16, H/8, W/8]`, or `[B, 128, H/16, W/16]` for MOSS Image, FLUX.2 and FLUX.3.
struct HostLatent {
    data: Vec<f32>,
    /// MiniMax H3 with a pi-H3 DWD adapter: the frames its pixel head decoded at the last step. Any video decode of
    /// this latent returns them, so SwarmUI's VAE Decode serves DWD runs as it serves the VAE's.
    dwd: Option<ImageBatch>,
}

impl HostLatent {
    fn new(data: Vec<f32>) -> Self {
        HostLatent { data, dwd: None }
    }
}

fn unsupported(what: impl Into<String>) -> EngineError {
    EngineError::Unsupported(what.into())
}

/// The tiled VAE nodes' tiles. The temporal settings are for clips, which only SeedVR2 decodes among the VAEs that take
/// these, and its VAE ignores them as ComfyUI's does.
fn vae_tiles(t: VaeTiling) -> Tiles {
    Tiles { size: t.tile_size as usize, overlap: t.overlap as usize }
}

fn internal(e: anyhow::Error) -> EngineError {
    if e.is::<Cancelled>() {
        return EngineError::Interrupted;
    }
    match e.chain().find_map(|c| c.downcast_ref::<lora::Unsupported>()) {
        Some(u) => unsupported(u.0.clone()),
        None => EngineError::Internal(e),
    }
}

impl Engine for NativeEngine {
    fn info(&self) -> EngineInfo {
        // Runs on server threads, possibly mid-generation: no generator lock here.
        let (vram_free, vram_total) = diffusion::cuda::mem_info().unwrap_or((0, 0));
        EngineInfo {
            name: "native".into(),
            version: env!("CARGO_PKG_VERSION").into(),
            devices: vec![DeviceInfo { name: "cuda:0".into(), kind: "cuda".into(), index: 0, vram_total: vram_total as u64, vram_free: vram_free as u64 }],
            ram_total: 0,
            ram_free: 0,
            attention_backends: ATTENTION.iter().map(|s| s.to_string()).collect(),
        }
    }

    fn inspect_model(&self, file: &ModelFile) -> EngineResult<Option<ModelCompatibility>> {
        detect::inspect(file, |class| self.refuses_node(class)).map(Some)
    }

    fn refuses_node(&self, class: &str) -> Option<String> {
        // with no answer about the GPU, only what no GPU runs is marked
        refused::reason(class, diffusion::cuda::device_cc().unwrap_or(i32::MAX), cfg!(windows)).map(str::to_string)
    }

    fn refuses_option(&self, class: &str, input: &str, option: &str) -> Option<String> {
        refused::option_reason(class, input, option, diffusion::cuda::device_cc().unwrap_or(i32::MAX)).map(str::to_string)
    }

    fn load_checkpoint(&self, req: &LoadCheckpoint) -> EngineResult<(ModelHandle, TextEncoderHandle, VaeHandle)> {
        // SwarmUI picks this loader for anything in its Stable-Diffusion folder, by folder alone.
        let family = check_dit(&req.file)?;
        if family == Family::Sd {
            // an SD checkpoint carries its CLIP and VAE, which load with the model
            let model = self.load_known_model(&req.file, family)?;
            let st = diffusion::st::SafeTensors::open(&req.file.path).map_err(internal)?;
            let encoder_type = if sd_file_is_xl(&req.file)? { SDXL_ENCODER } else { SD1_ENCODER };
            let sources = if diffusion::clip::has_clip_l(&st) { vec![req.file.clone()] } else { Vec::new() };
            let te = TextEncoderHandle { sources, encoder_type: encoder_type.into(), device: "default".into(), engine: Opaque::none(), patches: vec![] };
            let vae = VaeHandle::new(is_sd_vae(&req.file).then(|| req.file.clone()), Opaque::none());
            return Ok((model, te, vae));
        }
        if family == Family::SenseNova {
            // the text tower is in the file, and ComfyUI gives the checkpoint its pixel_space VAE
            let model = self.load_known_model(&req.file, family)?;
            let te = TextEncoderHandle { sources: vec![req.file.clone()], encoder_type: SENSENOVA_ENCODER.into(), device: "default".into(), engine: Opaque::none(), patches: vec![] };
            return Ok((model, te, VaeHandle::new(None, Opaque::none())));
        }
        if let Family::Flux(arch) = family {
            // an all-in-one FLUX.1, Chroma or SD 3 checkpoint carries its text encoders and VAE, and any of them can come from another file
            let model = self.load_known_model(&req.file, family)?;
            let (kind, sources) = match arch {
                FluxArch::Chroma if has_t5(&req.file) => (CHROMA_ENCODER, vec![req.file.clone()]),
                FluxArch::Sd3 if sd3_encoders(std::slice::from_ref(&req.file)).is_ok() => (SD3_ENCODER, vec![req.file.clone()]),
                _ if arch.clip_l() => flux1_encoders(std::slice::from_ref(&req.file)).map_or(("", vec![]), |both| (FLUX1_ENCODER, both.into())),
                _ => ("", vec![]),
            };
            let te = TextEncoderHandle {
                encoder_type: kind.into(),
                sources,
                device: "default".into(),
                engine: Opaque::none(),
                patches: vec![],
            };
            return Ok((model, te, VaeHandle::new(is_flux1_vae(&req.file).then(|| req.file.clone()), Opaque::none())));
        }
        // The other families' files hold only the diffusion model; SwarmUI adds its own CLIPLoader and VAELoader.
        Ok((
            self.load_known_model(&req.file, family)?,
            TextEncoderHandle { sources: vec![], encoder_type: String::new(), device: "default".into(), engine: Opaque::none(), patches: vec![] },
            VaeHandle::new(None, Opaque::none()),
        ))
    }

    fn load_diffusion_model(&self, req: &LoadDiffusionModel) -> EngineResult<ModelHandle> {
        // int8 files run as stored. An fp8 weight dtype (SwarmUI's automatic choice for MOSS Image) asks for 8-bit
        // weights: a bf16 file gets them as int8, quantized as it loads, but under --no-quant it would stay bf16
        if req.weight_dtype != WeightDtype::Default && !self.int8_weights && has_float_blocks(&req.file, check_dit(&req.file)?)? {
            return Err(unsupported(format!("{}: weight dtype {:?} on a bf16 file, which this server keeps in bf16 (--no-quant): choose default, or restart the server without --no-quant to load it as int8", req.file.name, req.weight_dtype)));
        }
        self.load_model(&req.file)
    }

    fn load_text_encoder(&self, req: &LoadTextEncoder) -> EngineResult<TextEncoderHandle> {
        let _report = diffusion::cuda::profile::report("load_text_encoder");
        if req.encoder_type == FLUX1_ENCODER {
            let both = flux1_encoders(&req.files).ok_or_else(|| unsupported("these text encoders (FLUX.1 needs T5-XXL and CLIP-L)"))?;
            self.gen().ensure_flux_te(&both[0].path, Some(&both[1].path)).map_err(internal)?;
            return Ok(TextEncoderHandle { sources: both.into(), encoder_type: FLUX1_ENCODER.into(), device: req.device.clone(), engine: Opaque::none(), patches: vec![] });
        }
        if req.encoder_type == SD3_ENCODER {
            let files = sd3_encoders(&req.files)?;
            self.gen().ensure_sd3_te(files.each_ref().map(Option::as_deref)).map_err(internal)?;
            return Ok(TextEncoderHandle { sources: req.files.clone(), encoder_type: SD3_ENCODER.into(), device: req.device.clone(), engine: Opaque::none(), patches: vec![] });
        }
        let [file] = req.files.as_slice() else {
            return Err(unsupported("several text encoder files on a model other than FLUX.1 and SD 3"));
        };
        let encoder_type = match req.encoder_type.as_str() {
            KREA_ENCODER => {
                self.gen().ensure_te(&file.path).map_err(internal)?;
                KREA_ENCODER
            }
            // Qwen-Image's own, Qwen Image 2.1's and Ming-Image's encoders go by the same type
            QWEN_IMAGE_ENCODER if is_qwen25vl(file) => {
                check_qwen25vl(file)?;
                self.gen().ensure_qwen_image_te(&file.path).map_err(internal)?;
                QWEN_IMAGE_ENCODER
            }
            "qwen_image" if is_qwen3vl_8b(file) => {
                check_qwen3vl_8b(file)?;
                self.gen().ensure_te(&file.path).map_err(internal)?;
                QWEN21_ENCODER
            }
            // mapped when it encodes, since which of its versions does depends on the diffusion model
            "qwen_image" if is_ming_te(file) => MING_ENCODER,
            "qwen_image" => return Err(unsupported(format!("{} as the text encoder of a Qwen Image model, which should be Qwen2.5-VL 7B for Qwen-Image, Qwen3-VL 8B for Qwen Image 2.1, or Ming-Image's", file.name))),
            IDEOGRAM_ENCODER if is_qwen3vl_8b(file) => {
                check_qwen3vl_8b(file)?;
                self.gen().ensure_te(&file.path).map_err(internal)?;
                IDEOGRAM_ENCODER
            }
            IDEOGRAM_ENCODER => return Err(unsupported("this Ideogram text encoder (this backend runs the full Qwen3-VL 8B, as Qwen Image 2.1's or Ideogram 4.6's int8 ConvRot file)")),
            "stable_diffusion" if is_qwen3_600m(file) => {
                self.gen().ensure_qwen3(&file.path).map_err(internal)?;
                ANIMA_ENCODER
            }
            MOSS_ENCODER => {
                self.gen().ensure_qwen35(&file.path).map_err(internal)?;
                MOSS_ENCODER
            }
            MINIMAX_ENCODER => {
                self.gen().ensure_h3_te(&file.path).map_err(internal)?;
                MINIMAX_ENCODER
            }
            LTX_ENCODER => {
                // mapped as it encodes: it doesn't fit beside the model
                let st = diffusion::st::SafeTensors::open(&file.path).map_err(internal)?;
                if !diffusion::ltxte::is_ltx_te(&st) {
                    return Err(unsupported(format!("{} as LTX 2.5's text encoder, which should be Gemma 4 12B with LTX 2.5's projection", file.name)));
                }
                LTX_ENCODER
            }
            CHROMA_ENCODER if has_t5(file) => {
                self.gen().ensure_flux_te(&file.path, None).map_err(internal)?;
                CHROMA_ENCODER
            }
            CHROMA_ENCODER => return Err(unsupported(format!("{} as Chroma's text encoder, which should be T5-XXL", file.name))),
            FLUX2_ENCODER | FLUX3_ENCODER | ZIMAGE_ENCODER => {
                let (name, arch) = match req.encoder_type.as_str() {
                    FLUX2_ENCODER => (FLUX2_ENCODER, flux2_encoder(file)),
                    FLUX3_ENCODER => (FLUX3_ENCODER, FluxArch::Flux3),
                    _ => (ZIMAGE_ENCODER, FluxArch::ZImage),
                };
                check_qwen3(file, arch)?;
                self.gen().ensure_te(&file.path).map_err(internal)?;
                name
            }
            t => return Err(unsupported(format!("text encoder type {t} (this backend only runs Krea 2, Anima, MOSS Image, Qwen-Image, Qwen Image 2.1, Ming-Image, Ideogram 4.6, Z-Image, SD 3, FLUX, LTX 2.5 and MiniMax H3)"))),
        };
        Ok(TextEncoderHandle { sources: req.files.clone(), encoder_type: encoder_type.into(), device: req.device.clone(), engine: Opaque::none(), patches: vec![] })
    }

    fn load_vae(&self, req: &LoadVae) -> EngineResult<VaeHandle> {
        if is_ayvae(&req.file) {
            return Err(unsupported("AyVAE as an ordinary VAE (it loads with Load AyVAE, and AyVAE Encode and AyVAE Decode use it)"));
        }
        if is_relayvsr_vae(&req.file) {
            self.gen().ensure_relayvsr_vae(&req.file.path).map_err(internal)?;
            return Ok(VaeHandle::new(Some(req.file.clone()), Opaque::none()));
        }
        if is_seedvr2_vae(&req.file) {
            self.gen().ensure_seedvr_vae(&req.file.path).map_err(internal)?;
            return Ok(VaeHandle::new(Some(req.file.clone()), Opaque::none()));
        }
        if is_h3_vae(&req.file) || is_ltx_vae(&req.file) {
            return Ok(VaeHandle::new(Some(req.file.clone()), Opaque::none()));
        }
        let mut gen = self.gen();
        if is_qwen21_vae(&req.file) {
            gen.ensure_vae21(&req.file.path)
        } else if is_ming_vae(&req.file) {
            gen.ensure_ming_vae(&req.file.path)
        } else if is_sd_vae(&req.file) {
            gen.ensure_sd_vae(&req.file.path)
        } else if is_flux1_vae(&req.file) {
            gen.ensure_flux_vae(&req.file.path)
        } else if is_flux2_vae(&req.file) {
            gen.ensure_flux2_vae(&req.file.path)
        } else {
            gen.ensure_vae(&req.file.path)
        }
        .map_err(internal)?;
        Ok(VaeHandle::new(Some(req.file.clone()), Opaque::none()))
    }

    fn encode_text(&self, req: &TextEncodeRequest) -> EngineResult<Conditioning> {
        let (file, clip_l) = match req.text_encoder.sources.as_slice() {
            [file] => (file, None),
            [t5, clip] if req.text_encoder.encoder_type == FLUX1_ENCODER => (t5, Some(clip.path.clone())),
            [first, ..] if req.text_encoder.encoder_type == SD3_ENCODER => (first, None),
            _ => return Err(unsupported("this text encoder (Krea 2 and FLUX.3 need one Qwen3-VL 4B file, Z-Image and FLUX.2 klein one Qwen3 file, FLUX.2 dev one Mistral Small 3 file, FLUX.1 T5-XXL and CLIP-L, SD 3 any of CLIP-L, CLIP-G and T5-XXL, Chroma T5-XXL, Anima one Qwen3 file, MOSS Image one Qwen3.5 file, Qwen-Image one Qwen2.5-VL 7B file, Qwen Image 2.1 one Qwen3-VL 8B file, Ming-Image one Ling file, MiniMax H3 one Qwen3-VL 32B file, SD 1.x and SDXL their checkpoint's CLIP)")),
        };
        let family = match req.text_encoder.encoder_type.as_str() {
            ANIMA_ENCODER => Family::Anima,
            MOSS_ENCODER => Family::Moss,
            MINIMAX_ENCODER => Family::H3,
            LTX_ENCODER => Family::Ltx,
            QWEN21_ENCODER => Family::Qwen21,
            QWEN_IMAGE_ENCODER => Family::QwenImage,
            MING_ENCODER => Family::Ming,
            IDEOGRAM_ENCODER => Family::Ideogram,
            KREA_ENCODER => Family::Krea2,
            SD1_ENCODER | SDXL_ENCODER => Family::Sd,
            SENSENOVA_ENCODER => Family::SenseNova,
            FLUX1_ENCODER => Family::Flux(FluxArch::Flux1),
            CHROMA_ENCODER => Family::Flux(FluxArch::Chroma),
            FLUX2_ENCODER => Family::Flux(flux2_encoder(file)),
            FLUX3_ENCODER => Family::Flux(FluxArch::Flux3),
            SD3_ENCODER => Family::Flux(FluxArch::Sd3),
            ZIMAGE_ENCODER => Family::Flux(FluxArch::ZImage),
            t => return Err(unsupported(format!("text encoder type {t}"))),
        };
        let images = match &req.mode {
            TextEncodeMode::Swarm(s) if family.encoder_images() => s.images.as_ref().map(prompt_images).unwrap_or_default(),
            TextEncodeMode::QwenImageEdit { images, .. } => images.iter().flat_map(|(_, b)| prompt_images(b)).collect(),
            _ => Vec::new(),
        };
        let loras = req.text_encoder.patches.iter().filter_map(|p| match p {
            TextEncoderPatch::Lora { file, strength } => Some(Lora { path: file.path.clone(), strength: *strength }),
            _ => None,
        }).collect();
        let minimax = match &req.mode {
            TextEncodeMode::Swarm(s) => s.minimax_refs.clone(),
            TextEncodeMode::MiniMax { refs, .. } => Some(refs.clone()),
            TextEncodeMode::Plain { .. } | TextEncodeMode::Sdxl { .. } | TextEncodeMode::QwenImageEdit { .. } => None,
        };
        let clip_layer = req.text_encoder.patches.iter().rev().find_map(|p| match p {
            TextEncoderPatch::StopAtLayer { layer } => Some(*layer),
            _ => None,
        });
        let sdxl_size = match &req.mode {
            TextEncodeMode::Sdxl { size, .. } => Some(*size),
            TextEncodeMode::Swarm(s) => Some(SdxlSize { width: s.width, height: s.height, crop_w: 0, crop_h: 0, target_width: s.target_width, target_height: s.target_height }),
            _ => None,
        };
        let leaves = matches!(req.mode, TextEncodeMode::Swarm(_));
        let guidance = match &req.mode {
            TextEncodeMode::Swarm(s) => s.guidance,
            _ => None,
        };
        let (template, numbers) = match &req.mode {
            TextEncodeMode::QwenImageEdit { images, plus, .. } => (if *plus { QwenTemplate::EditPlus } else { QwenTemplate::Plain }, images.iter().map(|(n, _)| *n).collect()),
            // SwarmTextEncodeAdvanced numbers its pictures from 1, and uses the template only with them
            _ => (if images.is_empty() { QwenTemplate::Plain } else { QwenTemplate::EditPlus }, (1..=images.len()).collect()),
        };
        let sd3 = if family.is_sd3() { sd3_encoders(&req.text_encoder.sources)? } else { Default::default() };
        let cond = DeferredCond { text_encoder: file.path.clone(), clip_l, sd3, encoder: family, prompt: encode_request(req, family), images, template, numbers, loras, minimax, clip_layer, sdxl_size, leaves };
        Ok(Conditioning::single(Opaque::new(cond), CondMeta { guidance, ..CondMeta::default() }))
    }

    fn empty_latent(&self, req: &EmptyLatentRequest) -> EngineResult<Latent> {
        if let EmptyLatentKind::MiniMaxH3AudioVideo { width, height, length } = req.kind {
            let (frames, t, audio_t) = requests::minimax_h3::try_temporal_shape(length)?;
            let (h, w) = (height as usize / 16, width as usize / 16);
            let tensor = |format, shape| LatentTensor { format, shape, data: Opaque::none() };
            let samples = LatentSamples::AudioVideo {
                video: tensor(LatentFormat::MiniMaxH3Video, vec![1, 24, t as usize, h, w]),
                audio: tensor(LatentFormat::MiniMaxH3Audio, vec![1, 32, 2, audio_t as usize]),
            };
            let pixel = PixelInfo { frames, fps: Some(24.0), audio_seconds: Some(audio_t as f64 / 40.0), ..PixelInfo::image(width, height, 1) };
            return Ok(Latent { samples, pixel, noise_mask: None, audio_noise_mask: None, batch_index: None, empty: false });
        }
        if let EmptyLatentKind::MiniMaxH3Image { width, height } = req.kind {
            return Ok(Latent::single(
                LatentTensor { format: LatentFormat::MiniMaxH3Video, shape: vec![req.batch_size as usize, 24, 1, height as usize / 16, width as usize / 16], data: Opaque::none() },
                PixelInfo::image(width, height, req.batch_size),
            ));
        }
        if let EmptyLatentKind::LtxvVideo { width, height, length } = req.kind {
            let t = length.saturating_sub(1) / 8 + 1;
            return Ok(Latent::single(
                LatentTensor { format: LatentFormat::LtxvVideo, shape: vec![req.batch_size as usize, diffusion::ltx::VIDEO_C, t as usize, height as usize / 32, width as usize / 32], data: Opaque::none() },
                PixelInfo { frames: (t - 1) * 8 + 1, ..PixelInfo::image(width, height, req.batch_size) },
            ));
        }
        if let EmptyLatentKind::LtxvAudio { frames, fps } = req.kind {
            let t = diffusion::ltx::audio_latents(frames as usize, fps);
            return Ok(Latent::single(
                LatentTensor { format: LatentFormat::LtxvAudio, shape: vec![req.batch_size as usize, diffusion::ltx::AUDIO_C, t, diffusion::ltx::AUDIO_F], data: Opaque::none() },
                PixelInfo { frames, fps: Some(fps), audio_seconds: Some(frames as f64 / fps), ..PixelInfo::image(0, 0, req.batch_size) },
            ));
        }
        if let EmptyLatentKind::Flux2 { width, height } = req.kind {
            let (b, h, w) = (req.batch_size as usize, height as usize / 16, width as usize / 16);
            return Ok(Latent::single(
                LatentTensor { format: LatentFormat::Flux2, shape: vec![b, diffusion::moss::CH, h, w], data: Opaque::none() },
                PixelInfo::image(width, height, req.batch_size),
            ));
        }
        if let EmptyLatentKind::Pixel { width, height } = req.kind {
            return Ok(Latent::single(
                LatentTensor { format: LatentFormat::Pixel, shape: vec![req.batch_size as usize, 3, height as usize, width as usize], data: Opaque::none() },
                PixelInfo::image(width, height, req.batch_size),
            ));
        }
        // RelayVSRConditioning's zeros: one latent frame per keyframe, sampled as they are
        if let EmptyLatentKind::RelayVsr { keyframes, latent_height, latent_width, width, height, frames } = req.kind {
            let shape = vec![1, diffusion::relayvsr::CH, keyframes as usize, latent_height as usize, latent_width as usize];
            return Ok(Latent::single(
                LatentTensor { format: LatentFormat::RelayVsr, shape, data: Opaque::none() },
                PixelInfo { frames, ..PixelInfo::image(width, height, 1) },
            ));
        }
        // Qwen Image 2.1's placeholder, which `sample` widens to its 64 channels
        if let EmptyLatentKind::Image4Ch { width, height } = req.kind {
            let (b, h, w) = (req.batch_size as usize, height as usize / 8, width as usize / 8);
            return Ok(Latent::single(
                LatentTensor { format: LatentFormat::Image4Ch, shape: vec![b, 4, h, w], data: Opaque::none() },
                PixelInfo::image(width, height, req.batch_size),
            ));
        }
        let EmptyLatentKind::Image16Ch { width, height } = req.kind else {
            return Err(unsupported(format!("latent {:?}", req.kind)));
        };
        let (b, h, w) = (req.batch_size as usize, height as usize / 8, width as usize / 8);
        Ok(Latent::single(
            LatentTensor { format: LatentFormat::Image16Ch, shape: vec![b, 16, h, w], data: Opaque::none() },
            PixelInfo::image(width, height, req.batch_size),
        ))
    }

    fn sample(&self, req: &SampleRequest, progress: &mut dyn ProgressSink) -> EngineResult<Latent> {
        let _report = diffusion::cuda::profile::report("sample");
        let file = req.model.source.as_ref().ok_or_else(|| unsupported("a model without a source file"))?;
        let family = check_dit(file)?;
        check_sample(req)?;
        let mut settings = model_settings(&req.model, family)?;
        if let (Family::H3, Some((sparse, name))) = (family, &self.always_sparse) {
            if settings.sparse.is_some() {
                return Err(unsupported(format!(
                    "a sparse attention node while this backend runs {name} on every MiniMax H3 generation; turn off Use Sparse Attention"
                )));
            }
            settings.sparse = Some(sparse.clone());
        }
        if !settings.attention_chosen && settings.sparse.is_none() && family != Family::Ming {
            settings.int8_attention = self.default_int8_attention;
        }
        if req.scheduler == "hyperflow" && h3::hyperflow_config(&file.path).is_none() {
            return Err(unsupported("the hyperflow scheduler on a model other than HyperFlow H3 Flash"));
        }
        if family == Family::H3 {
            return self.sample_h3(req, &settings, progress);
        }
        if req.scheduler == "ltx25" && family != Family::Ltx {
            return Err(unsupported("the ltx25 scheduler on a model other than LTX 2.5"));
        }
        if family == Family::Ltx {
            return self.sample_ltx(req, &settings, progress);
        }
        if family == Family::H3Image {
            return self.sample_h3_image(req, &settings, progress);
        }
        if family == Family::SeedVr2 {
            return self.sample_seedvr(req, &settings, progress);
        }
        if family == Family::RelayVsr {
            return self.sample_relayvsr(req, &settings, progress);
        }
        // SwarmUI sends Qwen Image 2.1 a half-size 4-channel placeholder, as ComfyUI widens it
        let widened = if family == Family::Qwen21 { req.latent.conform_empty(LatentFormat::QwenImage21, family.latent().0, family.latent().1 as u32) } else { None };
        let latent = widened.as_ref().unwrap_or(&req.latent);
        // zeros are an empty latent of any 16-channel model; values at another model's scale aren't
        let own = match family {
            Family::Ming => Some(LatentFormat::MingImage),
            f if f.flux1_latent() => Some(LatentFormat::Flux1),
            _ => None,
        };
        let renamed = match (&latent.samples, own) {
            (LatentSamples::Single(t), Some(format)) if t.format == LatentFormat::Image16Ch && t.data.is_none() => {
                Some(latent.with_samples(LatentSamples::Single(LatentTensor { format, ..t.clone() })))
            }
            _ => None,
        };
        let latent = renamed.as_ref().unwrap_or(latent);
        let LatentSamples::Single(tensor) = &latent.samples else {
            return Err(unsupported("audio/video latents"));
        };
        if (tensor.format == LatentFormat::MingImage) != (family == Family::Ming) {
            return Err(unsupported(if family == Family::Ming { "another model's latent on Ming-Image" } else { "a Ming-Image latent on another model" }));
        }
        if (tensor.format == LatentFormat::Flux1) != family.flux1_latent() {
            return Err(unsupported(if family.flux1_latent() { "another model's latent on FLUX.1, Chroma or Z-Image" } else { "a FLUX.1, Chroma or Z-Image latent on another model" }));
        }
        let &[batch, channels, lh, lw] = tensor.shape.as_slice() else {
            return Err(unsupported(format!("latent shape {:?}", tensor.shape)));
        };
        if channels != family.latent().0 {
            return Err(unsupported(format!("latent shape {:?} for this model", tensor.shape)));
        }
        let finish = |data| {
            Ok(latent.with_samples(LatentSamples::Single(LatentTensor {
                format: tensor.format.clone(),
                shape: tensor.shape.clone(),
                data: Opaque::new(HostLatent::new(data)),
            })))
        };
        let shape = (batch, lh, lw);
        // SwarmKSampler's ideogram4 is Ideogram 4.6's own schedule on a 4.6 model, the only Ideogram this backend runs
        let renamed;
        let req = if family == Family::Ideogram && req.scheduler == "ideogram4" {
            renamed = SampleRequest { scheduler: "ideogram46".into(), ..req.clone() };
            &renamed
        } else {
            req
        };
        let Some(sigmas) = schedule(req, &settings, (lh, lw))? else {
            // no step left: ComfyUI returns the latent it was given
            let plan = Plan::new(Vec::new(), latent, tensor, &settings)?;
            return finish(plan.latent.unwrap_or_else(|| vec![0.0; batch * channels * lh * lw]));
        };
        let plan = Plan::new(sigmas, latent, tensor, &settings)?;
        finish(match family {
            Family::Krea2 => self.sample_krea(req, shape, &settings, &plan, progress)?,
            Family::Anima => self.sample_anima(req, shape, &settings, &plan, progress)?,
            Family::Moss => self.sample_moss(req, shape, &settings, &plan, progress)?,
            Family::Qwen21 => self.sample_qwen21(req, shape, &settings, &plan, progress)?,
            Family::QwenImage => self.sample_qwen_image(req, shape, &settings, &plan, progress)?,
            Family::Ming => self.sample_ming(req, shape, &settings, &plan, progress)?,
            Family::Ideogram => self.sample_ideogram(req, shape, &settings, &plan, progress)?,
            Family::Flux(arch) => self.sample_flux(req, arch, shape, &settings, &plan, progress)?,
            Family::Sd => self.sample_sd(req, shape, &settings, &plan, progress)?,
            Family::SenseNova => self.sample_sensenova(req, shape, &settings, &plan, progress)?,
            Family::H3 | Family::H3Image | Family::Ltx | Family::SeedVr2 | Family::RelayVsr => unreachable!("H3, LTX 2.5, SeedVR2 and RelayVSR sample above"),
        })
    }

    fn vae_decode(&self, req: &VaeDecodeRequest, progress: &mut dyn ProgressSink) -> EngineResult<ImageBatch> {
        let _report = diffusion::cuda::profile::report("vae_decode");
        // a pi-H3 DWD run's frames come from its adapter's pixel head, which decoded them at the last step: they take
        // the VAE's place, and tiling has nothing left to split
        let (LatentSamples::AudioVideo { video: t, .. } | LatentSamples::Single(t)) = &req.latent.samples;
        if let Some(frames) = t.data.downcast_ref::<HostLatent>().filter(|_| t.format == LatentFormat::MiniMaxH3Video).and_then(|d| d.dwd.as_ref()) {
            return Ok(frames.clone());
        }
        if t.format == LatentFormat::LtxvVideo {
            return self.decode_ltx(req, t, progress);
        }
        match &req.latent.samples {
            LatentSamples::AudioVideo { video, .. } => return self.decode_h3(req, video, progress),
            LatentSamples::Single(t) if t.format == LatentFormat::MiniMaxH3Video => return self.decode_h3(req, t, progress),
            _ => {}
        }
        if req.vae.source.as_ref().is_some_and(is_relayvsr_vae) {
            return Err(unsupported("VAE Decode with RelayVSR's Flash decoder (it decodes with VSR Decode, which reads the low-quality video too)"));
        }
        if matches!(&req.latent.samples, LatentSamples::Single(t) if t.format == LatentFormat::RelayVsr) {
            return Err(unsupported("VAE Decode of a RelayVSR latent (it decodes with VSR Decode and the RelayVSR Flash decoder)"));
        }
        if matches!(&req.latent.samples, LatentSamples::Single(t) if t.format == LatentFormat::AyVae) {
            return Err(unsupported("VAE Decode of an AyVAE latent (it decodes with AyVAE Decode)"));
        }
        let tiles = req.tiling.map(vae_tiles);
        let seedvr_vae = req.vae.source.as_ref().is_some_and(is_seedvr2_vae);
        if let LatentSamples::Single(t) = &req.latent.samples {
            if seedvr_vae != (t.format == LatentFormat::SeedVr2) {
                return Err(unsupported(if seedvr_vae { "SeedVR2's VAE on another model's latent" } else { "a SeedVR2 latent through another VAE" }));
            }
            if seedvr_vae {
                return self.decode_seedvr(&req.vae, t, tiles, progress);
            }
        }
        if !req.vae.patches.is_empty() {
            return Err(unsupported("Seamless Tileable"));
        }
        let LatentSamples::Single(t) = &req.latent.samples else {
            return Err(unsupported("audio/video latents"));
        };
        let &[batch, channels, lh, lw] = t.shape.as_slice() else {
            return Err(unsupported(format!("latent shape {:?}", t.shape)));
        };
        let latent = t.data.downcast_ref::<HostLatent>().ok_or_else(|| unsupported("decoding a latent this engine didn't sample"))?;
        if (t.format == LatentFormat::Pixel) != req.vae.source.is_none() {
            return Err(unsupported(if req.vae.source.is_none() {
                "the pixel-space VAE on another model's latent"
            } else {
                "a SenseNova pixel latent through a VAE (it decodes with its checkpoint's own pixel_space VAE)"
            }));
        }
        if t.format == LatentFormat::Pixel {
            // ComfyUI's pixel_space VAE: (x + 1) / 2, clamped
            let mut rgb = Vec::with_capacity(batch * lh * lw * 3);
            for image in latent.data.chunks_exact(channels * lh * lw) {
                rgb.extend_from_slice(&diffusion::sensenova::to_rgb8(image, lw, lh));
            }
            progress.progress(batch as u32, batch as u32);
            return Ok(ImageBatch::from_u8(batch as u32, lh as u32, lw as u32, 3, rgb));
        }
        let file = req.vae.source.as_ref().ok_or_else(|| unsupported("the pixel-space VAE"))?;
        let ming = is_ming_vae(file);
        if ming != (t.format == LatentFormat::MingImage) {
            return Err(unsupported(if ming { "Ming-Image's VAE on another model's latent" } else { "a Ming-Image latent through another VAE" }));
        }
        if ming {
            return self.decode_ming(file, batch, (lh, lw), &latent.data, tiles, progress);
        }
        if is_qwen21_vae(file) {
            return self.decode_qwen21(file, batch, channels, (lh, lw), &latent.data, tiles, progress);
        }
        if is_sd_vae(file) {
            return self.decode_sd(file, batch, channels, (lh, lw), &latent.data, tiles, progress);
        }
        let flux1 = is_flux1_vae(file);
        if flux1 != (t.format == LatentFormat::Flux1) {
            return Err(unsupported(if flux1 { "FLUX.1's VAE on another model's latent" } else { "a FLUX.1, Chroma or Z-Image latent through another VAE" }));
        }
        let flux2 = is_flux2_vae(file);
        if flux2 != (channels == diffusion::moss::CH) {
            return Err(unsupported(format!("this VAE on a {channels}-channel latent")));
        }
        let scale = if flux2 { 16 } else { 8 };
        let (width, height) = (lw * scale, lh * scale);

        let mut gen = self.gen();
        if flux2 { gen.ensure_flux2_vae(&file.path) } else if flux1 { gen.ensure_flux_vae(&file.path) } else { gen.ensure_vae(&file.path) }.map_err(internal)?;
        let mut rgb = Vec::with_capacity(batch * height * width * 3);
        for (i, image) in latent.data.chunks_exact(channels * lh * lw).enumerate() {
            if progress.interrupted() {
                return Err(EngineError::Interrupted);
            }
            let pixels = if flux2 { gen.decode_moss(image, width, height, tiles) } else if flux1 { gen.decode_flux(image, width, height, tiles) } else { gen.decode_latent(image, width, height, tiles) };
            rgb.extend_from_slice(&pixels.map_err(internal)?);
            progress.progress(i as u32 + 1, batch as u32);
        }
        Ok(ImageBatch::from_u8(batch as u32, height as u32, width as u32, 3, rgb))
    }

    fn vae_encode(&self, req: &VaeEncodeRequest) -> EngineResult<Latent> {
        let tiles = req.tiling.map(vae_tiles);
        let file = req.vae.source.as_ref().ok_or_else(|| unsupported("the pixel-space VAE"))?;
        if is_relayvsr_vae(file) {
            return Err(unsupported("VAE Encode with RelayVSR's Flash decoder, which only decodes"));
        }
        if is_seedvr2_vae(file) {
            return self.encode_seedvr(file, &req.pixels, tiles);
        }
        if is_ltx_vae(file) {
            // whole frames at a time need no tiles
            return self.encode_ltx(file, &req.pixels);
        }
        if is_qwen21_vae(file) {
            return self.encode_qwen21(file, &req.pixels, tiles);
        }
        if is_ming_vae(file) {
            return self.encode_ming(file, &req.pixels, tiles);
        }
        if is_flux2_vae(file) {
            return self.encode_flux2(file, &req.pixels, tiles);
        }
        if is_sd_vae(file) {
            return self.encode_sd(file, &req.pixels, tiles);
        }
        if is_flux1_vae(file) {
            return self.encode_flux1(file, &req.pixels, tiles);
        }
        if is_h3_vae(file) {
            if tiles.is_some() {
                return Err(unsupported("VAE Encode in tiles on MiniMax H3"));
            }
            return self.encode_h3(file, &req.pixels);
        }
        let mut gen = self.gen();
        gen.ensure_vae(&file.path).map_err(internal)?;
        let frames = prompt_images(&req.pixels);
        let (mut data, mut size) = (Vec::new(), (0, 0));
        for f in &frames {
            let r = gen.encode_image(&f.rgb, f.width, f.height, tiles).map_err(internal)?;
            data.extend_from_slice(&r.latent);
            size = (r.height, r.width);
        }
        let (lh, lw) = size;
        let tensor = LatentTensor { format: LatentFormat::Image16Ch, shape: vec![frames.len(), 16, lh, lw], data: Opaque::new(HostLatent::new(data)) };
        Ok(Latent::single(tensor, PixelInfo::image(lw as u32 * 8, lh as u32 * 8, frames.len() as u32)))
    }

    fn latent_op(&self, op: &LatentOp) -> EngineResult<Latent> {
        latent::latent_op(op)
    }

    fn relayvsr_latent_stride(&self, model: &ModelHandle) -> EngineResult<u32> {
        self.relayvsr_stride(model)
    }

    fn vsr_decode(&self, req: &VsrDecodeRequest, progress: &mut dyn ProgressSink) -> EngineResult<ImageBatch> {
        self.decode_relayvsr(req, progress)
    }

    fn steppe_check(&self, model: &ModelFile, translator: bool) -> EngineResult<()> {
        self.check_steppe(model, translator).map(|_| ())
    }

    fn steppe(&self, req: &SteppeRequest, progress: &mut dyn ProgressSink) -> EngineResult<Latent> {
        self.run_steppe(req, progress)
    }

    fn steppe_hff(&self, images: &ImageBatch) -> EngineResult<f64> {
        families::steppe::measure_hff(images)
    }

    fn ayvae_check(&self, vae: &ModelFile) -> EngineResult<()> {
        families::steppe::check_ayvae(vae)
    }

    fn ayvae_encode(&self, req: &AyVaeEncodeRequest, progress: &mut dyn ProgressSink) -> EngineResult<Latent> {
        self.encode_ayvae(req, progress)
    }

    fn ayvae_decode(&self, req: &AyVaeDecodeRequest, progress: &mut dyn ProgressSink) -> EngineResult<ImageBatch> {
        self.decode_ayvae(req, progress)
    }

    fn sample_frames_that_fit(&self, latent: &Latent) -> EngineResult<Option<usize>> {
        self.seedvr_frames_that_fit(latent)
    }

    fn dwd_decode(&self, latent: &Latent) -> EngineResult<ImageBatch> {
        self.decode_h3_dwd(latent)
    }

    fn vae_decode_audio(&self, req: &VaeDecodeAudioRequest) -> EngineResult<AudioData> {
        let _report = diffusion::cuda::profile::report("vae_decode_audio");
        match &req.latent.samples {
            LatentSamples::AudioVideo { audio: t, .. } | LatentSamples::Single(t) if t.format == LatentFormat::LtxvAudio => self.decode_ltx_audio(req, t),
            _ => self.decode_h3_audio(req),
        }
    }

    fn warmup(&self, req: &WarmupRequest) -> EngineResult<()> {
        if let Some(f) = &req.model.source {
            self.load_model(f)?;
        }
        let mut gen = self.gen();
        if req.text_encoder.encoder_type == SD3_ENCODER {
            let files = sd3_encoders(&req.text_encoder.sources)?;
            gen.ensure_sd3_te(files.each_ref().map(Option::as_deref)).map_err(internal)?;
        } else if let [t5, clip] = req.text_encoder.sources.as_slice() {
            gen.ensure_flux_te(&t5.path, Some(&clip.path)).map_err(internal)?;
        } else if let [f] = req.text_encoder.sources.as_slice() {
            match req.text_encoder.encoder_type.as_str() {
                ANIMA_ENCODER => gen.ensure_qwen3(&f.path),
                MOSS_ENCODER => gen.ensure_qwen35(&f.path),
                QWEN_IMAGE_ENCODER => gen.ensure_qwen_image_te(&f.path),
                MING_ENCODER => {
                    let te = match &req.model.source {
                        Some(dit) => ming_text_encoder(&dit.name, &f.path)?,
                        None => f.path.clone(),
                    };
                    gen.ensure_ming_te(&te)
                }
                MINIMAX_ENCODER => gen.ensure_h3_te(&f.path),
                LTX_ENCODER => Ok(()),
                CHROMA_ENCODER => gen.ensure_flux_te(&f.path, None),
                SD1_ENCODER | SDXL_ENCODER => gen.ensure_sd(&f.path),
                SENSENOVA_ENCODER => gen.ensure_sensenova_te(&f.path),
                // the 8B of Qwen Image 2.1 as ensure_te takes it too
                _ => gen.ensure_te(&f.path),
            }
            .map_err(internal)?;
        }
        if let Some(f) = req.vae.source.as_ref().filter(|f| !is_h3_vae(f) && !is_ltx_vae(f)) {
            if is_relayvsr_vae(f) {
                gen.ensure_relayvsr_vae(&f.path)
            } else if is_seedvr2_vae(f) {
                gen.ensure_seedvr_vae(&f.path)
            } else if is_qwen21_vae(f) {
                gen.ensure_vae21(&f.path)
            } else if is_ming_vae(f) {
                gen.ensure_ming_vae(&f.path)
            } else if is_sd_vae(f) {
                gen.ensure_sd_vae(&f.path)
            } else if is_flux1_vae(f) {
                gen.ensure_flux_vae(&f.path)
            } else if is_flux2_vae(f) {
                gen.ensure_flux2_vae(&f.path)
            } else {
                gen.ensure_vae(&f.path)
            }
            .map_err(internal)?;
        }
        Ok(())
    }

    fn nvidia_vsr(&self, req: &NvidiaVsrRequest, progress: &mut dyn ProgressSink) -> EngineResult<ImageBatch> {
        self.upscale_nvidia(req, progress)
    }

    fn load_addon(&self, req: &LoadAddon) -> EngineResult<AddonHandle> {
        let weights = if req.kind == AddonKind::UpscaleModel && !nvvfx::is_model(&req.file.path) {
            let model = diffusion::esrgan::Checkpoint::open(&req.file.path).map_err(|e| unsupported(format!(
                "{}: expected an ESRGAN RRDBNet safetensors file such as RealESRGAN_x4plus.safetensors ({e:#})", req.file.name)))?;
            Opaque::new(model)
        } else {
            Opaque::none()
        };
        Ok(AddonHandle::new(req.kind, req.file.clone(), weights))
    }

    fn rgb_upscale_factor(&self, model: &AddonHandle) -> Option<u32> {
        model.engine.downcast_ref::<diffusion::esrgan::Checkpoint>().map(|c| c.scale() as u32)
    }

    fn upscale_image(&self, req: &UpscaleImageRequest) -> EngineResult<ImageBatch> {
        self.upscale_with_model(req)
    }

    fn idle(&self) {
        self.drop_vsr();
        if let Err(e) = self.gen().idle() {
            tracing::warn!("native: releasing VRAM failed: {e:#}");
        }
    }

    fn background_mask(&self, model: &AddonHandle, images: &ImageBatch) -> EngineResult<Mask> {
        self.remove_background(model, images)
    }

    fn nemotron_image(&self, req: &NemotronImageRequest, progress: &mut dyn ProgressSink) -> EngineResult<ImageBatch> {
        self.generate_nemotron(req, progress)
    }

    fn writes_text(&self, model: &ModelFile) -> bool {
        writes_text(model)
    }

    fn thinks(&self, model: &ModelFile) -> bool {
        thinks(model)
    }

    fn generate_text(&self, req: &TextGenerateRequest, progress: &mut dyn ProgressSink) -> EngineResult<TextReply> {
        let _report = diffusion::cuda::profile::report("generate_text");
        self.run_text(req, progress)
    }

    fn is_tipo(&self, model: &ModelFile) -> bool {
        is_tipo(model)
    }

    fn tipo(&self, req: &TipoRequest, progress: &mut dyn ProgressSink) -> EngineResult<TipoReply> {
        let _report = diffusion::cuda::profile::report("tipo");
        self.run_tipo(req, progress)
    }

    fn nemotron_load(&self, model: &ModelFile) -> EngineResult<()> {
        self.load_nemotron(model)
    }

    fn beers_image(&self, req: &BeersImageRequest, progress: &mut dyn ProgressSink) -> EngineResult<ImageBatch> {
        self.generate_beers(req, progress)
    }

    fn beers_load(&self, model: &ModelFile) -> EngineResult<()> {
        self.load_beers(model)
    }

    fn dreamlite2_image(&self, req: &DreamLite2ImageRequest, progress: &mut dyn ProgressSink) -> EngineResult<ImageBatch> {
        self.generate_dreamlite2(req, progress)
    }

    fn dreamlite2_load(&self, files: &DreamLite2Files) -> EngineResult<()> {
        self.load_dreamlite2(files)
    }

    fn wegen2_image(&self, req: &WegenImageRequest, progress: &mut dyn ProgressSink) -> EngineResult<ImageBatch> {
        self.generate_wegen2(req, progress)
    }

    fn wegen2_load(&self, model: &ModelFile) -> EngineResult<()> {
        self.load_wegen2(model)
    }

    fn magi2_video(&self, req: &Magi2VideoRequest, progress: &mut dyn ProgressSink) -> EngineResult<(ImageBatch, AudioData)> {
        self.generate_magi2(req, progress)
    }

    fn magi2_load(&self, files: &Magi2Files) -> EngineResult<()> {
        self.load_magi2(files)
    }

    fn image_to_3d(&self, req: &ImageTo3DRequest, progress: &mut dyn ProgressSink) -> EngineResult<Vec<u8>> {
        self.run_pixal3d(req, progress)
    }

    fn image_to_splat(&self, req: &ImageToSplatRequest, progress: &mut dyn ProgressSink) -> EngineResult<Vec<u8>> {
        self.run_triposplat(req, progress)
    }

    fn free_memory(&self, unload_models: bool, free_memory: bool) {
        if unload_models || free_memory {
            self.drop_vsr();
        }
        let mut gen = self.gen();
        let r = if unload_models {
            clear_header_cache();
            gen.unload()
        } else if free_memory {
            // weights leave VRAM for RAM; the models stay loaded
            gen.release_vram()
        } else {
            Ok(())
        };
        if let Err(e) = r {
            tracing::warn!("native: freeing memory failed: {e:#}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_limits_are_refused_before_cuda_initialization() {
        let options = NativeOptions { reserve_vram_mb: usize::MAX, ..Default::default() };
        let e = NativeEngine::new(&options).err().unwrap();
        assert!(e.to_string().contains("--reserve-vram"), "{e}");
    }

    /// Needs a CUDA GPU, but no checkpoint.
    #[test]
    fn a_panic_unloads_and_unpoisons_the_generator() {
        let engine = NativeEngine::new(&NativeOptions::default()).unwrap();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _gen = engine.gen();
            panic!("a job failed while it held the generator");
        }));
        assert!(r.is_err() && engine.gen.is_poisoned());
        drop(engine.gen());
        assert!(!engine.gen.is_poisoned());
    }
}
