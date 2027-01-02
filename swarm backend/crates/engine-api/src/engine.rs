//! The [`Engine`] trait: the heavy operations a native backend must provide.

use crate::conditioning::{ClipVisionOutput, Conditioning};
use crate::handles::{AddonHandle, ModelFile, ModelHandle, TextEncoderHandle, VaeHandle};
use crate::latent::Latent;
use crate::custom::{CustomNodeRequest, NodeValue};
use crate::custom_sampling::{CustomSampleOutput, CustomSampleRequest, ScheduleRequest, Sigmas};
use crate::media::{AudioData, ImageBatch, Mask};
use crate::requests::*;

/// Header-only checks. Companion names are conventional paths relative to the
/// models root. A workflow can explicitly supply a different encoder or VAE.
#[derive(Debug)]
pub struct ModelCompatibility {
    pub family: &'static str,
    pub defaults: Vec<&'static str>,
    pub extension: Option<&'static str>,
    pub notes: Vec<&'static str>,
}

pub type EngineResult<T> = Result<T, EngineError>;

#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    /// The user cancelled. The server reports this as `execution_interrupted`.
    #[error("interrupted")]
    Interrupted,
    /// The engine can't do this (yet). Shown to the SwarmUI user as the error message.
    #[error("unsupported: {0}")]
    Unsupported(String),
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error(transparent)]
    Internal(#[from] anyhow::Error),
}

/// A preview image sent to SwarmUI while sampling.
pub enum PreviewImage {
    /// Already-encoded JPEG (the cheapest option; what ComfyUI sends).
    Jpeg(Vec<u8>),
    Png(Vec<u8>),
    /// Raw RGB frame(s); the server encodes them (animated previews use the first frame).
    Rgb(ImageBatch),
}

/// Live feedback channel for long operations. Implemented by the server.
pub trait ProgressSink: Send {
    /// Step progress for the current node (`value` of `max`). SwarmUI shows this as the
    /// per-image progress bar.
    fn progress(&mut self, value: u32, max: u32);
    /// What the current node is about to do, besides the steps [`Self::progress`] counts: one of `load_model`,
    /// `load_text_encoder`, `apply_loras`, `encode_prompt`, `encode_pictures`, `encode_video`, `encode_audio`, `place_model`, `sample` or
    /// `decode_video`. `value` of `max` is how much of the stage is done; 0 of 0 where it isn't counted. For display only.
    fn stage(&mut self, _name: &str, _value: u32, _max: u32) {}
    /// A live preview image for the current node.
    fn preview(&mut self, image: PreviewImage);
    /// True once the user has asked to cancel. Long loops should poll this and return
    /// [`EngineError::Interrupted`].
    fn interrupted(&self) -> bool;
}

/// A no-op sink for callers that don't care about progress.
pub struct NullProgress;

impl ProgressSink for NullProgress {
    fn progress(&mut self, _: u32, _: u32) {}
    fn preview(&mut self, _: PreviewImage) {}
    fn interrupted(&self) -> bool {
        false
    }
}

#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub name: String,
    /// `"cuda"`, `"cpu"`, `"mps"`, ...
    pub kind: String,
    pub index: u32,
    pub vram_total: u64,
    pub vram_free: u64,
}

#[derive(Clone, Debug)]
pub struct EngineInfo {
    pub name: String,
    pub version: String,
    pub devices: Vec<DeviceInfo>,
    pub ram_total: u64,
    pub ram_free: u64,
    /// Attention implementations the engine can switch between (`ModelAttentionBackend`).
    /// Listed in `/object_info`, which is where SwarmUI's "Model Attention Backend" dropdown
    /// comes from. The first entry is the default.
    pub attention_backends: Vec<String>,
}

/// A native generation engine.
///
/// All methods are called from a single dedicated worker thread, one prompt at a
/// time (ComfyUI semantics), so implementations don't need internal locking for
/// per-prompt state. Loader methods may be called repeatedly with the same file;
/// the server caches loader results between prompts, but engines should still keep
/// their own weight cache keyed by path.
pub trait Engine: Send + Sync + 'static {
    fn info(&self) -> EngineInfo;

    /// Never load weights or change the running job. None means this engine cannot check headers.
    fn inspect_model(&self, _file: &ModelFile) -> EngineResult<Option<ModelCompatibility>> {
        Ok(None)
    }

    fn load_checkpoint(&self, req: &LoadCheckpoint) -> EngineResult<(ModelHandle, TextEncoderHandle, VaeHandle)>;
    fn load_diffusion_model(&self, req: &LoadDiffusionModel) -> EngineResult<ModelHandle>;
    fn load_text_encoder(&self, req: &LoadTextEncoder) -> EngineResult<TextEncoderHandle>;
    fn load_vae(&self, req: &LoadVae) -> EngineResult<VaeHandle>;

    /// `ImageOnlyCheckpointLoader` (SVD-style image-to-video checkpoints): the model, its
    /// CLIP-Vision encoder (an [`AddonKind::ClipVision`](crate::AddonKind) handle) and its VAE.
    /// Default: unsupported.
    fn load_image_only_checkpoint(&self, _req: &LoadCheckpoint) -> EngineResult<(ModelHandle, AddonHandle, VaeHandle)> {
        Err(EngineError::Unsupported("image-only checkpoints (ImageOnlyCheckpointLoader)".into()))
    }
    /// Add-on models (GLIGEN, upscalers, CLIP Vision, ControlNet, style models, ...).
    /// Default: a lazy handle holding just the file; load it when it's first used.
    fn load_addon(&self, req: &LoadAddon) -> EngineResult<AddonHandle> {
        Ok(AddonHandle::new(req.kind, req.file.clone(), crate::handles::Opaque::none()))
    }

    fn encode_text(&self, req: &TextEncodeRequest) -> EngineResult<Conditioning>;
    fn empty_latent(&self, req: &EmptyLatentRequest) -> EngineResult<Latent>;
    fn sample(&self, req: &SampleRequest, progress: &mut dyn ProgressSink) -> EngineResult<Latent>;

    fn vae_decode(&self, req: &VaeDecodeRequest, progress: &mut dyn ProgressSink) -> EngineResult<ImageBatch>;
    fn vae_encode(&self, req: &VaeEncodeRequest) -> EngineResult<Latent>;
    fn vae_decode_audio(&self, req: &VaeDecodeAudioRequest) -> EngineResult<AudioData>;

    /// ComfyUI-piFlow's `DWD Decode`: the frames a LakonLab DWD adapter's pixel head decoded at the last step of the
    /// sampling run that returned `latent`, in place of a VAE decode. Default: unsupported.
    fn dwd_decode(&self, _latent: &Latent) -> EngineResult<ImageBatch> {
        Err(EngineError::Unsupported("DWD Decode (LakonLab DWD adapters)".into()))
    }

    /// See [`SegmentRequest`] (`<segment:>`, `<clear:>`). Default: unsupported.
    fn segment(&self, req: &SegmentRequest) -> EngineResult<Mask> {
        Err(EngineError::Unsupported(match req {
            SegmentRequest::ClipSeg { .. } => "CLIPSeg segmentation (SwarmClipSeg)".into(),
            SegmentRequest::Yolo { .. } => "YOLO detection (SwarmYoloDetection)".into(),
        }))
    }

    /// `SwarmRemBg` (Remove Background): the images with the background made transparent,
    /// returned as RGBA. The server derives the node's MASK output as `1 - alpha`. Default: unsupported.
    fn remove_background(&self, _images: &ImageBatch) -> EngineResult<ImageBatch> {
        Err(EngineError::Unsupported("background removal (SwarmRemBg)".into()))
    }

    /// `RemoveBackground`: the foreground mask (1 on the object) of each image, from a background removal model (an
    /// [`AddonKind::BackgroundRemoval`](crate::AddonKind) handle). Default: unsupported.
    fn background_mask(&self, _model: &AddonHandle, _images: &ImageBatch) -> EngineResult<Mask> {
        Err(EngineError::Unsupported("background removal (RemoveBackground)".into()))
    }

    /// `BasicScheduler` / `SDTurboScheduler`: a model-dependent sigma schedule (see
    /// [`ScheduleRequest`]). Default: unsupported.
    fn model_sigmas(&self, req: &ScheduleRequest) -> EngineResult<Sigmas> {
        Err(EngineError::Unsupported(match req {
            ScheduleRequest::Basic { .. } => "model sigma schedules (BasicScheduler)".into(),
            ScheduleRequest::SdTurbo { .. } => "SD-Turbo sigma schedules (SDTurboScheduler)".into(),
        }))
    }

    /// `SamplerCustomAdvanced`: sample along `sigmas` with the guider. Default: unsupported.
    fn sample_custom(&self, _req: &CustomSampleRequest, _progress: &mut dyn ProgressSink) -> EngineResult<CustomSampleOutput> {
        Err(EngineError::Unsupported("custom sampling (SamplerCustomAdvanced)".into()))
    }

    /// See [`ClipVisionEncodeRequest`]. Default: unsupported.
    fn clip_vision_encode(&self, _req: &ClipVisionEncodeRequest) -> EngineResult<ClipVisionOutput> {
        Err(EngineError::Unsupported("CLIP-Vision encoding (CLIPVisionEncode)".into()))
    }

    /// See [`ImageTo3DRequest`]: the mesh as a binary glTF (`.glb`) file. Default: unsupported.
    fn image_to_3d(&self, _req: &ImageTo3DRequest, _progress: &mut dyn ProgressSink) -> EngineResult<Vec<u8>> {
        Err(EngineError::Unsupported("image to 3D (Pixal3DImageTo3D)".into()))
    }

    /// See [`NemotronImageRequest`]: the images, RGB. Default: unsupported.
    fn nemotron_image(&self, _req: &NemotronImageRequest, _progress: &mut dyn ProgressSink) -> EngineResult<ImageBatch> {
        Err(EngineError::Unsupported("Nemotron-Labs-Image (NemotronImageGenerate)".into()))
    }

    /// Loads a Nemotron-Labs-Image file without generating, for SwarmUI's model preload. Default: unsupported.
    fn nemotron_load(&self, _model: &ModelFile) -> EngineResult<()> {
        Err(EngineError::Unsupported("Nemotron-Labs-Image (NemotronImageLoad)".into()))
    }

    /// See [`BeersImageRequest`]: the images, RGB. Default: unsupported.
    fn beers_image(&self, _req: &BeersImageRequest, _progress: &mut dyn ProgressSink) -> EngineResult<ImageBatch> {
        Err(EngineError::Unsupported("Beers-CPT (BeersImageGenerate)".into()))
    }

    /// Loads Beers-CPT without generating, for SwarmUI's model preload. Default: unsupported.
    fn beers_load(&self, _model: &ModelFile) -> EngineResult<()> {
        Err(EngineError::Unsupported("Beers-CPT (BeersImageLoad)".into()))
    }

    /// See [`DreamLite2ImageRequest`]: the images, RGB. Default: unsupported.
    fn dreamlite2_image(&self, _req: &DreamLite2ImageRequest, _progress: &mut dyn ProgressSink) -> EngineResult<ImageBatch> {
        Err(EngineError::Unsupported("DreamLite2 (DreamLite2Generate)".into()))
    }

    /// Loads DreamLite2 without generating, for SwarmUI's model preload. Default: unsupported.
    fn dreamlite2_load(&self, _files: &DreamLite2Files) -> EngineResult<()> {
        Err(EngineError::Unsupported("DreamLite2 (DreamLite2Load)".into()))
    }

    /// See [`WegenImageRequest`]: the images, RGB. Default: unsupported.
    fn wegen2_image(&self, _req: &WegenImageRequest, _progress: &mut dyn ProgressSink) -> EngineResult<ImageBatch> {
        Err(EngineError::Unsupported("WeGen2 (WeGen2ImageGenerate)".into()))
    }

    /// Loads WeGen2 without generating, for SwarmUI's model preload. Default: unsupported.
    fn wegen2_load(&self, _model: &ModelFile) -> EngineResult<()> {
        Err(EngineError::Unsupported("WeGen2 (WeGen2ImageLoad)".into()))
    }

    /// See [`Magi2VideoRequest`]: the frames, RGB, and their sound. Default: unsupported.
    fn magi2_video(&self, _req: &Magi2VideoRequest, _progress: &mut dyn ProgressSink) -> EngineResult<(ImageBatch, AudioData)> {
        Err(EngineError::Unsupported("MAGI-2 (Magi2Generate)".into()))
    }

    /// Loads MAGI-2 without generating, for SwarmUI's model preload. Default: unsupported.
    fn magi2_load(&self, _files: &Magi2Files) -> EngineResult<()> {
        Err(EngineError::Unsupported("MAGI-2 (Magi2Load)".into()))
    }

    /// Whether [`Self::generate_text`] takes this text encoder file. Read from its header, without loading it, while other
    /// work may be running. Default: none.
    fn writes_text(&self, _model: &ModelFile) -> bool {
        false
    }

    /// Whether a text encoder file that writes text can think before it replies. Read as [`Self::writes_text`] is. Default:
    /// none.
    fn thinks(&self, _model: &ModelFile) -> bool {
        false
    }

    /// See [`TextGenerateRequest`]. Default: unsupported.
    fn generate_text(&self, _req: &TextGenerateRequest, _progress: &mut dyn ProgressSink) -> EngineResult<TextReply> {
        Err(EngineError::Unsupported("text generation".into()))
    }

    /// Whether [`Self::tipo`] takes this text encoder file, read as [`Self::writes_text`] is. Default: none.
    fn is_tipo(&self, _model: &ModelFile) -> bool {
        false
    }

    /// See [`TipoRequest`]. Default: unsupported.
    fn tipo(&self, _req: &TipoRequest, _progress: &mut dyn ProgressSink) -> EngineResult<TipoReply> {
        Err(EngineError::Unsupported("TIPO".into()))
    }

    /// See [`ImageToSplatRequest`]: the gaussian splat as a 3DGS `.ply` file. Default: unsupported.
    fn image_to_splat(&self, _req: &ImageToSplatRequest, _progress: &mut dyn ProgressSink) -> EngineResult<Vec<u8>> {
        Err(EngineError::Unsupported("image to gaussian splat (TripoSplatImageToSplat)".into()))
    }

    /// Fixed factor for float RGB upscalers, so the server can check the output size before inference.
    fn rgb_upscale_factor(&self, _model: &AddonHandle) -> Option<u32> {
        None
    }

    /// See [`UpscaleImageRequest`]. Default: unsupported.
    fn upscale_image(&self, _req: &UpscaleImageRequest) -> EngineResult<ImageBatch> {
        Err(EngineError::Unsupported("model upscaling (ImageUpscaleWithModel)".into()))
    }

    /// See [`NvidiaVsrRequest`]: the images after one RTX Video Super Resolution pass. Default: unsupported.
    fn nvidia_vsr(&self, _req: &NvidiaVsrRequest, _progress: &mut dyn ProgressSink) -> EngineResult<ImageBatch> {
        Err(EngineError::Unsupported("NVIDIA RTX Video Super Resolution".into()))
    }

    /// `RelayVSRConditioning`: low-quality pixels per latent pixel of `model`, a RelayVSR keyframe model (16 over its
    /// upscale factor), which sizes the latent. Default: unsupported.
    fn relayvsr_latent_stride(&self, _model: &ModelHandle) -> EngineResult<u32> {
        Err(EngineError::Unsupported("RelayVSR video upscaling (RelayVSRConditioning)".into()))
    }

    /// See [`VsrDecodeRequest`]: the upscaled clip. Default: unsupported.
    fn vsr_decode(&self, _req: &VsrDecodeRequest, _progress: &mut dyn ProgressSink) -> EngineResult<ImageBatch> {
        Err(EngineError::Unsupported("RelayVSR video upscaling (VSRDecode)".into()))
    }

    /// `SteppeLoadUpscaler` and `SteppeLoadTranslator`: whether [`Self::steppe`] runs this file, as the task its node
    /// loads it for. Read from its header; the model loads when it first runs. Default: unsupported.
    fn steppe_check(&self, _model: &ModelFile, _translator: bool) -> EngineResult<()> {
        Err(EngineError::Unsupported("Steppe latent upscaling and translation".into()))
    }

    /// See [`SteppeRequest`]: the new latent. Default: unsupported.
    fn steppe(&self, _req: &SteppeRequest, _progress: &mut dyn ProgressSink) -> EngineResult<Latent> {
        Err(EngineError::Unsupported("Steppe latent upscaling and translation".into()))
    }

    /// `SteppeMeasureHFF`: the fine detail of a batch of pictures, 0 to 1, on the scale of [`SteppeSettings::hff`].
    /// Default: unsupported.
    fn steppe_hff(&self, _images: &ImageBatch) -> EngineResult<f64> {
        Err(EngineError::Unsupported("Steppe Measure HFF".into()))
    }

    /// `SteppeLoadAyVAE`: whether [`Self::ayvae_encode`] and [`Self::ayvae_decode`] run this file. Default: unsupported.
    fn ayvae_check(&self, _vae: &ModelFile) -> EngineResult<()> {
        Err(EngineError::Unsupported("AyVAE".into()))
    }

    /// See [`AyVaeEncodeRequest`]. Default: unsupported.
    fn ayvae_encode(&self, _req: &AyVaeEncodeRequest, _progress: &mut dyn ProgressSink) -> EngineResult<Latent> {
        Err(EngineError::Unsupported("AyVAE".into()))
    }

    /// See [`AyVaeDecodeRequest`]: the pictures, RGBA with `alpha`. Default: unsupported.
    fn ayvae_decode(&self, _req: &AyVaeDecodeRequest, _progress: &mut dyn ProgressSink) -> EngineResult<ImageBatch> {
        Err(EngineError::Unsupported("AyVAE".into()))
    }

    /// The generic hook (see [`crate::custom`]): any node class without a dedicated request,
    /// such as other model families' nodes and third-party node packs. Default: unsupported.
    fn custom_node(&self, req: &CustomNodeRequest, _progress: &mut dyn ProgressSink) -> EngineResult<Vec<NodeValue>> {
        Err(EngineError::Unsupported(format!("node '{}'", req.class_type)))
    }

    /// Whether the server should register `class` and route it to [`Engine::custom_node`]. Asked
    /// once at startup for every node without native support that has a known schema: other model
    /// families' stock nodes (Wan, LTX-V, Hunyuan, SD3, ...) and third-party packs (IP-Adapter,
    /// SAM2, RIFE, GGUF, ...). Registered nodes are listed in `/object_info`, which makes SwarmUI
    /// enable the matching features, so only claim what `custom_node` really handles. Default: none.
    fn supports_custom_node(&self, _class: &str) -> bool {
        false
    }

    /// Why this engine refuses every use of the server's node `class`, or `None` if some use of it works. Asked once at
    /// startup. The node stays registered, so SwarmUI's parameters still get the refusal itself, and `/object_info`
    /// gives the reason as `unsupported`, for node editors to leave it out of their menus. Default: none.
    fn refuses_node(&self, _class: &str) -> Option<String> {
        None
    }

    /// Why this engine refuses `option` of `input` on the server's node `class` whatever else is set, or `None` if some
    /// use of it works. Asked once at startup, for each choice of a list and for a switch's `true` and `false`. The
    /// choice stays in the list, and `/object_info` gives the reason in the input's `unsupported_options`, for node
    /// editors to leave it out. Default: none.
    fn refuses_option(&self, _class: &str, _input: &str, _option: &str) -> Option<String> {
        None
    }

    /// The most latent frames of `latent`, a video latent, that one sampling fits in memory, for
    /// `SeedVR2TemporalChunk`'s `auto` mode. Default: `None`, no limit known (one chunk).
    fn sample_frames_that_fit(&self, _latent: &Latent) -> EngineResult<Option<usize>> {
        Ok(None)
    }

    /// See [`LatentOp`]. Default: unsupported.
    fn latent_op(&self, op: &LatentOp) -> EngineResult<Latent> {
        let name = format!("{op:?}");
        Err(EngineError::Unsupported(format!("latent operation {}", name.split([' ', '{', '(']).next().unwrap_or("?"))))
    }

    /// See [`UnsampleRequest`] (Unsampler Prompt). Default: unsupported.
    fn unsample(&self, _req: &UnsampleRequest, _progress: &mut dyn ProgressSink) -> EngineResult<Latent> {
        Err(EngineError::Unsupported("unsampling (SwarmUnsampler)".into()))
    }

    /// See [`VaeEncodeAudioRequest`] (Video Audio Input). Default: unsupported.
    fn vae_encode_audio(&self, _req: &VaeEncodeAudioRequest) -> EngineResult<Latent> {
        Err(EngineError::Unsupported("audio encoding (VAEEncodeAudio)".into()))
    }

    /// See [`AudioSilenceRequest`] (Audio Silent Prefix / Suffix Duration). Default: unsupported.
    fn audio_silence(&self, _req: &AudioSilenceRequest) -> EngineResult<Latent> {
        Err(EngineError::Unsupported("silent audio prefix/suffix (SwarmAudioSilentMaskPrefixSuffix)".into()))
    }

    /// See [`WarmupRequest`]. Default: nothing to do.
    fn warmup(&self, _req: &WarmupRequest) -> EngineResult<()> {
        Ok(())
    }

    /// No work has arrived for a while. Default: nothing to do.
    fn idle(&self) {}

    /// `POST /free`. SwarmUI calls this from its "Free VRAM" buttons. `unload_models` drops the models;
    /// `free_memory` alone moves weights out of VRAM and keeps the models loaded.
    fn free_memory(&self, _unload_models: bool, _free_memory: bool) {}
}
