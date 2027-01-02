//! One typed request per heavy engine operation. Every field here is something
//! SwarmUI can actually send for Krea 2, Anima, or MiniMax H3; see
//! `docs/INPUT_MAPPING.md` for which SwarmUI parameter feeds which field.

use crate::conditioning::{ClipVisionOutput, Conditioning};
use crate::handles::{AddonHandle, AddonKind, ModelFile, ModelHandle, TextEncoderHandle, VaeHandle, WeightDtype};
use crate::latent::Latent;
use crate::media::{AudioData, ImageBatch, Mask};
use crate::patches::{LoraHook, TextEncoderPatch};
use crate::prompt::ParsedPrompt;

// ---------------------------------------------------------------- loading ---

/// `CheckpointLoaderSimple`: one file containing model + text encoder + VAE.
#[derive(Clone, Debug)]
pub struct LoadCheckpoint {
    pub file: ModelFile,
}

/// `UNETLoader`: diffusion-model-only file (how all three target models are distributed).
#[derive(Clone, Debug)]
pub struct LoadDiffusionModel {
    pub file: ModelFile,
    pub weight_dtype: WeightDtype,
}

/// `CLIPLoader` (one file), `DualCLIPLoader` (two) or `TripleCLIPLoader` (three, of type `sd3`).
#[derive(Clone, Debug)]
pub struct LoadTextEncoder {
    pub files: Vec<ModelFile>,
    /// Krea 2: `"krea2"` (Qwen3-VL 4B). Anima: `"stable_diffusion"` (Qwen3 0.6B).
    /// MiniMax H3: `"minimax"` (Qwen3-VL 32B MiniMax finetune). MOSS Image: `"moss_image"`
    /// (Qwen3.5 9B). Qwen Image 2.1: `"qwen_image"` (Qwen3-VL 8B; the same type string as
    /// Qwen Image 1, told apart by the file).
    pub encoder_type: String,
    /// `"default"` or `"cpu"`.
    pub device: String,
}

/// `VAELoader`. Also used for MiniMax H3's audio VAE (SwarmUI loads it through the plain loader).
#[derive(Clone, Debug)]
pub struct LoadVae {
    pub file: ModelFile,
}

/// `SwarmJustLoadTheModelPlease`: SwarmUI's "load model" button and model preloading
/// (it sends a workflow with `steps = 0` ending in this node). Engines should load
/// everything to the device and return.
#[derive(Clone, Debug)]
pub struct WarmupRequest {
    pub model: ModelHandle,
    pub text_encoder: TextEncoderHandle,
    pub vae: VaeHandle,
}

/// Arithmetic and reshaping on engine-owned latents. The server can't touch latent data, so every
/// latent-to-latent node that isn't sampling or VAE work arrives here as one typed operation.
#[derive(Clone, Debug)]
pub enum LatentOp {
    /// `LatentAdd`: `a + b` (`b` resized to `a`'s spatial size if needed). Init Image Reset To Norm.
    Add { a: Latent, b: Latent },
    /// `LatentMultiply`: `latent * factor`. Init Image Reset To Norm.
    Multiply { latent: Latent, factor: f64 },
    /// `SwarmLatentBlendMasked`: `a * (1 - mask * factor) + b * (mask * factor)`, with `b` and the
    /// mask resized (bicubic) to `a`. Init Image Reset To Norm with a mask.
    BlendMasked { a: Latent, b: Latent, mask: Mask, factor: f64 },
    /// `RepeatLatentBatch`: repeat the batch `amount` times (Batch Size with an init image).
    RepeatBatch { latent: Latent, amount: u32 },
    /// `LatentFromBatch`: `length` latents starting at `index`.
    FromBatch { latent: Latent, index: u32, length: u32 },
    /// `LatentBatch`: concatenate two batches (`b` resized to `a`).
    Batch { a: Latent, b: Latent },
    /// `LatentUpscaleBy`: resize by `scale` with `method` (`nearest-exact`, `bilinear`, `area`,
    /// `bicubic`, `bislerp`). Refiner Upscale Method = `latent-*`.
    UpscaleBy { latent: Latent, method: String, scale: f64 },
    /// `TrimVideoLatent`: drop the first `trim_amount` latent frames.
    TrimVideo { latent: Latent, trim_amount: u32 },
    /// `SwarmReferenceOnly`: `reference` resized (bilinear) to `latent`'s spatial size, then
    /// concatenated *before* `latent` along the batch. The server sets the noise mask.
    PrependReference { reference: Latent, latent: Latent },
    /// `ReplaceVideoLatentFrames` (Kandinsky 5 image-to-video): `destination` with latent frames
    /// `index..index + source frames` replaced by `source`'s. The server resolves negative indices
    /// and skips the op (returning `destination`) when the source doesn't fit, as ComfyUI does. As in
    /// ComfyUI, the result keeps `source`'s other latent fields (noise mask etc.).
    ReplaceFrames { destination: Latent, source: Latent, index: u32 },
    /// `NormalizeVideoLatentStart` (Kandinsky 5 image-to-video): adaptive mean/std normalization
    /// of the first `start_frame_count` latent frames against the next
    /// `min(reference_frame_count, frames - 1)`. No-op for single-frame latents.
    NormalizeStart { latent: Latent, start_frame_count: u32, reference_frame_count: u32 },
    /// `SeedVR2TemporalChunk`: latent frames `start..end` of a video latent `[B, C, T, H, W]`, kept 5D.
    SliceFrames { latent: Latent, start: u32, end: u32 },
    /// `SeedVR2TemporalMerge`: video latent chunks in order, each starting `overlap` frames before the previous one
    /// ends (only the last may be shorter), the overlaps crossfaded with a Hann window over their middle third.
    MergeChunks { chunks: Vec<Latent>, overlap: u32 },
}

/// Segmentation models that turn an image into a mask (SwarmUI's `<segment:...>` and `<clear:...>`).
#[derive(Clone, Debug)]
pub enum SegmentRequest {
    /// `SwarmClipSeg` (`<segment:text>`, `<clear:text>`): CLIPSeg mask of what matches `text`,
    /// one mask per image. `threshold` is applied by the model as in SwarmUI's node.
    ClipSeg { images: ImageBatch, text: String, threshold: f64 },
    /// `SwarmYoloDetection` (`<segment:yolo-model,...>`): box mask of the `index`-th detection
    /// (0 = all) of `model` (an Ultralytics YOLOv8 file), optionally limited to comma-separated
    /// class names, ordered by `sort_order`, above `threshold` confidence.
    Yolo { image: ImageBatch, model: ModelFile, index: u32, class_filter: String, sort_order: String, threshold: f64 },
}

/// `ImageUpscaleWithModel` (Refiner Upscale Method = `model-*`, SeedVR pre-upscale).
#[derive(Clone, Debug)]
pub struct UpscaleImageRequest {
    pub model: AddonHandle,
    pub image: ImageBatch,
}

/// NVIDIA's RTX Video Super Resolution model (the VFX SDK's `VideoSuperRes`), listed among the upscale models. It runs
/// on NVIDIA's VFX runtime, which sits in the same folder.
pub const NVIDIA_VSR_MODEL: &str = "nvngx_vsr.dll";

/// How hard one RTX Video Super Resolution pass works: faster to slower and finer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NvidiaVsrLevel {
    Low,
    Medium,
    High,
    Ultra,
}

impl NvidiaVsrLevel {
    /// `LOW`, `MEDIUM`, `HIGH` or `ULTRA`, as the ComfyUI node's combos name them.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "LOW" => Self::Low,
            "MEDIUM" => Self::Medium,
            "HIGH" => Self::High,
            "ULTRA" => Self::Ultra,
            _ => return None,
        })
    }
}

/// What one RTX Video Super Resolution pass does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NvidiaVsrMode {
    /// Upscale to the request's size, at least the input's on each side.
    Upscale(NvidiaVsrLevel),
    /// Sharpen at the input's size.
    Deblur(NvidiaVsrLevel),
}

/// One pass of NVIDIA's RTX Video Super Resolution over every image (`RTXVideoSuperResolution`, which may run a
/// deblur pass before its upscale, and `ImageUpscaleWithModel` on [`NVIDIA_VSR_MODEL`]). Images are RGB; the result is
/// `width` x `height`. Frames are independent: the effect keeps no state between them.
#[derive(Clone, Debug)]
pub struct NvidiaVsrRequest {
    /// The [`NVIDIA_VSR_MODEL`] file.
    pub model: ModelFile,
    pub images: ImageBatch,
    pub width: u32,
    pub height: u32,
    pub mode: NvidiaVsrMode,
}

/// `SwarmUnsampler` (Unsampler Prompt): sample *backwards* from the init image towards noise,
/// over the reversed sigma schedule (`sigmas.flip(0) + 1e-4`), stopping `start_at_step` steps
/// short, so a forward pass with an edited prompt reproduces the image closely. Zero noise,
/// seed 0, respects the latent's noise mask.
#[derive(Clone, Debug)]
pub struct UnsampleRequest {
    pub model: ModelHandle,
    pub positive: Conditioning,
    pub negative: Conditioning,
    pub latent: Latent,
    pub steps: u32,
    pub start_at_step: u32,
    pub sampler: String,
    pub scheduler: String,
    pub previews: PreviewMode,
}

/// `GLIGENLoader`, `UpscaleModelLoader`, `CLIPVisionLoader`, `ControlNetLoader`, `StyleModelLoader`,
/// `LatentUpscaleModelLoader`, `ModelPatchLoader`.
#[derive(Clone, Debug)]
pub struct LoadAddon {
    pub kind: AddonKind,
    pub file: ModelFile,
}

// --------------------------------------------------------------- encoding ---

#[derive(Clone, Debug)]
pub struct TextEncodeRequest {
    pub text_encoder: TextEncoderHandle,
    pub mode: TextEncodeMode,
}

#[derive(Clone, Debug)]
pub enum TextEncodeMode {
    /// Vanilla `CLIPTextEncode`. SwarmUI uses this for Anima when the prompt has no Swarm
    /// tags and no parentheses. The text may still contain `(word:1.2)` emphasis.
    Plain { text: String },
    /// `SwarmTextEncodeAdvanced`. Krea 2 always uses this; Anima/H3 use it when the prompt
    /// has tags or parentheses, and H3 always uses it when references are attached.
    Swarm(SwarmTextEncode),
    /// `MiniMaxH3ImageConditioning`: a plain prompt with pictures shown before it (MiniMax-H3-Image edits).
    MiniMax { text: String, refs: MiniMaxReferences },
    /// `CLIPTextEncodeSDXL`: SwarmUI's encoder for SDXL base models when the prompt needs no Swarm tags. `text_g` goes
    /// to CLIP-G and `text_l` to CLIP-L (SwarmUI sends the same prompt to both); the sizes are SDXL's size
    /// conditioning.
    Sdxl { text_g: String, text_l: String, size: SdxlSize },
    /// `TextEncodeQwenImageEdit` (one picture, numbered 1), or with `plus` `TextEncodeQwenImageEditPlus`: a plain prompt
    /// after its pictures, already at the text encoder's size, each with the number of its input.
    QwenImageEdit { text: String, images: Vec<(usize, ImageBatch)>, plus: bool },
}

/// SDXL's size conditioning, as `CLIPTextEncodeSDXL` and `SwarmTextEncodeAdvanced` set it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SdxlSize {
    pub width: u32,
    pub height: u32,
    pub crop_w: u32,
    pub crop_h: u32,
    pub target_width: u32,
    pub target_height: u32,
}

#[derive(Clone, Debug)]
pub struct SwarmTextEncode {
    pub prompt: ParsedPrompt,
    /// Total sampling steps, for resolving `<fromto>` / `<alternate>`.
    pub steps: u32,
    /// "Intended" size (SDXL-style size conditioning). Krea 2 sends the real resolution.
    pub width: u32,
    pub height: u32,
    pub target_width: u32,
    pub target_height: u32,
    /// Embedded guidance (Flux-style). `None` when SwarmUI sends `-1`.
    pub guidance: Option<f64>,
    /// Chat template to wrap the prompt with. Krea 2 and MOSS Image => `Some("krea2")`.
    /// Qwen Image 2.1 => `None` (encoder default).
    pub llama_template: Option<String>,
    /// Vision inputs for VL text encoders: SwarmUI "Prompt Images", batched with `ImageBatch`.
    /// Krea 2 / MOSS Image: up to 10. Qwen Image 2.1: up to 16 (also sent as reference latents).
    pub images: Option<ImageBatch>,
    /// MiniMax H3 `<Picture i>` / `<Video k>` / `<Audio j>` references.
    pub minimax_refs: Option<MiniMaxReferences>,
    /// LoRAs referenced by `<lora:...//hook=N//>` tags in the prompt (index N).
    pub lora_hooks: Option<Vec<LoraHook>>,
    /// An encoded image for LLaVA-style text encoders (Hunyuan Video image-to-video's
    /// `<image:...>` prompt; ComfyUI passes its `mm_projected` as `image_embeds`).
    pub clip_vision: Option<ClipVisionOutput>,
}

/// `CLIPVisionEncode`: encode an image with a CLIP-Vision model (prompt images for style
/// models, ReVision/unCLIP, and some image-to-video models).
#[derive(Clone, Debug)]
pub struct ClipVisionEncodeRequest {
    pub model: AddonHandle,
    pub image: ImageBatch,
    /// `center`: center-crop to a square before resizing to the model's input size;
    /// `none`: resize the whole image.
    pub crop: String,
}

/// How MiniMax H3 reference pictures are sized and labelled for the text encoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MiniMaxRefStyle {
    /// `SwarmMiniMaxH3CollectReferences` (`MiniMaxH3ReferenceToVideo`): `<Picture i>: `, sized by `ref_image_size`,
    /// the same copy for the text encoder and the VAE.
    Video,
    /// `MiniMaxH3ImageConditioning`: `Picture i: `, a 1024 short edge for the text encoder and 1024 to 2048 for the VAE.
    Image,
}

/// Output of `SwarmMiniMaxH3CollectReferences`, or the pictures of `MiniMaxH3ImageConditioning`. The server collects
/// the raw media; encoding them (the H3 VAE for images/videos, audio VAE for audio, Qwen3-VL for the prompt side) is
/// the engine's job, from `encode_text` on.
#[derive(Clone, Debug)]
pub struct MiniMaxReferences {
    pub style: MiniMaxRefStyle,
    /// Without it the pictures only condition the text encoder.
    pub vae: Option<VaeHandle>,
    pub audio_vae: Option<VaeHandle>,
    pub width: u32,
    pub height: u32,
    /// Generation length in frames (refs videos get cropped to this).
    pub length: u32,
    /// `"match"` (scale refs down to the generation's pixel area) or `"max"` (2048px short edge).
    pub ref_image_size: String,
    /// Up to 9 reference images.
    pub images: Vec<ImageBatch>,
    /// Up to 3 reference videos (24 fps frames) with optional soundtracks.
    pub videos: Vec<(ImageBatch, Option<AudioData>)>,
    /// Up to 3 standalone audio references.
    pub audios: Vec<AudioData>,
}

// ---------------------------------------------------------------- latents ---

#[derive(Clone, Debug)]
pub struct EmptyLatentRequest {
    pub kind: EmptyLatentKind,
    pub batch_size: u32,
}

#[derive(Clone, Debug)]
pub enum EmptyLatentKind {
    /// `EmptyLatentImage`: `[B, 4, H/8, W/8]`. SwarmUI also uses this for Qwen Image 2.1, at half
    /// the real resolution, as a placeholder the sampler widens (see `Latent::conform_empty`).
    Image4Ch { width: u32, height: u32 },
    /// `EmptySD3LatentImage`: `[B, 16, H/8, W/8]` (Krea 2, Anima).
    Image16Ch { width: u32, height: u32 },
    /// `EmptyFlux2LatentImage`: `[B, 128, H/16, W/16]` (MOSS Image).
    Flux2 { width: u32, height: u32 },
    /// `EmptyHiDreamO1LatentImage`: `[B, 3, H, W]` pixels (SenseNova U1.6).
    Pixel { width: u32, height: u32 },
    /// `SwarmEmptyMiniMaxH3LatentAV`: joint video `[1, 24, T, H/16, W/16]` + audio `[1, 32, 2, A]`.
    MiniMaxH3AudioVideo { width: u32, height: u32, length: u32 },
    /// `MiniMaxH3ImageConditioning`'s latent for MiniMax-H3-Image: one frame, `[1, 24, 1, H/16, W/16]`.
    MiniMaxH3Image { width: u32, height: u32 },
    /// `EmptyLTXVLatentVideo`: `[B, 128, (length - 1) / 8 + 1, H/32, W/32]`.
    LtxvVideo { width: u32, height: u32, length: u32 },
    /// `LTXVEmptyLatentAudio`: `[B, 8, round(frames / fps * 25), 16]`.
    LtxvAudio { frames: u32, fps: f64 },
    /// `RelayVSRConditioning`'s latent: `[1, 48, keyframes, latent_height, latent_width]`, zeros. `width`, `height` and
    /// `frames` are the upscaled clip it decodes to.
    RelayVsr { keyframes: u32, latent_height: u32, latent_width: u32, width: u32, height: u32, frames: u32 },
}

/// `SteppeUpscaleLatent` or `SteppeTranslateLatent`, plain or advanced: a latent at twice the size, or in another VAE's
/// space, by one of Steppe's models.
#[derive(Clone, Debug)]
pub struct SteppeRequest {
    pub model: ModelFile,
    /// The released AyVAE file, where there is one: models that write AyVAE latents may need its code for an opaque
    /// picture.
    pub ayvae: Option<ModelFile>,
    pub latent: Latent,
    pub task: SteppeTask,
    pub settings: SteppeSettings,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SteppeTask {
    /// `spatial` doubles the sides, `temporal` the frame rate of a clip; `repeats` runs the whole upscale again on its
    /// own result.
    Upscale { spatial: bool, temporal: bool, repeats: u32 },
    Translate,
}

/// A Steppe model's sampler settings; `None` is the model's own value.
#[derive(Clone, Debug, PartialEq)]
pub struct SteppeSettings {
    /// How much fine detail the result has, 0 to 1. `None` lets the model decide.
    pub hff: Option<f64>,
    pub negative_hff: Option<f64>,
    pub guidance: f64,
    pub steps: Option<u32>,
    pub shift: Option<f64>,
    pub noise_scale: Option<f64>,
    pub seed: u64,
}

/// `SteppeAyVAEEncode`: pictures to an AyVAE latent, their sides cropped at the centre to multiples of 8.
#[derive(Clone, Debug)]
pub struct AyVaeEncodeRequest {
    pub vae: ModelFile,
    pub images: ImageBatch,
    /// Encode opacity, from `mask` (1 is transparent) or else from the pictures' alpha.
    pub alpha: bool,
    pub mask: Option<Mask>,
    /// Tile size in pixels, 0 for what fits; `None` takes the whole picture at once.
    pub tile_size: Option<u32>,
}

/// `SteppeAyVAEDecode`: an AyVAE latent to pictures.
#[derive(Clone, Debug)]
pub struct AyVaeDecodeRequest {
    pub vae: ModelFile,
    pub latent: Latent,
    /// Which of the file's decoders: `low`, `medium` or `high`.
    pub effort: String,
    pub alpha: bool,
    /// As [`AyVaeEncodeRequest::tile_size`].
    pub tile_size: Option<u32>,
}

/// RelayVSR's frame layout (`comfy.ldm.wan.model_vsr`).
pub mod relayvsr {
    /// Frames between keyframes.
    pub const KEYFRAME_INTERVAL: u32 = 15;

    /// `relay_keyframes`: every 15th frame of a clip of `frames`, and its last.
    pub fn keyframes(frames: u32) -> Vec<u32> {
        let mut k: Vec<u32> = (0..frames.saturating_sub(1)).step_by(KEYFRAME_INTERVAL as usize).collect();
        k.push(frames.saturating_sub(1));
        k
    }

    /// `relay_latent_size`: the latent of a `height` x `width` frame, whole 2x2 patches of `latent_stride` pixels per
    /// latent pixel.
    pub fn latent_size(height: u32, width: u32, latent_stride: u32) -> (u32, u32) {
        let s = latent_stride * 2;
        (height.div_ceil(s) * 2, width.div_ceil(s) * 2)
    }
}

/// MiniMax H3 temporal layout helpers, matching `SwarmModels.py::temporal_shape`.
pub mod minimax_h3 {
    pub const FPS: u32 = 24;
    pub const AUDIO_LATENT_FPS: f64 = 40.0;

    /// `_size_short_edge`: an aspect-kept size whose short edge is within [low, high], each side rounded to 32.
    pub fn size_short_edge(width: u32, height: u32, low: u32, high: u32) -> (u32, u32) {
        let short = width.min(height) as f64;
        let scale = short.clamp(low as f64, high as f64) / short;
        let side = |v: u32| ((v as f64 * scale / 32.0).round_ties_even() as u32 * 32).max(32);
        (side(width), side(height))
    }

    fn grid_length(length: u32) -> u64 {
        u64::from(length.saturating_sub(5)).div_ceil(17) * 17 + 5
    }

    /// Rounds up to the `17k + 5` grid. Use [`try_temporal_shape`] for request input.
    pub fn align_frames(n: u32) -> u32 {
        grid_length(n).try_into().expect("H3 frame count exceeds u32")
    }

    /// `(frame_count, video_latent_t, audio_latent_t)` for a validated length.
    pub fn temporal_shape(length: u32) -> (u32, u32, u32) {
        try_temporal_shape(length).expect("invalid H3 clip length")
    }

    /// Check both the aligned frame count and the longer 40 Hz audio stream
    /// before narrowing to the dimensions stored in an engine request.
    pub fn try_temporal_shape(length: u32) -> crate::EngineResult<(u32, u32, u32)> {
        match length {
            0 => Err(crate::EngineError::InvalidInput("H3 requires at least one frame".into())),
            1 => Ok((1, 1, 2)),
            2 => Ok((2, 2, 3)),
            _ => {
                let frames = grid_length(length);
                let audio_t = (frames as f64 / FPS as f64 * AUDIO_LATENT_FPS).round();
                if frames > u32::MAX as u64 || audio_t > u32::MAX as f64 {
                    return Err(crate::EngineError::InvalidInput(format!("H3 clip length {length} overflows the video or audio dimensions")));
                }
                let frames = frames as u32;
                Ok((frames, (frames - 5) / 17 * 5 + 2, audio_t as u32))
            }
        }
    }

    #[test]
    fn temporal_shape_checks_both_streams() {
        assert_eq!(try_temporal_shape(1).unwrap(), (1, 1, 2));
        assert_eq!(try_temporal_shape(2).unwrap(), (2, 2, 3));
        assert_eq!(try_temporal_shape(6).unwrap(), (22, 7, 37));
        for invalid in [0, 3_000_000_000, u32::MAX] {
            assert!(matches!(try_temporal_shape(invalid), Err(crate::EngineError::InvalidInput(_))));
        }
    }
}

// --------------------------------------------------------------- sampling ---

/// `SwarmKSampler` (what SwarmUI always uses when the Swarm nodes are advertised),
/// `KSamplerAdvanced`, or `KSampler`, normalized into one request.
#[derive(Clone, Debug)]
pub struct SampleRequest {
    pub model: ModelHandle,
    /// Optional separate model for the negative pass (SwarmUI "Negative Model" param).
    pub model_negative: Option<ModelHandle>,
    pub positive: Conditioning,
    pub negative: Conditioning,
    /// May be an empty placeholder with the wrong channel count; see `Latent::conform_empty`.
    pub latent: Latent,
    pub noise_seed: u64,
    /// Inject fresh noise at the start (false when continuing a refiner pass).
    pub add_noise: bool,
    pub steps: u32,
    /// Skip steps before this (img2img: `round(steps * (1 - creativity))`).
    pub start_at_step: u32,
    /// Stop after this step (10000 => run to the end).
    pub end_at_step: u32,
    pub return_with_leftover_noise: bool,
    /// `KSampler.denoise`; SwarmUI's samplers express this through start/end steps and send 1.0.
    pub denoise: f64,
    pub cfg: f64,
    /// ComfyUI sampler name. Model defaults SwarmUI picks when the user hasn't:
    /// Krea 2 / MOSS Image / Qwen Image 2.1 => `euler`, Anima => `er_sde`, MiniMax H3 => `res_multistep`.
    pub sampler: String,
    /// ComfyUI scheduler name. All five default to `simple`. Qwen Image 2.1 Turbo is meant to
    /// use `align_your_steps` (a fixed 8-step sigma list in `SwarmKSampler`).
    pub scheduler: String,
    pub variation: Option<VariationSeed>,
    /// Sigma overrides (`None` when SwarmUI sends -1).
    pub sigma_min: Option<f64>,
    pub sigma_max: Option<f64>,
    pub rho: f64,
    pub previews: PreviewMode,
    /// Tiled sampling (SwarmUI "Tile Sample" param) with this tile size.
    pub tile_size: Option<u32>,
}

#[derive(Clone, Copy, Debug)]
pub struct VariationSeed {
    pub seed: u64,
    pub strength: f64,
}

/// `SwarmKSampler.previews`. Video models default to `Animate`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreviewMode {
    Default,
    None,
    One,
    Second,
    Iterate,
    Animate,
}

impl PreviewMode {
    pub const OPTIONS: [&'static str; 6] = ["default", "none", "one", "second", "iterate", "animate"];

    pub fn parse(s: &str) -> Self {
        match s {
            "none" => PreviewMode::None,
            "one" => PreviewMode::One,
            "second" => PreviewMode::Second,
            "iterate" => PreviewMode::Iterate,
            "animate" => PreviewMode::Animate,
            _ => PreviewMode::Default,
        }
    }
}

// -------------------------------------------------------------------- VAE ---

#[derive(Clone, Copy, Debug)]
pub struct VaeTiling {
    pub tile_size: u32,
    pub overlap: u32,
    pub temporal_size: u32,
    pub temporal_overlap: u32,
}

/// `VAEDecode` / `VAEDecodeTiled`. For MiniMax H3 SwarmUI always uses tiled decode
/// (256 / 64, temporal 9999 = no temporal tiling) unless "model specific enhancements" is off.
///
/// Return RGBA (`channels = 4`) from alpha-capable VAEs (Qwen Image 2.1). The server saves it as
/// an RGBA PNG; SwarmUI adds `SplitImageWithAlpha` wherever it needs plain RGB.
#[derive(Clone, Debug)]
pub struct VaeDecodeRequest {
    pub vae: VaeHandle,
    pub latent: Latent,
    pub tiling: Option<VaeTiling>,
}

/// `VSRDecode`: RelayVSR's keyframe latent through its Flash decoder (the `vae`), which reads the whole low-quality
/// clip beside it and returns it upscaled by the decoder's factor. `detail` scales what the decoder adds to the bicubic
/// upscale of each frame, 1 being the model's full output.
#[derive(Clone, Debug)]
pub struct VsrDecodeRequest {
    pub vae: VaeHandle,
    pub latent: Latent,
    /// The same clip `RelayVSRConditioning` was given, every frame.
    pub images: ImageBatch,
    pub detail: f64,
}

/// `VAEEncode` / `VAEEncodeTiled` (init images, reference latents, H3 keyframes).
/// `pixels` may be RGB or RGBA. RGBA VAEs (Qwen Image 2.1) get RGB from loaded images (pad alpha
/// with 1.0, as ComfyUI does) and RGBA when SwarmUI re-encodes a decode (refiner / upscale).
#[derive(Clone, Debug)]
pub struct VaeEncodeRequest {
    pub vae: VaeHandle,
    pub pixels: ImageBatch,
    pub tiling: Option<VaeTiling>,
}

/// `VAEDecodeAudio` (MiniMax H3 audio half, via its audio VAE) / `VAEDecodeAudioTiled`.
#[derive(Clone, Debug)]
pub struct VaeDecodeAudioRequest {
    pub vae: VaeHandle,
    pub latent: Latent,
    /// `VAEDecodeAudioTiled` (VAE Tile Size / Overlap on audio models): tile along the time axis.
    pub tiling: Option<AudioTiling>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioTiling {
    pub tile_size: u32,
    pub overlap: u32,
}

/// `VAEEncodeAudio`: encode a waveform with an audio VAE. SwarmUI uses it for Video Audio
/// Input on MiniMax H3: the clip (padded by `SwarmEnsureAudio` to at least 0.1 s, silence at
/// the *start*) becomes the audio half of the AV latent, with an all-zero noise mask so
/// sampling keeps it. The result's `pixel.audio_seconds` should be the clip's duration.
#[derive(Clone, Debug)]
pub struct VaeEncodeAudioRequest {
    pub vae: VaeHandle,
    pub audio: AudioData,
}

/// `SwarmAudioSilentMaskPrefixSuffix` (Audio Silent Prefix / Suffix Duration). On the audio
/// latent: encode `max(prefix, suffix)` seconds of silence (zeros, the VAE's channel count and
/// sample rate, padded up to a multiple of its hop length) with `vae`, copy the first latent
/// frames of that into the first `prefix` and last `suffix` seconds' worth of frames along the
/// time axis, and return the latent with a noise mask that is 0 there (keep) and 1 elsewhere,
/// merged with any existing `noise_mask`. Durations of 0 leave that end alone.
#[derive(Clone, Debug)]
pub struct AudioSilenceRequest {
    pub vae: VaeHandle,
    pub latent: Latent,
    pub prefix_seconds: f64,
    pub suffix_seconds: f64,
}

// ---------------------------------------------------------------- 3D ---

/// `Pixal3DImageTo3D` (the node of the Pixal3D SwarmUI extension): an image and its object mask to a
/// vertex-coloured mesh, following ComfyUI's Pixal3D example workflow from `ImageCropToMask` to `PaintMesh`.
#[derive(Clone, Debug)]
pub struct ImageTo3DRequest {
    /// `diffusion_models`: the Pixal3D checkpoint (all four sub-models)
    pub diffusion_model: ModelFile,
    /// `clip_vision`: DINOv3 ViT-L with the NAF weights
    pub clip_vision: ModelFile,
    pub shape_vae: ModelFile,
    pub texture_vae: ModelFile,
    /// The first image of the batch is used.
    pub image: ImageBatch,
    /// The object's mask, either polarity (`LoadImage`'s is 1 - alpha; the crop tells them apart like
    /// `ImageCropToMask`). Without one the image's alpha is used.
    pub mask: Option<Mask>,
    /// Seed of the structure, shape and refine samplers; the texture sampler takes `seed + 1`.
    pub seed: u64,
    /// Horizontal field of view of the photo, degrees.
    pub fov: f64,
    /// Voxel resolution of the refined shape: 1024 to 2048 in steps of 128.
    pub resolution: u32,
    pub structure_steps: u32,
    pub shape_steps: u32,
    pub refine_steps: u32,
    pub texture_steps: u32,
    /// CFG of the three geometry samplers (the texture sampler runs at 1).
    pub cfg: f64,
    /// Run the texture stage; without it the mesh is grey.
    pub texture: bool,
    /// Simplify the mesh to at most this many triangles; 0 keeps the full one.
    pub max_faces: u32,
}

/// `NemotronImageGenerate`: Nemotron-Labs-Image's text to image. The model writes the image as visual tokens, one at a
/// time, and decodes them itself: there is no sampler, scheduler, CFG, negative prompt, VAE or text encoder to choose.
#[derive(Clone, Debug)]
pub struct NemotronImageRequest {
    /// `diffusion_models`: the file `tools/nemotron_image_convert.py` writes (generator, tokenizer and decoder)
    pub model: ModelFile,
    /// Plain text: the model card's chat template puts it after "Generate a WxH image."
    pub prompt: String,
    /// Multiples of 16.
    pub width: u32,
    pub height: u32,
    /// The first image's seed; image `i` takes `seed + i`.
    pub seed: u64,
    /// Images sampled together, 1 to 8.
    pub batch_size: u32,
    /// Softmax temperature of the tokens (the model card's 0.9); 0 takes the likeliest token.
    pub temperature: f64,
}

/// `BeersImageGenerate`: Beers-CPT's text to image, or with pictures an edit of them. One checkpoint holds the language
/// model, its vision tower and the diffusion heads, and draws in pixels with its own sampler: there is no VAE, text
/// encoder, sampler or scheduler to choose.
#[derive(Clone, Debug)]
pub struct BeersImageRequest {
    /// `checkpoints`: either shard of the release's folder; the other is read from beside it.
    pub model: ModelFile,
    pub prompt: String,
    /// Empty: the model's unconditional branch, which has no prompt at all.
    pub negative: String,
    /// Edit these pictures (RGB or RGBA, any size: the model resizes them itself); none is text to image.
    pub pictures: Vec<ImageBatch>,
    /// Multiples of 32.
    pub width: u32,
    pub height: u32,
    /// The first image's seed; image `i` takes `seed + i`.
    pub seed: u64,
    pub batch_size: u32,
    pub steps: u32,
    /// Text guidance; 1 turns it off.
    pub cfg: f64,
    /// An edit's guidance by its pictures; 1 drops the branch without them.
    pub image_cfg: f64,
    /// The schedule's shift.
    pub shift: f64,
    /// The two-end-dense schedule's kappa.
    pub kappa: f64,
}

/// DreamLite2's three files.
#[derive(Clone, Debug)]
pub struct DreamLite2Files {
    /// `diffusion_models` or `checkpoints`: Base or Mobile.
    pub model: ModelFile,
    /// `text_encoders`: Qwen3.5 0.8B.
    pub text_encoder: ModelFile,
    /// `vae`: TAEF2.
    pub vae: ModelFile,
}

/// `DreamLite2Generate`: DreamLite2's text to image, or with pictures an edit or a composition of them, by the model's own
/// schedule and guidance.
#[derive(Clone, Debug)]
pub struct DreamLite2ImageRequest {
    pub files: DreamLite2Files,
    pub prompt: String,
    /// What the guidance leads away from; unread when both are 1.
    pub negative: String,
    /// Edit these pictures (RGB or RGBA, any size: the engine resizes them as the model's code does); none is text to
    /// image.
    pub pictures: Vec<ImageBatch>,
    /// An edit takes the trained size nearest the first picture's shape instead of `width` and `height`.
    pub match_picture: bool,
    /// Multiples of 32.
    pub width: u32,
    pub height: u32,
    /// The first image's seed; image `i` takes `seed + i`.
    pub seed: u64,
    pub batch_size: u32,
    pub steps: u32,
    /// Text guidance; 1 turns it off, as Mobile needs.
    pub cfg: f64,
    /// An edit's guidance by its pictures; 1 turns it off, as Mobile needs.
    pub image_cfg: f64,
}

/// `WeGen2ImageGenerate`: WeGen2's text to image, or with pictures an edit or a composition of them. One file holds the
/// model, its tokenizer and its pixel patchify, and it draws in pixels with its own sampler: there is no VAE, text
/// encoder, sampler or scheduler to choose.
#[derive(Clone, Debug)]
pub struct WegenImageRequest {
    /// `diffusion_models` or `checkpoints`: the file tools/wegen2_convert.py writes.
    pub model: ModelFile,
    pub prompt: String,
    /// Edit or combine these pictures, in order (RGB or RGBA, any size: the model resizes them itself); none is text
    /// to image.
    pub pictures: Vec<ImageBatch>,
    /// Multiples of 32.
    pub width: u32,
    pub height: u32,
    /// The first image's seed; image `i` takes `seed + i`.
    pub seed: u64,
    pub batch_size: u32,
    /// Schedule points, the model's way of counting: `steps - 1` updates.
    pub steps: u32,
    /// Text guidance; 1 turns it off.
    pub cfg: f64,
    /// An edit's guidance by its pictures; 1 turns it off.
    pub image_cfg: f64,
}

/// The files MAGI-2 runs from.
#[derive(Clone, Debug)]
pub struct Magi2Files {
    /// `diffusion_models` or `checkpoints`: the file tools/magi2_prune.py writes.
    pub model: ModelFile,
    /// `text_encoders`: Qwen3.5 27B in 4 bits.
    pub text_encoder: ModelFile,
    /// `vae`: the decoders of the video and of the sound.
    pub vae: ModelFile,
    pub audio_vae: ModelFile,
}

/// `Magi2Generate`: a video with sound from a prompt, by MAGI-2 cut down to one set of experts. The model makes both at
/// once by its own schedules and without guidance, so there is no negative prompt, sampler or scheduler to choose.
#[derive(Clone, Debug)]
pub struct Magi2VideoRequest {
    pub files: Magi2Files,
    /// One LoRA on the model and its strength.
    pub lora: Option<(ModelFile, f32)>,
    pub prompt: String,
    /// Multiples of 16.
    pub width: u32,
    pub height: u32,
    /// At least this many: 4k + 1 at 12.5 fps, 4k + 2 at 25.
    pub frames: u32,
    /// 12.5 or 25.
    pub fps: f64,
    pub seed: u64,
    pub steps: u32,
    pub video_shift: f64,
    pub audio_shift: f64,
}

/// Who wrote a turn of a [`TextGenerateRequest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatRole {
    System,
    User,
    Assistant,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChatTurn {
    pub role: ChatRole,
    pub text: String,
}

/// How a [`TextGenerateRequest`]'s tokens are drawn. The defaults are those of ComfyUI's Generate Text node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TextSampling {
    /// 0 takes the likeliest token.
    pub temperature: f64,
    /// 0 is all of them.
    pub top_k: u32,
    pub top_p: f64,
    pub min_p: f64,
    pub repetition_penalty: f64,
    pub presence_penalty: f64,
    pub seed: u64,
}

impl Default for TextSampling {
    fn default() -> Self {
        Self { temperature: 0.7, top_k: 64, top_p: 0.95, min_p: 0.05, repetition_penalty: 1.05, presence_penalty: 0.0, seed: 0 }
    }
}

/// `POST /v1/chat/completions`: the next turn of a conversation, written by a text encoder that is a whole language model.
#[derive(Clone, Debug)]
pub struct TextGenerateRequest {
    /// `text_encoders`: a file [`crate::Engine::writes_text`] takes
    pub model: ModelFile,
    /// Put in the model's own chat template.
    pub turns: Vec<ChatTurn>,
    /// The most tokens written, thinking included.
    pub max_tokens: u32,
    /// Think before replying: for a model [`crate::Engine::thinks`] is true for. The reply's text leaves the thinking out.
    pub thinking: bool,
    pub sampling: TextSampling,
    /// The text encoder's patches (`LoraLoader`'s clip half), baked in for this reply. Engines refuse the others.
    pub patches: Vec<TextEncoderPatch>,
    /// Pictures the last user turn shows, each frame one, in front of its text as Qwen3-VL's template puts them: Ideogram
    /// 4.6's magic prompt. Empty for a plain chat.
    pub images: Vec<ImageBatch>,
}

#[derive(Clone, Debug)]
pub struct TextReply {
    /// Empty if `max_tokens` came while the model was thinking.
    pub text: String,
    pub prompt_tokens: u32,
    /// Thinking included.
    pub tokens: u32,
    /// False when `max_tokens` cut it short.
    pub ended: bool,
}

/// How long a [`TipoRequest`]'s result should be: TIPO's length tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TipoLength {
    VeryShort,
    Short,
    Long,
    VeryLong,
}

/// `POST /tipo`: an image prompt's tags expanded, and a caption written after them, by TIPO v2.1, a small language model
/// made for that. Its defaults are those of KGen, which runs TIPO in ComfyUI and the WebUIs.
#[derive(Clone, Debug)]
pub struct TipoRequest {
    /// `text_encoders`: a file [`crate::Engine::is_tipo`] takes
    pub model: ModelFile,
    /// Tags, and sentences, which the model reads as a caption to start from
    pub prompt: String,
    /// Write a caption after the tags, in place of any the prompt has
    pub caption: bool,
    pub length: TipoLength,
    /// Width over height, which the model is told
    pub aspect_ratio: Option<f64>,
    pub sampling: TextSampling,
    pub max_tokens: u32,
}

#[derive(Clone, Debug)]
pub struct TipoReply {
    /// The expanded prompt: the prompt's tags, the new ones, then the caption
    pub text: String,
    /// The new tags alone
    pub tags: Vec<String>,
    /// Empty unless one was asked for
    pub caption: String,
    pub prompt_tokens: u32,
    pub tokens: u32,
    /// False when `max_tokens` cut it short
    pub ended: bool,
}

/// `TripoSplatImageToSplat` (the gaussian splat node of the Pixal3D SwarmUI extension): an image and its object mask to
/// a 3D gaussian splat, following Comfy-Org's Idol example workflow from `TripoSplatPreprocessImage` to
/// `VAEDecodeTripoSplat`. Works for TripoSplat and its fine-tune Idol.
#[derive(Clone, Debug)]
pub struct ImageToSplatRequest {
    /// `diffusion_models`: a TripoSplat or Idol flow model
    pub diffusion_model: ModelFile,
    /// `clip_vision`: DINOv3 ViT-H/16+
    pub clip_vision: ModelFile,
    /// `vae`: the Flux 2 VAE, which encodes the image
    pub vae: ModelFile,
    /// `vae`: the octree gaussian decoder
    pub decoder: ModelFile,
    /// The first image of the batch is used.
    pub image: ImageBatch,
    /// The object's mask, 1 on the object, as `TripoSplatPreprocessImage` takes it. Without one the image's alpha.
    pub mask: Option<Mask>,
    /// Seed of the sampler and of the decode's point sampling.
    pub seed: u64,
    pub steps: u32,
    pub cfg: f64,
    /// Gaussians to decode: a multiple of 32 from 32768 to 1048576.
    pub num_gaussians: u32,
}
