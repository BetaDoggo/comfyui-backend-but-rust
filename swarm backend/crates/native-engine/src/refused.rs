//! Node classes the server has, but whose every use ends in a refusal here. `/object_info` marks them, so a node editor
//! can leave them out of its menus. They stay registered: SwarmUI's own parameters still get the refusal's message.
//!
//! `option_reason` does the same for single choices of a node that otherwise works.
//!
//! A class belongs here only when no model and no setting makes it work, or when it does nothing. When an engine method, patch or conditioning
//! feature starts working for one family, take its nodes out.

use crate::detect::{IDEOGRAM_ENCODER, KREA_ENCODER, MINIMAX_ENCODER, MOSS_ENCODER};

const CUSTOM_SAMPLING: &str = "custom sampling (SamplerCustomAdvanced) isn't implemented; use KSampler or SwarmKSampler";
const CONTROLNET: &str = "ControlNet isn't implemented for any model";
const CLIP_VISION: &str = "CLIP Vision, and the style and image-prompt models that need it, aren't implemented";
const GLIGEN: &str = "GLIGEN isn't implemented";
const HOOKS: &str = "LoRA hooks aren't implemented; use LoraLoader";
const MODEL_OPTION: &str = "no model here implements this option";
const MODEL_PATCH: &str = "model patches (DiffSynth ControlNet, LLLite) aren't implemented";
const VIDEO_LATENT: &str = "frame operations on video latents aren't implemented";
const AUDIO_INPUT: &str = "encoding audio into a latent isn't implemented";
const EMBEDDING_MATH: &str = "combining prompt embeddings isn't implemented";
const TILEABLE: &str = "seamless tiling isn't implemented";
const DETECTION: &str = "this detection model isn't implemented";
const VSR: &str = "the only upscale model that runs is NVIDIA's RTX Video Super Resolution, which needs Windows";

const KREA_REFERENCES: &str = "Krea 2, the only model here that reads this, takes index and index_timestep_zero";
const DISCRETE: &str = "only eps and v_prediction are implemented";

/// Why `option` of a node's `input` is refused by every model, on a GPU of compute capability `cc`. An option that one
/// family runs doesn't belong here.
pub(crate) fn option_reason(class: &str, input: &str, option: &str, cc: i32) -> Option<&'static str> {
    Some(match (class, input, option) {
        ("CLIPLoader", "type", "stable_diffusion" | "qwen_image" | KREA_ENCODER | MOSS_ENCODER | MINIMAX_ENCODER | IDEOGRAM_ENCODER) => return None,
        ("CLIPLoader", "type", _) => "no model that runs here uses this type of text encoder",
        ("CLIPLoader", "device", "cpu") => "text encoders always run on the GPU here",
        ("SwarmKSampler", "scheduler", "ltxv-image") => "this scheduler isn't implemented",
        ("SwarmKSampler", "tile_sample", "true") => "tiled sampling isn't implemented",
        ("ModelSamplingDiscrete", "sampling", "lcm" | "x0" | "img_to_img" | "img_to_img_flow") => DISCRETE,
        ("ModelSamplingDiscrete", "zsnr", "true") => "zsnr isn't implemented",
        ("ModelSamplingAuraFlow", "sampling", "img_to_img_velocity") => "only flow is implemented",
        ("ConditioningSetMask", "set_cond_area", "mask bounds") => "only the default area is implemented",
        ("ModelAttentionBackend", "attention", "fp4") if cc < 120 => "fp4 attention needs an RTX 50-series GPU",
        ("SteppeLoadAyVAE" | "SteppeLoadTranslator" | "SteppeLoadUpscaler", "dtype", "float32") => "Steppe runs in bfloat16 here",
        ("SenseNovaConditioning", "task", "image thinking" | "interleave" | "self-correction") => "only the image task runs here, as the others write text",
        ("SnapRef", "ref_guidance_on", "true") => "separate reference guidance isn't implemented",
        ("FluxKontextMultiReferenceLatentMethod", "reference_latents_method", "index" | "index_timestep_zero") => return None,
        ("FluxKontextMultiReferenceLatentMethod", "reference_latents_method", _) => KREA_REFERENCES,
        _ => return None,
    })
}

/// Why every use of `class` is refused, on a GPU of compute capability `cc` (75 for an RTX 20-series).
pub(crate) fn reason(class: &str, cc: i32, windows: bool) -> Option<&'static str> {
    Some(match class {
        "SamplerCustomAdvanced" | "DualCFGGuider" | "KSamplerSelect" | "RandomNoise" | "BasicScheduler" | "KarrasScheduler" | "SDTurboScheduler"
        | "SplitSigmas" => CUSTOM_SAMPLING,
        "ControlNetLoader" | "ControlNetApplyAdvanced" | "ControlNetInpaintingAliMamaApply" | "SetUnionControlNetType" => CONTROLNET,
        "CLIPVisionLoader" | "CLIPVisionEncode" | "StyleModelLoader" | "StyleModelApply" | "unCLIPConditioning" => CLIP_VISION,
        "GLIGENLoader" | "GLIGENTextBoxApply" => GLIGEN,
        "CreateHookLora" | "SetClipHooks" => HOOKS,
        "FreeU" | "FreeU_V2" | "SelfAttentionGuidance" | "PerturbedAttentionGuidance" | "NAGuidance" | "CFGNorm" | "VideoLinearCFGGuidance"
        | "ModelNoiseScale" | "ModelSamplingSD3" | "HyperTile" | "EasyCache" | "SwarmReferenceOnly" => MODEL_OPTION,
        "ModelPatchLoader" | "QwenImageDiffsynthControlnet" | "AnimaLLLiteApply" => MODEL_PATCH,
        "TrimVideoLatent" | "NormalizeVideoLatentStart" | "ReplaceVideoLatentFrames" => VIDEO_LATENT,
        "VAEEncodeAudio" | "SwarmAudioSilentMaskPrefixSuffix" => AUDIO_INPUT,
        "ConditioningAverage" | "ConditioningConcat" => EMBEDDING_MATH,
        "SwarmModelTiling" | "SwarmTileableVAE" => TILEABLE,
        "SwarmClipSeg" | "SwarmYoloDetection" => DETECTION,
        "SwarmRemBg" => "rembg isn't implemented; use Load Background Removal Model and Remove Background",
        "SwarmUnsampler" => "unsampling isn't implemented",
        "InpaintModelConditioning" => "no dedicated inpainting model runs here; use Set Latent Noise Mask",
        "DualCLIPLoader" => "no model here takes two text encoder files; SDXL checkpoints carry both of theirs",
        "TorchCompileModel" => "the kernels are compiled already, so this node does nothing here",
        "ImageOnlyCheckpointLoader" => "no image-only checkpoint runs here",
        "LatentUpscaleModelLoader" => "no node here takes these models; Steppe's have their own loader",
        "SwarmSam2BBoxFromJson" => "no node here takes its boxes (SAM2 isn't implemented)",
        "UpscaleModelLoader" | "ImageUpscaleWithModel" | "RTXVideoSuperResolution" if !windows => VSR,
        "WeGen2ImageLoad" | "WeGen2ImageGenerate" if cc < 80 => "WeGen2 needs an RTX 30-series GPU or newer",
        "RelayVSRConditioning" | "VSRDecode" if cc < 80 => "RelayVSR needs an RTX 30-series GPU or newer",
        "BlockSparseAttention" if cc < 80 => "sparse attention needs an RTX 30-series GPU or newer",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use swarm_engine_api::*;

    use super::{option_reason, reason};
    use crate::detect::Family;
    use crate::settings::model_settings;

    #[test]
    fn gpu_and_system_limits() {
        assert!(reason("WeGen2ImageLoad", 75, false).is_some() && reason("WeGen2ImageLoad", 80, false).is_none());
        assert!(reason("ImageUpscaleWithModel", 120, false).is_some() && reason("ImageUpscaleWithModel", 120, true).is_none());
        assert!(reason("SwarmKSampler", 75, false).is_none());
    }

    #[test]
    fn options() {
        assert!(option_reason("CLIPLoader", "type", "lumina2", 120).is_some());
        for working in ["stable_diffusion", "qwen_image", "krea2", "moss_image", "minimax", "ideogram4"] {
            assert!(option_reason("CLIPLoader", "type", working, 75).is_none(), "{working}");
        }
        assert!(option_reason("ModelAttentionBackend", "attention", "fp4", 75).is_some());
        assert!(option_reason("ModelAttentionBackend", "attention", "fp4", 120).is_none());
        assert!(option_reason("SwarmKSampler", "tile_sample", "false", 75).is_none());
    }

    /// Every model option marked as refused really is, by each family.
    #[test]
    fn marked_model_options_are_refused() {
        let patches = [
            ("FreeU", ModelPatch::FreeU { version: 1, b1: 1.1, b2: 1.2, s1: 0.9, s2: 0.2 }),
            ("SelfAttentionGuidance", ModelPatch::SelfAttentionGuidance { scale: 0.5, blur_sigma: 2.0 }),
            ("PerturbedAttentionGuidance", ModelPatch::PerturbedAttentionGuidance { scale: 3.0 }),
            ("NAGuidance", ModelPatch::NormalizedAttentionGuidance { scale: 5.0, alpha: 0.5, tau: 1.5 }),
            ("CFGNorm", ModelPatch::CfgNorm { strength: 1.0, pre_cfg: false }),
            ("VideoLinearCFGGuidance", ModelPatch::VideoLinearCfg { min_cfg: 1.0 }),
            ("ModelNoiseScale", ModelPatch::NoiseScale { noise_scale: 1.0 }),
            ("ModelSamplingSD3", ModelPatch::SamplingSd3 { shift: 3.0 }),
            ("HyperTile", ModelPatch::HyperTile { tile_size: 256, swap_size: 2, max_depth: 0, scale_depth: false }),
            ("EasyCache", ModelPatch::EasyCache { reuse_threshold: 0.2, start_percent: 0.15, end_percent: 0.95, verbose: false }),
            ("SwarmReferenceOnly", ModelPatch::ReferenceOnly { batch: 1 }),
            ("SwarmModelTiling", ModelPatch::Tiling { axis: TileAxis::Both }),
        ];
        // MiniMax-H3-Image is left out: its settings start by reading the checkpoint
        let families = [
            Family::Krea2, Family::Qwen21, Family::Anima, Family::Ming, Family::Ideogram, Family::Moss, Family::H3, Family::SeedVr2, Family::RelayVsr,
            Family::Sd, Family::SenseNova,
        ];
        for (class, patch) in patches {
            assert!(reason(class, 120, true).is_some(), "{class} isn't marked");
            for family in families {
                let model = ModelHandle::new(None, None, Opaque::none()).with_patch(patch.clone());
                assert!(matches!(model_settings(&model, family), Err(EngineError::Unsupported(_))), "{class}");
            }
        }
    }
}
