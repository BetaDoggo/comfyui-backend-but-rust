//! Each model family's built-in defaults, in one place: the files it loads from a models folder in SwarmUI's layout,
//! how it samples, and the sampler, steps and CFG the CLI uses when they aren't given. The CLI and the server's native
//! engine both read these, so a correction here reaches both. Paths are relative to the models folder.
//!
//! Adding a family starts with an entry here; `swarm backend/docs/ADDING_MODELS.md` has the rest.

use crate::samplers::ModelSampling;

/// A family's defaults.
#[derive(Clone, Copy, Debug)]
pub struct Defaults {
    /// What the CLI's messages call it
    pub name: &'static str,
    pub dit: &'static str,
    /// The text encoder, unless the checkpoint holds it
    pub te: Option<&'static str>,
    /// The VAE, unless the checkpoint holds it
    pub vae: Option<&'static str>,
    /// ComfyUI's model sampling for the family, or `None` for the sigma grid stored in the checkpoint
    pub sampling: Option<ModelSampling>,
    /// Whether `--shift` may replace the shift. Off where the model fixes its sigmas, or has no shift
    pub takes_shift: bool,
    pub sampler: &'static str,
    /// `None`: one step per interval of the checkpoint's sigma grid, which the model was distilled for
    pub steps: Option<usize>,
    pub cfg: f64,
}

impl Defaults {
    /// The family's model sampling with `shift` in place of its own, if given. `None` for a checkpoint's grid.
    pub fn sampling_with(&self, shift: Option<f64>) -> Option<ModelSampling> {
        let s = self.sampling?;
        Some(match (s, shift) {
            (ModelSampling::Flow { .. }, Some(shift)) => ModelSampling::Flow { shift },
            (ModelSampling::Flux { .. }, Some(shift)) => ModelSampling::Flux { shift },
            (ModelSampling::SenseNova { .. }, Some(shift)) => ModelSampling::SenseNova { shift },
            _ => s,
        })
    }
}

/// Krea 2 Turbo: ComfyUI's `ModelSamplingFlux` at its fixed shift.
pub const KREA2: Defaults = Defaults {
    name: "Krea 2",
    dit: "Stable-diffusion/kroma-v0.3.1-turbo-opd-W8A8.safetensors",
    te: Some("clip/qwen3vl_4b.safetensors"),
    vae: Some(QWEN_IMAGE_VAE),
    sampling: Some(ModelSampling::Flux { shift: 1.15 }),
    takes_shift: true,
    sampler: "euler",
    steps: Some(8),
    cfg: 1.0,
};

pub const ANIMA: Defaults = Defaults {
    name: "Anima",
    dit: "Stable-diffusion/animaInt8Mxfp8_turboV11Int8.safetensors",
    te: Some("clip/qwen_3_600m.safetensors"),
    vae: Some(QWEN_IMAGE_VAE),
    sampling: Some(ModelSampling::Flow { shift: 3.0 }),
    takes_shift: true,
    sampler: "er_sde",
    steps: Some(8),
    cfg: 1.0,
};

pub const MOSS: Defaults = Defaults {
    name: "MOSS Image",
    dit: "Stable-diffusion/moss_image_sft_int8_convrot_attn.safetensors",
    te: Some("clip/qwen3.5_9b_int8_convrot.safetensors"),
    vae: Some(FLUX2_VAE),
    sampling: Some(ModelSampling::Flow { shift: 5.0 }),
    takes_shift: true,
    sampler: "euler",
    steps: Some(8),
    cfg: 1.0,
};

/// Qwen Image 2.1: ComfyUI's `shift`, its mu at 1024x1024.
pub const QWEN21: Defaults = Defaults {
    name: "Qwen Image 2.1",
    dit: "Stable-diffusion/rayQwen21_v1Int8Convrot.safetensors",
    te: Some("clip/qwen3vl_8b_int8_convrot.safetensors"),
    vae: Some("VAE/QwenImage/qwen_image_2.1_vae_bf16.safetensors"),
    sampling: Some(ModelSampling::Flux { shift: 0.69 }),
    takes_shift: true,
    sampler: "euler",
    steps: Some(8),
    cfg: 1.0,
};

/// Qwen-Image-Edit 2511, whose code Qwen-Image and the earlier Edit models share: ComfyUI's shift. SwarmUI sets a plain
/// shift of 3 instead.
pub const QWEN_IMAGE: Defaults = Defaults {
    name: "Qwen-Image",
    dit: "diffusion_models/qwen_image_edit_2511_int8_convrot.safetensors",
    te: Some("text_encoders/qwen_2.5_vl_7b_nvfp4.safetensors"),
    vae: Some(QWEN_IMAGE_VAE),
    sampling: Some(ModelSampling::Flux { shift: 1.15 }),
    takes_shift: true,
    sampler: "euler",
    steps: Some(40),
    cfg: 4.0,
};

/// Ming-Image 0.2 Design: ComfyUI's shift, the reference code's at 1024x1024. The 0.1 and 0.2 text encoders differ in the
/// parts after the language model, so each diffusion model needs its own.
pub const MING: Defaults = Defaults {
    name: "Ming-Image",
    dit: "diffusion_models/ming_image_0.2_design_int8_convrot.safetensors",
    te: Some("clip/ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors"),
    vae: Some("VAE/MingImage/ming_image_vae_bf16.safetensors"),
    sampling: Some(ModelSampling::Flow { shift: 3.16 }),
    takes_shift: true,
    sampler: "euler",
    steps: Some(12),
    cfg: 1.0,
};

/// Ideogram 4.6: ComfyUI's native shift, which its own scheduler (`ideogram46`, the CLI's default for it) doesn't read.
pub const IDEOGRAM: Defaults = Defaults {
    name: "Ideogram 4.6",
    dit: "Stable-diffusion/ideogram_4.6_int8_convrot.safetensors",
    te: Some("clip/qwen3vl_8b_int8_convrot.safetensors"),
    vae: Some(FLUX2_VAE),
    sampling: Some(ModelSampling::Flow { shift: 1.0 }),
    takes_shift: true,
    sampler: "euler",
    steps: Some(12),
    cfg: 1.0,
};

/// Z-Image Turbo: ComfyUI's shift.
pub const ZIMAGE: Defaults = Defaults {
    name: "Z-Image",
    dit: "diffusion_models/z_image_turbo_int8_convrot.safetensors",
    te: Some("text_encoders/qwen_3_4b_fp8_mixed.safetensors"),
    vae: Some(FLUX1_VAE),
    sampling: Some(ModelSampling::Flow { shift: 3.0 }),
    takes_shift: true,
    sampler: "euler",
    steps: Some(8),
    cfg: 1.0,
};

/// FLUX.1 dev and Kontext: ComfyUI's shift. The text encoder here is T5-XXL, and [`CLIP_L`] is the second.
pub const FLUX1: Defaults = Defaults {
    name: "FLUX.1",
    dit: "diffusion_models/flux1-dev-kontext_fp8_scaled.safetensors",
    te: Some("text_encoders/t5xxl_fp8_e4m3fn_scaled.safetensors"),
    vae: Some(FLUX1_VAE),
    sampling: Some(ModelSampling::Flux { shift: 1.15 }),
    takes_shift: true,
    sampler: "euler",
    steps: Some(20),
    cfg: 1.0,
};

/// FLUX.1 schnell, which has no shift.
pub const SCHNELL: Defaults = Defaults { name: "FLUX.1 schnell", sampling: Some(ModelSampling::Flow { shift: 1.0 }), steps: Some(4), ..FLUX1 };

/// Chroma1-HD, made from schnell, without its distillation: ComfyUI's shift. SwarmUI sets a plain shift of 1 instead.
pub const CHROMA: Defaults = Defaults { name: "Chroma", dit: "diffusion_models/Chroma1-HD-fp8mixed.safetensors", steps: Some(26), cfg: 4.0, ..FLUX1 };

/// Stable Diffusion 3.5 Medium: ComfyUI's shift, and the release's steps and CFG. The text encoder here is T5-XXL, beside
/// [`CLIP_L`] and [`CLIP_G`], and a checkpoint can hold all three and the VAE.
pub const SD3: Defaults = Defaults {
    name: "SD 3.5",
    dit: "diffusion_models/sd3.5_medium.safetensors",
    te: Some("text_encoders/t5xxl_fp8_e4m3fn_scaled.safetensors"),
    vae: Some(SD3_VAE),
    sampling: Some(ModelSampling::Flow { shift: 3.0 }),
    takes_shift: true,
    sampler: "euler",
    steps: Some(40),
    cfg: 4.5,
};

/// FLUX.2 klein, distilled for four steps.
pub const FLUX2: Defaults = Defaults {
    name: "FLUX.2 klein",
    dit: "diffusion_models/flux-2-klein-4b-fp8.safetensors",
    te: Some("text_encoders/qwen_3_4b_fp8_mixed.safetensors"),
    vae: Some(FLUX2_VAE),
    sampling: Some(ModelSampling::Flux { shift: 2.02 }),
    takes_shift: true,
    sampler: "euler",
    steps: Some(4),
    cfg: 1.0,
};

/// FLUX.2 dev, distilled for guidance alone. Its files are the smallest official ones: 21 GB and 12 GB.
pub const FLUX2_DEV: Defaults = Defaults {
    name: "FLUX.2 dev",
    dit: "diffusion_models/flux2-dev-nvfp4.safetensors",
    te: Some("text_encoders/mistral_3_small_flux2_fp4_mixed.safetensors"),
    steps: Some(20),
    ..FLUX2
};

/// FLUX.3 Image klein, distilled for 8 or 16 steps.
pub const FLUX3: Defaults = Defaults {
    name: "FLUX.3",
    dit: "diffusion_models/flux3-image-klein-int8-convrot.safetensors",
    te: Some("text_encoders/qwen3vl_4b.safetensors"),
    vae: Some(FLUX2_VAE),
    sampling: Some(ModelSampling::Flux { shift: 1.93586 }),
    takes_shift: true,
    sampler: "er_sde",
    steps: Some(16),
    cfg: 1.0,
};

/// SD 1.x: CLIP and VAE come in the checkpoint.
pub const SD1: Defaults = Defaults {
    name: "SD 1.x",
    dit: "Stable-diffusion/v1-5-pruned-emaonly-fp16.safetensors",
    te: None,
    vae: None,
    sampling: Some(ModelSampling::Discrete { zsnr: false }),
    takes_shift: false,
    sampler: "euler",
    steps: Some(20),
    cfg: 7.0,
};

pub const SDXL: Defaults = Defaults { name: "SDXL", dit: "Stable-diffusion/sd_xl_base_1.0.safetensors", ..SD1 };

/// Fixed video shift for MiniMax H3.
pub const H3_SHIFT_VIDEO: f64 = 12.0;
/// Images Nemotron can decode together.
pub const NEMOTRON_MAX_BATCH: usize = 8;
/// Maximum number of speculative tokens after the current token in text generation.
pub const TEXT_DRAFTS: usize = 3;

/// MiniMax H3, text to video with audio. Its video shift is fixed; the audio's is [`crate::h3::SHIFT_AUDIO`]. HyperFlow
/// H3 Flash checkpoints sample with `euler` instead (see [`crate::h3::hyperflow_config`]).
pub const H3: Defaults = Defaults {
    name: "MiniMax H3",
    dit: "Stable-diffusion/minimax_h3_fl2va_pruned_w6a8.safetensors",
    te: Some("clip/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"),
    vae: Some("VAE/MiniMaxH3/minimax_h3_video_vae_int8_convrot.safetensors"),
    sampling: Some(ModelSampling::Flow { shift: H3_SHIFT_VIDEO }),
    takes_shift: false,
    sampler: "res_multistep",
    steps: Some(8),
    cfg: 1.0,
};

/// MiniMax H3's audio VAE, beside [`H3`]'s video VAE.
pub const H3_AUDIO_VAE: &str = "VAE/MiniMaxH3/minimax_h3_audio_vae_fp32.safetensors";

/// MiniMax-H3-Image: H3's text encoder, and the sigma grid its heads were distilled on, from the checkpoint.
pub const H3_IMAGE: Defaults = Defaults {
    name: "MiniMax-H3-Image",
    dit: "Stable-diffusion/minimax_h3_image_pruned_int8_convrot.safetensors",
    vae: Some("VAE/MiniMaxH3/minimax_h3_image_vae_fp16.safetensors"),
    sampling: None,
    sampler: "euler",
    steps: None,
    ..H3
};

/// Nemotron-Labs-Image isn't diffusion: one file holds its generator, tokenizer and image decoder.
pub const NEMOTRON: &str = "diffusion_models/Nemotron-Labs-Image-30B-A3B-nvfp4.safetensors";
/// The release's folder, its two shards read in place.
pub const BEERS: &str = "Stable-diffusion/Beers-CPT";
/// WeGen2 in the file tools/wegen2_convert.py writes: the model, its tokenizer and its pixel patchify in one.
pub const WEGEN2: &str = "diffusion_models/WeGen2-nvfp4.safetensors";

/// MAGI-2 in the file tools/magi2_prune.py writes, and the text encoder and decoders of its ComfyUI release.
pub struct Magi2Files {
    pub dit: &'static str,
    pub te: &'static str,
    pub vae: &'static str,
    pub audio_vae: &'static str,
}
pub const MAGI2: Magi2Files = Magi2Files {
    dit: "Stable-diffusion/magi2_one_set_27b.safetensors",
    te: "clip/qwen3.5_27b_w4a8_int.safetensors",
    vae: "VAE/magi2_video_vae.safetensors",
    audio_vae: "VAE/magi2_audio_vae.safetensors",
};

/// LTX 2.5's distilled transformer, its text encoder and its VAEs, where SwarmUI keeps them. The video VAE is the one with
/// the convolutional decoder.
pub struct LtxFiles {
    pub dit: &'static str,
    pub te: &'static str,
    pub vae: &'static str,
    pub audio_vae: &'static str,
}
pub const LTX: LtxFiles = LtxFiles {
    dit: "diffusion_models/ltx-2.5-22b-distilled-transformer-nvfp4.safetensors",
    te: "text_encoders/gemma4-12b-with-proj-ltx-2.5-nvfp4.safetensors",
    vae: "VAE/ltx-2.5-video-vae-conv-bf16.safetensors",
    audio_vae: "VAE/ltx-2.5-audio-vae-bf16.safetensors",
};

/// DreamLite2's release: Mobile by default, as it is the faster of the two; Base is `dreamlite2_base.safetensors`
/// beside it, with the same text encoder and autoencoder.
pub struct DreamLite2Files {
    pub dit: &'static str,
    pub te: &'static str,
}
pub const DREAMLITE2: DreamLite2Files =
    DreamLite2Files { dit: "diffusion_models/DreamLite2/dreamlite2_mobile.safetensors", te: "text_encoders/qwen3.5_0.8b.safetensors" };
pub const DREAMLITE2_VAE: &str = "VAE/DreamLite2/taef2.safetensors";

pub const QWEN_IMAGE_VAE: &str = "VAE/qwen_image_vae.safetensors";
pub const FLUX1_VAE: &str = "VAE/Flux/ae.safetensors";
/// FLUX.1's second text encoder.
pub const CLIP_L: &str = "text_encoders/clip_l.safetensors";
/// SD 3's bigG text encoder.
pub const CLIP_G: &str = "text_encoders/clip_g.safetensors";
/// Where SwarmUI keeps it.
pub const SD3_VAE: &str = "VAE/OfficialStableDiffusion/sd35_vae.safetensors";
pub const FLUX2_VAE: &str = "VAE/flux2-vae.safetensors";

// Restoration, upscaling, background removal and 3D, which the CLI runs as tools.
pub const SEEDVR2_DIT: &str = "diffusion_models/SeedVR2/seedvr2_3b_int8_convrot.safetensors";
pub const SEEDVR2_VAE: &str = "VAE/SeedVR2/seedvr2_ema_vae_fp16.safetensors";
pub const RELAYVSR_DIT: &str = "diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors";
pub const RELAYVSR_VAE: &str = "VAE/relayvsr_flash_vae_x2_fp32.safetensors";
pub const AYVAE: &str = "VAE/ayvae_2d.safetensors";
pub const BIREFNET: &str = "background_removal/birefnet.safetensors";
/// The anime segmentation model SnapRef Moss masks its pictures with.
pub const ISNETIS: &str = "background_removal/isnetis.onnx";
pub const NVIDIA_VSR: &str = "upscale_models/nvidia-vfx/nvngx_vsr.dll";
pub const PIXAL3D_DIT: &str = "diffusion_models/Pixal3D/pixal3d_int8_convrot.safetensors";
pub const PIXAL3D_DINO: &str = "clip_vision/dino_v3_L_naf_fp32.safetensors";
pub const PIXAL3D_SHAPE_VAE: &str = "VAE/Pixal3D/trellis_2_shape_vae_bf16.safetensors";
pub const PIXAL3D_TEXTURE_VAE: &str = "VAE/Pixal3D/trellis_2_texture_vae_bf16.safetensors";
/// Idol (TripoSplat), which decodes with [`FLUX2_VAE`] too.
pub const IDOL_DIT: &str = "diffusion_models/idol_fp16.safetensors";
pub const IDOL_DINO: &str = "clip_vision/dino_v3_vit_h_bf16.safetensors";
pub const IDOL_DECODER: &str = "VAE/idol_decoder_fp16.safetensors";

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [Defaults; 19] = [KREA2, ANIMA, MOSS, QWEN21, QWEN_IMAGE, MING, IDEOGRAM, ZIMAGE, FLUX1, SCHNELL, CHROMA, FLUX2, FLUX2_DEV, FLUX3, SD3, SD1, SDXL, H3, H3_IMAGE];

    #[test]
    fn shift_replaces_only_a_shift() {
        assert_eq!(ANIMA.sampling_with(Some(2.0)), Some(ModelSampling::Flow { shift: 2.0 }));
        assert_eq!(KREA2.sampling_with(Some(2.0)), Some(ModelSampling::Flux { shift: 2.0 }));
        assert_eq!(KREA2.sampling_with(None), KREA2.sampling);
        assert_eq!(SD1.sampling_with(Some(2.0)), Some(ModelSampling::Discrete { zsnr: false }));
        assert_eq!(H3_IMAGE.sampling_with(Some(2.0)), None);
    }

    #[test]
    fn families_that_take_a_shift_have_one() {
        for f in ALL {
            let shifted = matches!(f.sampling, Some(ModelSampling::Flow { .. } | ModelSampling::Flux { .. }));
            assert!(!f.takes_shift || shifted, "{} takes --shift but has none", f.name);
            assert_eq!(f.sampling.is_none(), f.steps.is_none(), "{}: a grid sets the steps, and only a grid", f.name);
        }
    }
}
