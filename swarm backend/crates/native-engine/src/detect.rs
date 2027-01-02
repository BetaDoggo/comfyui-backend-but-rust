//! What a model file is: its family, or which VAE or text encoder, told from its safetensors header.

mod header;
pub(crate) use header::read_header;

use diffusion::h3;
use diffusion::pipeline::FluxArch;
use swarm_engine_api::*;

use crate::{internal, unsupported};

/// [`TextEncoderHandle::encoder_type`] of Krea 2's Qwen3-VL 4B, SwarmUI's own type.
pub(crate) const KREA_ENCODER: &str = "krea2";
/// [`TextEncoderHandle::encoder_type`] of Anima's Qwen3 0.6B; SwarmUI's own type is the generic
/// `stable_diffusion`.
pub(crate) const ANIMA_ENCODER: &str = "anima";
pub(crate) const MOSS_ENCODER: &str = "moss_image";
/// [`TextEncoderHandle::encoder_type`] of Qwen Image 2.1's Qwen3-VL 8B; SwarmUI's own type is `qwen_image`, which Qwen
/// Image 1 shares.
pub(crate) const QWEN21_ENCODER: &str = "qwen_image_2.1";
pub(crate) const MINIMAX_ENCODER: &str = "minimax";
/// [`TextEncoderHandle::encoder_type`] of Qwen-Image's Qwen2.5-VL 7B, SwarmUI's `CLIPLoader` type.
pub(crate) const QWEN_IMAGE_ENCODER: &str = "qwen_image";
/// [`TextEncoderHandle::encoder_type`] of Ming-Image's Ling encoder; SwarmUI's own type is `qwen_image`, which Qwen Image
/// shares.
pub(crate) const MING_ENCODER: &str = "ming_image";
/// [`TextEncoderHandle::encoder_type`] of Ideogram 4.6's Qwen3-VL 8B, SwarmUI's `CLIPLoader` type.
pub(crate) const IDEOGRAM_ENCODER: &str = "ideogram4";
/// [`TextEncoderHandle::encoder_type`] of a SenseNova checkpoint's text tower, which only `CheckpointLoaderSimple` hands
/// out.
pub(crate) const SENSENOVA_ENCODER: &str = "sensenova";
/// [`TextEncoderHandle::encoder_type`] of an SD 1.x or SDXL checkpoint's own CLIP text encoders, which only
/// `CheckpointLoaderSimple` hands out.
pub(crate) const SD1_ENCODER: &str = "sd1";
pub(crate) const SDXL_ENCODER: &str = "sdxl";

/// SwarmUI's types for FLUX.1's T5-XXL and CLIP-L (`DualCLIPLoader`), FLUX.2's Qwen3 (klein) or Mistral (dev), FLUX.3's Qwen3-VL 4B and
/// Z-Image's Qwen3 4B.
pub(crate) const FLUX1_ENCODER: &str = "flux";
/// Chroma's T5-XXL.
pub(crate) const CHROMA_ENCODER: &str = "chroma";
pub(crate) const FLUX2_ENCODER: &str = "flux2";
/// SD 3's CLIP-L, CLIP-G and T5-XXL, any of them: `TripleCLIPLoader` has no type of its own.
pub(crate) const SD3_ENCODER: &str = "sd3";
pub(crate) const FLUX3_ENCODER: &str = "flux3";
pub(crate) const ZIMAGE_ENCODER: &str = "lumina2";

/// LTX 2.5's Gemma 4 12B, with the projection of its states.
pub(crate) const LTX_ENCODER: &str = "ltxv";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Family {
    Krea2,
    Anima,
    Moss,
    H3,
    /// MiniMax-H3-Image: H3's transformer without audio, on its own sigma grid
    H3Image,
    /// LTX 2.5: video with sound
    Ltx,
    Qwen21,
    /// Qwen-Image, and Qwen-Image-Edit from reference latents
    QwenImage,
    /// Ming-Image: RGBA text to image
    Ming,
    /// Ideogram 4.6: Flux 2's latent, edits from reference latents
    Ideogram,
    /// SeedVR2 3B, the restoration model SwarmUI's SeedVR stage runs
    SeedVr2,
    /// RelayVSR's keyframe model (Wan 2.2 TI2V 5B), the video upscaler of the RelayVSR extension's stage
    RelayVsr,
    /// SD 1.x and SDXL base checkpoints, with their own CLIP and VAE
    Sd,
    /// SenseNova U1.6: its text tower is in the same file, and it samples pixels
    SenseNova,
    /// FLUX.1, Chroma, FLUX.2, FLUX.3, Z-Image and SD 3
    Flux(FluxArch),
}

impl Family {
    /// (latent channels, pixels per latent)
    pub(crate) fn latent(self) -> (usize, usize) {
        match self {
            Family::Moss | Family::Ideogram => (diffusion::moss::CH, 16),
            Family::Qwen21 => (diffusion::qwen21::CH, diffusion::vae21::SCALE),
            Family::Sd => (diffusion::unet::CH, 8),
            Family::SenseNova => (3, 1),
            Family::Flux(arch) => arch.latent(),
            _ => (16, 8),
        }
    }

    /// The families whose text encoders take the prompt as one piece, with images.
    pub(crate) fn one_piece(self) -> bool {
        matches!(self, Family::Krea2 | Family::Qwen21 | Family::QwenImage)
    }

    /// The families whose text encoders read SwarmTextEncodeAdvanced's images through the vision tower.
    pub(crate) fn encoder_images(self) -> bool {
        self.one_piece() || matches!(self, Family::H3 | Family::Ideogram | Family::Flux(FluxArch::Flux3))
    }

    /// The families that read reference latents.
    pub(crate) fn references(self) -> bool {
        matches!(self, Family::Krea2 | Family::Qwen21 | Family::QwenImage | Family::Ideogram) || matches!(self, Family::Flux(arch) if arch.takes_references())
    }

    /// The models that read Flux Guidance Scale.
    pub(crate) fn guidance(self) -> bool {
        matches!(self, Family::Flux(arch) if arch.takes_guidance())
    }

    /// The models whose latents are FLUX.1's VAE's.
    pub(crate) fn flux1_latent(self) -> bool {
        matches!(self, Family::Flux(arch) if !arch.flux2_vae())
    }

    /// The models of this group that take `ModelSamplingFlux`'s shift: Z-Image's is `ModelSamplingAuraFlow`'s, and SD 3's
    /// `ModelSamplingSD3`'s.
    pub(crate) fn flux_shift(self) -> bool {
        matches!(self, Family::Flux(arch) if !matches!(arch, FluxArch::ZImage | FluxArch::Sd3))
    }

    pub(crate) fn is_sd3(self) -> bool {
        self == Family::Flux(FluxArch::Sd3)
    }

    /// The models of this group that take `ModelSamplingAuraFlow`'s shift, which SwarmUI always sets on Chroma.
    pub(crate) fn flow_shift(self) -> bool {
        matches!(self, Family::Flux(FluxArch::ZImage | FluxArch::Chroma))
    }

    /// The families whose tokenizers read ComfyUI's `(word:1.2)` weights: CLIP's, and T5's on FLUX.1, Chroma and SD 3.
    pub(crate) fn weights_syntax(self) -> bool {
        self == Family::Sd || matches!(self, Family::Flux(arch) if arch.t5())
    }
}

/// True for a MOSS Image or Anima file whose blocks are floats or fp8, which are quantized as they load, or run in bf16
/// with `--no-quant`.
pub(crate) fn has_float_blocks(file: &ModelFile, family: Family) -> EngineResult<bool> {
    if !matches!(family, Family::Moss | Family::Anima) {
        return Ok(false);
    }
    let h = read_header(&file.path).map_err(internal)?;
    if diffusion::refrain::is_refrain(|k| h.get(k).is_some()) {
        // its FP8 file is read as bf16
        return Ok(true);
    }
    let name = match diffusion::anima::is_anima(|k| h.get(k).is_some()) {
        true => "blocks.0.mlp.layer1.weight".to_string(),
        false => format!("layers.0.proj.{}.weight", diffusion::moss::first_qkv(|k| h.get(k).is_some())),
    };
    Ok(!matches!(h[name]["dtype"].as_str(), Some("I8" | "U8")))
}

/// Refuses a file whose layer `name` isn't in a format the engine reads. The rest of its layers are checked as it loads.
fn check_format(file: &ModelFile, h: &serde_json::Value, model: &str, name: &str) -> EngineResult<()> {
    let dtype = h[format!("{name}.weight")]["dtype"].as_str().unwrap_or("no");
    match diffusion::formats::refused(dtype, |side| h.get(format!("{name}.{side}")).is_some()) {
        Some(why) => Err(unsupported(format!("{}: {model} with {why}", file.name))),
        None => Ok(()),
    }
}

/// The file's architecture. Refuses other models and formats before any weights are touched.
pub(crate) fn check_dit(file: &ModelFile) -> EngineResult<Family> {
    if h3::is_hyperflow_diffusers(&file.path) {
        return Err(unsupported(format!("{}: {}", file.name, h3::HYPERFLOW_DIFFUSERS)));
    }
    if let Some(c) = h3::hyperflow_config(&file.path) {
        if c["quantization"]["method"] != "int8_convrot" {
            return Err(unsupported(format!("{}: this backend only runs the int8 ConvRot HyperFlow H3 Flash release", file.name)));
        }
        return Ok(Family::H3);
    }
    let h = read_header(&file.path).map_err(|e| unsupported(format!("{}: not a readable safetensors file ({e})", file.name)))?;
    if diffusion::seedvr::is_seedvr2_7b(|k| h.get(k).is_some()) {
        return Err(unsupported(format!("{}: SeedVR2 7B (this backend runs the 3B)", file.name)));
    }
    if diffusion::seedvr::is_seedvr2(|k| h.get(k).is_some()) {
        check_format(file, &h, "SeedVR2 3B", "blocks.0.attn.proj_qkv.vid")?;
        return Ok(Family::SeedVr2);
    }
    if diffusion::relayvsr::is_relayvsr(|k| h.get(k).is_some()) {
        check_format(file, &h, "RelayVSR", "blocks.0.self_attn.q")?;
        return Ok(Family::RelayVsr);
    }
    if diffusion::qwen21::is_qwen21(|k| h.get(k).is_some()) {
        check_format(file, &h, "Qwen Image 2.1", "transformer_blocks.0.img_mlp.gate_up")?;
        return Ok(Family::Qwen21);
    }
    if diffusion::sensenova::is_sensenova(|k| h.get(k).is_some()) {
        check_format(file, &h, "SenseNova U1.6", "language_model.model.layers.0.self_attn.q_proj_mot_gen")?;
        return Ok(Family::SenseNova);
    }
    if diffusion::refrain::is_refrain(|k| h.get(k).is_some()) {
        let dt = &h["shared.net.blocks.0.mlp.layer1.weight"]["dtype"];
        if dt != "BF16" && dt != "F8_E4M3" {
            return Err(unsupported(format!("{}: this backend only runs Refrain's BF16 and FP8 files", file.name)));
        }
        return Ok(Family::Anima);
    }
    if diffusion::anima::is_anima(|k| h.get(k).is_some()) {
        check_format(file, &h, "Anima", "blocks.0.mlp.layer1")?;
        return Ok(Family::Anima);
    }
    if diffusion::moss::is_moss(|k| h.get(k).is_some()) {
        let qkv = format!("layers.0.proj.{}", diffusion::moss::first_qkv(|k| h.get(k).is_some()));
        check_format(file, &h, "MOSS Image", &qkv)?;
        return Ok(Family::Moss);
    }
    if diffusion::ming::is_ming(|k| h.get(k).and_then(|t| t["shape"][0].as_u64()).map(|n| n as usize)) {
        check_format(file, &h, "Ming-Image", "layers.0.attention.qkv")?;
        return Ok(Family::Ming);
    }
    if diffusion::ideogram::is_ideogram(|k| h.get(k).is_some()) {
        if !diffusion::ideogram::is_46(|k| h.get(k).is_some()) {
            return Err(unsupported(format!("{}: Ideogram 4.0 (this backend runs Ideogram 4.6)", file.name)));
        }
        check_format(file, &h, "Ideogram 4.6", "layers.0.attention.qkv")?;
        return Ok(Family::Ideogram);
    }
    let shape = |k: &str| h.get(k)?["shape"].as_array()?.iter().map(|n| n.as_u64().map(|n| n as usize)).collect::<Option<Vec<_>>>();
    if diffusion::qwenimage::Config::detect(shape).map_err(|e| unsupported(format!("{}: {e}", file.name)))?.is_some() {
        check_format(file, &h, "Qwen-Image", "transformer_blocks.0.attn.to_q")?;
        return Ok(Family::QwenImage);
    }
    if let Some(arch) = FluxArch::detect(shape).map_err(|e| unsupported(format!("{}: {e}", file.name)))? {
        check_format(file, &h, arch.defaults().name, match arch {
            FluxArch::ZImage => "layers.0.attention.qkv",
            FluxArch::Flux3 => "single_blocks.0.attn_out",
            FluxArch::Sd3 => "joint_blocks.0.x_block.attn.qkv",
            _ => "double_blocks.0.img_attn.qkv",
        })?;
        return Ok(Family::Flux(arch));
    }
    if diffusion::pipeline::is_sd(|k| h.get(k).is_some()) {
        sd_is_xl(file, &h)?;
        return Ok(Family::Sd);
    }
    if h3::is_h3_image(|k| h.get(k).is_some()) {
        let q = "blocks.0.attn.qkv_proj";
        check_format(file, &h, "MiniMax-H3-Image", q)?;
        // NVFP4 has both its scales
        if h[format!("{q}.weight")]["dtype"] == "U8" && h.get(format!("{q}.weight_s_rel")).is_none()
            && !(h[format!("{q}.weight_scale")]["dtype"] == "F8_E4M3" && h[format!("{q}.weight_scale_2")]["dtype"] == "F32") {
            return Err(unsupported(format!("{}: MiniMax-H3-Image in NVFP4 without its scales", file.name)));
        }
        return Ok(Family::H3Image);
    }
    if h3::is_nvfp4(|k| h.get(k).is_some()) {
        return Ok(Family::H3);
    }
    if h3::is_h3(|k| h.get(k).is_some()) {
        check_format(file, &h, "MiniMax H3", "blocks.0.attn.qkv_proj")?;
        return Ok(Family::H3);
    }
    if diffusion::ltx::is_ltx25(|k| h.get(k).is_some()) {
        check_format(file, &h, "LTX 2.5", "transformer_blocks.0.attn1.to_q")?;
        return Ok(Family::Ltx);
    }
    if diffusion::ltx::is_other_ltx(|k| h.get(k).is_some()) {
        return Err(unsupported(format!("{}: {}", file.name, diffusion::ltx::OTHER)));
    }
    if wegen2_file(&file.path) {
        return Err(unsupported(format!(
            "{}: WeGen2 runs only through its own node, WeGen2ImageGenerate. In SwarmUI, install the WeGen2 extension (swarm backend/wegen2-extension), which sends it for this model",
            file.name
        )));
    }
    if magi2_file(&file.path) {
        if diffusion::magi2::is_locked() {
            return Err(unsupported(format!("{}: {}", file.name, diffusion::magi2::LOCKED)));
        }
        return Err(unsupported(format!(
            "{}: MAGI-2 runs only through its own node, Magi2Generate. In SwarmUI, install the MAGI-2 extension (swarm backend/magi2-extension), which sends it for this model",
            file.name
        )));
    }
    if beers_file(&file.path) {
        return Err(unsupported(format!(
            "{}: Beers-CPT runs only through its own node, BeersImageGenerate. In SwarmUI, install the Beers extension (swarm backend/beers-extension), which sends it for this model",
            file.name
        )));
    }
    if dreamlite2_file(&file.path) {
        return Err(unsupported(format!(
            "{}: DreamLite2 runs only through its own node, DreamLite2Generate. In SwarmUI, install the DreamLite2 extension (swarm backend/dreamlite2-extension), which sends it for this model",
            file.name
        )));
    }
    if !diffusion::dit::is_krea2(|k| h.get(k).is_some()) {
        return Err(unsupported(format!("{}: this backend only runs Krea 2, Anima, MOSS Image, Qwen-Image, Qwen Image 2.1, Ming-Image, Ideogram 4.6, Z-Image, SD 3.5 Medium, FLUX.1, Chroma, FLUX.2 klein and dev, FLUX.3, SenseNova U1.6, SD 1.x, SDXL, LTX 2.5, MiniMax H3 and MiniMax-H3-Image models", file.name)));
    }
    check_format(file, &h, "Krea 2", "blocks.0.attn.gate")?;
    Ok(Family::Krea2)
}

/// Whether an SD checkpoint is SDXL (else SD 1.x), from its header: float or fp8 weights, quantized to int8 here unless the
/// server runs with `--no-quant`. SD 2.x, the SDXL refiner, inpainting UNets are refused.
fn sd_is_xl(file: &ModelFile, h: &serde_json::Value) -> EngineResult<bool> {
    if !diffusion::unet::is_unet(|k| h.get(k).is_some()) {
        return Err(unsupported(format!("{}: no SD UNet", file.name)));
    }
    let conv_in = &h["input_blocks.0.0.weight"];
    let dtype = conv_in["dtype"].as_str().unwrap_or("?");
    if !matches!(dtype, "F16" | "BF16" | "F32" | "F8_E4M3" | "F8_E5M2") {
        return Err(unsupported(format!("{}: {dtype} SD weights (this backend runs fp16, bf16, fp32 or fp8 SD 1.x and SDXL checkpoints, and quantizes them to int8 itself)", file.name)));
    }
    if conv_in["shape"][1] != 4 {
        return Err(unsupported(format!("{}: a UNet that takes {} input channels (inpainting and instruct models)", file.name, conv_in["shape"][1])));
    }
    let keys = h.as_object().map(|o| o.iter()).into_iter().flatten();
    let context = keys.filter(|(k, _)| k.ends_with("attn2.to_k.weight")).find_map(|(_, t)| t["shape"][1].as_u64());
    let adm = h.get("label_emb.0.0.weight").and_then(|t| t["shape"][1].as_u64());
    diffusion::unet::prediction(|k| h.get(k).is_some()).map_err(|why| unsupported(format!("{}: {why}", file.name)))?;
    match (context, adm) {
        (Some(768), None) => Ok(false),
        (Some(2048), Some(2816)) => Ok(true),
        _ => Err(unsupported(format!("{}: this UNet (this backend runs SD 1.x and SDXL base models, not SD 2.x, the SDXL refiner or others)", file.name))),
    }
}

/// [`sd_is_xl`] of a file.
pub(crate) fn sd_file_is_xl(file: &ModelFile) -> EngineResult<bool> {
    sd_is_xl(file, &*read_header(&file.path).map_err(internal)?)
}

/// Whether an SD checkpoint's schedule has a zero terminal SNR.
pub(crate) fn sd_file_is_zsnr(file: &ModelFile) -> EngineResult<bool> {
    let h = read_header(&file.path).map_err(internal)?;
    Ok(diffusion::unet::prediction(|k| h.get(k).is_some()).map_err(unsupported)?.zsnr)
}

/// An SD 1.x or SDXL VAE, alone or in a checkpoint: the 4-channel latent's decoder.
pub(crate) fn is_sd_vae(file: &ModelFile) -> bool {
    read_header(&file.path).is_ok_and(|h| {
        diffusion::sdvae::key_prefix(|k| h.get(k).is_some()).is_some_and(|p| h[format!("{p}decoder.conv_in.weight")]["shape"][1] == 4)
    })
}

/// FLUX.1's VAE, alone or in a checkpoint: SD's with a 16-channel latent.
pub(crate) fn is_flux1_vae(file: &ModelFile) -> bool {
    read_header(&file.path).is_ok_and(|h| {
        diffusion::sdvae::key_prefix(|k| h.get(k).is_some()).is_some_and(|p| h[format!("{p}decoder.conv_in.weight")]["shape"][1] == diffusion::sdvae::FLUX_Z)
    })
}

/// Whether a file has T5-XXL's encoder.
pub(crate) fn has_t5(file: &ModelFile) -> bool {
    diffusion::st::SafeTensors::open(&file.path).is_ok_and(|s| diffusion::t5::prefix(s.tensors.keys(), |k| s.info(k).ok().map(|i| i.shape.clone())).is_some())
}

/// FLUX.1's text encoders among `files`, as (T5-XXL, CLIP-L). One checkpoint can hold both.
pub(crate) fn flux1_encoders(files: &[ModelFile]) -> Option<[ModelFile; 2]> {
    let clip = |f: &&ModelFile| diffusion::st::SafeTensors::open(&f.path).is_ok_and(|s| diffusion::clip::has_clip_l(&s));
    Some([files.iter().find(|f| has_t5(f))?.clone(), files.iter().find(clip)?.clone()])
}

/// SD 3's text encoders among `files`, in any order, as [CLIP-L, CLIP-G, T5-XXL]. One checkpoint can hold several; a file
/// without any, or two of the same, is refused.
pub(crate) fn sd3_encoders(files: &[ModelFile]) -> EngineResult<[Option<std::path::PathBuf>; 3]> {
    let mut out = [None, None, None];
    for f in files {
        let held = diffusion::pipeline::sd3_encoders(&diffusion::st::SafeTensors::open(&f.path).map_err(internal)?);
        if held == [false; 3] {
            return Err(unsupported(format!("{} as SD 3's text encoder, which should be CLIP-L, CLIP-G or T5-XXL", f.name)));
        }
        for (slot, name) in out.iter_mut().zip(["CLIP-L", "CLIP-G", "T5-XXL"]).zip(held).filter(|x| x.1).map(|x| x.0) {
            if slot.replace(f.path.clone()).is_some() {
                return Err(unsupported(format!("two files with SD 3's {name}")));
            }
        }
    }
    Ok(out)
}

/// The FLUX.2 model whose text encoder `file` is: dev's is Mistral Small 3, and `CLIPLoader` has one type for both.
pub(crate) fn flux2_encoder(file: &ModelFile) -> FluxArch {
    let mistral = read_header(&file.path).is_ok_and(|h| {
        diffusion::te::is_mistral3(|k| h.get(k)?["shape"].as_array()?.iter().map(|n| n.as_u64().map(|n| n as usize)).collect())
    });
    if mistral { FluxArch::Flux2Dev } else { FluxArch::Klein }
}

/// Refuses a file that isn't the Qwen3 (or, for FLUX.2 dev, Mistral) text encoder `arch` reads: the 4B, the 8B too on FLUX.2 klein, and on FLUX.3 the 4B
/// with a vision tower.
pub(crate) fn check_qwen3(file: &ModelFile, arch: FluxArch) -> EngineResult<()> {
    let h = read_header(&file.path).map_err(internal)?;
    if arch == FluxArch::Flux2Dev {
        if flux2_encoder(file) != arch {
            return Err(unsupported(format!("{} as FLUX.2 dev's text encoder, which should be Mistral Small 3", file.name)));
        }
        if h.get("tekken_model").is_none() {
            return Err(unsupported(format!("{}: it has no tokenizer (tekken_model): use a Mistral file made for ComfyUI", file.name)));
        }
        return check_format(file, &h, "Mistral", "model.layers.0.self_attn.q_proj");
    }
    let pre = ["model.language_model.", "model."].into_iter().find(|p| h.get(format!("{p}layers.0.self_attn.q_norm.weight")).is_some());
    let width = pre.and_then(|p| h[format!("{p}layers.0.input_layernorm.weight")]["shape"][0].as_u64());
    let vision = ["model.visual.", "visual."].iter().any(|p| h.get(format!("{p}deepstack_merger_list.0.linear_fc1.weight")).is_some());
    let (fits, wanted) = match arch {
        FluxArch::Flux3 => (width == Some(2560) && vision, "the Qwen3-VL 4B"),
        FluxArch::Klein => (matches!(width, Some(2560 | 4096)) && !vision, "a Qwen3 4B, the 8B for klein 9B, or Mistral Small 3 for FLUX.2 dev"),
        _ => (width == Some(2560) && !vision, "the Qwen3 4B"),
    };
    if !fits {
        return Err(unsupported(format!("{} as {}'s text encoder, which should be {wanted}", file.name, arch.defaults().name)));
    }
    check_format(file, &h, "Qwen3", &format!("{}layers.0.self_attn.q_proj", pre.unwrap()))
}

/// Qwen Image 2.1's `CLIPLoader` type is Qwen Image 1's `qwen_image`; this tells the Qwen3-VL 8B by its shape and its
/// vision tower.
pub(crate) fn is_qwen3vl_8b(file: &ModelFile) -> bool {
    read_header(&file.path).is_ok_and(|h| {
        h["model.layers.0.input_layernorm.weight"]["shape"][0] == 4096 && h.get("model.visual.deepstack_merger_list.0.linear_fc1.weight").is_some()
    })
}

/// The Qwen3-VL 8B in a format the encoder reads. Anything else is refused here before any weights are read.
pub(crate) fn check_qwen3vl_8b(file: &ModelFile) -> EngineResult<()> {
    let h = read_header(&file.path).map_err(internal)?;
    check_format(file, &h, "Qwen3-VL 8B", "model.layers.0.self_attn.q_proj")
}

/// Qwen-Image's text encoder, the Qwen2.5-VL 7B.
pub(crate) fn is_qwen25vl(file: &ModelFile) -> bool {
    read_header(&file.path).is_ok_and(|h| {
        diffusion::qwen25vl::is_qwen25vl(|k| h.get(k)?["shape"].as_array()?.iter().map(|n| n.as_u64().map(|n| n as usize)).collect())
    })
}

/// Refuses a Qwen2.5-VL 7B in a format the encoder doesn't read.
pub(crate) fn check_qwen25vl(file: &ModelFile) -> EngineResult<()> {
    let h = read_header(&file.path).map_err(internal)?;
    check_format(file, &h, "Qwen2.5-VL 7B", "model.layers.0.self_attn.q_proj")
}

/// Ming-Image's text encoder, whose `CLIPLoader` type is `qwen_image` too.
pub(crate) fn is_ming_te(file: &ModelFile) -> bool {
    read_header(&file.path).is_ok_and(|h| diffusion::mingte::is_ming_te(|k| h.get(k).is_some()))
}

/// Ming-Image's VAE: Wan 2.1's with alpha.
pub(crate) fn is_ming_vae(file: &ModelFile) -> bool {
    read_header(&file.path).is_ok_and(|h| {
        h.get("decoder.upsamples.0.residual.2.weight").is_some() && h["decoder.head.2.weight"]["shape"].as_array().is_some_and(|s| s.len() == 5 && s[0] == 4)
    })
}

/// Qwen Image 2.1's VAE: the Wan 2.2 layout with a one-frame kernel.
pub(crate) fn is_qwen21_vae(file: &ModelFile) -> bool {
    read_header(&file.path).is_ok_and(|h| {
        h.get("decoder.upsamples.0.upsamples.0.residual.2.weight").is_some() && h["decoder.head.2.weight"]["shape"].as_array().is_some_and(|s| s.len() == 5 && s[2] == 1)
    })
}

/// Anima's `CLIPLoader` type is the generic `stable_diffusion`; this tells its encoder by shape.
pub(crate) fn is_qwen3_600m(file: &ModelFile) -> bool {
    read_header(&file.path).is_ok_and(|h| h["model.layers.0.input_layernorm.weight"]["shape"][0] == 1024)
}

/// True for an H3 VAE file with the encoder, which both the video and the image VAE carry.
pub(crate) fn has_h3_encoder(file: &ModelFile) -> bool {
    is_h3_vae(file) && read_header(&file.path).is_ok_and(|h| h.get("encoder.conv_in.weight").is_some())
}

/// True for H3's audio VAE with its encoder.
pub(crate) fn has_h3_audio_encoder(file: &ModelFile) -> bool {
    read_header(&file.path).is_ok_and(|h| h.get("pre_block.attn.zero_k_bias").is_some() && h.get("encoder.block.0.weight").is_some())
}

/// Whether `path` is a converted Nemotron-Labs-Image file, from its header alone.
pub(crate) fn nemotron_file(path: &std::path::Path) -> bool {
    diffusion::st::SafeTensors::open(path).is_ok_and(|s| s.metadata.get("nemotron_image").is_some_and(|f| f == diffusion::nemotron::FORMAT))
}

/// Whether `path` is a converted WeGen2 file, from its header alone.
pub(crate) fn wegen2_file(path: &std::path::Path) -> bool {
    diffusion::st::SafeTensors::open(path).is_ok_and(|s| s.metadata.get("wegen2").is_some_and(|f| f == diffusion::wegen2::FORMAT))
}

/// Whether `path` is MAGI-2 cut down to one set of experts, from its header alone.
pub(crate) fn magi2_file(path: &std::path::Path) -> bool {
    diffusion::st::SafeTensors::open(path).is_ok_and(|s| diffusion::magi2::is_magi2(&s))
}

/// Whether `path` is either shard of Beers-CPT, from the headers of it and the shards beside it.
pub(crate) fn beers_file(path: &std::path::Path) -> bool {
    diffusion::st::SafeTensors::open_shards(path).is_ok_and(|s| diffusion::beers::is_beers(|k| s.has(k)))
}

/// Whether `path` is DreamLite2's transformer, from its header alone.
pub(crate) fn dreamlite2_file(path: &std::path::Path) -> bool {
    diffusion::st::SafeTensors::open(path).is_ok_and(|s| diffusion::dreamlite2::is_dreamlite2(&s))
}

// Text catalog requests ask several questions about each encoder. Validate
// the mapped tensors once, then retain only the answers, never the mapping.
#[derive(Clone, Copy, Default)]
struct TextCapabilities {
    writes: bool,
    thinks: bool,
    tipo: bool,
}

static TEXT: header::Cache<TextCapabilities> = header::Cache::new(256, 256 * std::mem::size_of::<TextCapabilities>());

pub(crate) fn clear_header_cache() {
    header::clear_header_cache();
    TEXT.clear();
}

fn text_capabilities(file: &ModelFile) -> TextCapabilities {
    TEXT.load(&file.path, |handle, _| {
        let st = diffusion::st::SafeTensors::from_file(handle)?;
        let caps = TextCapabilities {
            writes: diffusion::textgen::writes_text(&st),
            thinks: diffusion::qwen35gen::writes_text(&st),
            tipo: diffusion::tipo::is_tipo(&st),
        };
        Ok((caps, std::mem::size_of::<TextCapabilities>()))
    }).map(|caps| *caps).unwrap_or_default()
}

pub(crate) fn writes_text(file: &ModelFile) -> bool {
    text_capabilities(file).writes
}

pub(crate) fn is_tipo(file: &ModelFile) -> bool {
    text_capabilities(file).tipo
}

pub(crate) fn thinks(file: &ModelFile) -> bool {
    text_capabilities(file).thinks
}

/// True for MiniMax H3's video or audio VAE, which load when they decode.
pub(crate) fn is_h3_vae(file: &ModelFile) -> bool {
    read_header(&file.path).is_ok_and(|h| h.get("decoder.transformer_blocks.0.scale1").is_some() || h.get("pre_block.attn.zero_k_bias").is_some())
}

/// True for LTX 2.5's video or audio VAE, which load when they're used.
pub(crate) fn is_ltx_vae(file: &ModelFile) -> bool {
    diffusion::st::SafeTensors::open(&file.path).is_ok_and(|s| diffusion::ltxvae::is_video_vae(&s) || diffusion::ltxvae::is_audio_vae(&s))
}

/// True for SeedVR2's VAE.
pub(crate) fn is_seedvr2_vae(file: &ModelFile) -> bool {
    read_header(&file.path).is_ok_and(|h| diffusion::seedvr::is_seedvr2_vae(|k| h.get(k).is_some()))
}

/// True for RelayVSR's Flash decoder.
pub(crate) fn is_relayvsr_vae(file: &ModelFile) -> bool {
    read_header(&file.path).is_ok_and(|h| diffusion::relayvsr::is_flash(|k| h.get(k).is_some()))
}

/// A file's safetensors metadata, empty if it has none or can't be read.
pub(crate) fn metadata(file: &ModelFile) -> std::collections::HashMap<String, String> {
    let read = |h: &serde_json::Value| h.get("__metadata__").and_then(|m| serde_json::from_value(m.clone()).ok());
    read_header(&file.path).ok().and_then(|h| read(&h)).unwrap_or_default()
}

/// True for AyVAE, which Steppe's nodes encode and decode with.
pub(crate) fn is_ayvae(file: &ModelFile) -> bool {
    diffusion::ayvae::is_ayvae(&metadata(file))
}

/// True for the Flux 2 VAE, which MOSS Image uses.
pub(crate) fn is_flux2_vae(file: &ModelFile) -> bool {
    read_header(&file.path).is_ok_and(|h| h.get("bn.running_mean").is_some())
}

#[cfg(test)]
mod tests;

/// Check the same header as the loader. Only look for special workflows
/// after standard detection fails, so ordinary prompts hit the header cache.
pub(crate) fn inspect(file: &ModelFile, refusal: impl Fn(&str) -> Option<String>) -> EngineResult<ModelCompatibility> {
    use diffusion::families as f;
    let mut result = ModelCompatibility { family: "", defaults: vec![], extension: None, notes: vec![] };
    let family = match check_dit(file) {
        Ok(family) => family,
        Err(err) => {
            let (name, extension) = if wegen2_file(&file.path) {
                if let Some(reason) = refusal("WeGen2ImageLoad") {
                    return Err(unsupported(reason));
                }
                ("WeGen2", "wegen2")
            } else if magi2_file(&file.path) {
                if let Some(reason) = refusal("Magi2Load") {
                    return Err(unsupported(reason));
                }
                result.defaults.extend([f::MAGI2.te, f::MAGI2.vae, f::MAGI2.audio_vae]);
                ("MAGI-2", "magi2")
            } else if nemotron_file(&file.path) {
                ("Nemotron-Labs-Image", "nemotron")
            } else if dreamlite2_file(&file.path) {
                result.defaults.extend([f::DREAMLITE2.te, f::DREAMLITE2_VAE]);
                ("DreamLite2", "dreamlite2")
            } else if beers_file(&file.path) {
                ("Beers-CPT", "beers")
            } else {
                return Err(err);
            };
            result.family = name;
            result.extension = Some(extension);
            return Ok(result);
        }
    };
    let defaults = match family {
        Family::Krea2 => f::KREA2,
        Family::Anima => f::ANIMA,
        Family::Moss => f::MOSS,
        Family::Qwen21 => f::QWEN21,
        Family::QwenImage => f::QWEN_IMAGE,
        Family::Ming => f::MING,
        Family::Ideogram => f::IDEOGRAM,
        Family::Flux(arch) => {
            if arch.clip_l() {
                result.defaults.push(f::CLIP_L);
            }
            let mut d = *arch.defaults();
            if arch == FluxArch::Sd3 {
                // a checkpoint can hold its text encoders and VAE
                if sd3_encoders(std::slice::from_ref(file)).is_ok() {
                    d.te = None;
                } else {
                    result.defaults.extend([f::CLIP_L, f::CLIP_G]);
                }
                d.vae = d.vae.filter(|_| !is_flux1_vae(file));
            }
            d
        }
        Family::H3 => {
            result.defaults.push(f::H3_AUDIO_VAE);
            f::H3
        }
        Family::H3Image => f::H3_IMAGE,
        Family::Ltx => {
            result.family = "LTX 2.5";
            result.defaults.extend([f::LTX.te, f::LTX.vae, f::LTX.audio_vae]);
            return Ok(result);
        }
        Family::Sd => {
            let xl = sd_file_is_xl(file)?;
            let st = diffusion::st::SafeTensors::open(&file.path).map_err(internal)?;
            if !diffusion::clip::has_clip_l(&st) || (xl && !diffusion::clip::has_clip_g(&st)) {
                result.notes.push("Select a checkpoint with its CLIP text encoders.");
            }
            if !is_sd_vae(file) {
                result.notes.push("Select an external SD VAE.");
            }
            if xl { f::SDXL } else { f::SD1 }
        }
        Family::SenseNova => {
            result.family = "SenseNova U1.6";
            return Ok(result);
        }
        Family::SeedVr2 => {
            result.family = "SeedVR2 3B";
            result.defaults.push(f::SEEDVR2_VAE);
            result.notes.push("Use the SeedVR restoration stage.");
            return Ok(result);
        }
        Family::RelayVsr => {
            if let Some(reason) = refusal("RelayVSRConditioning") {
                return Err(unsupported(reason));
            }
            result.family = "RelayVSR";
            result.notes.push("Use the RelayVSR stage with the matching scale decoder.");
            return Ok(result);
        }
    };
    result.family = defaults.name;
    if family == Family::Anima {
        let header = read_header(&file.path).map_err(internal)?;
        if diffusion::refrain::is_refrain(|key| header.get(key).is_some()) {
            result.family = "Refrain";
            result.notes.push("Use the Refrain extension for SwarmUI model detection and reference controls.");
        }
    }
    result.defaults.extend(defaults.te);
    result.defaults.extend(defaults.vae);
    Ok(result)
}
