//! What a model file is: its family, or which VAE or text encoder, told from its safetensors header.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use diffusion::h3;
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Family {
    Krea2,
    Anima,
    Moss,
    H3,
    /// MiniMax-H3-Image: H3's transformer without audio, on its own sigma grid
    H3Image,
    Qwen21,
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
}

impl Family {
    /// (latent channels, pixels per latent)
    pub(crate) fn latent(self) -> (usize, usize) {
        match self {
            Family::Moss | Family::Ideogram => (diffusion::moss::CH, 16),
            Family::Qwen21 => (diffusion::qwen21::CH, diffusion::vae21::SCALE),
            Family::Sd => (diffusion::unet::CH, 8),
            Family::SenseNova => (3, 1),
            _ => (16, 8),
        }
    }

    /// The families whose text encoders take the prompt as one piece, with images.
    pub(crate) fn one_piece(self) -> bool {
        matches!(self, Family::Krea2 | Family::Qwen21)
    }

    /// The families whose text encoders read SwarmTextEncodeAdvanced's images through the vision tower.
    pub(crate) fn encoder_images(self) -> bool {
        self.one_piece() || matches!(self, Family::H3 | Family::Ideogram)
    }

    /// The families that read reference latents.
    pub(crate) fn references(self) -> bool {
        matches!(self, Family::Krea2 | Family::Qwen21 | Family::Ideogram)
    }
}

/// The safetensors header, as JSON. Family checks ask for the same files' headers on every request, so parsed headers
/// are kept, each until its file's size or modification time changes.
pub(crate) fn read_header(path: &Path) -> anyhow::Result<Arc<serde_json::Value>> {
    type Key = (PathBuf, u64, Option<std::time::SystemTime>);
    static CACHE: Mutex<Vec<(Key, Arc<serde_json::Value>)>> = Mutex::new(Vec::new());
    const KEEP: usize = 32;
    let mut f = std::fs::File::open(path)?;
    let meta = f.metadata()?;
    let key: Key = (path.to_path_buf(), meta.len(), meta.modified().ok());
    if let Some((_, h)) = CACHE.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|(k, _)| *k == key) {
        return Ok(h.clone());
    }
    let mut n = [0u8; 8];
    f.read_exact(&mut n)?;
    let mut h = vec![0u8; diffusion::st::header_len(n, meta.len())?];
    f.read_exact(&mut h)?;
    let h = Arc::new(serde_json::from_slice(&h)?);
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    cache.retain(|(k, _)| k.0 != key.0);
    if cache.len() >= KEEP {
        cache.remove(0);
    }
    cache.push((key, Arc::clone(&h)));
    Ok(h)
}

/// True for a MOSS Image or Anima file whose blocks are bf16, which are quantized as they load.
pub(crate) fn has_bf16_blocks(file: &ModelFile, family: Family) -> EngineResult<bool> {
    if !matches!(family, Family::Moss | Family::Anima) {
        return Ok(false);
    }
    let h = read_header(&file.path).map_err(internal)?;
    if diffusion::refrain::is_refrain(|k| h.get(k).is_some()) {
        // its FP8 file is read as bf16
        return Ok(true);
    }
    let scale = match diffusion::anima::key_prefix(|k| h.get(k).is_some()) {
        Some(p) => format!("{p}blocks.0.mlp.layer1.weight_scale"),
        None => format!("layers.0.proj.{}.weight_scale", diffusion::moss::first_qkv(|k| h.get(k).is_some())),
    };
    Ok(h.get(scale).is_none())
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
        return Err(unsupported(format!("{}: SeedVR2 7B (this backend runs the 3B int8 ConvRot release)", file.name)));
    }
    if diffusion::seedvr::is_seedvr2(|k| h.get(k).is_some()) {
        if h.get("blocks.0.attn.proj_qkv.vid.weight_scale").is_none() || h["blocks.0.attn.proj_qkv.vid.weight"]["dtype"] != "I8" {
            return Err(unsupported(format!("{}: this backend only runs the int8 ConvRot SeedVR2 3B release", file.name)));
        }
        return Ok(Family::SeedVr2);
    }
    if let Some(p) = diffusion::relayvsr::key_prefix(|k| h.get(k).is_some()) {
        if h.get(format!("{p}blocks.0.self_attn.q.weight_scale")).is_none() || h[format!("{p}blocks.0.self_attn.q.weight")]["dtype"] != "I8" {
            return Err(unsupported(format!("{}: this backend only runs the int8 ConvRot RelayVSR releases", file.name)));
        }
        return Ok(Family::RelayVsr);
    }
    if let Some(p) = diffusion::qwen21::key_prefix(|k| h.get(k).is_some()) {
        if h.get(format!("{p}transformer_blocks.0.img_mlp.gate_up.weight_scale")).is_none() {
            return Err(unsupported(format!("{}: this backend only runs int8 ConvRot Qwen Image 2.1 checkpoints", file.name)));
        }
        return Ok(Family::Qwen21);
    }
    if let Some(p) = diffusion::sensenova::key_prefix(|k| h.get(k).is_some()) {
        let q = &h[format!("{p}language_model.model.layers.0.self_attn.q_proj_mot_gen.weight")];
        if !p.is_empty() || q["dtype"] != "I8" || h.get(format!("{p}language_model.model.layers.0.self_attn.q_proj_mot_gen.weight_scale")).is_none() {
            return Err(unsupported(format!("{}: this backend only runs the int8 ConvRot SenseNova U1.6 release, as published", file.name)));
        }
        return Ok(Family::SenseNova);
    }
    if diffusion::refrain::is_refrain(|k| h.get(k).is_some()) {
        let dt = &h["shared.net.blocks.0.mlp.layer1.weight"]["dtype"];
        if dt != "BF16" && dt != "F8_E4M3" {
            return Err(unsupported(format!("{}: this backend only runs Refrain's BF16 and FP8 files", file.name)));
        }
        return Ok(Family::Anima);
    }
    if let Some(p) = diffusion::anima::key_prefix(|k| h.get(k).is_some()) {
        let bf16 = h[format!("{p}blocks.0.mlp.layer1.weight")]["dtype"] == "BF16";
        if h.get(format!("{p}blocks.0.mlp.layer1.weight_scale")).is_none() && !bf16 {
            return Err(unsupported(format!("{}: this backend only runs int8 ConvRot or bf16 Anima checkpoints", file.name)));
        }
        return Ok(Family::Anima);
    }
    if diffusion::moss::is_moss(|k| h.get(k).is_some()) {
        let qkv = format!("layers.0.proj.{}", diffusion::moss::first_qkv(|k| h.get(k).is_some()));
        let bf16 = h.get(format!("{qkv}.weight")).and_then(|t| t.get("dtype")).is_some_and(|d| d == "BF16");
        if h.get(format!("{qkv}.weight_scale")).is_none() && !bf16 {
            return Err(unsupported(format!("{}: this backend only runs int8 ConvRot or bf16 MOSS Image checkpoints", file.name)));
        }
        return Ok(Family::Moss);
    }
    if diffusion::ming::is_ming(|k| h.get(k).and_then(|t| t["shape"][0].as_u64()).map(|n| n as usize)) {
        if h.get("layers.0.attention.qkv.weight_scale").is_none() || h["layers.0.attention.qkv.weight"]["dtype"] != "I8" {
            return Err(unsupported(format!("{}: this backend only runs int8 ConvRot Ming-Image checkpoints", file.name)));
        }
        return Ok(Family::Ming);
    }
    if diffusion::ideogram::is_ideogram(|k| h.get(k).is_some()) {
        if !diffusion::ideogram::is_46(|k| h.get(k).is_some()) {
            return Err(unsupported(format!("{}: Ideogram 4.0 (this backend runs Ideogram 4.6)", file.name)));
        }
        let qkv = &h["layers.0.attention.qkv.weight"]["dtype"];
        if !(qkv == "I8" && h.get("layers.0.attention.qkv.weight_scale").is_some() || qkv == "BF16") {
            return Err(unsupported(format!("{}: this backend only runs int8 ConvRot or bf16 Ideogram 4.6 checkpoints", file.name)));
        }
        return Ok(Family::Ideogram);
    }
    if diffusion::pipeline::is_sd(|k| h.get(k).is_some()) {
        sd_is_xl(file, &h)?;
        return Ok(Family::Sd);
    }
    if h3::is_h3_image(|k| h.get(k).is_some()) {
        let dt = &h["blocks.0.attn.qkv_proj.weight"]["dtype"];
        let fp4 = dt == "U8" && h["blocks.0.attn.qkv_proj.weight_scale"]["dtype"] == "F8_E4M3"
            && h["blocks.0.attn.qkv_proj.weight_scale_2"]["dtype"] == "F32" && h.get("blocks.0.attn.qkv_proj.comfy_quant").is_some();
        if !fp4 && !(dt == "I8" && h.get("blocks.0.attn.qkv_proj.weight_scale").is_some()) {
            return Err(unsupported(format!("{}: this backend runs int8 ConvRot MiniMax-H3-Image or ComfyUI NVFP4", file.name)));
        }
        return Ok(Family::H3Image);
    }
    if h3::is_nvfp4(|k| h.get(k).is_some()) {
        return Ok(Family::H3);
    }
    if let Some(p) = h3::key_prefix(|k| h.get(k).is_some()) {
        let qkv = format!("{p}blocks.0.attn.qkv_proj");
        let int8 = h[format!("{qkv}.weight")]["dtype"] == "I8"
            && h[format!("{qkv}.weight_scale")]["dtype"] == "F32"
            && h[format!("{qkv}.comfy_quant")]["dtype"] == "U8";
        if !int8 && h.get(format!("{qkv}.weight_s_rel")).is_none() {
            return Err(unsupported(format!("{}: expected w6a8 MiniMax H3, int8 ConvRot or tela's NVFP4 release", file.name)));
        }
        return Ok(Family::H3);
    }
    if wegen2_file(&file.path) {
        return Err(unsupported(format!(
            "{}: WeGen2 runs only through its own node, WeGen2ImageGenerate. In SwarmUI, install the WeGen2 extension (swarm backend/wegen2-extension), which sends it for this model",
            file.name
        )));
    }
    if beers_file(&file.path) {
        return Err(unsupported(format!(
            "{}: Beers-CPT runs only through its own node, BeersImageGenerate. In SwarmUI, install the Beers extension (swarm backend/beers-extension), which sends it for this model",
            file.name
        )));
    }
    let Some(p) = diffusion::dit::key_prefix(|k| h.get(k).is_some()) else {
        return Err(unsupported(format!("{}: this backend only runs Krea 2, Anima, MOSS Image, Qwen Image 2.1, Ming-Image, Ideogram 4.6, SenseNova U1.6, SD 1.x, SDXL, MiniMax H3 and MiniMax-H3-Image models", file.name)));
    };
    if h.get(format!("{p}blocks.0.attn.gate.weight_scale")).is_none() {
        return Err(unsupported(format!("{}: this backend only runs W8A8 (ConvRot int8) Krea 2 checkpoints", file.name)));
    }
    Ok(Family::Krea2)
}

/// Whether an SD checkpoint is SDXL (else SD 1.x), from its header: fp16, bf16 or fp32 weights, quantized to int8 here
/// unless the server runs with `--no-quant`. SD 2.x, the SDXL refiner, inpainting UNets and quantized files are refused.
fn sd_is_xl(file: &ModelFile, h: &serde_json::Value) -> EngineResult<bool> {
    let p = diffusion::unet::key_prefix(|k| h.get(k).is_some()).ok_or_else(|| unsupported(format!("{}: no SD UNet", file.name)))?;
    let conv_in = &h[format!("{p}input_blocks.0.0.weight")];
    let dtype = conv_in["dtype"].as_str().unwrap_or("?");
    if !matches!(dtype, "F16" | "BF16" | "F32") {
        return Err(unsupported(format!("{}: {dtype} SD weights (this backend runs fp16, bf16 or fp32 SD 1.x and SDXL checkpoints, and quantizes them to int8 itself)", file.name)));
    }
    if conv_in["shape"][1] != 4 {
        return Err(unsupported(format!("{}: a UNet that takes {} input channels (inpainting and instruct models)", file.name, conv_in["shape"][1])));
    }
    let keys = h.as_object().map(|o| o.iter()).into_iter().flatten();
    let context = keys.filter(|(k, _)| k.starts_with(p) && k.ends_with("attn2.to_k.weight")).find_map(|(_, t)| t["shape"][1].as_u64());
    let adm = h.get(format!("{p}label_emb.0.0.weight")).and_then(|t| t["shape"][1].as_u64());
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

/// An SD 1.x or SDXL VAE, alone or in a checkpoint: the 4-channel latent's decoder.
pub(crate) fn is_sd_vae(file: &ModelFile) -> bool {
    read_header(&file.path).is_ok_and(|h| {
        diffusion::sdvae::key_prefix(|k| h.get(k).is_some()).is_some_and(|p| h[format!("{p}decoder.conv_in.weight")]["shape"][1] == 4)
    })
}

/// Qwen Image 2.1's `CLIPLoader` type is Qwen Image 1's `qwen_image`; this tells the Qwen3-VL 8B by its shape and its
/// vision tower.
pub(crate) fn is_qwen3vl_8b(file: &ModelFile) -> bool {
    read_header(&file.path).is_ok_and(|h| {
        h["model.layers.0.input_layernorm.weight"]["shape"][0] == 4096 && h.get("model.visual.deepstack_merger_list.0.linear_fc1.weight").is_some()
    })
}

/// The Qwen3-VL 8B as the encoder loads it: int8 ConvRot, embeddings included, or Comfy-Org's fp8 file
/// (`qwen3vl_8b.safetensors`, SwarmUI's own default for Qwen Image 2.1 and Ideogram), which is quantized to int8 ConvRot as
/// it loads. Anything else is refused here before any weights are read.
pub(crate) fn check_qwen3vl_8b(file: &ModelFile) -> EngineResult<()> {
    let h = read_header(&file.path).map_err(internal)?;
    let q = &h["model.layers.0.self_attn.q_proj.weight"]["dtype"];
    let int8 = q == "I8" && h.get("model.embed_tokens.weight_scale").is_some();
    let fp8 = q == "F8_E4M3" && h.get("model.layers.0.self_attn.q_proj.weight_scale").is_some() && h["model.embed_tokens.weight"]["dtype"] == "BF16";
    if int8 || fp8 {
        return Ok(());
    }
    Err(unsupported(format!(
        "{}: this backend runs the Qwen3-VL 8B as int8 ConvRot (qwen3vl_8b_int8_convrot.safetensors) or Comfy-Org's fp8 (qwen3vl_8b.safetensors); choose one in SwarmUI's Qwen Model parameter",
        file.name
    )))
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

/// Whether `path` is either shard of Beers-CPT, from the headers of it and the shards beside it.
pub(crate) fn beers_file(path: &std::path::Path) -> bool {
    diffusion::st::SafeTensors::open_shards(path).is_ok_and(|s| diffusion::beers::is_beers(|k| s.has(k)))
}

/// True for the Qwen3-VL 4B and 8B and the Qwen3.5 9B text encoders, which are whole language models.
pub(crate) fn writes_text(file: &ModelFile) -> bool {
    diffusion::st::SafeTensors::open(&file.path).is_ok_and(|s| diffusion::textgen::writes_text(&s))
}

/// True for TIPO v2.1's checkpoint.
pub(crate) fn is_tipo(file: &ModelFile) -> bool {
    diffusion::st::SafeTensors::open(&file.path).is_ok_and(|s| diffusion::tipo::is_tipo(&s))
}

/// True for those of [`writes_text`]'s that can think first: Qwen3.5.
pub(crate) fn thinks(file: &ModelFile) -> bool {
    diffusion::st::SafeTensors::open(&file.path).is_ok_and(|s| diffusion::qwen35gen::writes_text(&s))
}

/// True for MiniMax H3's video or audio VAE, which load when they decode.
pub(crate) fn is_h3_vae(file: &ModelFile) -> bool {
    read_header(&file.path).is_ok_and(|h| h.get("decoder.transformer_blocks.0.scale1").is_some() || h.get("pre_block.attn.zero_k_bias").is_some())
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
