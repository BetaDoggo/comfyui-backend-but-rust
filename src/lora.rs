//! LoRAs, baked into the weights the way ComfyUI patches a quantized model: each patched int8 weight
//! is dequantized to bf16, the patches are added in bf16, and it is requantized with fresh row scales
//! and stochastic rounding seeded by the module's name. Sampling then runs the normal int8 kernels.
//!
//! Every family goes through here. What one needs of its own is an [`Arch`] with its LoRA names ([`names`]: the generic ones
//! come from its tensors' names, diffusers' and others from a list of modules), and then either
//! * [`apply`], where its weights sit in [`Store`]s as the file has them: they are patched in place, one tensor at a time; or
//! * [`rebuild`], where loading changes them (a UNet's kernels, a CLIP's packed q, k and v): the loader runs again over the
//!   parts that changed, from an [`Patches::overlay`] of the file; or
//! * [`Patches::add_to`], where they are read from the file each time they are used (T5).
//!
//! Where RAM can't hold the patched weights of a model that streams from its file, [`apply`] leaves them as they are and has
//! each block patched in VRAM whenever it is copied there ([`streamed`]), with the same result.
//!
//! Each returns whether a weight changed, and then the family drops what it derived from them: modulations and prompts.

use crate::cuda::{memcpy_d2d, memcpy_h2d, DevBuf, Stream};
use crate::ffi::{k, null, off, s, DT_BF16, DT_F16, DT_F32, PM};
use crate::lora_adapters::{self as adapters, Tensor, Work};
use crate::offload::{Placed, Store, Stored};
use crate::st::{f16_bytes, f32_bytes, Dt, SafeTensors};
use anyhow::{anyhow, Context, Result};
use half::{bf16, f16};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::time::Instant;

mod names;
mod patches;
mod state;
mod streamed;
pub use patches::{names_text_encoder, rebuild, Patches};
pub use state::{Lora, State, Unsupported};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arch {
    Krea2,
    Anima,
    Moss,
    H3,
    Qwen21,
    /// SenseNova's generation tower: ComfyUI names it as `convert_sensenova` renames the checkpoint's weights.
    SenseNova,
    /// Only for [`matched_modules`]: the engine can't patch SeedVR2.
    SeedVr2,
    /// `comfy` names the encoder inside ComfyUI's text encoder model, as in `qwen3vl_4b`. With `vision`, the LoRA's vision
    /// tower modules go to [`Arch::Vision`], baked apart; without it, a LoRA with them is refused.
    TextEncoder { comfy: &'static str, vision: bool },
    /// A Qwen3-VL text encoder's vision tower, which ComfyUI names `{comfy}.transformer.visual`.
    Vision { comfy: &'static str },
    /// Z-Image and Ming-Image, one model in two sizes of context.
    ZImage,
    /// FLUX.1, Chroma and FLUX.2.
    Flux,
    Flux3,
    /// SD 3 and 3.5.
    Sd3,
    /// Qwen-Image and Qwen-Image-Edit.
    QwenImage,
    Ideogram,
    /// The UNet of SD 1.x and SDXL.
    Unet,
    /// A CLIP text encoder, `clip_l` or `clip_g`, in transformers' naming or OpenCLIP's. bigG without CLIP-L is the `first`.
    Clip { comfy: &'static str, first: bool },
    /// T5-XXL, whose place in the names depends on the CLIPs beside it.
    T5 { clip_l: bool, clip_g: bool },
}

impl Arch {
    /// ComfyUI's name for a module, which seeds its requantization.
    fn module(self, stem: &str) -> String {
        match self {
            Arch::TextEncoder { comfy, .. } => format!("{comfy}.transformer.model.{stem}"),
            Arch::Vision { comfy } => format!("{comfy}.transformer.visual.{stem}"),
            Arch::SenseNova => format!("diffusion_model.{}", sensenova_name(stem).unwrap_or_else(|| stem.to_string())),
            _ => format!("diffusion_model.{stem}"),
        }
    }

    /// The dtype ComfyUI patches in: its compute dtype, float32 for text encoders (`full_precision_mm`).
    fn dtype(self) -> i32 {
        match self {
            Arch::TextEncoder { .. } | Arch::Vision { .. } | Arch::Clip { .. } | Arch::T5 { .. } => DT_F32,
            Arch::Unet => DT_F16,
            _ => DT_BF16,
        }
    }

    /// The dtype ComfyUI holds the float weights in, which patched ones are rounded to.
    fn held(self) -> i32 {
        if matches!(self, Arch::Unet | Arch::Clip { .. }) { DT_F16 } else { DT_BF16 }
    }

    fn is_text_encoder(self) -> bool {
        matches!(self, Arch::TextEncoder { .. } | Arch::Vision { .. } | Arch::Clip { .. } | Arch::T5 { .. })
    }
}

fn elem(dt: i32) -> usize {
    if dt == DT_F32 { 4 } else { 2 }
}

fn encode(dt: i32, v: &[f32]) -> Vec<u8> {
    if dt == DT_F32 {
        return f32_bytes(v).to_vec();
    }
    let mut out = vec![0u8; v.len() * 2];
    if dt == DT_F16 {
        adapters::par_items(&mut out, 2, |i, o| o.copy_from_slice(&f16::from_f32(v[i]).to_le_bytes()));
    } else {
        adapters::par_items(&mut out, 2, |i, o| o.copy_from_slice(&bf16::from_f32(v[i]).to_le_bytes()));
    }
    out
}

fn decode(dt: i32, b: &[u8]) -> Vec<f32> {
    let mut out = vec![0.0; b.len() / elem(dt)];
    adapters::par_items(&mut out, 1, |i, o| {
        o[0] = match dt {
            DT_F32 => f32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap()),
            DT_F16 => f16::from_le_bytes([b[i * 2], b[i * 2 + 1]]).to_f32(),
            _ => bf16::from_le_bytes([b[i * 2], b[i * 2 + 1]]).to_f32(),
        };
    });
    out
}

/// A tensor of a LoRA file as device bytes in `dt`.
fn bytes_of(f: &SafeTensors, name: &str, dt: i32) -> Result<Vec<u8>> {
    match dt {
        DT_F32 => Ok(f32_bytes(&f.f32_vec(name, false)?).to_vec()),
        DT_F16 => Ok(f16_bytes(&f.f32_vec(name, false)?)),
        _ => f.bf16_bytes(name),
    }
}

/// [`bytes_of`], without a copy where the file has them so.
fn held_bytes<'f>(f: &'f SafeTensors, name: &str, dt: i32) -> Result<Cow<'f, [u8]>> {
    let held = f.info(name)?.dtype;
    Ok(if (dt == DT_BF16 && held == Dt::BF16) || (dt == DT_F16 && held == Dt::F16) { Cow::Borrowed(f.bytes(name)?) } else { Cow::Owned(bytes_of(f, name, dt)?) })
}

/// How a LoRA's weight lies over the model's.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum Way {
    #[default]
    Same,
    /// Its first half of rows on the model's second and the other way round: diffusers' last modulation has the scale before
    /// the shift (`swap_scale_shift`)
    Swapped,
    /// Columns on rows: OpenCLIP's `text_projection`
    Transposed,
}

/// A model tensor, optionally only rows `.0 .. .0 + .1` of it.
#[derive(Clone, Debug, PartialEq)]
struct Target {
    tensor: String,
    rows: Option<(usize, usize)>,
    way: Way,
}

impl Target {
    fn whole(tensor: &str) -> Target {
        Target { tensor: tensor.to_string(), rows: None, way: Way::Same }
    }

    fn rows(tensor: &str, first: usize, count: usize) -> Target {
        Target { tensor: tensor.to_string(), rows: Some((first, count)), way: Way::Same }
    }

    /// The same weight in the block `to` gives for its own, or `None` outside the blocks.
    fn in_block(&self, to: &[usize]) -> Option<Target> {
        let (block, rest) = self.tensor.strip_prefix("blocks.")?.split_once('.')?;
        Some(Target { tensor: format!("blocks.{}.{rest}", to.get(block.parse::<usize>().ok()?)?), rows: self.rows, way: self.way })
    }
}

/// ComfyUI's `string_to_seed` (a CRC-32).
pub fn string_to_seed(data: &str) -> u64 {
    let mut crc = 0xFFFF_FFFFu32;
    for c in data.chars() {
        crc ^= c as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
        }
    }
    (crc ^ 0xFFFF_FFFF) as u64
}

/// `comfy.utils.krea2_to_diffusers`, without its output prefix: (diffusers name, model module).
fn krea2_to_diffusers(layers: usize) -> Vec<(String, String)> {
    const BLOCK: [(&str, &str); 9] = [("attn.to_q", "attn.wq"), ("attn.to_k", "attn.wk"), ("attn.to_v", "attn.wv"), ("attn.to_gate", "attn.gate"),
        ("attn.to_out.0", "attn.wo"), ("attn.to_out", "attn.wo"), ("ff.gate", "mlp.gate"), ("ff.up", "mlp.up"), ("ff.down", "mlp.down")];
    let mut v = Vec::new();
    let mut block = |to: String, from: String| {
        for (d, c) in BLOCK {
            v.push((format!("{to}.{d}"), format!("{from}.{c}")));
        }
    };
    for i in 0..layers {
        block(format!("transformer_blocks.{i}"), format!("blocks.{i}"));
    }
    for i in 0..2 {
        block(format!("text_fusion.layerwise_blocks.{i}"), format!("txtfusion.layerwise_blocks.{i}"));
        block(format!("text_fusion.refiner_blocks.{i}"), format!("txtfusion.refiner_blocks.{i}"));
    }
    for (d, c) in [("img_in", "first"), ("time_embed.linear_1", "tmlp.0"), ("time_embed.linear_2", "tmlp.2"), ("time_mod_proj", "tproj.1"),
        ("txt_in.linear_1", "txtmlp.1"), ("txt_in.linear_2", "txtmlp.3"), ("text_fusion.projector", "txtfusion.projector"),
        ("final_layer.linear", "last.linear")]
    {
        v.push((d.to_string(), c.to_string()));
    }
    v
}

/// ComfyUI's name for a tensor of a SenseNova checkpoint's generation tower (`convert_sensenova`), or `None` for the
/// text tower's, which ComfyUI loads as the text encoder.
fn sensenova_name(name: &str) -> Option<String> {
    if !name.contains("_mot_gen") && !name.starts_with("fm_modules.") {
        return None;
    }
    let n = name.strip_prefix("language_model.model.").or_else(|| name.strip_prefix("fm_modules.")).unwrap_or(name);
    Some(n.replace("vision_model_mot_gen.embeddings.", "patch_embed.").replace("fm_head.", "head.").replace("_mot_gen", ""))
}

/// `comfy.lora.model_lora_keys_clip` for a Qwen3-VL vision tower, whose tensors `keys` are named without its prefix.
fn vision_keys(comfy: &str, keys: &[(String, usize)]) -> HashMap<String, Target> {
    let mut map = HashMap::new();
    for (k, _) in keys {
        if let Some(base) = k.strip_suffix(".weight") {
            let to = Target::whole(k);
            map.insert(format!("text_encoders.{comfy}.transformer.visual.{base}"), to.clone());
            map.insert(format!("text_encoders.transformer.visual.{base}"), to);
        }
    }
    map
}

/// `comfy.lora.model_lora_keys_clip` for an encoder of one Llama-like model: `lora_te_` is kohya's.
fn text_encoder_keys(comfy: &str, keys: &[(String, usize)]) -> HashMap<String, Target> {
    let mut map = HashMap::new();
    for (k, _) in keys {
        if let Some(base) = k.strip_suffix(".weight") {
            let to = Target::whole(k);
            map.insert(format!("text_encoders.{comfy}.transformer.model.{base}"), to.clone());
            map.insert(format!("text_encoders.transformer.model.{base}"), to.clone());
            map.insert(format!("lora_te_{}", base.replace('.', "_")), to);
        }
    }
    map
}

/// `comfy.lora.model_lora_keys_unet` for these models, or the text encoder's. `keys` are the model's
/// tensors with `.0` the row count of each.
fn key_map(arch: Arch, keys: &[(String, usize)]) -> HashMap<String, Target> {
    if let Arch::TextEncoder { comfy, .. } = arch {
        return text_encoder_keys(comfy, keys);
    }
    if let Arch::Vision { comfy } = arch {
        return vision_keys(comfy, keys);
    }
    if let Some(map) = names::key_map(arch, keys) {
        return map;
    }
    let mut map = HashMap::new();
    let whole = Target::whole;
    if arch == Arch::SenseNova {
        for (k, _) in keys {
            let Some(name) = sensenova_name(k) else { continue };
            match name.strip_suffix(".weight") {
                Some(base) => {
                    map.insert(format!("lora_unet_{}", base.replace('.', "_")), whole(k));
                    map.insert(format!("diffusion_model.{base}"), whole(k));
                }
                None => {
                    map.insert(format!("diffusion_model.{name}"), whole(k));
                }
            }
        }
        return map;
    }
    for (k, rows) in keys {
        match k.strip_suffix(".weight") {
            Some(base) => {
                map.insert(format!("lora_unet_{}", base.replace('.', "_")), whole(k));
                map.insert(format!("diffusion_model.{base}"), whole(k));
                // ComfyUI's MiniMax H3 also takes bare module names, as LakonLab's pi-H3 adapters write them
                if arch == Arch::H3 {
                    map.insert(base.to_string(), whole(k));
                }
                if arch == Arch::Moss {
                    map.insert(base.to_string(), whole(k));
                    if let Some(proj) = base.strip_suffix(".qkv").filter(|b| b.ends_with(".proj")) {
                        let third = rows / 3;
                        for (i, p) in ["q", "k", "v"].iter().enumerate() {
                            let key = format!("{proj}.{p}");
                            let to = Target::rows(k, i * third, third);
                            map.insert(format!("diffusion_model.{key}"), to.clone());
                            map.insert(format!("lora_unet_{}", key.replace('.', "_")), to.clone());
                            map.insert(key, to);
                        }
                    }
                }
            }
            None => {
                map.insert(format!("diffusion_model.{k}"), whole(k));
            }
        }
    }
    if arch == Arch::Krea2 {
        let layers = keys.iter().filter(|(k, _)| k.ends_with(".attn.gate.weight") && k.starts_with("blocks.")).count();
        for (d, c) in krea2_to_diffusers(layers) {
            let to = whole(&format!("{c}.weight"));
            map.insert(format!("diffusion_model.{d}"), to.clone());
            map.insert(format!("transformer.{d}"), to.clone());
            map.insert(format!("lycoris_{}", d.replace('.', "_")), to.clone());
            map.insert(d, to);
        }
    }
    map
}

/// What follows a module's name in the tensors of a LoRA file, for each thing that can patch it.
const SUFFIXES: [&str; 36] = [".lora_up.weight", "_lora.up.weight", ".lora_B.weight", ".lora.up.weight", ".lora_B", ".lora_linear_layer.up.weight",
    ".lora_B.default.weight", ".lora_down.weight", "_lora.down.weight", ".lora_A.weight", ".lora.down.weight", ".lora_A", ".lora_linear_layer.down.weight",
    ".lora_A.default.weight", ".hada_w1_a", ".lokr_w1", ".lokr_w2", ".lokr_w1_a", ".lokr_w2_a", ".a1.weight", ".oft_blocks", ".w_norm", ".b_norm", ".diff",
    ".diff_b", ".set_weight", ".alpha", ".dora_scale", ".reshape_weight", ".lora_mid.weight", ".lokr_w1_b", ".lokr_w2_b", ".hada_w1_b", ".a2.weight",
    ".b1.weight", ".b2.weight"];

fn module_names(st: &SafeTensors) -> Vec<&str> {
    let mut names: Vec<&str> = st.tensors.keys().filter_map(|k| SUFFIXES.iter().find_map(|sfx| k.strip_suffix(sfx))).collect();
    names.sort();
    names.dedup();
    names
}

/// The block a LoRA module of Anima's names, in either of [`key_map`]'s spellings. The text adapter's blocks aren't it.
fn anima_block(module: &str) -> Option<usize> {
    let rest = ["diffusion_model.blocks.", "lora_unet_blocks_"].iter().find_map(|p| module.strip_prefix(p))?;
    rest[..rest.find(|c: char| !c.is_ascii_digit())?].parse().ok()
}

/// Where the blocks of an Anima LoRA with these `modules` go in the model, or `None` when it numbers them as the model
/// does. Anima-2.9B has 12 blocks inserted between the base model's 28, so a LoRA of the base model moves to where those
/// are now, and the inserted blocks get nothing. The file doesn't say which model it is for: one that stops before block
/// 28 is taken for the base model's. A LoRA with more blocks than the model would land on other blocks than it was
/// trained on, so it is refused.
fn anima_blocks(name: &str, modules: &[&str], tensors: &HashMap<String, usize>) -> Result<Option<Vec<usize>>> {
    let Some(last) = modules.iter().filter_map(|m| anima_block(m)).max() else { return Ok(None) };
    let count = tensors.keys().filter_map(|t| t.strip_prefix("blocks.")?.split('.').next()?.parse::<usize>().ok()).max().map_or(0, |b| b + 1);
    if last >= count {
        return Err(Unsupported(format!("{name}: a LoRA for block {last} on a model that has {count}. LoRAs made for Anima-2.9B only fit \
            Anima-2.9B; the 28-block Anima's fit it, Anima-2.9B and Refrain")).into());
    }
    let base = crate::snapref::base_blocks_in_29b();
    if count != 40 || last >= base.len() {
        return Ok(None);
    }
    eprintln!("[lora] {name}: made for the 28-block Anima, so its blocks are moved to where Anima-2.9B has them");
    Ok(Some(base))
}

/// One patch, with tensors named as the LoRA file names them. Everything but `Diff` and `Set` is a
/// `comfy.weight_adapter`; `dora` is its `dora_scale`.
#[derive(Clone, Debug)]
enum Op {
    /// `strength * alpha / rank * up @ down`
    Lora { up: String, down: String, mid: Option<String>, alpha: Option<f32>, dora: Option<String> },
    Loha { w1: (String, String), w2: (String, String), tucker: Option<(String, String)>, alpha: Option<f32>, dora: Option<String> },
    Lokr { w1: Factor, w2: Factor, alpha: Option<f32>, dora: Option<String> },
    Glora { a: (String, String), b: (String, String), alpha: Option<f32>, dora: Option<String> },
    Oft { blocks: String, alpha: Option<f32>, dora: Option<String> },
    Boft { blocks: String, rescale: Option<String>, alpha: Option<f32>, dora: Option<String> },
    Diff(String),
    Set(String),
    /// A MOSS Image control adapter's wider `video_embedder`: with no control image its extra inputs
    /// are zeros, so only the columns the model has count.
    SetLeft(String),
    /// A LakonLab adapter's replacement weight in ComfyUI's int8 ConvRot (weight, row scales): dequantized and set, at
    /// full strength whatever the adapter's, as `patch_model_with_adapter` sets it.
    SetQuant(String, String),
}

/// A LakonLab adapter (ComfyUI-piFlow's `Load LakonLab Adapter`), such as pi-H3's: LoRA pairs, and whole tensors that
/// replace the model's. The LoRA path takes its pairs and its int8 ConvRot weights; the model takes the rest.
pub fn is_lakonlab_adapter(st: &SafeTensors) -> bool {
    st.metadata.contains_key("policy_config") || st.tensors.keys().any(|k| k.starts_with("dwd_"))
}

/// One side of a Kronecker product: a whole tensor, or two with an optional Tucker core.
#[derive(Clone, Debug)]
enum Factor {
    Full(String),
    Pair(String, String, Option<String>),
}

#[derive(Clone, Debug)]
struct Patch {
    file: usize,
    op: Op,
    strength: f32,
    rows: Option<(usize, usize)>,
    way: Way,
}

/// The bias beside a weight; a slice of the weight's rows has the same slice of it.
fn bias_of(t: &Target) -> Target {
    let tensor = match t.tensor.strip_suffix("in_proj_weight") {
        // OpenCLIP's packed q, k and v
        Some(pre) => format!("{pre}in_proj_bias"),
        None => format!("{}.bias", t.tensor.strip_suffix(".weight").unwrap_or(&t.tensor)),
    };
    Target { tensor, ..t.clone() }
}

/// The adapter of module `x`, like the loop in `comfy.lora.load_lora`: the last that matches wins.
fn adapter_of(st: &SafeTensors, x: &str, alpha: Option<f32>, dora: Option<&String>, name: &str) -> Result<Option<Op>> {
    let n = |sfx: &str| format!("{x}{sfx}");
    let has = |sfx: &str| st.has(&n(sfx));
    let dora = dora.cloned();
    let mut op = None;
    const PAIRS: [(&str, &str); 7] = [(".lora_up.weight", ".lora_down.weight"), ("_lora.up.weight", "_lora.down.weight"), (".lora_B.weight", ".lora_A.weight"),
        (".lora.up.weight", ".lora.down.weight"), (".lora_B", ".lora_A"), (".lora_linear_layer.up.weight", ".lora_linear_layer.down.weight"),
        (".lora_B.default.weight", ".lora_A.default.weight")];
    if let Some((up, down)) = PAIRS.iter().find(|(up, _)| has(up)) {
        if has(".reshape_weight") {
            return Err(Unsupported(format!("{name}: reshaped patches, which widen a model's inputs")).into());
        }
        let mid = (*up == ".lora_up.weight" && has(".lora_mid.weight")).then(|| n(".lora_mid.weight"));
        op = Some(Op::Lora { up: n(up), down: n(down), mid, alpha, dora: dora.clone() });
    }
    if has(".hada_w1_a") {
        let tucker = has(".hada_t1").then(|| (n(".hada_t1"), n(".hada_t2")));
        op = Some(Op::Loha { w1: (n(".hada_w1_a"), n(".hada_w1_b")), w2: (n(".hada_w2_a"), n(".hada_w2_b")), tucker, alpha, dora: dora.clone() });
    }
    if [".lokr_w1", ".lokr_w2", ".lokr_w1_a", ".lokr_w2_a"].iter().any(|s| has(s)) {
        let w1 = if has(".lokr_w1") { Factor::Full(n(".lokr_w1")) } else { Factor::Pair(n(".lokr_w1_a"), n(".lokr_w1_b"), None) };
        let w2 = if has(".lokr_w2") { Factor::Full(n(".lokr_w2")) } else { Factor::Pair(n(".lokr_w2_a"), n(".lokr_w2_b"), has(".lokr_t2").then(|| n(".lokr_t2"))) };
        op = Some(Op::Lokr { w1, w2, alpha, dora: dora.clone() });
    }
    if has(".a1.weight") {
        op = Some(Op::Glora { a: (n(".a1.weight"), n(".a2.weight")), b: (n(".b1.weight"), n(".b2.weight")), alpha, dora: dora.clone() });
    }
    if has(".oft_blocks") {
        let blocks = n(".oft_blocks");
        match st.info(&blocks)?.shape.len() {
            3 => op = Some(Op::Oft { blocks, alpha, dora }),
            4 => op = Some(Op::Boft { blocks, rescale: has(".rescale").then(|| n(".rescale")), alpha, dora }),
            _ => {}
        }
    }
    Ok(op)
}

/// Every patch of `file`, as (model tensor, patch), like `comfy.lora.load_lora` + `add_patches`: a
/// file has one patch per target, the last one found. Also returns how many modules matched nothing.
fn load_patches(st: &SafeTensors, file: usize, name: &str, strength: f32, arch: Arch, map: &HashMap<String, Target>, tensors: &HashMap<String, usize>)
    -> Result<(Vec<(String, Patch)>, usize)> {
    let vision_apart = matches!(arch, Arch::TextEncoder { vision: true, .. });
    let mut found: BTreeMap<(String, Option<(usize, usize)>), (Way, Op)> = BTreeMap::new();
    let mut put = |to: &Target, op: Op| {
        if tensors.contains_key(&to.tensor) {
            found.insert((to.tensor.clone(), to.rows), (to.way, op));
        }
    };
    if arch == Arch::Moss && st.has("video_embedder.weight") && st.has("layers.0.proj.q.lora_A.weight") {
        for t in ["video_embedder.weight", "video_embedder.bias"] {
            if st.has(t) {
                put(&Target::whole(t), Op::SetLeft(t.to_string()));
            }
        }
    }
    let blocks = if arch == Arch::Anima { anima_blocks(name, &module_names(st), tensors)? } else { None };
    let mut ignored = 0;
    for x in module_names(st) {
        if matches!(arch, Arch::TextEncoder { .. }) && x.contains(".transformer.visual.") {
            if vision_apart {
                continue;
            }
            return Err(Unsupported(format!("{name}: LoRAs that patch the vision tower")).into());
        }
        let Some(to) = map.get(x) else {
            ignored += ["lora_te", "text_encoder"].iter().all(|p| !x.starts_with(p)) as usize;
            continue;
        };
        let moved = blocks.as_ref().and_then(|b| to.in_block(b));
        let to = moved.as_ref().unwrap_or(to);
        let scalar = |k: String| st.has(&k).then(|| st.f32_vec(&k, false).map(|v| v[0])).transpose();
        let alpha = scalar(format!("{x}.alpha"))?;
        let dora = format!("{x}.dora_scale");
        let dora = st.has(&dora).then_some(dora);
        if let Some(op) = adapter_of(st, x, alpha, dora.as_ref(), name)? {
            put(to, op);
        }
        let n = |sfx: &str| format!("{x}{sfx}");
        if st.has(&n(".w_norm")) {
            put(to, Op::Diff(n(".w_norm")));
            if st.has(&n(".b_norm")) {
                put(&bias_of(to), Op::Diff(n(".b_norm")));
            }
        }
        if st.has(&n(".diff")) {
            put(to, Op::Diff(n(".diff")));
        }
        if st.has(&n(".diff_b")) {
            put(&bias_of(to), Op::Diff(n(".diff_b")));
        }
        if st.has(&n(".set_weight")) {
            put(to, Op::Set(n(".set_weight")));
        }
    }
    if arch == Arch::H3 && is_lakonlab_adapter(st) {
        for x in st.tensors.keys().filter_map(|k| k.strip_suffix(".comfy_quant")) {
            let (w, sc) = (format!("{x}.weight"), format!("{x}.weight_scale"));
            if x.starts_with("dwd_") {
                continue;
            }
            let Some(to) = map.get(x) else {
                return Err(Unsupported(format!("{name}: a replacement for {x}, which this model doesn't have")).into());
            };
            let quant = st.bytes(&format!("{x}.comfy_quant")).ok().and_then(|b| serde_json::from_slice::<serde_json::Value>(b).ok());
            if !quant.is_some_and(|q| q["format"] == "int8_tensorwise" && q["convrot"] == true && q["convrot_groupsize"] == 256) || !st.has(&sc) {
                return Err(Unsupported(format!("{name}: {x} is quantized other than int8 ConvRot with 256-wide groups")).into());
            }
            put(to, Op::SetQuant(w, sc));
        }
    }
    Ok((found.into_iter().map(|((t, rows), (way, op))| (t, Patch { file, op, strength, rows, way })).collect(), ignored))
}

/// A tensor of a LoRA file, cast to `dt` as `calculate_weight` casts it.
fn tensor_of(f: &SafeTensors, name: &str, dt: i32) -> Result<Tensor> {
    let mut v = f.f32_vec(name, dt == DT_BF16)?;
    if dt == DT_F16 {
        v.iter_mut().for_each(|x| *x = f16::from_f32(*x).to_f32());
    }
    Ok(Tensor::new(f.info(name)?.shape.clone(), v))
}

/// A matrix product on the device, in `dt`.
fn device_mm(a: &Tensor, b: &Tensor, dt: i32, st: &Stream) -> Result<Tensor> {
    let (rows, k, cols) = (a.shape[0], a.shape[1], b.shape[1]);
    let (x, y) = (upload(&encode(dt, &a.data), st)?, upload(&encode(dt, &b.data), st)?);
    let d = DevBuf::alloc_async(rows * cols * elem(dt), st)?;
    k!(gpu_gemm(x.ptr(), k as i64, y.ptr(), cols as i64, d.ptr(), cols as i64, null(), rows as i64, cols as i64, k as i64, 0, dt, dt, 1.0, 0.0, s(st)))?;
    let mut bytes = vec![0u8; rows * cols * elem(dt)];
    d.download(0, &mut bytes, st)?;
    Ok(Tensor::new(vec![rows, cols], decode(dt, &bytes)))
}

/// What an adapter does to a weight.
enum Change {
    /// values to add
    Add(Vec<f32>),
    /// the new weight
    Replace(Vec<f32>),
}

/// Swap the halves of a tensor's rows.
fn swap_halves<T>(v: &mut [T]) {
    let half = v.len() / 2;
    v.rotate_left(half);
}

/// `calculate_weight` of an adapter. `weight` reads the weight as it stands, which only some need, and `kernel` is how many
/// values of its flattened rows one input channel has.
fn change_of(p: &Patch, f: &SafeTensors, dt: i32, kernel: usize, weight: &mut dyn FnMut() -> Result<Tensor>, st: &Stream) -> Result<Change> {
    let (op, strength) = (&p.op, p.strength);
    let t = |n: &String| tensor_of(f, n, dt);
    let work = match dt {
        DT_F32 => Work::F32,
        DT_F16 => Work::F16,
        _ => Work::BF16,
    };
    let mut mm = |a: &Tensor, b: &Tensor| device_mm(a, b, dt, st);
    let per_rank = |alpha: &Option<f32>, rank: usize| alpha.map_or(1.0, |a| a / rank as f32);
    let (mut diff, scale, dora) = match op {
        Op::Lora { up, down, mid, alpha, dora } => {
            let (u, d) = (t(up)?, t(down)?);
            let diff = match mid {
                Some(m) => adapters::lora_mid(&u, &d, &t(m)?, &mut mm)?,
                None => mm(&u.flat(), &d.flat())?,
            };
            (diff, per_rank(alpha, d.rows()), dora)
        }
        Op::Loha { w1, w2, tucker, alpha, dora } => {
            let (a, b) = ((t(&w1.0)?, t(&w1.1)?), (t(&w2.0)?, t(&w2.1)?));
            let cores = tucker.as_ref().map(|(x, y)| Ok::<_, anyhow::Error>((t(x)?, t(y)?))).transpose()?;
            (adapters::loha((&a.0, &a.1), (&b.0, &b.1), cores.as_ref().map(|(x, y)| (x, y)), work, &mut mm)?, per_rank(alpha, a.1.rows()), dora)
        }
        Op::Lokr { w1, w2, alpha, dora } => {
            let mut dim = None;
            let mut side = |w: &Factor, mm: &mut dyn FnMut(&Tensor, &Tensor) -> Result<Tensor>| -> Result<Tensor> {
                Ok(match w {
                    Factor::Full(n) => t(n)?,
                    Factor::Pair(a, b, core) => {
                        let (a, b) = (t(a)?, t(b)?);
                        dim = Some(b.rows());
                        match core {
                            Some(c) => adapters::tucker(&t(c)?, &b, &a, mm)?,
                            None => mm(&a.flat(), &b.flat())?,
                        }
                    }
                })
            };
            let (a, b) = (side(w1, &mut mm)?, side(w2, &mut mm)?);
            (adapters::kron(&a, &b, work), dim.map_or(1.0, |d| per_rank(alpha, d)), dora)
        }
        Op::Glora { a, b, alpha, dora } => {
            let w = weight()?;
            let (diff, rank) = adapters::glora(&t(&a.0)?, &t(&a.1)?, &t(&b.0)?, &t(&b.1)?, &w, work, &mut mm)?;
            (diff, per_rank(alpha, rank), dora)
        }
        Op::Oft { blocks, alpha, dora } => {
            let a = alpha.unwrap_or(0.0);
            let diff = adapters::oft(&t(blocks)?, a, strength, &weight()?, &mut mm)?;
            (diff, if dora.is_some() { a } else { 1.0 }, dora)
        }
        Op::Boft { blocks, rescale, alpha, dora } => {
            let a = alpha.ok_or_else(|| anyhow!("BOFT without an alpha"))?;
            let rescale = rescale.as_ref().map(t).transpose()?;
            let diff = adapters::boft(&t(blocks)?, rescale.as_ref(), a, strength, &weight()?)?;
            (diff, if dora.is_some() { a } else { 1.0 }, dora)
        }
        Op::Diff(_) | Op::Set(_) | Op::SetLeft(_) | Op::SetQuant(..) => unreachable!("handled by add_patches"),
    };
    if p.way == Way::Swapped {
        swap_halves(&mut diff.data);
    }
    Ok(match dora {
        Some(d) => Change::Replace(adapters::dora(&t(d)?, &weight()?, kernel, &diff.data, scale, strength, work)?),
        None => {
            let mut v = diff.data;
            adapters::par_items(&mut v, 1, |_, o| o[0] *= strength * scale);
            Change::Add(v)
        }
    })
}

/// Apply `patches` to the weight `w` of `per_row` x rows values, in `dt`. `kernel` is as in [`change_of`].
#[allow(clippy::too_many_arguments)]
fn add_patches(w: &DevBuf, dt: i32, rows: usize, per_row: usize, kernel: usize, patches: &[Patch], files: &[SafeTensors], tensor: &str, st: &Stream)
    -> Result<()> {
    let size = elem(dt);
    for p in patches {
        let f = &files[p.file];
        let (start, n) = p.rows.unwrap_or((0, rows));
        let first = start * per_row * size;
        let dst = off(w.ptr(), first);
        let want = n * per_row;
        match &p.op {
            Op::Lora { up, down, alpha, mid: None, dora: None } if p.way != Way::Swapped && f.info(up)?.shape.len() >= 2 && f.info(down)?.shape.len() >= 2 => {
                // a convolution's are matrices too, with the kernel in the columns
                let flat = |name: &String| f.info(name).map(|i| (i.shape[0], i.shape[1..].iter().product::<usize>()));
                let ((nu, ru), (rd, kd)) = (flat(up)?, flat(down)?);
                if ru != rd || nu * kd != want {
                    eprintln!("[lora] ERROR {tensor}: shape {nu}x{ru} @ {rd}x{kd} doesn't fit {want} values, not merged");
                    continue;
                }
                let a = upload(&held_bytes(f, up, dt)?, st)?;
                let b = upload(&held_bytes(f, down, dt)?, st)?;
                let d = DevBuf::alloc_async(want * size, st)?;
                k!(gpu_gemm(a.ptr(), ru as i64, b.ptr(), kd as i64, d.ptr(), kd as i64, null(), nu as i64, kd as i64, ru as i64, 0, dt, dt, 1.0, 0.0,
                    s(st)))?;
                let scale = p.strength as f64 * alpha.map_or(1.0, |v| v as f64 / rd as f64);
                k!(gpu_lora_add(dt, dst, d.ptr(), scale as f32, want as i64, s(st)))?;
            }
            Op::Diff(name) | Op::Set(name) => {
                if f.info(name)?.numel() != want {
                    eprintln!("[lora] WARNING SHAPE MISMATCH {tensor} WEIGHT NOT MERGED");
                    continue;
                }
                let mut bytes = bytes_of(f, name, dt)?;
                if p.way == Way::Swapped && matches!(p.op, Op::Diff(_)) {
                    swap_halves(&mut bytes);
                }
                let d = upload(&bytes, st)?;
                if matches!(p.op, Op::Set(_)) {
                    crate::cuda::memcpy_d2d(dst, d.ptr(), want * size, st)?;
                } else if p.strength != 0.0 {
                    k!(gpu_lora_add(dt, dst, d.ptr(), p.strength, want as i64, s(st)))?;
                }
            }
            Op::SetQuant(name, scale) => {
                let info = f.info(name)?;
                if info.numel() != want || info.shape.first() != Some(&n) {
                    eprintln!("[lora] WARNING SHAPE MISMATCH {tensor} WEIGHT NOT MERGED");
                    continue;
                }
                let (q, sc) = (upload(f.bytes(name)?, st)?, upload(f.bytes(scale)?, st)?);
                k!(gpu_convrot_dequant(dt, q.ptr(), sc.ptr(), dst, n as i64, per_row as i32, s(st)))?;
            }
            Op::SetLeft(name) => {
                let t = tensor_of(f, name, dt)?;
                let cols = t.data.len() / t.rows().max(1);
                if t.rows() != n || cols < per_row {
                    eprintln!("[lora] WARNING SHAPE MISMATCH {tensor} WEIGHT NOT MERGED");
                    continue;
                }
                let left: Vec<f32> = t.data.chunks_exact(cols).flat_map(|r| r[..per_row].iter().copied()).collect();
                w.upload(first, &encode(dt, &left), st)?;
            }
            Op::Glora { .. } if kernel > 1 => {
                return Err(Unsupported(format!("GLoRA on a convolution ({tensor})")).into());
            }
            _ => {
                let mut weight = || {
                    st.sync()?;
                    let mut b = vec![0u8; want * size];
                    w.download(first, &mut b, st)?;
                    Ok(Tensor::new(vec![n, per_row], decode(dt, &b)))
                };
                // like ComfyUI, a patch that doesn't fit is reported and left out
                match change_of(p, f, dt, kernel, &mut weight, st) {
                    Ok(Change::Add(v)) | Ok(Change::Replace(v)) if v.len() != want => eprintln!("[lora] ERROR {tensor}: {} values don't fit {want}, not merged", v.len()),
                    Ok(Change::Add(v)) => {
                        let d = upload(&encode(dt, &v), st)?;
                        k!(gpu_lora_add(dt, dst, d.ptr(), 1.0, want as i64, s(st)))?;
                    }
                    Ok(Change::Replace(v)) => w.upload(first, &encode(dt, &v), st)?,
                    Err(e) => eprintln!("[lora] ERROR {tensor}: {e:#}, not merged"),
                }
            }
        }
    }
    Ok(())
}

fn upload(bytes: &[u8], st: &Stream) -> Result<DevBuf> {
    let d = DevBuf::alloc_async(bytes.len(), st)?;
    d.upload(0, bytes, st)?;
    Ok(d)
}

/// Parity tests (tools/lora_cmp.py): write a weight out if `$LORA_DUMP/<stem>.want` exists.
fn dump_baked(stem: &str, w: &DevBuf, q: (PM, usize), sc: (PM, usize), st: &Stream) -> Result<()> {
    let Ok(dir) = std::env::var("LORA_DUMP") else {
        return Ok(());
    };
    if Path::new(&dir).join(format!("{stem}.want")).exists() {
        for (name, (at, len)) in [("float", (w.ptr(), w.size())), ("q", q), ("scale", sc)] {
            let b = DevBuf::alloc_async(len, st)?;
            memcpy_d2d(b.ptr(), at, len, st)?;
            let mut v = vec![0u8; len];
            b.download(0, &mut v, st)?;
            std::fs::write(format!("{dir}/{stem}.{name}.bin"), &v)?;
        }
    }
    Ok(())
}

/// A weight as the patches see it: `rows` of `per_row` values, `kernel` as in [`change_of`].
#[derive(Clone, Copy)]
struct Weight {
    rows: usize,
    per_row: usize,
    kernel: usize,
}

impl Weight {
    fn values(self) -> usize {
        self.rows * self.per_row
    }
}

/// Patch the int8 ConvRot weight `q` with row scales `sc`, both on the device: back to floats, the patches, and int8 again with
/// the rounding that ComfyUI seeds by the module's name.
#[allow(clippy::too_many_arguments)]
fn requantize(arch: Arch, tensor: &str, q: PM, sc: PM, to: Weight, patches: &[Patch], files: &[SafeTensors], st: &Stream) -> Result<()> {
    let (dt, rows, per_row) = (arch.dtype(), to.rows, to.per_row);
    let stem = tensor.strip_suffix(".weight").ok_or_else(|| anyhow!("{tensor}: not a weight"))?;
    let w = DevBuf::alloc_async(to.values() * elem(dt), st)?;
    k!(gpu_convrot_dequant(dt, q, sc, w.ptr(), rows as i64, per_row as i32, s(st)))?;
    add_patches(&w, dt, rows, per_row, to.kernel, patches, files, tensor, st)?;
    let seed = string_to_seed(&arch.module(stem));
    k!(gpu_convrot_requant(dt, w.ptr(), q, sc, rows as i64, per_row as i32, seed, s(st)))?;
    dump_baked(stem, &w, (q, to.values()), (sc, rows * 4), st)
}

/// Values of a w6a8 weight's row that share a relative scale.
const W6_GROUP: usize = 32;

/// As [`requantize`] for w6a8 weights: 6-bit codes -> int8 -> bf16 -> patches -> 6-bit codes.
#[allow(clippy::too_many_arguments)]
fn requantize_w6(arch: Arch, tensor: &str, q: PM, rel: PM, chan: PM, to: Weight, patches: &[Patch], files: &[SafeTensors], st: &Stream) -> Result<()> {
    let (rows, per_row) = (to.rows, to.per_row);
    let stem = tensor.strip_suffix(".weight").ok_or_else(|| anyhow!("{tensor}: not a weight"))?;
    let i8s = DevBuf::alloc_async(to.values(), st)?;
    let w = DevBuf::alloc_async(to.values() * 2, st)?;
    k!(gpu_w6_decode(q, rel, i8s.ptr(), rows as i64, per_row as i32, W6_GROUP as i32, s(st)))?;
    k!(gpu_convrot_dequant(DT_BF16, i8s.ptr(), chan, w.ptr(), rows as i64, per_row as i32, s(st)))?;
    add_patches(&w, DT_BF16, rows, per_row, 1, patches, files, tensor, st)?;
    if let Some(dir) = std::env::var_os("LORA_DUMP").filter(|d| Path::new(d).join(format!("{stem}.want")).exists()) {
        let mut v = vec![0u8; w.size()];
        w.download(0, &mut v, st)?;
        std::fs::write(Path::new(&dir).join(format!("{stem}.float.bin")), &v)?;
    }
    let seed = string_to_seed(&arch.module(stem));
    k!(gpu_w6_requant(w.ptr(), q, rel, chan, rows as i64, per_row as i32, seed, s(st)))
}

struct Model<'a> {
    arch: Arch,
    st: &'a SafeTensors,
    prefix: &'a str,
    stores: Vec<Store<'a>>,
    /// model tensor -> (store, unit, place), for every copy of it
    places: HashMap<String, Vec<(usize, usize, Placed)>>,
    /// (store, unit) -> whether its image in RAM still holds the file's bytes where this pass hasn't written
    clean: HashMap<(usize, usize), bool>,
}

impl Model<'_> {
    /// Put `src` in place of every copy of `tensor`.
    fn write(&mut self, tensor: &str, src: &DevBuf, st: &Stream) -> Result<()> {
        self.place(tensor)?;
        for &(store, unit, p) in &self.places[tensor] {
            self.stores[store].write(unit, p.off, src, p.len, st)?;
        }
        Ok(())
    }

    fn place(&self, tensor: &str) -> Result<(usize, usize, Placed)> {
        self.places.get(tensor).and_then(|p| p.first()).copied().ok_or_else(|| Unsupported(format!("a LoRA patching {tensor}, which isn't a stored weight here")).into())
    }

    fn file_name(&self, tensor: &str) -> String {
        format!("{}{tensor}", self.prefix)
    }

    /// A raw tensor as the file holds it, on the device. It comes from its unit's page-locked image when that image is
    /// the file's, which copies at full speed, else from the file's mapping. Each tensor is read before this pass
    /// writes it, so an image that was the file's when the pass first looked still is, where it is read.
    fn upload_original(&mut self, tensor: &str, st: &Stream) -> Result<DevBuf> {
        let (store, unit, p) = self.place(tensor)?;
        if matches!(p.kind, Stored::Raw) {
            let image = self.stores[store].unit_image(unit)?;
            let clean = *self.clean.entry((store, unit)).or_insert(image.is_some_and(|(_, rewritten)| !rewritten));
            if let (true, Some((base, _))) = (clean, image) {
                let d = DevBuf::alloc_async(p.len, st)?;
                // SAFETY: the unit's image is mapped or pinned for as long as its store, and holds the piece
                unsafe { memcpy_h2d(d.ptr(), base.add(p.off), p.len, st) }?;
                return Ok(d);
            }
        }
        upload(self.st.bytes(&self.file_name(tensor))?, st)
    }

    /// `tensor` as the file has it.
    fn weight(&self, tensor: &str) -> Result<Weight> {
        let info = self.st.info(&self.file_name(tensor))?;
        let rows = info.shape.first().copied().unwrap_or(1);
        Ok(Weight { rows, per_row: info.numel() / rows.max(1), kernel: info.shape.iter().skip(2).product() })
    }

    fn is_w6(&self, stem: &str) -> bool {
        self.st.has(&self.file_name(&format!("{stem}.weight_s_rel")))
    }

    /// [`Self::weight`] of 6-bit codes, which the file has packed.
    fn w6_weight(&self, tensor: &str, stem: &str) -> Result<Weight> {
        let rows = self.st.info(&self.file_name(tensor))?.shape[0];
        Ok(Weight { rows, per_row: self.st.info(&self.file_name(&format!("{stem}.weight_s_rel")))?.shape[1] * W6_GROUP, kernel: 1 })
    }

    /// Put a tensor back as the file holds it.
    fn restore(&mut self, tensor: &str, st: &Stream) -> Result<()> {
        let place = self.place(tensor)?;
        let name = self.file_name(tensor);
        let bytes = match place.2.kind {
            Stored::Raw => {
                if let Some(stem) = tensor.strip_suffix(".weight") {
                    let names = if self.st.has(&self.file_name(&format!("{stem}.weight_s_rel"))) { vec![format!("{stem}.weight_s_rel"), format!("{stem}.weight_s_channel")] } else { vec![format!("{stem}.weight_scale")] };
                    for scale in names {
                        let d = upload(self.st.bytes(&self.file_name(&scale))?, st)?;
                        self.write(&scale, &d, st)?;
                    }
                }
                self.st.bytes(&name)?.to_vec()
            }
            Stored::Bf16 => self.st.bf16_bytes(&name)?,
            Stored::F32(add) => f32_bytes(&self.st.f32_vec(&name, true)?.into_iter().map(|x| x + add).collect::<Vec<_>>()),
        };
        let d = upload(&bytes, st)?;
        self.write(tensor, &d, st)
    }

    fn bake(&mut self, tensor: &str, patches: &[Patch], files: &[SafeTensors], st: &Stream) -> Result<()> {
        let kind = self.place(tensor)?.2.kind;
        if !matches!(kind, Stored::Raw) {
            let d = upload(&self.patched_floats(tensor, kind, patches, files, st)?, st)?;
            return self.write(tensor, &d, st);
        }
        let stem = tensor.strip_suffix(".weight").ok_or_else(|| anyhow!("{tensor}: not a weight"))?;
        let q = self.upload_original(tensor, st)?;
        if self.is_w6(stem) {
            let (rel, chan) = (format!("{stem}.weight_s_rel"), format!("{stem}.weight_s_channel"));
            let (r, c) = (self.upload_original(&rel, st)?, self.upload_original(&chan, st)?);
            requantize_w6(self.arch, tensor, q.ptr(), r.ptr(), c.ptr(), self.w6_weight(tensor, stem)?, patches, files, st)?;
            self.write(tensor, &q, st)?;
            self.write(&rel, &r, st)?;
            return self.write(&chan, &c, st);
        }
        let scale = format!("{stem}.weight_scale");
        let sc = self.upload_original(&scale, st)?;
        requantize(self.arch, tensor, q.ptr(), sc.ptr(), self.weight(tensor)?, patches, files, st)?;
        self.write(tensor, &q, st)?;
        self.write(&scale, &sc, st)
    }
}

/// The model's weight tensors under `prefix`, each with its row count, and ComfyUI's LoRA key names for them.
fn model_keys(arch: Arch, st: &SafeTensors, prefix: &str) -> (HashMap<String, usize>, HashMap<String, Target>) {
    let tensors: HashMap<String, usize> = st.tensors.iter()
        .filter_map(|(k, i)| Some((k.strip_prefix(prefix)?.to_string(), i.shape.first().copied().unwrap_or(1))))
        .filter(|(k, _)| !k.ends_with(".weight_scale") && !k.ends_with(".weight_s_rel") && !k.ends_with(".weight_s_channel") && !k.ends_with(".comfy_quant"))
        .collect();
    let keys: Vec<(String, usize)> = tensors.iter().map(|(k, r)| (k.clone(), *r)).collect();
    let map = key_map(arch, &keys);
    (tensors, map)
}

/// How many modules of `lora` name a tensor of `model` by ComfyUI's keys for it. ComfyUI skips a module
/// that names none, logging `lora key not loaded`, so a LoRA that matches nothing changes nothing there.
pub fn matched_modules(arch: Arch, model: &SafeTensors, prefix: &str, lora: &Path) -> Result<usize> {
    let (tensors, map) = model_keys(arch, model, prefix);
    let file = SafeTensors::open(lora)?;
    Ok(module_names(&file).into_iter().filter(|x| map.get(*x).is_some_and(|t| tensors.contains_key(&t.tensor))).count())
}

/// A LoRA pair run beside a weight rather than baked into it, as tela's `:branch` runs it: `scale * up . down` added to
/// rows `rows` of `tensor` (all of them when `None`). `up` is `[rows, rank]` and `down` `[rank, cols]`, float32.
pub struct BranchPair {
    pub tensor: String,
    pub rows: Option<(usize, usize)>,
    pub rank: usize,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
    pub scale: f32,
}

/// A LakonLab adapter's int8 ConvRot weight that replaces `tensor`: `weight` and its row scales `scale` in `file`.
pub struct Replacement {
    pub tensor: String,
    pub file: PathBuf,
    pub weight: String,
    pub scale: String,
}

/// `loras`' patches on the tensors `branch` picks, as pairs to run beside them, and a LakonLab adapter's replacements of
/// them. Only plain LoRA pairs run beside: any other adapter on such a tensor is refused.
pub fn branch_pairs(arch: Arch, st: &SafeTensors, prefix: &str, loras: &[Lora], branch: &dyn Fn(&str) -> bool) -> Result<(Vec<BranchPair>, Vec<Replacement>)> {
    let (tensors, map) = model_keys(arch, st, prefix);
    let (mut out, mut replaced) = (Vec::new(), Vec::new());
    for (i, l) in loras.iter().enumerate() {
        let f = SafeTensors::open(&l.path)?;
        let name = file_label(&l.path);
        let (patches, _) = load_patches(&f, i, &name, l.strength, arch, &map, &tensors).with_context(|| format!("reading {name}"))?;
        for (tensor, p) in patches.into_iter().filter(|(t, _)| branch(t)) {
            if let Op::SetQuant(weight, scale) = &p.op {
                if p.rows.is_some() {
                    return Err(Unsupported(format!("{name}: a replacement of part of {tensor}")).into());
                }
                replaced.push(Replacement { tensor, file: l.path.clone(), weight: weight.clone(), scale: scale.clone() });
                continue;
            }
            let Op::Lora { up, down, mid: None, alpha, dora: None } = &p.op else {
                let what = match &p.op {
                    Op::Lora { mid: Some(_), .. } => "a LoCon mid weight",
                    Op::Lora { .. } => "DoRA",
                    Op::Loha { .. } => "LoHa",
                    Op::Lokr { .. } => "LoKr",
                    Op::Glora { .. } => "GLoRA",
                    Op::Oft { .. } | Op::Boft { .. } => "OFT",
                    _ => "a whole-weight patch",
                };
                return Err(Unsupported(format!("{name}: {what} on {tensor}; beside NVFP4 weights only plain LoRA pairs run")).into());
            };
            let (u, d) = (tensor_of(&f, up, DT_F32)?.flat(), tensor_of(&f, down, DT_F32)?.flat());
            let rank = d.rows();
            let scale = p.strength * alpha.map_or(1.0, |a| a / rank as f32);
            out.push(BranchPair { tensor, rows: p.rows, rank, up: u.data, down: d.data, scale });
        }
    }
    Ok((out, replaced))
}

/// Make the model's weights hold `loras`, in order. Only tensors whose patches changed are touched.
/// Returns true if any weight changed, so whatever was derived from the weights must be dropped.
pub fn apply(arch: Arch, st: &SafeTensors, prefix: &str, stores: Vec<Store>, state: &mut State, loras: &[Lora], s0: &Stream) -> Result<bool> {
    apply_except(arch, st, prefix, stores, state, loras, &|_| false, s0)
}

/// [`apply`], leaving the tensors `skip` picks as the file holds them: their patches run some other way.
#[allow(clippy::too_many_arguments)]
pub fn apply_except(arch: Arch, st: &SafeTensors, prefix: &str, stores: Vec<Store>, state: &mut State, loras: &[Lora], skip: &dyn Fn(&str) -> bool,
    s0: &Stream) -> Result<bool> {
    let changes = apply_changes(arch, st, prefix, stores, state, loras, skip, s0)?;
    Ok(changes.counts() != (0, 0))
}

/// The full change set lets a model invalidate only the caches that read these tensors.
pub(crate) fn apply_changes(arch: Arch, st: &SafeTensors, prefix: &str, stores: Vec<Store>, state: &mut State, loras: &[Lora],
    skip: &dyn Fn(&str) -> bool, s0: &Stream) -> Result<state::Changes> {
    apply_with(arch, st, prefix, stores, state, loras, skip, crate::offload::available_ram(), s0)
}

/// [`apply_changes`] with `free` bytes of RAM, where that is known.
#[allow(clippy::too_many_arguments)]
fn apply_with(arch: Arch, st: &SafeTensors, prefix: &str, mut stores: Vec<Store>, state: &mut State, loras: &[Lora], skip: &dyn Fn(&str) -> bool,
    free: Option<u64>, s0: &Stream) -> Result<state::Changes> {
    if state.matches(loras) {
        return Ok(state::Changes::default());
    }
    let t0 = Instant::now();
    let mut patches = Patches::read(arch, st, prefix, loras, &|t| !skip(t))?;

    let mut places = HashMap::new();
    for (i, store) in stores.iter().enumerate() {
        for (u, l) in store.layouts().iter().enumerate() {
            for (name, p) in l.tensors(st)? {
                if let Some(n) = name.strip_prefix(prefix) {
                    places.entry(n.to_string()).or_insert_with(Vec::new).push((i, u, p));
                }
            }
        }
    }

    // an encoder's last layers can go unused and unloaded, and then nothing can read their patches
    if matches!(arch, Arch::TextEncoder { .. }) {
        let layer = |t: &str| t.strip_prefix("layers.")?.split('.').next()?.parse::<usize>().ok();
        let last = places.keys().filter_map(|t| layer(t)).max().unwrap_or(0);
        patches.want.retain(|t, _| layer(t).is_none_or(|i| i <= last));
    }

    s0.sync()?;
    for store in &stores {
        if let Store::Set(w) = store {
            w.quiesce()?;
        }
    }
    let desired = patches.signatures(loras);
    let Patches { files, want, .. } = patches;
    let mut m = Model { arch, st, prefix, stores: std::mem::take(&mut stores), places, clean: HashMap::new() };
    let changes = state.update(loras, desired, |restore, bake| {
        let (changed, streamed) = m.streamed_units(restore.iter().chain(bake), free)?;
        m.patch_on_use(&changed, &streamed, &want, &files, loras, s0)?;
        // the others are rewritten where they are, in RAM and VRAM
        m.places.values_mut().for_each(|p| p.retain(|p| !streamed.contains(&(p.0, p.1))));
        let left = |list: &[String]| list.iter().filter(|t| !m.places[*t].is_empty()).cloned().collect::<Vec<_>>();
        let (restore, bake) = (left(restore), left(bake));
        for tensor in &restore {
            m.restore(tensor, s0)?;
        }
        for tensor in &bake {
            m.bake(tensor, &want[tensor], &files, s0)?;
            s0.sync()?;
        }
        s0.sync()?;
        for store in &mut m.stores {
            if let Store::Set(w) = store {
                w.restart_ring()?;
                w.evict_rewritten();
            }
        }
        Ok(())
    })?;
    let (baked, restored) = changes.counts();
    eprintln!("[lora] {} LoRAs: {baked} tensors patched, {} restored in {:.2}s", loras.len(), restored, t0.elapsed().as_secs_f64());
    Ok(changes)
}

/// The modules of a text encoder LoRA that would patch nothing in the encoder `st` (prefix `prefix`) or its vision tower
/// (prefix `vision`), which [`apply`] passes over because a file can hold other encoders' too. Text generation reads every
/// one of its weights, so it refuses such a LoRA instead.
pub fn text_encoder_misses(comfy: &'static str, st: &SafeTensors, prefix: &str, vision: Option<&str>, lora: &Lora) -> Result<Vec<String>> {
    let (tensors, map) = model_keys(Arch::TextEncoder { comfy, vision: vision.is_some() }, st, prefix);
    let tower = vision.map(|v| model_keys(Arch::Vision { comfy }, st, v));
    let file = SafeTensors::open(&lora.path)?;
    let mut misses = Vec::new();
    for x in module_names(&file) {
        let placed = |tensors: &HashMap<String, usize>, map: &HashMap<String, Target>| map.get(x).is_some_and(|to| tensors.contains_key(&to.tensor));
        if x.contains(".transformer.visual.") {
            match &tower {
                Some((t, m)) if !placed(t, m) => misses.push(x.to_string()),
                Some(_) => {}
                None => return Err(Unsupported(format!("{}: LoRAs that patch the vision tower", file_label(&lora.path))).into()),
            }
        } else if !placed(&tensors, &map) {
            misses.push(x.to_string());
        }
    }
    Ok(misses)
}

pub(crate) fn file_label(p: &Path) -> String {
    p.file_name().map_or_else(|| p.display().to_string(), |n| n.to_string_lossy().into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A safetensors file of one-element bf16 tensors with these names.
    fn tiny_safetensors(name: &str, tensors: &[&str]) -> PathBuf {
        let header: Vec<String> = tensors.iter().enumerate()
            .map(|(i, t)| format!("\"{t}\":{{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[{},{}]}}", i * 2, i * 2 + 2))
            .collect();
        let json = format!("{{{}}}", header.join(","));
        let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(json.as_bytes());
        bytes.resize(bytes.len() + tensors.len() * 2, 0);
        let path = std::env::temp_dir().join(format!("diffusion-lora-test-{}-{name}.safetensors", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        path
    }

    #[test]
    fn matched_modules_skips_another_models_lora() {
        let model = tiny_safetensors("seedvr", &["blocks.0.attn.proj_qkv.vid.weight", "vid_in.proj.weight"]);
        let other = tiny_safetensors("moss", &["diffusion_model.layers.0.proj.q.lora_A.weight", "diffusion_model.layers.0.proj.q.lora_B.weight"]);
        let own = tiny_safetensors("own", &["lora_unet_blocks_0_attn_proj_qkv_vid.lora_down.weight", "lora_unet_blocks_0_attn_proj_qkv_vid.lora_up.weight",
            "diffusion_model.vid_in.proj.lora_A.weight", "diffusion_model.vid_in.proj.lora_B.weight"]);
        let st = SafeTensors::open(&model).unwrap();
        assert_eq!(matched_modules(Arch::SeedVr2, &st, "", &other).unwrap(), 0);
        assert_eq!(matched_modules(Arch::SeedVr2, &st, "", &own).unwrap(), 2);
        drop(st);
        for p in [model, other, own] {
            let _ = std::fs::remove_file(p);
        }
    }

    #[test]
    fn fused_slices_take_weights_and_biases_in_every_algorithm() {
        let file = tiny_safetensors("fused", &["transformer.single_transformer_blocks.0.attn.to_k.lora_A.weight", "transformer.single_transformer_blocks.0.attn.to_k.lora_B.weight",
            "transformer.single_transformer_blocks.0.attn.to_q.diff_b", "lycoris_single_transformer_blocks_0_proj_mlp.lokr_w1", "lycoris_single_transformer_blocks_0_proj_mlp.lokr_w2",
            "transformer.norm_out.linear.diff", "diffusion_model.double_blocks.0.img_attn.qkv.hada_w1_a", "diffusion_model.double_blocks.0.img_attn.qkv.hada_w1_b",
            "diffusion_model.double_blocks.0.img_attn.qkv.hada_w2_a", "diffusion_model.double_blocks.0.img_attn.qkv.hada_w2_b", "transformer.other.lora_A.weight",
            "transformer.other.lora_B.weight"]);
        let tensors: HashMap<String, usize> = [("single_blocks.0.linear1.weight", 21504), ("single_blocks.0.linear1.bias", 21504), ("double_blocks.0.img_attn.qkv.weight", 9216),
            ("final_layer.adaLN_modulation.1.weight", 6144)].map(|(k, r)| (k.to_string(), r)).into();
        let map = key_map(Arch::Flux, &tensors.iter().map(|(k, r)| (k.clone(), *r)).collect::<Vec<_>>());
        let st = SafeTensors::open(&file).unwrap();
        let (found, ignored) = load_patches(&st, 0, "test", 1.0, Arch::Flux, &map, &tensors).unwrap();
        drop(st);
        let _ = std::fs::remove_file(file);
        let of = |tensor: &str, rows: Option<(usize, usize)>| found.iter().find(|(t, p)| t == tensor && p.rows == rows).map(|(_, p)| p).unwrap();
        assert!(matches!(of("single_blocks.0.linear1.weight", Some((3072, 3072))).op, Op::Lora { .. }));
        assert!(matches!(of("single_blocks.0.linear1.bias", Some((0, 3072))).op, Op::Diff(_)));
        assert!(matches!(of("single_blocks.0.linear1.weight", Some((9216, 12288))).op, Op::Lokr { .. }));
        assert!(matches!(of("double_blocks.0.img_attn.qkv.weight", None).op, Op::Loha { .. }));
        assert_eq!(of("final_layer.adaLN_modulation.1.weight", None).way, Way::Swapped);
        assert_eq!((found.len(), ignored), (5, 1));
    }

    #[test]
    fn a_swapped_modulation_moves_scale_to_its_place() {
        // diffusers' rows are scale, scale, shift, shift; the model's are shift first
        let mut rows = [1, 1, 2, 2, 3, 3, 4, 4];
        swap_halves(&mut rows);
        assert_eq!(rows, [3, 3, 4, 4, 1, 1, 2, 2]);
    }

    #[test]
    fn seed_is_comfys_crc() {
        assert_eq!(string_to_seed("123456789"), 0xCBF4_3926);
    }

    #[test]
    fn moss_splits_fused_qkv() {
        let m = key_map(Arch::Moss, &[("layers.0.proj.qkv.weight".to_string(), 9216)]);
        let to = Target::rows("layers.0.proj.qkv.weight", 3072, 3072);
        assert_eq!(m["diffusion_model.layers.0.proj.k"], to);
        assert_eq!(m["layers.0.proj.k"], to);
        assert_eq!(m["lora_unet_layers_0_proj_k"], to);
        assert_eq!(m["layers.0.proj.qkv"].rows, None);
    }

    #[test]
    fn krea_maps_diffusers_names() {
        let m = key_map(Arch::Krea2, &[("blocks.0.attn.gate.weight".to_string(), 6144), ("txtfusion.projector.weight".to_string(), 1)]);
        assert_eq!(m["transformer.transformer_blocks.0.attn.to_gate"].tensor, "blocks.0.attn.gate.weight");
        assert_eq!(m["diffusion_model.blocks.0.attn.gate"].tensor, "blocks.0.attn.gate.weight");
        assert_eq!(m["lycoris_text_fusion_projector"].tensor, "txtfusion.projector.weight");
    }

    #[test]
    fn sensenova_takes_comfys_converted_names() {
        let gen = "language_model.model.layers.3.self_attn.q_proj_mot_gen.weight";
        let m = key_map(Arch::SenseNova, &[(gen.to_string(), 4096), ("language_model.model.layers.3.mlp_mot_gen.down_proj.weight".to_string(), 4096),
            ("language_model.model.layers.3.self_attn.q_proj.weight".to_string(), 4096)]);
        assert_eq!(m["diffusion_model.layers.3.self_attn.q_proj"].tensor, gen);
        assert_eq!(m["lora_unet_layers_3_mlp_down_proj"].tensor, "language_model.model.layers.3.mlp_mot_gen.down_proj.weight");
        // the text tower is ComfyUI's text encoder, not the diffusion model
        assert_eq!(m.len(), 4);
        assert_eq!(Arch::SenseNova.module("language_model.model.layers.3.self_attn.q_proj_mot_gen"), "diffusion_model.layers.3.self_attn.q_proj");
        assert_eq!(sensenova_name("fm_modules.vision_model_mot_gen.embeddings.patch_embedding.weight").unwrap(), "patch_embed.patch_embedding.weight");
    }

    #[test]
    fn qwen21_takes_diffusers_names_as_stored() {
        let m = key_map(Arch::Qwen21, &[("transformer_blocks.3.attn.to_out.0.weight".to_string(), 4096), ("transformer_blocks.3.img_mlp.gate_up.weight".to_string(), 24576)]);
        assert_eq!(m["diffusion_model.transformer_blocks.3.attn.to_out.0"].tensor, "transformer_blocks.3.attn.to_out.0.weight");
        assert_eq!(m["lora_unet_transformer_blocks_3_img_mlp_gate_up"].rows, None);
        assert_eq!(Arch::Qwen21.module("transformer_blocks.3.attn.to_out.0"), "diffusion_model.transformer_blocks.3.attn.to_out.0");
    }

    #[test]
    fn anima_uses_module_paths() {
        let m = key_map(Arch::Anima, &[("blocks.0.cross_attn.k_proj.weight".to_string(), 2048)]);
        assert_eq!(m["lora_unet_blocks_0_cross_attn_k_proj"].tensor, "blocks.0.cross_attn.k_proj.weight");
        assert_eq!(m["diffusion_model.blocks.0.cross_attn.k_proj"].tensor, "blocks.0.cross_attn.k_proj.weight");
        assert!(!m.contains_key("blocks.0.cross_attn.k_proj"));
    }

    #[test]
    fn anima_loras_of_the_base_model_move_to_their_blocks_in_29b() {
        let model = |blocks: usize| -> HashMap<String, usize> {
            (0..blocks).map(|b| (format!("blocks.{b}.mlp.layer1.weight"), 8192)).chain([("llm_adapter.blocks.5.mlp.0.weight".to_string(), 4096)]).collect()
        };
        let patched = |modules: &[&str], blocks: usize| {
            let file = tiny_safetensors(&format!("anima-{blocks}-{}", modules.len()), &modules.iter().map(|m| format!("{m}.diff")).collect::<Vec<_>>().iter().map(String::as_str).collect::<Vec<_>>());
            let tensors = model(blocks);
            let map = key_map(Arch::Anima, &tensors.iter().map(|(k, r)| (k.clone(), *r)).collect::<Vec<_>>());
            let st = SafeTensors::open(&file).unwrap();
            let found = load_patches(&st, 0, "test", 1.0, Arch::Anima, &map, &tensors).map(|(p, _)| p.into_iter().map(|(t, _)| t).collect::<Vec<_>>());
            drop(st);
            let _ = std::fs::remove_file(file);
            found
        };
        // both spellings; the text adapter's blocks stay
        let base = ["diffusion_model.blocks.0.mlp.layer1", "diffusion_model.blocks.2.mlp.layer1", "lora_unet_blocks_27_mlp_layer1", "diffusion_model.llm_adapter.blocks.5.mlp.0"];
        assert_eq!(patched(&base, 40).unwrap(), ["blocks.0.mlp.layer1.weight", "blocks.3.mlp.layer1.weight", "blocks.39.mlp.layer1.weight", "llm_adapter.blocks.5.mlp.0.weight"]);
        assert_eq!(patched(&base, 28).unwrap(), ["blocks.0.mlp.layer1.weight", "blocks.2.mlp.layer1.weight", "blocks.27.mlp.layer1.weight", "llm_adapter.blocks.5.mlp.0.weight"]);
        // the bigger model's own LoRA stays as it is there, and doesn't fit the smaller one
        let own = ["diffusion_model.blocks.2.mlp.layer1", "lora_unet_blocks_39_mlp_layer1"];
        assert_eq!(patched(&own, 40).unwrap(), ["blocks.2.mlp.layer1.weight", "blocks.39.mlp.layer1.weight"]);
        assert!(patched(&own, 28).unwrap_err().is::<Unsupported>());
    }

    #[test]
    fn text_encoders_use_comfys_three_names() {
        let m = key_map(Arch::TextEncoder { comfy: "qwen3_06b", vision: false }, &[("layers.0.self_attn.q_proj.weight".to_string(), 4096)]);
        for k in ["lora_te_layers_0_self_attn_q_proj", "text_encoders.transformer.model.layers.0.self_attn.q_proj",
            "text_encoders.qwen3_06b.transformer.model.layers.0.self_attn.q_proj"] {
            assert_eq!(m[k].tensor, "layers.0.self_attn.q_proj.weight");
        }
        assert_eq!(Arch::TextEncoder { comfy: "qwen3_06b", vision: false }.module("layers.0"), "qwen3_06b.transformer.model.layers.0");
    }

    #[test]
    fn vision_towers_use_comfys_visual_names() {
        let m = key_map(Arch::Vision { comfy: "qwen3vl_8b" }, &[("blocks.0.attn.qkv.weight".to_string(), 3456)]);
        for k in ["text_encoders.transformer.visual.blocks.0.attn.qkv", "text_encoders.qwen3vl_8b.transformer.visual.blocks.0.attn.qkv"] {
            assert_eq!(m[k].tensor, "blocks.0.attn.qkv.weight");
        }
    }
}
