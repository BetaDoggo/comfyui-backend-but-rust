//! ComfyUI-Steppe's nodes, under their own names and inputs, so one workflow runs here and on a ComfyUI with that node pack:
//! latent upscalers and translators, and AyVAE's loader, encode and decode. Files are never downloaded here, so the lists
//! hold only what is in the folders.

use std::io::Read;
use std::path::Path;
use std::sync::Arc;

use swarm_engine_api::{AyVaeDecodeRequest, AyVaeEncodeRequest, EngineError, Mask, ModelFile, ModelFolder, Opaque, SteppeRequest, SteppeSettings, SteppeTask};

use super::loaders::resolve;
use super::{input_err, ExecContext, NodeError, NodeInputs, NodeOutput, NodeRegistry, NodeResult};
use crate::env::ServerEnv;
use crate::schema::*;
use crate::value::Value;

const UPSCALER: &str = "STEPPE_UPSCALER";
const TRANSLATOR: &str = "STEPPE_TRANSLATOR";
const AYVAE: &str = "AYVAE";
/// The released AyVAE file.
const AYVAE_FILE: &str = "ayvae_2d.safetensors";
const DEFAULT_UPSCALER: &str = "steppe_ayvae_recursive_500M_1step.safetensors";
/// Where translators may be; the second is for files put beside the upscalers.
const TRANSLATOR_FOLDERS: [ModelFolder; 2] = [ModelFolder::LatentTranslateModels, ModelFolder::LatentUpscaleModels];
const DTYPES: [&str; 3] = ["auto", "bfloat16", "float32"];

const HFF: &str = "How much fine detail the result has, 0 to 1. -1 lets the model decide. Steppe Measure HFF takes it from a picture.";
const GUIDANCE: &str = "1 is off. One-step upscalers take it as a learned input at no cost, 2 also works well; AyVAE's one-step translators ignore it. Base models guide between hff and negative hff, at twice the time.";
const STEPS: &str = "Base models only. 0 is the model's own.";
const TILED: &str = "Tiles give the same result as one pass, so this only trades speed for VRAM.";

/// A safetensors file's metadata, if it can be read.
fn metadata(path: &Path) -> Option<serde_json::Value> {
    const MOST: u64 = 16 << 20;
    let mut f = std::fs::File::open(path).ok()?;
    let mut n = [0u8; 8];
    f.read_exact(&mut n).ok()?;
    let n = u64::from_le_bytes(n);
    if n > MOST {
        return None;
    }
    let mut h = vec![0u8; n as usize];
    f.read_exact(&mut h).ok()?;
    serde_json::from_slice::<serde_json::Value>(&h).ok()?.get("__metadata__").cloned()
}

/// Whether a file is a Steppe model for one of the loaders: by its metadata, or by its released name if it has none.
fn is_model(file: &ModelFile, translator: bool) -> bool {
    match metadata(&file.path) {
        Some(m) => m.get("steppe.format").is_some() && m.get("steppe.source_latent_space").and_then(|v| v.as_str()).is_some_and(|s| !s.is_empty()) == translator,
        None => {
            let name = file.name.rsplit('/').next().unwrap_or("").to_ascii_lowercase();
            name.starts_with("steppe_") && name.contains("_to_") == translator
        }
    }
}

fn is_ayvae(file: &ModelFile) -> bool {
    file.name.rsplit('/').next().is_some_and(|n| n.eq_ignore_ascii_case(AYVAE_FILE)) || metadata(&file.path).is_some_and(|m| m.get("ayvae").is_some())
}

fn list(env: &ServerEnv, folders: &[ModelFolder], keep: impl Fn(&ModelFile) -> bool) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for f in folders {
        for name in env.models.list(*f) {
            if !out.contains(&name) && env.models.resolve(*f, &name).is_some_and(|m| keep(&m)) {
                out.push(name);
            }
        }
    }
    out
}

/// A list of files with `default` chosen if it's there.
fn files(input: &str, names: &[String], default: &str) -> InputSpec {
    if names.iter().any(|n| n == default) { combo_default(input, names, default) } else { combo(input, names) }
}

/// The AyVAE a model's opacity is relative to: the released file, wherever it is in the VAE folder.
fn reference_ayvae(env: &ServerEnv) -> Option<ModelFile> {
    let names = env.models.list(ModelFolder::Vae);
    let name = names.iter().find(|n| n.rsplit('/').next().is_some_and(|n| n.eq_ignore_ascii_case(AYVAE_FILE)))?;
    env.models.resolve(ModelFolder::Vae, name)
}

fn dtype() -> InputSpec {
    combo_default("dtype", &DTYPES, "auto").tooltip("This backend runs bfloat16, the type the files are in.")
}

fn compile() -> InputSpec {
    boolean("compile", false).tooltip("ComfyUI only: this backend's kernels are compiled already.")
}

fn check_dtype(i: &NodeInputs) -> Result<(), NodeError> {
    match i.string("dtype")? {
        "float32" => Err(EngineError::Unsupported("Steppe in float32 (this backend runs it in bfloat16: choose auto)".into()).into()),
        _ => Ok(()),
    }
}

fn loaded(ty: &str, file: ModelFile) -> NodeResult {
    Ok(NodeOutput::one(Value::Other { ty: ty.into(), data: Opaque::new(file) }))
}

fn upscale_inputs(s: NodeSchema) -> NodeSchema {
    s.input(link("upscaler", UPSCALER))
        .input(link("latent", "LATENT"))
        .input(boolean("spatial", true).tooltip("Twice the height and width."))
        .input(boolean("temporal", false).tooltip("Twice the frame rate, on video models. Image models ignore it."))
        .input(float("hff", -1.0, -1.0, 1.0, 0.01).tooltip(HFF))
        .input(float("guidance", 1.0, 1.0, 30.0, 0.1).tooltip(GUIDANCE))
        .input(int("steps", 0, 0, 200).tooltip(STEPS))
        .input(int("seed", 0, 0, MAX_SEED))
}

fn translate_inputs(s: NodeSchema) -> NodeSchema {
    s.input(link("translator", TRANSLATOR))
        .input(link("latent", "LATENT"))
        .input(float("hff", -1.0, -1.0, 1.0, 0.01).tooltip(HFF))
        .input(float("guidance", 1.0, 1.0, 30.0, 0.1).tooltip(GUIDANCE))
        .input(int("steps", 0, 0, 200).tooltip(STEPS))
        .input(int("seed", 0, 0, MAX_SEED))
}

fn sampler_inputs(s: NodeSchema) -> NodeSchema {
    s.input(float("negative_hff", -1.0, -1.0, 1.0, 0.01).tooltip("Base models: the hff guidance leads away from. -1 is none."))
        .input(float("shift", 0.0, 0.0, 20.0, 0.1).tooltip("Base models: the schedule's shift. 0 is the model's own."))
        .input(float("noise_scale", -1.0, -1.0, 2.0, 0.01).tooltip("The strength of the starting noise. -1 is the model's own."))
}

fn repeats() -> InputSpec {
    int("repeats", 1, 1, 10).optional().tooltip("Runs the whole upscale again on its own result: 2 is 4x, 3 is 8x. Memory use grows quickly.")
}

/// The sampler settings, where the nodes' -1 and 0 are the model's own values.
fn settings(i: &NodeInputs, advanced: bool) -> Result<SteppeSettings, NodeError> {
    let at_least_0 = |name: &str| -> Result<Option<f64>, NodeError> { Ok(Some(i.float(name)?).filter(|v| *v >= 0.0)) };
    Ok(SteppeSettings {
        hff: at_least_0("hff")?,
        negative_hff: if advanced { at_least_0("negative_hff")? } else { None },
        guidance: i.float("guidance")?,
        steps: Some(i.uint("steps")?).filter(|v| *v > 0),
        shift: if advanced { Some(i.float("shift")?).filter(|v| *v > 0.0) } else { None },
        noise_scale: if advanced { at_least_0("noise_scale")? } else { None },
        seed: i.int("seed")? as u64,
    })
}

fn run(i: &NodeInputs, ctx: &mut ExecContext, advanced: bool, task: SteppeTask) -> NodeResult {
    let model = match task {
        SteppeTask::Translate => i.other::<ModelFile>("translator", TRANSLATOR)?,
        SteppeTask::Upscale { .. } => i.other::<ModelFile>("upscaler", UPSCALER)?,
    };
    let req = SteppeRequest { model: model.clone(), ayvae: reference_ayvae(ctx.env), latent: i.latent("latent")?.clone(), task, settings: settings(i, advanced)? };
    let engine = ctx.engine;
    Ok(NodeOutput::one(Value::Latent(engine.steppe(&req, ctx)?)))
}

fn upscale(i: &NodeInputs, ctx: &mut ExecContext, advanced: bool) -> NodeResult {
    let repeats = if i.get("repeats").is_some() { i.uint("repeats")? } else { 1 };
    if !(1..=10).contains(&repeats) {
        return Err(input_err("repeats must be an integer from 1 to 10"));
    }
    run(i, ctx, advanced, SteppeTask::Upscale { spatial: i.boolean("spatial")?, temporal: i.boolean("temporal")?, repeats })
}

/// `tiled` and `tile_size` as pixels per tile, 0 for what fits, `None` for one pass.
fn tile_size(i: &NodeInputs) -> Result<Option<u32>, NodeError> {
    Ok(if i.boolean("tiled")? { Some(i.uint("tile_size")? / 64 * 64) } else { None })
}

fn tile_inputs(s: NodeSchema) -> NodeSchema {
    s.input(boolean("tiled", true).tooltip(TILED)).input(int_step("tile_size", 0, 0, 8192, 64).tooltip("In pixels. 0 is the largest that fits."))
}

pub fn register(r: &mut NodeRegistry, env: &ServerEnv) {
    r.add_cacheable(
        env,
        |env| {
            let names = list(env, &[ModelFolder::LatentUpscaleModels], |f| is_model(f, false));
            NodeSchema::new("SteppeLoadUpscaler", "Load Steppe Upscaler", "Steppe")
                .describe("Loads a Steppe latent upscaler from latent_upscale_models. Pick the one for your latents' VAE: steppe_ayvae_* for AyVAE, steppe_flux_2_* for FLUX.2's (MOSS Image).")
                .input(files("model_name", &names, DEFAULT_UPSCALER))
                .input(dtype())
                .input(compile())
                .input(combo_default("h3_tiling", &["auto", "tiled", "full"], "auto").optional().tooltip("For MiniMax H3's video upscalers, which this backend doesn't run."))
                .output(UPSCALER, "upscaler")
        },
        |i, ctx| {
            check_dtype(i)?;
            let file = resolve(ctx.env, &[ModelFolder::LatentUpscaleModels], i.string("model_name")?)?;
            ctx.engine.steppe_check(&file, false)?;
            loaded(UPSCALER, file)
        },
    );

    r.add(
        env,
        |_| {
            upscale_inputs(NodeSchema::new("SteppeUpscaleLatent", "Steppe Upscale Latent", "Steppe").describe("Upscales a latent 2x with a Steppe model. The result decodes with its VAE as it is, with no sampling after it."))
                .input(repeats())
                .output("LATENT", "LATENT")
        },
        |i, ctx| upscale(i, ctx, false),
    );

    r.add(
        env,
        |_| {
            sampler_inputs(upscale_inputs(NodeSchema::new("SteppeUpscaleLatentAdvanced", "Steppe Upscale Latent (Advanced)", "Steppe").describe("Steppe latent upscaling with its sampler's settings.")))
                .input(int("temporal_window", 0, 0, 1024).tooltip("Video models: latent frames per window, 0 for the whole clip."))
                .input(int("temporal_context", 2, 1, 16).tooltip("Video models: frames each window shares with the one before."))
                .input(repeats())
                .output("LATENT", "LATENT")
        },
        |i, ctx| upscale(i, ctx, true),
    );

    r.add(
        env,
        |_| {
            NodeSchema::new("SteppeMeasureHFF", "Steppe Measure HFF", "Steppe")
                .describe("How much fine detail an image has, 0 to 1, averaged over a batch: the hff to match its sharpness. Measure at the target resolution.")
                .input(link("image", "IMAGE"))
                .output("FLOAT", "hff")
        },
        |i, ctx| Ok(NodeOutput::one(Value::Float(ctx.engine.steppe_hff(i.image("image")?)?))),
    );

    r.add_cacheable(
        env,
        |env| {
            NodeSchema::new("SteppeLoadTranslator", "Load Steppe Translator", "Steppe")
                .describe("Loads a Steppe latent translator from latent_translate_models: it turns one VAE's latents into another's of the same picture.")
                .input(combo("model_name", &list(env, &TRANSLATOR_FOLDERS, |f| is_model(f, true))))
                .input(dtype())
                .input(compile())
                .output(TRANSLATOR, "translator")
        },
        |i, ctx| {
            check_dtype(i)?;
            let file = resolve(ctx.env, &TRANSLATOR_FOLDERS, i.string("model_name")?)?;
            ctx.engine.steppe_check(&file, true)?;
            loaded(TRANSLATOR, file)
        },
    );

    r.add(
        env,
        |_| {
            translate_inputs(NodeSchema::new("SteppeTranslateLatent", "Steppe Translate Latent", "Steppe").describe("Turns one VAE's latents into another's, at the same resolution. Decode the result with the other VAE."))
                .output("LATENT", "LATENT")
        },
        |i, ctx| run(i, ctx, false, SteppeTask::Translate),
    );

    r.add(
        env,
        |_| {
            sampler_inputs(translate_inputs(NodeSchema::new("SteppeTranslateLatentAdvanced", "Steppe Translate Latent (Advanced)", "Steppe").describe("Steppe latent translation with its sampler's settings.")))
                .output("LATENT", "LATENT")
        },
        |i, ctx| run(i, ctx, true, SteppeTask::Translate),
    );

    r.add_cacheable(
        env,
        |env| {
            NodeSchema::new("SteppeLoadAyVAE", "Load AyVAE", "Steppe/AyVAE")
                .describe("Loads AyVAE, Steppe's RGBA image VAE, from the VAE folder.")
                .input(files("vae_name", &list(env, &[ModelFolder::Vae], is_ayvae), AYVAE_FILE))
                .input(dtype())
                .output(AYVAE, "ayvae")
        },
        |i, ctx| {
            check_dtype(i)?;
            let file = resolve(ctx.env, &[ModelFolder::Vae], i.string("vae_name")?)?;
            ctx.engine.ayvae_check(&file)?;
            loaded(AYVAE, file)
        },
    );

    r.add(
        env,
        |_| {
            let s = NodeSchema::new("SteppeAyVAEEncode", "AyVAE Encode", "Steppe/AyVAE")
                .describe("Encodes an image, with its opacity, into an AyVAE latent. Its sides are cropped at the centre to multiples of 8.")
                .input(link("ayvae", AYVAE))
                .input(link("image", "IMAGE").tooltip("RGB, or RGBA with straight alpha."))
                .input(boolean("encode_alpha", true).tooltip("Encode opacity from the mask or an RGBA image. Off takes the image as opaque."));
            tile_inputs(s)
                .input(link("mask", "MASK").optional().tooltip("Opacity as a mask, 1 being transparent, as Load Image makes it. Used instead of the image's alpha."))
                .input(compile().optional())
                .output("LATENT", "LATENT")
        },
        |i, ctx| {
            let req = AyVaeEncodeRequest {
                vae: i.other::<ModelFile>("ayvae", AYVAE)?.clone(),
                images: i.image("image")?.clone(),
                alpha: i.boolean("encode_alpha")?,
                mask: i.opt_mask("mask")?.cloned(),
                tile_size: tile_size(i)?,
            };
            let engine = ctx.engine;
            Ok(NodeOutput::one(Value::Latent(engine.ayvae_encode(&req, ctx)?)))
        },
    );

    r.add(
        env,
        |_| {
            let s = NodeSchema::new("SteppeAyVAEDecode", "AyVAE Decode", "Steppe/AyVAE")
                .describe("Decodes an AyVAE latent. The mask is 1 where the image is transparent, and all 0 without decode_alpha.")
                .input(link("ayvae", AYVAE))
                .input(link("samples", "LATENT"))
                .input(combo_default("effort", &["low", "medium", "high"], "high").tooltip("Which decoder: high is the best, medium is faster and slightly softer, low is only a preview."))
                .input(boolean("decode_alpha", false).tooltip("On makes an RGBA image, off an RGB one."));
            tile_inputs(s)
                .input(compile().optional())
                .input(boolean("preview", true).optional().tooltip("ComfyUI only: a live preview in the node."))
                .output("IMAGE", "image")
                .output("MASK", "mask")
        },
        |i, ctx| {
            let alpha = i.boolean("decode_alpha")?;
            let req = AyVaeDecodeRequest {
                vae: i.other::<ModelFile>("ayvae", AYVAE)?.clone(),
                latent: i.latent("samples")?.clone(),
                effort: i.string("effort")?.into(),
                alpha,
                tile_size: tile_size(i)?,
            };
            let engine = ctx.engine;
            let image = engine.ayvae_decode(&req, ctx)?;
            let mask = Mask { count: image.count, height: image.height, width: image.width, data: Arc::new(image.alpha().iter().map(|a| 1.0 - a).collect()) };
            Ok(NodeOutput::values(vec![Value::Image(image), Value::Mask(mask)]))
        },
    );
}
