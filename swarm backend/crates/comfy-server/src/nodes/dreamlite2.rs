//! `DreamLite2Generate`: DreamLite2's text to image, or an edit or composition of pictures, in one node. The model samples
//! with its own schedule and guides an edit by its text and its pictures apart, which ComfyUI's samplers have no place
//! for, so the node takes the three files and does it all. ComfyUI has no node for it; this one is the engine's, for a
//! SwarmUI extension to call.

use swarm_engine_api::{DreamLite2Files, DreamLite2ImageRequest, ModelFolder};

use super::loaders::resolve;
use super::{input_err, NodeError, NodeInputs, NodeOutput, NodeRegistry};
use crate::env::ServerEnv;
use crate::schema::*;
use crate::value::Value;

/// Picture inputs `images.image_1` and on, as SwarmUI names an Autogrow's members.
const MAX_PICTURES: u32 = 8;
/// Where the diffusion model may be: SwarmUI lists both folders as models.
const FOLDERS: [ModelFolder; 2] = [ModelFolder::DiffusionModels, ModelFolder::Checkpoints];

/// The inputs that name the model's files.
fn files(schema: NodeSchema, env: &ServerEnv) -> NodeSchema {
    let mut dits = env.models.list(ModelFolder::DiffusionModels);
    dits.extend(env.models.list(ModelFolder::Checkpoints));
    schema
        .input(combo("unet_name", &dits).tooltip("dreamlite2_mobile or dreamlite2_base."))
        .input(combo("clip_name", &env.models.list(ModelFolder::TextEncoders)).tooltip("Qwen3.5 0.8B, from DreamLite2's release."))
        .input(combo("vae_name", &env.models.list(ModelFolder::Vae)).tooltip("TAEF2, from DreamLite2's release."))
}

fn resolve_files(i: &NodeInputs, env: &ServerEnv) -> Result<DreamLite2Files, NodeError> {
    Ok(DreamLite2Files {
        model: resolve(env, &FOLDERS, i.string("unet_name")?)?,
        text_encoder: resolve(env, &[ModelFolder::TextEncoders], i.string("clip_name")?)?,
        vae: resolve(env, &[ModelFolder::Vae], i.string("vae_name")?)?,
    })
}

pub fn register(r: &mut NodeRegistry, env: &ServerEnv) {
    r.add(
        env,
        |env| {
            let names = (1..=MAX_PICTURES).map(|n| format!("image_{n}")).collect();
            files(NodeSchema::new("DreamLite2Generate", "DreamLite2 Generate", "image"), env)
                .describe("DreamLite2: text to image, or with pictures an edit or composition of them, by the model's own schedule and guidance. Mobile takes 4 steps with both guidances at 1; Base takes 20 with cfg 7.5, or 4 for an edit.")
                .input(string("prompt", "", true))
                .input(string("negative", "", true).tooltip("Only read when a guidance is above 1."))
                .input(int_step("width", 1024, 32, 8192, 32).tooltip("A multiple of 32."))
                .input(int_step("height", 1024, 32, 8192, 32))
                .input(int("seed", 0, 0, MAX_SEED))
                .input(int("batch_size", 1, 1, 64).tooltip("Images made one after another, each with the next seed."))
                .input(int("steps", 4, 1, 1000).tooltip("Mobile is made for 4, Base for 20."))
                .input(float("cfg", 1.0, 1.0, 30.0, 0.1).tooltip("Text guidance: 1 (off) for Mobile, which is distilled. Base uses 7.5, or 4 for an edit."))
                .input(float("image_cfg", 1.0, 1.0, 30.0, 0.05).tooltip("An edit's guidance by its pictures: 1 (off) for Mobile, 1.5 for Base."))
                .input(boolean("match_picture", false).tooltip("An edit takes the trained size nearest the first picture's shape, and width and height aren't used. Off, that picture is stretched to width and height."))
                .input(autogrow_names("images", names, link("image", "IMAGE")).optional().tooltip("Pictures to edit or combine, in socket order. Without any, text to image."))
                .output("IMAGE", "IMAGE")
        },
        |i, ctx| {
            let dim = |name: &str| -> Result<u32, NodeError> {
                let v = i.int(name)?;
                if v <= 0 || v % 32 != 0 || v > u32::MAX as i64 {
                    return Err(input_err(format!("DreamLite2Generate: {name} must be a positive multiple of 32, not {v}")));
                }
                Ok(v as u32)
            };
            let positive = |name: &str| -> Result<u32, NodeError> {
                let v = i.int(name)?;
                if v < 1 || v > u32::MAX as i64 {
                    return Err(input_err(format!("DreamLite2Generate: {name} must be 1 or more, not {v}")));
                }
                Ok(v as u32)
            };
            let pictures = i
                .group("images")
                .into_iter()
                .map(|(_, v)| match v {
                    Value::Image(b) => Ok(b.clone()),
                    other => Err(input_err(format!("DreamLite2Generate: images take IMAGE, not {}", other.type_name()))),
                })
                .collect::<Result<Vec<_>, _>>()?;
            let req = DreamLite2ImageRequest {
                files: resolve_files(i, ctx.env)?,
                prompt: i.string("prompt")?.to_string(),
                negative: i.string("negative")?.to_string(),
                pictures,
                match_picture: i.boolean("match_picture")?,
                width: dim("width")?,
                height: dim("height")?,
                seed: i.int("seed")? as u64,
                batch_size: positive("batch_size")?,
                steps: positive("steps")?,
                cfg: i.float("cfg")?,
                image_cfg: i.float("image_cfg")?,
            };
            let engine = ctx.engine;
            Ok(NodeOutput::one(Value::Image(engine.dreamlite2_image(&req, ctx)?)))
        },
    );

    r.add(
        env,
        |env| {
            files(NodeSchema::new("DreamLite2Load", "DreamLite2 Load", "image"), env)
                .describe("Loads DreamLite2 without generating: the SwarmUI extension's model preload.")
                .output_node()
        },
        |i, ctx| {
            ctx.engine.dreamlite2_load(&resolve_files(i, ctx.env)?)?;
            Ok(NodeOutput::empty())
        },
    );
}
