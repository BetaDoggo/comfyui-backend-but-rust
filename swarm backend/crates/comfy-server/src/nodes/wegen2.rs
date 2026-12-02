//! `WeGen2ImageGenerate`: WeGen2's text to image, or an edit or composition of pictures, in one node. One file holds the
//! model, its tokenizer and its pixel patchify, and it draws in pixels with its own sampler, so there is no VAE, text
//! encoder, sampler or scheduler to wire. ComfyUI has no node for it; this one is the engine's, for a SwarmUI extension
//! to call.

use swarm_engine_api::{ModelFolder, WegenImageRequest};

use super::loaders::resolve;
use super::{input_err, NodeError, NodeOutput, NodeRegistry};
use crate::env::ServerEnv;
use crate::schema::*;
use crate::value::Value;

/// Picture inputs `images.image_1` and on, as SwarmUI names an Autogrow's members.
const MAX_PICTURES: u32 = 8;
/// Where the file may be: SwarmUI lists both folders as models.
const FOLDERS: [ModelFolder; 2] = [ModelFolder::DiffusionModels, ModelFolder::Checkpoints];

fn models(env: &ServerEnv) -> Vec<String> {
    let mut v = env.models.list(ModelFolder::DiffusionModels);
    v.extend(env.models.list(ModelFolder::Checkpoints));
    v
}

pub fn register(r: &mut NodeRegistry, env: &ServerEnv) {
    r.add(
        env,
        |env| {
            let names = (1..=MAX_PICTURES).map(|n| format!("image_{n}")).collect();
            NodeSchema::new("WeGen2ImageGenerate", "WeGen2 Generate", "image")
                .describe("WeGen2: text to image in pixels, or with pictures an edit or composition of them, by the model's own sampler. Needs the file tools/wegen2_convert.py writes. The model's prompt enhancer isn't run: the prompt goes in as written.")
                .input(combo("unet_name", &models(env)))
                .input(string("prompt", "", true))
                .input(int_step("width", 1024, 32, 8192, 32).tooltip("A multiple of 32."))
                .input(int_step("height", 1024, 32, 8192, 32))
                .input(int("seed", 0, 0, MAX_SEED))
                .input(int("batch_size", 1, 1, 64).tooltip("Images made one after another, each with the next seed."))
                .input(int("steps", 50, 2, 1000).tooltip("Schedule points, as the model counts them: 50 by default, 49 updates."))
                .input(float("cfg", 4.0, 1.0, 30.0, 0.1).tooltip("Text guidance, 4 by default. 1 turns it off and halves the time."))
                .input(float("image_cfg", 1.0, 1.0, 30.0, 0.05).tooltip("An edit's guidance by its pictures, off (1) by default. Above 1 it adds a third pass per step and needs cfg above 1."))
                .input(autogrow_names("images", names, link("image", "IMAGE")).optional().tooltip("Pictures to edit or combine, in socket order. Without any, text to image."))
                .output("IMAGE", "IMAGE")
        },
        |i, ctx| {
            let dim = |name: &str| -> Result<u32, NodeError> {
                let v = i.int(name)?;
                if v <= 0 || v % 32 != 0 || v > u32::MAX as i64 {
                    return Err(input_err(format!("WeGen2ImageGenerate: {name} must be a positive multiple of 32, not {v}")));
                }
                Ok(v as u32)
            };
            let at_least = |name: &str, min: i64| -> Result<u32, NodeError> {
                let v = i.int(name)?;
                if v < min || v > u32::MAX as i64 {
                    return Err(input_err(format!("WeGen2ImageGenerate: {name} must be {min} or more, not {v}")));
                }
                Ok(v as u32)
            };
            let pictures = i
                .group("images")
                .into_iter()
                .map(|(_, v)| match v {
                    Value::Image(b) => Ok(b.clone()),
                    other => Err(input_err(format!("WeGen2ImageGenerate: images take IMAGE, not {}", other.type_name()))),
                })
                .collect::<Result<Vec<_>, _>>()?;
            let req = WegenImageRequest {
                model: resolve(ctx.env, &FOLDERS, i.string("unet_name")?)?,
                prompt: i.string("prompt")?.to_string(),
                pictures,
                width: dim("width")?,
                height: dim("height")?,
                seed: i.int("seed")? as u64,
                batch_size: at_least("batch_size", 1)?,
                steps: at_least("steps", 2)?,
                cfg: i.float("cfg")?,
                image_cfg: i.float("image_cfg")?,
            };
            let engine = ctx.engine;
            Ok(NodeOutput::one(Value::Image(engine.wegen2_image(&req, ctx)?)))
        },
    );

    r.add(
        env,
        |env| {
            NodeSchema::new("WeGen2ImageLoad", "WeGen2 Load", "image")
                .describe("Loads WeGen2 without generating: the SwarmUI extension's model preload.")
                .input(combo("unet_name", &models(env)))
                .output_node()
        },
        |i, ctx| {
            let model = resolve(ctx.env, &FOLDERS, i.string("unet_name")?)?;
            ctx.engine.wegen2_load(&model)?;
            Ok(NodeOutput::empty())
        },
    );
}
