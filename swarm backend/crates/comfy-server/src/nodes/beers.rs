//! `BeersImageGenerate`: Beers-CPT's text to image, or an edit of pictures, in one node. One checkpoint holds the
//! language model, its vision tower and the diffusion heads, and draws in pixels with its own sampler, so there is no
//! VAE, text encoder, sampler or scheduler to wire. ComfyUI has no node for it; this one is the engine's, for a SwarmUI
//! extension to call.

use swarm_engine_api::{BeersImageRequest, ModelFolder};

use super::loaders::resolve;
use super::{input_err, NodeError, NodeOutput, NodeRegistry};
use crate::env::ServerEnv;
use crate::schema::*;
use crate::value::Value;

/// Picture inputs `images.image_1` and on, as SwarmUI names an Autogrow's members.
const MAX_PICTURES: u32 = 8;

pub fn register(r: &mut NodeRegistry, env: &ServerEnv) {
    r.add(
        env,
        |env| {
            let names = (1..=MAX_PICTURES).map(|n| format!("image_{n}")).collect();
            NodeSchema::new("BeersImageGenerate", "Beers-CPT Generate", "image")
                .describe("Beers-CPT: text to image in pixels, or with pictures an edit of them, by the model's own sampler. Either shard of the release's folder in Stable-diffusion loads both.")
                .input(combo("ckpt_name", &env.models.list(ModelFolder::Checkpoints)))
                .input(string("prompt", "", true))
                .input(string("negative", "", true).tooltip("Empty is the model's unconditional branch, which has no prompt at all."))
                .input(int_step("width", 1024, 32, 8192, 32).tooltip("A multiple of 32."))
                .input(int_step("height", 1024, 32, 8192, 32))
                .input(int("seed", 0, 0, MAX_SEED))
                .input(int("batch_size", 1, 1, 64).tooltip("Images made together, each with the next seed."))
                .input(int("steps", 75, 1, 1000).tooltip("The model's own default is 75."))
                .input(float("cfg", 4.0, 1.0, 30.0, 0.1).tooltip("Text guidance: the model uses 4 for text to image and 6 for edits. 1 turns it off."))
                .input(float("image_cfg", 1.25, 1.0, 30.0, 0.05).tooltip("An edit's guidance by its pictures (1.25 by default). 1 drops the branch without them, saving a third of the time."))
                .input(float("shift", 3.0, 0.1, 30.0, 0.1).tooltip("The schedule's shift: the model uses 3 for text to image and 6 for edits."))
                .input(float("kappa", 0.35, 0.0, 1.0, 0.01).tooltip("How much the two-end-dense schedule gathers steps at both ends (0.35 by default)."))
                .input(autogrow_names("images", names, link("image", "IMAGE")).optional().tooltip("Pictures to edit, in socket order. Without any, text to image."))
                .output("IMAGE", "IMAGE")
        },
        |i, ctx| {
            let dim = |name: &str| -> Result<u32, NodeError> {
                let v = i.int(name)?;
                if v <= 0 || v % 32 != 0 || v > u32::MAX as i64 {
                    return Err(input_err(format!("BeersImageGenerate: {name} must be a positive multiple of 32, not {v}")));
                }
                Ok(v as u32)
            };
            let positive = |name: &str| -> Result<u32, NodeError> {
                let v = i.int(name)?;
                if v < 1 || v > u32::MAX as i64 {
                    return Err(input_err(format!("BeersImageGenerate: {name} must be 1 or more, not {v}")));
                }
                Ok(v as u32)
            };
            let pictures = i
                .group("images")
                .into_iter()
                .map(|(_, v)| match v {
                    Value::Image(b) => Ok(b.clone()),
                    other => Err(input_err(format!("BeersImageGenerate: images take IMAGE, not {}", other.type_name()))),
                })
                .collect::<Result<Vec<_>, _>>()?;
            let req = BeersImageRequest {
                model: resolve(ctx.env, &[ModelFolder::Checkpoints], i.string("ckpt_name")?)?,
                prompt: i.string("prompt")?.to_string(),
                negative: i.string("negative")?.to_string(),
                pictures,
                width: dim("width")?,
                height: dim("height")?,
                seed: i.int("seed")? as u64,
                batch_size: positive("batch_size")?,
                steps: positive("steps")?,
                cfg: i.float("cfg")?,
                image_cfg: i.float("image_cfg")?,
                shift: i.float("shift")?,
                kappa: i.float("kappa")?,
            };
            let engine = ctx.engine;
            Ok(NodeOutput::one(Value::Image(engine.beers_image(&req, ctx)?)))
        },
    );

    r.add(
        env,
        |env| {
            NodeSchema::new("BeersImageLoad", "Beers-CPT Load", "image")
                .describe("Loads Beers-CPT without generating: the SwarmUI extension's model preload.")
                .input(combo("ckpt_name", &env.models.list(ModelFolder::Checkpoints)))
                .output_node()
        },
        |i, ctx| {
            let model = resolve(ctx.env, &[ModelFolder::Checkpoints], i.string("ckpt_name")?)?;
            ctx.engine.beers_load(&model)?;
            Ok(NodeOutput::empty())
        },
    );
}
