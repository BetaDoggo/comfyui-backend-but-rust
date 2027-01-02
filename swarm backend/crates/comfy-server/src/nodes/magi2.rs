//! `Magi2Generate`: a video with sound by MAGI-2 cut down to one set of experts, in one node. The model draws both at once
//! with its own schedules, and its text encoder and decoders are used for nothing else, so there is nothing to wire. The
//! node is the engine's, for a SwarmUI extension to call: the authors' ComfyUI nodes run the whole model.

use swarm_engine_api::{Magi2Files, Magi2VideoRequest, ModelFolder};

use super::loaders::resolve;
use super::{input_err, NodeError, NodeInputs, NodeOutput, NodeRegistry};
use crate::env::ServerEnv;
use crate::schema::*;
use crate::value::Value;

/// Where the model may be: SwarmUI lists both folders as models.
const FOLDERS: [ModelFolder; 2] = [ModelFolder::DiffusionModels, ModelFolder::Checkpoints];
const RATES: [&str; 2] = ["12.5", "25"];

fn files(schema: NodeSchema, env: &ServerEnv) -> NodeSchema {
    let mut dits = env.models.list(ModelFolder::DiffusionModels);
    dits.extend(env.models.list(ModelFolder::Checkpoints));
    let vaes = env.models.list(ModelFolder::Vae);
    schema
        .input(combo("unet_name", &dits).tooltip("The file tools/magi2_prune.py writes."))
        .input(combo("clip_name", &env.models.list(ModelFolder::TextEncoders)).tooltip("qwen3.5_27b_w4a8_int, from the model's ComfyUI release."))
        .input(combo("vae_name", &vaes).tooltip("magi2_video_vae."))
        .input(combo("audio_vae_name", &vaes).tooltip("magi2_audio_vae."))
}

fn resolve_files(i: &NodeInputs, env: &ServerEnv) -> Result<Magi2Files, NodeError> {
    Ok(Magi2Files {
        model: resolve(env, &FOLDERS, i.string("unet_name")?)?,
        text_encoder: resolve(env, &[ModelFolder::TextEncoders], i.string("clip_name")?)?,
        vae: resolve(env, &[ModelFolder::Vae], i.string("vae_name")?)?,
        audio_vae: resolve(env, &[ModelFolder::Vae], i.string("audio_vae_name")?)?,
    })
}

pub fn register(r: &mut NodeRegistry, env: &ServerEnv) {
    r.add(
        env,
        |env| {
            files(NodeSchema::new("Magi2Generate", "MAGI-2 Generate", "video"), env)
                .describe("MAGI-2 with one fixed set of experts: text to video with sound, by the model's own schedules and without guidance.")
                .input(string("prompt", "", true))
                .input(int_step("width", 640, 16, 4096, 16).tooltip("A multiple of 16."))
                .input(int_step("height", 352, 16, 4096, 16))
                .input(int("frames", 65, 1, 4096).tooltip("Rounded up to 4k + 1 at 12.5 fps, and 4k + 2 at 25."))
                .input(combo("fps", &RATES.map(String::from)))
                .input(int("seed", 0, 0, MAX_SEED))
                .input(int("steps", 16, 1, 1000).tooltip("16, or 8 with the turbo LoRA."))
                .input(float("video_shift", 7.0, 0.01, 100.0, 0.01))
                .input(float("audio_shift", 3.0, 0.01, 100.0, 0.01))
                .input(float("lora_strength", 1.0, -10.0, 10.0, 0.01).tooltip("Read only with a LoRA."))
                .input(combo("lora_name", &env.models.list(ModelFolder::Loras)).optional().tooltip("The turbo LoRA, or another for this model."))
                .output("IMAGE", "IMAGE")
                .output("AUDIO", "AUDIO")
        },
        |i, ctx| {
            let positive = |name: &str, multiple: i64| -> Result<u32, NodeError> {
                let v = i.int(name)?;
                if v <= 0 || v % multiple != 0 || v > u32::MAX as i64 {
                    return Err(input_err(format!("Magi2Generate: {name} must be a positive multiple of {multiple}, not {v}")));
                }
                Ok(v as u32)
            };
            let lora = match i.opt_string("lora_name")? {
                Some(name) => Some((resolve(ctx.env, &[ModelFolder::Loras], name)?, i.float("lora_strength")? as f32)),
                None => None,
            };
            let req = Magi2VideoRequest {
                files: resolve_files(i, ctx.env)?,
                lora,
                prompt: i.string("prompt")?.to_string(),
                width: positive("width", 16)?,
                height: positive("height", 16)?,
                frames: positive("frames", 1)?,
                fps: i.string("fps")?.parse().map_err(|_| input_err("Magi2Generate: fps must be 12.5 or 25"))?,
                seed: i.int("seed")? as u64,
                steps: positive("steps", 1)?,
                video_shift: i.float("video_shift")?,
                audio_shift: i.float("audio_shift")?,
            };
            let engine = ctx.engine;
            let (frames, sound) = engine.magi2_video(&req, ctx)?;
            Ok(NodeOutput { values: vec![Value::Image(frames), Value::Audio(sound)], ..NodeOutput::default() })
        },
    );

    r.add(
        env,
        |env| {
            files(NodeSchema::new("Magi2Load", "MAGI-2 Load", "video"), env)
                .describe("Loads MAGI-2 without generating: the SwarmUI extension's model preload.")
                .output_node()
        },
        |i, ctx| {
            ctx.engine.magi2_load(&resolve_files(i, ctx.env)?)?;
            Ok(NodeOutput::empty())
        },
    );
}
