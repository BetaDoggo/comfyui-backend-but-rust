//! LTX 2.5's nodes: its empty latents, its audio VAE, its frame rate and the picture a clip starts from.

use std::sync::Arc;

use swarm_engine_api::{EmptyLatentKind, LatentOp, LatentSamples, LoadVae, Mask, ModelFolder, VaeDecodeAudioRequest, VaeEncodeRequest};

use super::loaders::resolve;
use super::sampling::empty_latent;
use super::{input_err, NodeOutput, NodeRegistry};
use crate::encode;
use crate::env::ServerEnv;
use crate::schema::*;
use crate::value::Value;

pub fn register(r: &mut NodeRegistry, env: &ServerEnv) {
    r.add(
        env,
        |_| {
            NodeSchema::new("EmptyLTXVLatentVideo", "Empty LTXV Latent Video", "model/latent/ltxv")
                .input(int_step("width", 768, 64, MAX_RESOLUTION, 32))
                .input(int_step("height", 512, 64, MAX_RESOLUTION, 32))
                .input(int_step("length", 97, 1, MAX_RESOLUTION, 8))
                .input(int("batch_size", 1, 1, 4096))
                .output("LATENT", "LATENT")
        },
        |i, ctx| empty_latent(ctx, EmptyLatentKind::LtxvVideo { width: i.uint("width")?, height: i.uint("height")?, length: i.uint("length")? }, i.uint("batch_size")?),
    );

    r.add(
        env,
        |_| {
            NodeSchema::new("LTXVEmptyLatentAudio", "Empty LTXV Latent Audio", "model/latent/ltxv")
                .input(int_step("frames_number", 97, 1, 1000, 1).tooltip("Number of frames."))
                .input(float("frame_rate", 25.0, 1.0, 1000.0, 0.01).tooltip("Number of frames per second."))
                .input(int("batch_size", 1, 1, 4096).tooltip("The number of latent audio samples in the batch."))
                .input(link("audio_vae", "VAE").tooltip("The Audio VAE model to get configuration from."))
                .output("LATENT", "Latent")
        },
        |i, ctx| empty_latent(ctx, EmptyLatentKind::LtxvAudio { frames: i.uint("frames_number")?, fps: i.float("frame_rate")? }, i.uint("batch_size")?),
    );

    r.add_cacheable(
        env,
        |env| {
            NodeSchema::new("SwarmLTXVAudioVAELoader", "Swarm LTXV Audio VAE Loader", "SwarmUI/video")
                .describe("Loads an LTX-2 audio VAE from the VAE models folder.")
                .input(combo("vae_name", &env.models.list(ModelFolder::Vae)).tooltip("Audio VAE file."))
                .output("VAE", "Audio VAE")
        },
        |i, ctx| {
            let file = resolve(ctx.env, &[ModelFolder::Vae], i.string("vae_name")?)?;
            Ok(NodeOutput::one(Value::Vae(ctx.engine.load_vae(&LoadVae { file })?)))
        },
    );

    r.add(
        env,
        |_| {
            NodeSchema::new("LTXVAudioVAEDecode", "LTXV Audio VAE Decode", "model/latent/ltxv")
                .input(link("samples", "LATENT").tooltip("The latent to be decoded."))
                .input(link("audio_vae", "VAE").tooltip("The Audio VAE model used for decoding the latent."))
                .output("AUDIO", "Audio")
        },
        |i, ctx| {
            let req = VaeDecodeAudioRequest { vae: i.vae("audio_vae")?.clone(), latent: i.latent("samples")?.clone(), tiling: None };
            Ok(NodeOutput::one(Value::Audio(ctx.engine.vae_decode_audio(&req)?)))
        },
    );

    r.add(
        env,
        |_| {
            NodeSchema::new("LTXVConditioning", "LTXVConditioning", "model/conditioning/ltxv")
                .input(link("positive", "CONDITIONING"))
                .input(link("negative", "CONDITIONING"))
                .input(float("frame_rate", 25.0, 0.0, 1000.0, 0.01))
                .output("CONDITIONING", "positive")
                .output("CONDITIONING", "negative")
        },
        |i, _| {
            let fps = i.float("frame_rate")?;
            let set = |name: &str| Ok::<_, super::NodeError>(Value::Conditioning(i.conditioning(name)?.map_meta(|m| m.frame_rate = Some(fps))));
            Ok(NodeOutput::values(vec![set("positive")?, set("negative")?]))
        },
    );

    r.add(
        env,
        |_| {
            NodeSchema::new("LTXVPreprocess", "LTXV Preprocess", "video/preprocessors")
                .input(link("image", "IMAGE"))
                .input(int("img_compression", 35, 0, 100).tooltip("Amount of compression to apply on image."))
                .output("IMAGE", "output_image")
        },
        |i, ctx| {
            let (image, crf) = (i.image("image")?, i.uint("img_compression")?);
            if crf == 0 {
                return Ok(NodeOutput::one(Value::Image(image.clone())));
            }
            let mut out: Option<swarm_engine_api::ImageBatch> = None;
            for n in 0..image.count {
                // x264's scale ends at 51, where ComfyUI's encoder clamps it too
                let still = encode::compress_still(&ctx.env.ffmpeg, &ctx.env.temp_dir, &image.slice(n, 1), crf.min(51))?;
                out = Some(match out {
                    Some(o) => o.concat(&still),
                    None => still,
                });
            }
            Ok(NodeOutput::one(Value::Image(out.ok_or_else(|| input_err("no picture to compress"))?)))
        },
    );

    r.add(
        env,
        |_| {
            NodeSchema::new("LTXVImgToVideoInplace", "LTXVImgToVideoInplace", "model/conditioning/ltxv")
                .input(link("vae", "VAE"))
                .input(link("image", "IMAGE"))
                .input(link("latent", "LATENT"))
                .input(float_nostep("strength", 1.0, 0.0, 1.0))
                .input(boolean("bypass", false).tooltip("Bypass the conditioning."))
                .output("LATENT", "latent")
        },
        |i, ctx| {
            let latent = i.latent("latent")?;
            if i.boolean("bypass")? {
                return Ok(NodeOutput::one(Value::Latent(latent.clone())));
            }
            let strength = i.float("strength")? as f32;
            let LatentSamples::Single(t) = &latent.samples else {
                return Err(input_err("LTXVImgToVideoInplace needs a plain video latent"));
            };
            let &[_, _, frames, h, w] = t.shape.as_slice() else {
                return Err(input_err(format!("LTXVImgToVideoInplace needs a video latent, not one of shape {:?}", t.shape)));
            };
            let pixels = encode::resize(i.image("image")?, w as u32 * 32, h as u32 * 32, "bilinear", "center")?;
            let source = ctx.engine.vae_encode(&VaeEncodeRequest { vae: i.vae("vae")?.clone(), pixels, tiling: None })?;
            let first = match &source.samples {
                LatentSamples::Single(s) if s.shape.len() == 5 => s.shape[2],
                _ => 1,
            };
            let mut mask = match &latent.noise_mask {
                None => vec![1.0f32; frames],
                Some(m) if m.width == 1 && m.height == 1 && m.count as usize == frames => m.data.to_vec(),
                Some(_) => return Err(input_err("LTXVImgToVideoInplace on a latent with a noise mask of its own")),
            };
            mask.iter_mut().take(first).for_each(|m| *m = 1.0 - strength);
            let mut out = ctx.engine.latent_op(&LatentOp::ReplaceFrames { destination: latent.clone(), source, index: 0 })?;
            out.noise_mask = Some(Mask { count: frames as u32, height: 1, width: 1, data: Arc::new(mask) });
            Ok(NodeOutput::one(Value::Latent(out)))
        },
    );
}
