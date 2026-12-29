//! Output nodes: the websocket-streaming `SwarmSave*WS` nodes SwarmUI uses, the
//! file-saving ComfyUI fallbacks, and the model warmup node.

use serde_json::json;
use swarm_engine_api::WarmupRequest;

use super::{input_err, NodeOutput, NodeRegistry, NodeResult, ADD_METADATA, SWARM_OUTPUT_IMAGE, SWARM_OUTPUT_TEXT, SWARM_OUTPUT_VIDEO};
use crate::encode;
use crate::env::ServerEnv;
use crate::schema::*;
use crate::value::Value;

/// ComfyUI `BinaryEventTypes` value SwarmUI treats as "raw BMP" (used by `bit_depth = raw`).
const EVENT_RAW_BMP: u32 = 10;
/// ComfyUI `BinaryEventTypes.TEXT`.
const EVENT_TEXT: u32 = 3;

/// A directory scan gives a starting point. Exclusive creation reserves each name.
pub(super) struct OutputSeries {
    target: std::path::PathBuf,
    pub subfolder: String,
    stem: String,
    counter: u64,
}

impl OutputSeries {
    pub fn new(dir: &std::path::Path, prefix: &str) -> anyhow::Result<Self> {
        let prefix = prefix.replace('\\', "/");
        let (subfolder, stem) = prefix.rsplit_once('/').unwrap_or(("", &prefix));
        let mut target = ServerEnv::safe_join(dir, subfolder, "x").ok_or_else(|| anyhow::anyhow!("invalid output folder"))?;
        target.pop();
        std::fs::create_dir_all(&target)?;
        let start = format!("{stem}_");
        let mut counter = 0;
        for item in std::fs::read_dir(&target)? {
            let name = item?.file_name();
            let name = name.to_string_lossy();
            if let Some((digits, _)) = name.strip_prefix(&start).and_then(|tail| tail.split_once(['_', '.'])) {
                if let Ok(n) = digits.parse::<u64>() {
                    counter = counter.max(n);
                }
            }
        }
        Ok(Self { target, subfolder: subfolder.into(), stem: stem.into(), counter })
    }

    pub fn save(&mut self, suffix: &str, bytes: &[u8]) -> anyhow::Result<String> {
        use std::io::{ErrorKind, Write};
        anyhow::ensure!(!suffix.contains(['/', '\\', ':']), "invalid output suffix");
        loop {
            self.counter = self.counter.checked_add(1).ok_or_else(|| anyhow::anyhow!("output counter exhausted"))?;
            let name = format!("{}_{:05}{suffix}", self.stem, self.counter);
            let path = self.target.join(&name);
            let mut file = match std::fs::File::create_new(&path) {
                Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                result => result?,
            };
            if let Err(e) = file.write_all(bytes) {
                drop(file);
                let _ = std::fs::remove_file(path);
                return Err(e.into());
            }
            return Ok(name);
        }
    }
}

pub(super) fn save_pngs(dir: &std::path::Path, type_name: &str, prefix: &str, images: &swarm_engine_api::ImageBatch) -> NodeResult {
    let mut series = OutputSeries::new(dir, prefix)?;
    let mut results = Vec::new();
    for idx in 0..images.count {
        let filename = series.save("_.png", &encode::png8(images, idx)?)?;
        let subfolder = &series.subfolder;
        results.push(json!({ "filename": filename, "subfolder": subfolder, "type": type_name }));
    }
    Ok(NodeOutput { lists: Default::default(), values: vec![Value::Image(images.clone())], ui: Some(json!({ "images": results })) })
}

pub fn register(r: &mut NodeRegistry, env: &ServerEnv) {
    r.add(
        env,
        |_| {
            NodeSchema::new(ADD_METADATA, "Swarm Add Save Metadata WS", "SwarmUI/images")
                .describe("Adds a metadata key/value pair to SwarmUI's metadata tracker for this generation, which will be appended to any images saved after this node triggers.")
                .input(string("key", "", false))
                .input(string("value", "", false))
                .output_node()
        },
        |i, ctx| {
            // SwarmUI's own node: a text progress, then a TEXT frame of a 4-byte zero and "key:value"
            let text = format!("{}:{}", i.string("key")?, i.string("value")?);
            let node = ctx.node_id.clone();
            ctx.events.progress(&node, SWARM_OUTPUT_TEXT, SWARM_OUTPUT_TEXT);
            let mut payload = 0u32.to_be_bytes().to_vec();
            payload.extend_from_slice(text.as_bytes());
            ctx.events.binary(EVENT_TEXT, payload);
            Ok(NodeOutput::empty())
        },
    );

    r.add(
        env,
        |_| {
            NodeSchema::new("SwarmSaveImageWS", "Swarm Save Image WS", "SwarmUI/images")
                .describe("Acts like a special version of 'SaveImage' that doesn't actual save to disk, instead it sends directly over websocket.")
                .input(link("images", "IMAGE"))
                .input(combo_default("bit_depth", &["8bit", "16bit", "raw"], "8bit").optional())
                .output_node()
        },
        |i, ctx| {
            let images = i.image("images")?;
            let depth = i.opt_string("bit_depth")?.unwrap_or("8bit");
            for idx in 0..images.count {
                ctx.check_interrupt()?;
                match depth {
                    "raw" => {
                        let bytes = encode::bmp(images, idx)?;
                        let node = ctx.node_id.clone();
                        ctx.events.progress(&node, SWARM_OUTPUT_IMAGE, SWARM_OUTPUT_IMAGE);
                        let mut payload = 1u32.to_be_bytes().to_vec();
                        payload.extend_from_slice(&bytes);
                        ctx.events.binary(EVENT_RAW_BMP, payload);
                    }
                    "16bit" => ctx.send_output(SWARM_OUTPUT_IMAGE, 2, &encode::png16(images, idx)?),
                    _ => ctx.send_output(SWARM_OUTPUT_IMAGE, 2, &encode::png8(images, idx)?),
                }
            }
            Ok(NodeOutput::empty())
        },
    );

    r.add(
        env,
        |_| {
            NodeSchema::new("SwarmSaveAnimationWS", "Swarm Save Animation WS", "SwarmUI/video")
                .input(link("images", "IMAGE"))
                .input(float("fps", 6.0, 0.01, 1000.0, 0.01))
                .input(boolean("lossless", true))
                .input(int("quality", 80, 0, 100))
                .input(combo("method", &["default", "fastest", "slowest"]))
                .input(combo("format", &["webp", "gif", "gif-hd", "h264-mp4", "h265-mp4", "webm", "prores"]))
                .input(link("audio", "AUDIO").optional())
                .output_node()
        },
        |i, ctx| {
            let images = i.image("images")?;
            if images.count == 0 {
                return Ok(NodeOutput::empty());
            }
            let options = encode::AnimationOptions {
                format: i.string("format")?,
                fps: i.float("fps")?,
                lossless: i.boolean("lossless")?,
                quality: i.int("quality")? as u8,
                method: i.string("method")?,
            };
            let audio = i.opt_audio("audio")?;
            options.validate(audio.is_some())?;
            let (code, bytes) = encode::encode_video(&ctx.env.ffmpeg, &ctx.env.temp_dir, images, options, audio)?;
            ctx.send_output(SWARM_OUTPUT_VIDEO, code, &bytes);
            Ok(NodeOutput::empty())
        },
    );

    r.add(
        env,
        |_| {
            NodeSchema::new("SwarmSaveAudioWS", "Swarm Save Audio WS", "SwarmUI/audio")
                .input(link("audio", "AUDIO"))
                .input(combo_default("format", &["mp3", "wav", "flac", "ogg"], "mp3"))
                .output_node()
        },
        |i, ctx| {
            let audio = i.audio("audio")?;
            let format = i.string("format")?;
            let (code, bytes) = encode::encode_audio(&ctx.env.ffmpeg, &ctx.env.temp_dir, audio, format)?;
            ctx.send_output(SWARM_OUTPUT_IMAGE, code, &bytes);
            Ok(NodeOutput::empty())
        },
    );

    r.add(
        env,
        |_| {
            NodeSchema::new("SaveAudioAdvanced", "Save Audio (Advanced)", "audio")
                .input(link("audio", "AUDIO").tooltip("The audio to save."))
                .input(string("filename_prefix", "audio/ComfyUI", false).tooltip("The prefix for the file to save. May include formatting tokens such as %date:yyyy-MM-dd%."))
                .input(
                    dynamic_combo(
                        "format",
                        vec![
                            ("flac", vec![]),
                            ("mp3", vec![combo_default("quality", &["V0", "128k", "320k"], "V0")]),
                            ("opus", vec![combo_default("quality", &["64k", "96k", "128k", "192k", "320k"], "128k")]),
                        ],
                    )
                    .tooltip("The file format in which to save the audio."),
                )
                .output("AUDIO", "audio")
                .output_node()
        },
        |i, ctx| {
            // SwarmUI's fallback when its own audio saver is missing (it always sends flac or mp3 V0).
            let audio = i.audio("audio")?;
            let format = i.string("format")?;
            let quality = i.opt_string("format.quality")?.unwrap_or("");
            let q: Vec<&str> = match (format, quality) {
                ("flac", _) => vec!["-c:a", "flac"],
                ("mp3", "V0") | ("mp3", "") => vec!["-c:a", "libmp3lame", "-q:a", "0"],
                ("mp3", b) => vec!["-c:a", "libmp3lame", "-b:a", b],
                ("opus", b) => vec!["-c:a", "libopus", "-b:a", if b.is_empty() { "128k" } else { b }, "-ar", "48000"],
                (other, _) => return Err(input_err(format!("unknown audio format '{other}'"))),
            };
            let ext = if format == "opus" { "opus" } else { format };
            let bytes = encode::ffmpeg_audio(&ctx.env.ffmpeg, &ctx.env.temp_dir, audio, ext, &q)?;
            let mut series = OutputSeries::new(&ctx.env.output_dir, i.string("filename_prefix")?)?;
            let filename = series.save(&format!("_.{ext}"), &bytes)?;
            let subfolder = series.subfolder;
            let ui = json!({ "audio": [{ "filename": filename, "subfolder": subfolder, "type": "output" }] });
            Ok(NodeOutput { lists: Default::default(), values: vec![Value::Audio(audio.clone())], ui: Some(ui) })
        },
    );

    r.add(
        env,
        |_| {
            NodeSchema::new("SaveImage", "Save Image", "image")
                .input(link("images", "IMAGE"))
                .input(string("filename_prefix", "ComfyUI", false))
                .output("IMAGE", "images")
                .output_node()
        },
        |i, ctx| save_pngs(&ctx.env.output_dir, "output", i.string("filename_prefix")?, i.image("images")?),
    );

    r.add(
        env,
        |_| NodeSchema::new("PreviewImage", "Preview Image", "image").input(link("images", "IMAGE")).output("IMAGE", "images").output_node(),
        |i, ctx| save_pngs(&ctx.env.temp_dir, "temp", &format!("ComfyUI_temp_{}", &uuid::Uuid::new_v4().simple().to_string()[..5]), i.image("images")?),
    );

    r.add(
        env,
        |_| {
            NodeSchema::new("SwarmJustLoadTheModelPlease", "Swarm Just Load The Model Please", "SwarmUI/internal")
                .describe("Internal node that acts as a final output for a model/clip/vae. This allows swarm to load models when needed without generating anything.")
                .input(link("model", "MODEL"))
                .input(link("clip", "CLIP,GEMMA"))
                .input(link("vae", "VAE"))
                .output_node()
        },
        |i, ctx| {
            ctx.engine.warmup(&WarmupRequest { model: i.model("model")?.clone(), text_encoder: i.clip("clip")?.clone(), vae: i.vae("vae")?.clone() })?;
            Ok(NodeOutput::empty())
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exclusive_saves_survive_counter_rollover_and_stale_scans() {
        let root = std::env::temp_dir().join(format!("output-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        std::fs::write(root.join("series_99998_.png"), b"first").unwrap();
        let mut a = OutputSeries::new(&root, "series").unwrap();
        let mut b = OutputSeries::new(&root, "series").unwrap();
        assert_eq!(a.save("_.png", b"second").unwrap(), "series_99999_.png");
        assert_eq!(a.save("_.png", b"third").unwrap(), "series_100000_.png");
        assert_eq!(b.save("_.png", b"fourth").unwrap(), "series_100001_.png");
        assert_eq!(std::fs::read(root.join("series_100000_.png")).unwrap(), b"third");
        std::fs::write(root.join("only_100004.txt"), b"existing").unwrap();
        let mut text = OutputSeries::new(&root, "only").unwrap();
        assert_eq!(text.save(".txt", b"new").unwrap(), "only_100005.txt");
        std::fs::write(root.join(format!("full_{}.txt", u64::MAX)), b"last").unwrap();
        assert!(OutputSeries::new(&root, "full").unwrap().save(".txt", b"overflow").is_err());
        assert!(OutputSeries::new(&root, "only_100004.txt/nested").is_err());
        std::fs::remove_dir_all(root).unwrap();
    }
}
