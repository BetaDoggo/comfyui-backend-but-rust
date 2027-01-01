//! Text encoding and conditioning metadata nodes.

use swarm_engine_api::requests::minimax_h3;
use swarm_engine_api::{
    AddonKind, CondMask, EmptyLatentKind, EmptyLatentRequest, GligenBox, MiniMaxKeyframe, MiniMaxRefStyle, MiniMaxReferences, ParsedPrompt, SdxlSize,
    ImageBatch, SwarmTextEncode, TextEncodeMode, TextEncodeRequest, VaeEncodeRequest,
};

use super::{NodeError, NodeOutput, NodeRegistry};
use crate::encode;
use crate::env::ServerEnv;
use crate::schema::*;
use crate::value::Value;

/// A picture at about `side` x `side` pixels, its sides multiples of `multiple`, as Qwen-Image-Edit's nodes resize theirs.
fn qwen_edit_size(img: &ImageBatch, side: u32, multiple: u32) -> Result<ImageBatch, NodeError> {
    let by = ((side as f64).powi(2) / (img.width as f64 * img.height as f64)).sqrt();
    let to = |n: u32| (n as f64 * by / multiple as f64).round_ties_even() as u32 * multiple;
    let (w, h) = (to(img.width), to(img.height));
    if w == 0 || h == 0 {
        return Err(super::input_err(format!("a {}x{} picture is too narrow to edit", img.width, img.height)));
    }
    Ok(encode::resize(img, w, h, "area", "disabled")?)
}

pub fn register(r: &mut NodeRegistry, env: &ServerEnv) {
    r.add(
        env,
        |_| {
            NodeSchema::new("CLIPTextEncode", "CLIP Text Encode (Prompt)", "model/conditioning")
                .input(string("text", "", true).no_default())
                .input(link("clip", "CLIP"))
                .output("CONDITIONING", "CONDITIONING")
        },
        |i, ctx| {
            let req = TextEncodeRequest { text_encoder: i.clip("clip")?.clone(), mode: TextEncodeMode::Plain { text: i.string("text")?.to_string() } };
            Ok(NodeOutput::one(Value::Conditioning(ctx.engine.encode_text(&req)?)))
        },
    );

    r.add(
        env,
        |_| {
            NodeSchema::new("CLIPTextEncodeSDXL", "CLIP Text Encode (SDXL)", "model/conditioning/stable diffusion")
                .input(link("clip", "CLIP"))
                .input(int("width", 1024, 0, MAX_RESOLUTION))
                .input(int("height", 1024, 0, MAX_RESOLUTION))
                .input(int("crop_w", 0, 0, MAX_RESOLUTION).advanced())
                .input(int("crop_h", 0, 0, MAX_RESOLUTION).advanced())
                .input(int("target_width", 1024, 0, MAX_RESOLUTION))
                .input(int("target_height", 1024, 0, MAX_RESOLUTION))
                .input(string("text_g", "", true).no_default())
                .input(string("text_l", "", true).no_default())
                .output("CONDITIONING", "CONDITIONING")
        },
        |i, ctx| {
            let size = SdxlSize {
                width: i.uint("width")?,
                height: i.uint("height")?,
                crop_w: i.uint("crop_w")?,
                crop_h: i.uint("crop_h")?,
                target_width: i.uint("target_width")?,
                target_height: i.uint("target_height")?,
            };
            let mode = TextEncodeMode::Sdxl { text_g: i.string("text_g")?.to_string(), text_l: i.string("text_l")?.to_string(), size };
            let req = TextEncodeRequest { text_encoder: i.clip("clip")?.clone(), mode };
            Ok(NodeOutput::one(Value::Conditioning(ctx.engine.encode_text(&req)?)))
        },
    );

    r.add(
        env,
        |_| {
            let names = (1..=100).map(|n| format!("image_{n}")).collect();
            let images = autogrow_names("images", names, link("image", "IMAGE"));
            NodeSchema::new("HiDreamO1ReferenceImages", "HiDream-O1 Reference Images", "model/conditioning/hidream")
                .describe("Attach ordered reference images to positive and negative conditioning.")
                .input(link("positive", "CONDITIONING"))
                .input(link("negative", "CONDITIONING"))
                .input(images.optional().tooltip("Reference images are used in numeric socket order."))
                .output("CONDITIONING", "positive")
                .output("CONDITIONING", "negative")
        },
        |i, _| {
            // in socket order; with none (SwarmUI sends it without Prompt Images too) both prompts stay as they are
            let mut images: Vec<_> = i.group("images").into_iter().filter_map(|(n, v)| if let Value::Image(b) = v { Some((n, b.clone())) } else { None }).collect();
            images.sort_by_key(|(n, _)| *n);
            let attach = |c: &swarm_engine_api::Conditioning| c.map_meta(|m| m.reference_images.extend(images.iter().map(|(_, b)| b.clone())));
            let (pos, neg) = (i.conditioning("positive")?, i.conditioning("negative")?);
            Ok(NodeOutput::values(vec![Value::Conditioning(attach(pos)), Value::Conditioning(attach(neg))]))
        },
    );

    r.add(
        env,
        |_| {
            let samples = || link("samples", "LATENT").optional().tooltip("Previous sampler output, connected when continuing after an image request.");
            NodeSchema::new("SenseNovaConditioning", "SenseNova Conditioning", "model/sampling/sensenova")
                .describe("Encode reference images, image thinking, interleaved text, or self-correction with CLIP. Connect HiDream-O1 Reference Images before this node and use a standard sampler for images. Text-to-image without thinking needs only CLIP Text Encode; text-only output can use Generate Text.")
                .input(link("clip", "CLIP").optional())
                .input(link("conditioning", "CONDITIONING"))
                .input(link("negative", "CONDITIONING").optional())
                .input(
                    dynamic_combo(
                        "task",
                        vec![
                            ("image", vec![]),
                            ("image thinking", vec![]),
                            ("interleave", vec![boolean("thinking", true), samples()]),
                            ("self-correction", vec![samples()]),
                        ],
                    )
                    .tooltip("Select the task. Its prompt template and stopping behavior are set automatically."),
                )
                .input(int("max_tokens", 1024, 1, 8192).advanced().tooltip("Maximum tokens generated during this call."))
                .output("CONDITIONING", "conditioning")
                .output("STRING", "generated_text")
                .output("CONDITIONING", "negative")
                .output("BOOLEAN", "image_requested")
        },
        |i, _| {
            // The image task re-encodes the prompts with their reference pictures, which the engine always does with
            // pictures attached: the prompts pass through. The others generate text first, which the engine doesn't.
            let task = i.string("task")?;
            if task != "image" {
                return Err(swarm_engine_api::EngineError::Unsupported(format!("SenseNova Conditioning's {task} task (it generates text; only the image task runs here)")).into());
            }
            let positive = i.conditioning("conditioning")?.clone();
            let negative = i.opt_conditioning("negative")?.cloned().unwrap_or_else(|| swarm_engine_api::Conditioning { entries: Vec::new() });
            Ok(NodeOutput::values(vec![Value::Conditioning(positive), Value::Str(String::new()), Value::Conditioning(negative), Value::Bool(true)]))
        },
    );

    r.add(
        env,
        |_| {
            NodeSchema::new("MiniMaxH3ImageConditioning", "MiniMax H3 Image Conditioning", "model/conditioning/minimax")
                .describe("Text-to-image, or with images an edit guided by them. The prompt refers to them as <Picture 1>, <Picture 2>, ...")
                .input(link("clip", "CLIP"))
                .input(link("vae", "VAE").optional().null_default())
                .input(string("prompt", "", true).no_default())
                .input(int_step("width", 0, 0, MAX_RESOLUTION, 32).tooltip("0 uses the width of image_1 after its reference scaling, or 2048 without images"))
                .input(int_step("height", 0, 0, MAX_RESOLUTION, 32).tooltip("0 uses the height of image_1 after its reference scaling, or 2048 without images"))
                .input(autogrow("images", "image_", 0, 100, link("image", "IMAGE")).optional())
                .output("CONDITIONING", "positive")
                .output("LATENT", "LATENT")
        },
        |i, ctx| {
            // image_1 is the picture to edit; the engine sizes them all
            let mut images: Vec<_> = i.group("images").into_iter().filter_map(|(n, v)| if let Value::Image(b) = v { Some((n, b.slice(0, 1))) } else { None }).collect();
            images.sort_by_key(|(n, _)| *n);
            // 0 is image_1's size after its VAE scaling, or the model's 2048 without images
            let size = images.first().map_or((2048, 2048), |(_, b)| minimax_h3::size_short_edge(b.width, b.height, 1024, 2048));
            let (width, height) = match (i.uint("width")?, i.uint("height")?) {
                (w, h) => (if w == 0 { size.0 } else { w }, if h == 0 { size.1 } else { h }),
            };
            if width % 32 != 0 || height % 32 != 0 {
                return Err(super::input_err(format!("MiniMax-H3-Image: {width}x{height} isn't a multiple of 32")));
            }
            let text = i.string("prompt")?.to_string();
            let mode = if images.is_empty() {
                TextEncodeMode::Plain { text }
            } else {
                let refs = MiniMaxReferences {
                    style: MiniMaxRefStyle::Image,
                    vae: i.opt_vae("vae")?.cloned(),
                    audio_vae: None,
                    width,
                    height,
                    length: 1,
                    ref_image_size: "match".into(),
                    images: images.into_iter().map(|(_, b)| b).collect(),
                    videos: Vec::new(),
                    audios: Vec::new(),
                };
                TextEncodeMode::MiniMax { text, refs }
            };
            let req = TextEncodeRequest { text_encoder: i.clip("clip")?.clone(), mode };
            let cond = ctx.engine.encode_text(&req)?;
            let mut latent = ctx.engine.empty_latent(&EmptyLatentRequest { kind: EmptyLatentKind::MiniMaxH3Image { width, height }, batch_size: 1 })?;
            latent.empty = true;
            Ok(NodeOutput::values(vec![Value::Conditioning(cond), Value::Latent(latent)]))
        },
    );

    // Edit 2509's and 2511's node takes three pictures, each small for the text encoder and larger as a reference latent;
    // the first Edit model's gives both the same picture.
    for (class, display, plus, names) in [
        ("TextEncodeQwenImageEdit", "Text Encode Qwen Image Edit", false, &["image"][..]),
        ("TextEncodeQwenImageEditPlus", "Text Encode Qwen Image Edit Plus", true, &["image1", "image2", "image3"]),
    ] {
    r.add(
        env,
        move |_| {
            let s = NodeSchema::new(class, display, "model/conditioning/qwen image")
                .input(link("clip", "CLIP"))
                .input(string("prompt", "", true).no_default())
                .input(link("vae", "VAE").optional());
            names.iter().fold(s, |s, n| s.input(link(n, "IMAGE").optional())).output("CONDITIONING", "CONDITIONING")
        },
        move |i, ctx| {
            let vae = i.opt_vae("vae")?;
            let (mut images, mut latents) = (Vec::new(), Vec::new());
            for (n, name) in names.iter().enumerate() {
                let Some(img) = i.opt_image(name)? else { continue };
                let img = img.to_rgb();
                let seen = if plus { qwen_edit_size(&img, 384, 1)? } else { qwen_edit_size(&img, 1024, 1)? };
                if let Some(vae) = vae {
                    let pixels = if plus { qwen_edit_size(&img, 1024, 8)? } else { seen.clone() };
                    latents.push(ctx.engine.vae_encode(&VaeEncodeRequest { vae: vae.clone(), pixels, tiling: None })?);
                }
                images.push((n + 1, seen));
            }
            let req = TextEncodeRequest { text_encoder: i.clip("clip")?.clone(), mode: TextEncodeMode::QwenImageEdit { text: i.string("prompt")?.to_string(), images, plus } };
            let cond = ctx.engine.encode_text(&req)?;
            Ok(NodeOutput::one(Value::Conditioning(cond.map_meta(|m| m.reference_latents.extend(latents.iter().cloned())))))
        },
    );
    }

    // SwarmClipTextEncodeAdvanced is the older name (no LoRA hooks); SwarmUI no longer emits it.
    for (class, display, with_hooks) in [("SwarmTextEncodeAdvanced", "Swarm Text Encode Advanced", true), ("SwarmClipTextEncodeAdvanced", "SwarmClipTextEncodeAdvanced", false)] {
    r.add(
        env,
        move |_| {
            let s = NodeSchema::new(class, display, "SwarmUI/clip")
                .describe("Acts like the regular CLIPTextEncode, but supports Swarm prompt tags such as '<break>', '<fromto[0.5]:a, b>', '<alternate:a, b>', '<weight[2]:text>', '<embed:name>'.")
                .input(link("clip", "CLIP"))
                .input(int("steps", 20, 1, 10000))
                .input(string("prompt", "", true).no_default())
                .input(int("width", 1024, 0, MAX_RESOLUTION))
                .input(int("height", 1024, 0, MAX_RESOLUTION))
                .input(int("target_width", 1024, 0, MAX_RESOLUTION))
                .input(int("target_height", 1024, 0, MAX_RESOLUTION))
                .input(float("guidance", -1.0, -1.0, 100.0, 0.1).optional())
                .input(string("llama_template", "", true).optional())
                .input(link("clip_vision_output", "CLIP_VISION_OUTPUT").optional().null_default())
                .input(link("images", "IMAGE").optional().null_default())
                .input(link("minimax_refs", "MiniMaxReferences").optional().null_default());
            let s = if with_hooks { s.input(link("lora_hooks", "HOOKS").optional().null_default()) } else { s };
            s.output("CONDITIONING", "CONDITIONING")
        },
        |i, ctx| {
            let guidance = i.float("guidance")?;
            let template = i.opt_string("llama_template")?.filter(|t| !t.trim().is_empty());
            let enc = SwarmTextEncode {
                prompt: ParsedPrompt::parse(i.string("prompt")?),
                steps: i.uint("steps")?,
                width: i.uint("width")?,
                height: i.uint("height")?,
                target_width: i.uint("target_width")?,
                target_height: i.uint("target_height")?,
                guidance: (guidance >= 0.0).then_some(guidance),
                llama_template: template.map(str::to_string),
                images: i.opt_image("images")?.cloned(),
                minimax_refs: match i.get("minimax_refs") {
                    Some(Value::MiniMaxRefs(r)) => Some(r.clone()),
                    _ => None,
                },
                lora_hooks: i.opt_hooks("lora_hooks")?.cloned(),
                clip_vision: i.opt_clip_vision_output("clip_vision_output")?.cloned(),
            };
            let req = TextEncodeRequest { text_encoder: i.clip("clip")?.clone(), mode: TextEncodeMode::Swarm(enc) };
            Ok(NodeOutput::one(Value::Conditioning(ctx.engine.encode_text(&req)?)))
        },
    );
    }

    // ---------------------------------------------------------- regional prompting ---
    r.add(
        env,
        |_| {
            NodeSchema::new("ConditioningSetMask", "Conditioning (Set Mask)", "model/conditioning/transform")
                .input(link("conditioning", "CONDITIONING"))
                .input(link("mask", "MASK"))
                .input(float("strength", 1.0, 0.0, 10.0, 0.01))
                .input(combo("set_cond_area", &["default", "mask bounds"]))
                .output("CONDITIONING", "CONDITIONING")
        },
        |i, _| {
            let area = CondMask { mask: i.mask("mask")?.clone(), strength: i.float("strength")?, set_area_to_bounds: i.string("set_cond_area")? != "default" };
            Ok(NodeOutput::one(Value::Conditioning(i.conditioning("conditioning")?.map_meta(|m| m.mask = Some(area.clone())))))
        },
    );
    r.add(
        env,
        |_| {
            NodeSchema::new("ConditioningCombine", "Conditioning (Combine)", "model/conditioning/transform")
                .input(link("conditioning_1", "CONDITIONING"))
                .input(link("conditioning_2", "CONDITIONING"))
                .output("CONDITIONING", "CONDITIONING")
        },
        |i, _| {
            // ComfyUI: conditioning_1 + conditioning_2 (list concatenation; the sampler runs every entry).
            let mut out = i.conditioning("conditioning_1")?.clone();
            out.entries.extend(i.conditioning("conditioning_2")?.entries.iter().cloned());
            Ok(NodeOutput::one(Value::Conditioning(out)))
        },
    );
    r.add(
        env,
        |_| {
            NodeSchema::new("GLIGENTextBoxApply", "Apply GLIGEN Text Box", "model/conditioning/gligen")
                .input(link("conditioning_to", "CONDITIONING"))
                .input(link("clip", "CLIP"))
                .input(link("gligen_textbox_model", "GLIGEN"))
                .input(string("text", "", true).no_default())
                .input(int_step("width", 64, 8, MAX_RESOLUTION, 8))
                .input(int_step("height", 64, 8, MAX_RESOLUTION, 8))
                .input(int_step("x", 0, 0, MAX_RESOLUTION, 8))
                .input(int_step("y", 0, 0, MAX_RESOLUTION, 8))
                .output("CONDITIONING", "CONDITIONING")
        },
        |i, ctx| {
            // ComfyUI encodes the box text with the same CLIP (it uses the pooled output).
            let req = TextEncodeRequest { text_encoder: i.clip("clip")?.clone(), mode: TextEncodeMode::Plain { text: i.string("text")?.to_string() } };
            let text = Box::new(ctx.engine.encode_text(&req)?);
            let gligen = GligenBox {
                model: i.addon("gligen_textbox_model", AddonKind::Gligen)?.clone(),
                text,
                x: i.uint("x")?,
                y: i.uint("y")?,
                width: i.uint("width")?,
                height: i.uint("height")?,
            };
            Ok(NodeOutput::one(Value::Conditioning(i.conditioning("conditioning_to")?.map_meta(|m| m.gligen.push(gligen.clone())))))
        },
    );

    r.add(
        env,
        |_| {
            NodeSchema::new("ConditioningZeroOut", "ConditioningZeroOut", "model/conditioning/transform")
                .input(link("conditioning", "CONDITIONING"))
                .output("CONDITIONING", "CONDITIONING")
        },
        |i, _| Ok(NodeOutput::one(Value::Conditioning(i.conditioning("conditioning")?.map_meta(|m| m.zeroed = true)))),
    );

    r.add(
        env,
        |_| {
            NodeSchema::new("ConditioningMultiply", "Conditioning (Multiply)", "model/conditioning/transform")
                .input(link("conditioning", "CONDITIONING"))
                .input(float("multiplier", 1.0, -100.0, 100.0, 0.01))
                .output("CONDITIONING", "CONDITIONING")
        },
        |i, _| {
            let f = i.float("multiplier")?;
            Ok(NodeOutput::one(Value::Conditioning(i.conditioning("conditioning")?.map_meta(|m| m.multiplier *= f))))
        },
    );

    r.add(
        env,
        |_| {
            NodeSchema::new("ReferenceLatent", "ReferenceLatent", "model/conditioning")
                .input(link("conditioning", "CONDITIONING"))
                .input(link("latent", "LATENT").optional())
                .output("CONDITIONING", "CONDITIONING")
        },
        |i, _| {
            let cond = i.conditioning("conditioning")?;
            let out = match i.opt_latent("latent")? {
                Some(l) => cond.map_meta(|m| m.reference_latents.push(l.clone())),
                None => cond.clone(),
            };
            Ok(NodeOutput::one(Value::Conditioning(out)))
        },
    );

    r.add(
        env,
        |_| {
            NodeSchema::new("FluxGuidance", "FluxGuidance", "model/conditioning/flux")
                .input(link("conditioning", "CONDITIONING"))
                .input(float("guidance", 3.5, 0.0, 100.0, 0.1))
                .output("CONDITIONING", "CONDITIONING")
        },
        |i, _| {
            let guidance = i.float("guidance")?;
            Ok(NodeOutput::one(Value::Conditioning(i.conditioning("conditioning")?.map_meta(|m| m.guidance = Some(guidance)))))
        },
    );

    r.add(
        env,
        |_| {
            NodeSchema::new("FluxKontextMultiReferenceLatentMethod", "Edit Model Reference Method", "model/conditioning/flux")
                .input(link("conditioning", "CONDITIONING"))
                .input(combo(
                    "reference_latents_method",
                    &["offset", "index", "uxo/uno", "index_timestep_zero", "index_timestep_zero_isolated", "index_timestep_zero_text_start"],
                ))
                .output("CONDITIONING", "CONDITIONING")
        },
        |i, _| {
            let method = i.string("reference_latents_method")?.to_string();
            Ok(NodeOutput::one(Value::Conditioning(i.conditioning("conditioning")?.map_meta(|m| m.reference_latents_method = Some(method.clone())))))
        },
    );

    r.add(
        env,
        |_| {
            NodeSchema::new("SwarmMiniMaxH3CollectReferences", "Swarm MiniMax H3 Collect References", "SwarmUI/video")
                .describe("<Picture i> / <Video k> / <Audio j> reference collection for MiniMax H3. Feed the output into SwarmTextEncodeAdvanced.")
                .input(link("vae", "VAE"))
                .input(link("audio_vae", "VAE"))
                .input(int_step("width", 1344, 32, MAX_RESOLUTION, 32))
                .input(int_step("height", 768, 32, MAX_RESOLUTION, 32))
                .input(int_step("length", 124, 1, 3600, 1))
                .input(combo_default("ref_image_size", &["match", "max"], "match"))
                .input(autogrow("ref_images", "ref_image_", 0, 9, link("ref_image", "IMAGE")).optional())
                .input(autogrow("ref_videos", "ref_video_", 0, 3, link("ref_video", "IMAGE")).optional())
                .input(autogrow("ref_video_audios", "ref_video_audio_", 0, 3, link("ref_video_audio", "AUDIO")).optional())
                .input(autogrow("ref_audios", "ref_audio_", 0, 3, link("ref_audio", "AUDIO")).optional())
                .output("MiniMaxReferences", "MiniMax References")
        },
        |i, _| {
            let images = i.group("ref_images").into_iter().filter_map(|(_, v)| if let Value::Image(b) = v { Some(b.clone()) } else { None }).collect();
            let audios = i.group("ref_audios").into_iter().filter_map(|(_, v)| if let Value::Audio(a) = v { Some(a.clone()) } else { None }).collect();
            let soundtracks = i.group("ref_video_audios");
            let videos = i
                .group("ref_videos")
                .into_iter()
                .filter_map(|(idx, v)| {
                    let Value::Image(frames) = v else { return None };
                    let track = soundtracks.iter().find(|(j, _)| *j == idx).and_then(|(_, a)| if let Value::Audio(a) = a { Some((*a).clone()) } else { None });
                    Some((frames.clone(), track))
                })
                .collect();
            Ok(NodeOutput::one(Value::MiniMaxRefs(MiniMaxReferences {
                style: MiniMaxRefStyle::Video,
                vae: Some(i.vae("vae")?.clone()),
                audio_vae: Some(i.vae("audio_vae")?.clone()),
                width: i.uint("width")?,
                height: i.uint("height")?,
                length: i.uint("length")?,
                ref_image_size: i.string("ref_image_size")?.to_string(),
                images,
                videos,
                audios,
            })))
        },
    );

    r.add(
        env,
        |_| {
            NodeSchema::new("SwarmMiniMaxH3ImageCollectReferences", "Swarm MiniMax H3 Image Collect References", "SwarmUI/conditioning")
                .describe("Collects MiniMax H3 Image references for SwarmTextEncodeAdvanced.")
                .input(link("vae", "VAE"))
                .input(autogrow("ref_images", "ref_image_", 0, 100, link("ref_image", "IMAGE")).optional())
                .output("MiniMaxReferences", "MiniMax References")
        },
        |i, _| {
            // labelled `Picture i: ` in the order SwarmUI numbers them, and sized like MiniMaxH3ImageConditioning's
            let mut images: Vec<_> = i.group("ref_images").into_iter().filter_map(|(n, v)| if let Value::Image(b) = v { Some((n, b.clone())) } else { None }).collect();
            images.sort_by_key(|(n, _)| *n);
            Ok(NodeOutput::one(Value::MiniMaxRefs(MiniMaxReferences {
                style: MiniMaxRefStyle::Image,
                vae: Some(i.vae("vae")?.clone()),
                audio_vae: None,
                width: 0,
                height: 0,
                length: 1,
                ref_image_size: "match".into(),
                images: images.into_iter().map(|(_, b)| b).collect(),
                videos: Vec::new(),
                audios: Vec::new(),
            })))
        },
    );

    r.add(
        env,
        |_| {
            NodeSchema::new("SwarmMiniMaxH3AddKeyframes", "Swarm MiniMax H3 Add Keyframes", "SwarmUI/video")
                .input(link("vae", "VAE"))
                .input(link("latent", "LATENT"))
                .input(link("conditioning", "CONDITIONING"))
                .input(link("first_frame", "IMAGE").optional())
                .input(link("last_frame", "IMAGE").optional())
                .output("CONDITIONING", "conditioning")
        },
        |i, ctx| {
            let latent = i.latent("latent")?;
            let (w, h) = (latent.pixel.width, latent.pixel.height);
            let (frame_count, _, _) = minimax_h3::try_temporal_shape(latent.pixel.frames)?;
            let mut keyframes = Vec::new();
            for (name, index) in [("first_frame", 0), ("last_frame", frame_count.saturating_sub(1))] {
                if let Some(img) = i.opt_image(name)? {
                    let pixels = encode::resize(&img.slice(0, 1), w, h, "lanczos", "disabled")?;
                    let encoded = ctx.engine.vae_encode(&VaeEncodeRequest { vae: i.vae("vae")?.clone(), pixels, tiling: None })?;
                    keyframes.push(MiniMaxKeyframe { frame_index: index, latent: encoded });
                }
            }
            let cond = i.conditioning("conditioning")?;
            if keyframes.is_empty() {
                return Ok(NodeOutput::one(Value::Conditioning(cond.clone())));
            }
            Ok(NodeOutput::one(Value::Conditioning(cond.map_meta(|m| {
                m.minimax_keyframes = keyframes.clone();
                m.minimax_frame_count = Some(frame_count);
            }))))
        },
    );
}
