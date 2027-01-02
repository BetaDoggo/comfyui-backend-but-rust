//! Family detection on synthetic safetensors files. Most detectors read only the header.
//! Those that map the whole file also validate tensor lengths, so their fixtures include a small payload.

use super::*;
use serde_json::json;
use std::path::PathBuf;

/// A folder of synthetic files, gone when the test ends.
struct Files(PathBuf);

impl Files {
    fn new(test: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("native_engine_{test}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Files(dir)
    }

    fn file(&self, name: &str, tensors: &[(&str, &str, &[usize])]) -> ModelFile {
        self.with_metadata(name, tensors, None)
    }

    /// Text generation opens a full mapping. Give even negative cases valid tensor storage
    /// so an invalid file cannot masquerade as a correct refusal of a trimmed encoder.
    fn mapped(&self, name: &str, tensors: &[(&str, &str, &[usize])]) -> ModelFile {
        let mut header = serde_json::Map::new();
        let mut offset = 0;
        for (key, dtype, shape) in tensors {
            let width = match *dtype {
                "BF16" => 2,
                "I8" | "F8_E4M3" => 1,
                "F32" => 4,
                _ => panic!("unhandled fixture dtype {dtype}"),
            };
            let end = offset + width * shape.iter().product::<usize>();
            header.insert(key.to_string(), json!({"dtype":dtype, "shape":shape, "data_offsets":[offset, end]}));
            offset = end;
        }
        assert!(offset <= 1 << 20, "keep fixtures small");
        let file = self.write(name, header, offset);
        diffusion::st::SafeTensors::open(&file.path).unwrap();
        file
    }

    /// A file of `tensors`, each a key, dtype and shape.
    fn with_metadata(&self, name: &str, tensors: &[(&str, &str, &[usize])], metadata: Option<serde_json::Value>) -> ModelFile {
        let mut h = serde_json::Map::new();
        if let Some(m) = metadata {
            h.insert("__metadata__".into(), m);
        }
        for (key, dtype, shape) in tensors {
            h.insert(key.to_string(), json!({ "dtype": dtype, "shape": shape, "data_offsets": [0, 0] }));
        }
        self.write(name, h, 0)
    }

    fn write(&self, name: &str, header: serde_json::Map<String, serde_json::Value>, payload: usize) -> ModelFile {
        let h = serde_json::to_vec(&header).unwrap();
        let mut bytes = (h.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(&h);
        bytes.resize(bytes.len() + payload, 0);
        let path = self.0.join(format!("{name}.safetensors"));
        std::fs::write(&path, bytes).unwrap();
        model_file(name, path)
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn model_file(name: &str, path: PathBuf) -> ModelFile {
    ModelFile { folder: ModelFolder::DiffusionModels, name: name.into(), path }
}

type Tensors = Vec<(&'static str, &'static str, &'static [usize])>;

/// FLUX.1's keys, dev's with the guidance embedding.
fn flux(guidance: bool) -> Tensors {
    let mut t: Tensors = vec![
        ("double_blocks.0.img_attn.norm.key_norm.scale", "BF16", &[128]),
        ("double_blocks.0.img_attn.qkv.weight", "I8", &[1]),
        ("double_blocks.0.img_attn.qkv.weight_scale", "F32", &[1]),
        ("single_blocks.0.linear1.weight", "BF16", &[1]),
        ("vector_in.in_layer.weight", "BF16", &[1]),
        ("img_in.weight", "BF16", &[3072, 64]),
        ("txt_in.weight", "BF16", &[3072, 4096]),
    ];
    if guidance {
        t.push(("guidance_in.in_layer.weight", "BF16", &[1]));
    }
    t
}

/// FLUX.1's blocks, all of them, with the network that makes their modulation.
fn chroma() -> Tensors {
    let mut t = flux(false);
    t.retain(|(k, ..)| !k.starts_with("vector_in"));
    t.extend([("distilled_guidance_layer.in_proj.weight", "BF16", &[5120, 64][..]), ("distilled_guidance_layer.layers.0.in_layer.weight", "BF16", &[1])]);
    let blocks = (1..19).map(|i| format!("double_blocks.{i}.img_attn.qkv.weight")).chain((1..38).map(|i| format!("single_blocks.{i}.linear1.weight")));
    t.extend(blocks.map(|k| (&*k.leak(), "I8", &[1][..])));
    t
}

/// SD 3.5's blocks `width` wide: Medium's are 1536, Large's 2432.
fn sd3(width: usize) -> Tensors {
    let shape = |s: Vec<usize>| -> &'static [usize] { s.leak() };
    let mut t: Tensors = vec![
        ("model.diffusion_model.pos_embed", "F16", shape(vec![1, 147456, width])),
        ("model.diffusion_model.x_embedder.proj.weight", "F16", shape(vec![width, 16, 2, 2])),
        ("model.diffusion_model.context_embedder.weight", "F16", shape(vec![width, 4096])),
        ("model.diffusion_model.y_embedder.mlp.0.weight", "F16", shape(vec![width, 2048])),
        ("model.diffusion_model.joint_blocks.0.context_block.attn.qkv.weight", "F16", shape(vec![3 * width, width])),
        ("model.diffusion_model.final_layer.linear.weight", "F16", shape(vec![64, width])),
    ];
    t.extend((0..width / 64).map(|i| (&*format!("model.diffusion_model.joint_blocks.{i}.x_block.attn.qkv.weight").leak(), "F16", shape(vec![3 * width, width]))));
    t
}

/// The tensors that tell each family's supported releases apart.
fn families() -> Vec<(Family, &'static str, Tensors)> {
    vec![
        (Family::Krea2, "krea2", vec![
            ("txtfusion.projector.weight", "BF16", &[1]),
            ("blocks.0.attn.gate.weight", "I8", &[1]),
            ("blocks.0.attn.gate.weight_scale", "F32", &[1]),
            ("blocks.0.mod.lin", "BF16", &[1]),
        ]),
        // a checkpoint with ComfyUI's prefix, its text fusion quantized too
        (Family::Krea2, "krea2-prefixed", vec![
            ("model.diffusion_model.txtfusion.projector.weight", "F32", &[1]),
            ("model.diffusion_model.txtfusion.refiner_blocks.0.attn.wq.weight", "I8", &[1]),
            ("model.diffusion_model.blocks.0.attn.gate.weight", "I8", &[1]),
            ("model.diffusion_model.blocks.0.attn.gate.weight_scale", "F32", &[1]),
            ("model.diffusion_model.blocks.0.mod.lin", "F16", &[1]),
        ]),
        (Family::Anima, "anima", vec![
            ("llm_adapter.blocks.0.cross_attn.q_proj.weight", "BF16", &[1]),
            ("blocks.0.mlp.layer1.weight", "I8", &[1]),
            ("blocks.0.mlp.layer1.weight_scale", "F32", &[1]),
        ]),
        (Family::Anima, "anima-net", vec![
            ("net.llm_adapter.blocks.0.cross_attn.q_proj.weight", "BF16", &[1]),
            ("net.blocks.0.mlp.layer1.weight", "I8", &[1]),
            ("net.blocks.0.mlp.layer1.weight_scale", "F32", &[1]),
        ]),
        (Family::Anima, "anima-bf16", vec![
            ("llm_adapter.blocks.0.cross_attn.q_proj.weight", "BF16", &[1]),
            ("blocks.0.mlp.layer1.weight", "BF16", &[1]),
        ]),
        (Family::Anima, "refrain-bf16", vec![
            ("shared.net.blocks.0.mlp.layer1.weight", "BF16", &[1]),
            ("main.depth.visit", "F32", &[28, 3, 2048]),
            ("duo.depth.visit", "F32", &[28, 3, 2048]),
        ]),
        // read as bf16
        (Family::Anima, "refrain-fp8-as-bf16", vec![
            ("shared.net.blocks.0.mlp.layer1.weight", "F8_E4M3", &[1]),
            ("main.depth.visit", "F32", &[28, 3, 2048]),
            ("duo.depth.visit", "F32", &[28, 3, 2048]),
        ]),
        (Family::Moss, "moss-int8", vec![
            ("shared_block_modulation.weight", "BF16", &[1]),
            ("layers.0.proj.ffn_up_gate.weight", "I8", &[1]),
            ("layers.0.proj.qkv.weight", "I8", &[1]),
            ("layers.0.proj.qkv.weight_scale", "F32", &[1]),
        ]),
        (Family::Moss, "moss-bf16", vec![
            ("shared_block_modulation.weight", "BF16", &[1]),
            ("layers.0.proj.ffn_up_gate.weight", "BF16", &[1]),
            ("layers.0.proj.qkv.weight", "BF16", &[1]),
        ]),
        // q, k and v stored apart, as MossRAEL is
        (Family::Moss, "moss-apart-int8", vec![
            ("shared_block_modulation.weight", "BF16", &[1]),
            ("layers.0.proj.ffn_up_gate.weight", "I8", &[1]),
            ("layers.0.proj.q.weight", "I8", &[1]),
            ("layers.0.proj.q.weight_scale", "F32", &[1]),
        ]),
        (Family::Moss, "moss-apart-bf16", vec![
            ("shared_block_modulation.weight", "BF16", &[1]),
            ("layers.0.proj.ffn_up_gate.weight", "BF16", &[1]),
            ("layers.0.proj.q.weight", "BF16", &[1]),
        ]),
        (Family::H3, "h3", vec![
            ("video_patch_proj.weight", "BF16", &[1]),
            ("audio_patch_proj.weight", "BF16", &[1]),
            ("condition_proj.weight", "BF16", &[1]),
            ("blocks.0.attn.qkv_proj.weight", "I8", &[1]),
            ("blocks.0.attn.qkv_proj.weight_s_rel", "I8", &[1]),
        ]),
        (Family::H3Image, "h3-image", vec![
            ("video_patch_proj.weight", "BF16", &[1]),
            ("condition_proj.weight", "BF16", &[1]),
            ("blocks.0.attn.qkv_proj.weight", "I8", &[1]),
            ("blocks.0.attn.qkv_proj.weight_scale", "F32", &[1]),
        ]),
        (Family::Qwen21, "qwen21", vec![
            ("txt_in.text_norm.weight", "BF16", &[1]),
            ("modulation.1.weight", "BF16", &[1]),
            ("transformer_blocks.0.attn.norm_q.weight", "BF16", &[1]),
            ("img_in.weight", "BF16", &[1]),
            ("proj_out.weight", "BF16", &[1]),
            ("transformer_blocks.0.img_mlp.gate_up.weight", "I8", &[1]),
            ("transformer_blocks.0.img_mlp.gate_up.weight_scale", "F32", &[1]),
        ]),
        (Family::QwenImage, "qwen-image-edit", vec![
            ("txt_norm.weight", "BF16", &[3584]),
            ("img_in.weight", "BF16", &[3072, 64]),
            ("proj_out.weight", "BF16", &[64, 3072]),
            ("transformer_blocks.0.attn.norm_q.weight", "BF16", &[128]),
            ("transformer_blocks.0.attn.norm_added_q.weight", "BF16", &[128]),
            ("transformer_blocks.0.img_mod.1.weight", "I8", &[1]),
            ("transformer_blocks.0.attn.to_q.weight", "I8", &[1]),
            ("transformer_blocks.0.attn.to_q.weight_scale", "F32", &[1]),
        ]),
        (Family::Ming, "ming", vec![
            ("cap_embedder.1.weight", "BF16", &[diffusion::ming::F, 1]),
            ("noise_refiner.0.attention.k_norm.weight", "BF16", &[1]),
            ("layers.0.attention.qkv.weight", "I8", &[1]),
            ("layers.0.attention.qkv.weight_scale", "F32", &[1]),
        ]),
        (Family::Flux(FluxArch::ZImage), "z-image", vec![
            ("cap_embedder.1.weight", "BF16", &[diffusion::ming::F, 2560]),
            ("noise_refiner.0.attention.k_norm.weight", "BF16", &[1]),
            ("cap_pad_token", "BF16", &[1]),
            ("x_pad_token", "BF16", &[1]),
            ("layers.0.attention.qkv.weight", "I8", &[1]),
            ("layers.0.attention.qkv.weight_scale", "F32", &[1]),
        ]),
        (Family::Flux(FluxArch::Flux1), "flux1-dev", flux(true)),
        (Family::Flux(FluxArch::Schnell), "flux1-schnell", flux(false)),
        (Family::Flux(FluxArch::Chroma), "chroma", chroma()),
        (Family::Flux(FluxArch::Klein), "flux2-klein", vec![
            ("double_blocks.0.img_attn.norm.key_norm.scale", "BF16", &[128]),
            ("double_blocks.0.img_attn.qkv.weight", "I8", &[1]),
            ("double_blocks.0.img_attn.qkv.weight_scale", "F32", &[1]),
            ("single_blocks.0.linear1.weight", "BF16", &[1]),
            ("double_stream_modulation_img.lin.weight", "BF16", &[1]),
            ("img_in.weight", "BF16", &[3072, 128]),
            ("txt_in.weight", "BF16", &[3072, 7680]),
        ]),
        (Family::Flux(FluxArch::Flux2Dev), "flux2-dev", vec![
            ("double_blocks.0.img_attn.norm.key_norm.scale", "BF16", &[128]),
            ("double_blocks.0.img_attn.qkv.weight", "I8", &[1]),
            ("double_blocks.0.img_attn.qkv.weight_scale", "F32", &[1]),
            ("single_blocks.0.linear1.weight", "BF16", &[1]),
            ("double_stream_modulation_img.lin.weight", "BF16", &[1]),
            ("guidance_in.in_layer.weight", "BF16", &[1]),
            ("img_in.weight", "BF16", &[6144, 128]),
            ("txt_in.weight", "BF16", &[6144, 15360]),
        ]),
        (Family::Flux(FluxArch::Flux3), "flux3", vec![
            ("content_mode_blocks.image.0.attn_out.weight", "BF16", &[1]),
            ("single_stream_modulations.txt.lin.weight", "BF16", &[1]),
            ("single_blocks.0.attn_out.weight", "I8", &[1]),
            ("single_blocks.0.attn_out.weight_scale", "F32", &[1]),
        ]),
        (Family::Flux(FluxArch::Sd3), "sd3.5-medium", sd3(1536)),
        (Family::Ideogram, "ideogram", vec![
            ("embed_image_indicator.weight", "BF16", &[1]),
            ("llm_cond_proj.weight", "BF16", &[1]),
            ("final_layer.linear.weight", "BF16", &[1]),
            ("ref_latent_proj.weight", "BF16", &[1]),
            ("reference_latent_indicator.weight", "BF16", &[1]),
            ("layers.0.attention.qkv.weight", "I8", &[1]),
            ("layers.0.attention.qkv.weight_scale", "F32", &[1]),
        ]),
        (Family::SeedVr2, "seedvr2", vec![
            ("blocks.31.mlp.all.proj_in_gate.weight", "I8", &[1]),
            ("positive_conditioning", "BF16", &[1]),
            ("blocks.0.attn.proj_qkv.vid.weight", "I8", &[1]),
            ("blocks.0.attn.proj_qkv.vid.weight_scale", "F32", &[1]),
        ]),
        (Family::RelayVsr, "relayvsr", vec![
            ("lq_proj_in.conv1.weight", "F32", &[1]),
            ("patch_embedding.weight", "F32", &[1]),
            ("blocks.0.self_attn.q.weight", "I8", &[1]),
            ("blocks.0.self_attn.q.weight_scale", "F32", &[1]),
        ]),
        (Family::Sd, "sd1", vec![
            ("model.diffusion_model.input_blocks.0.0.weight", "F16", &[320, 4, 3, 3]),
            ("model.diffusion_model.time_embed.0.weight", "F16", &[1]),
            ("model.diffusion_model.input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight", "F16", &[320, 768]),
        ]),
        (Family::Sd, "sdxl", vec![
            ("model.diffusion_model.input_blocks.0.0.weight", "F16", &[320, 4, 3, 3]),
            ("model.diffusion_model.time_embed.0.weight", "F16", &[1]),
            ("model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight", "F16", &[640, 2048]),
            ("model.diffusion_model.label_emb.0.0.weight", "F16", &[1280, 2816]),
        ]),
        (Family::SenseNova, "sensenova", vec![
            ("fm_modules.vision_model_mot_gen.embeddings.patch_embedding.weight", "BF16", &[1]),
            ("fm_modules.fm_head.conv1.weight", "BF16", &[1]),
            ("language_model.model.layers.0.self_attn.q_proj_mot_gen.weight", "I8", &[1]),
            ("language_model.model.layers.0.self_attn.q_proj_mot_gen.weight_scale", "F32", &[1]),
            ("language_model.model.embed_tokens.weight", "BF16", &[1]),
            ("language_model.model.norm.weight", "BF16", &[1]),
        ]),
    ]
}

/// `tensors` with their keys under ComfyUI's checkpoint prefix.
fn prefixed(files: &Files, name: &str, tensors: &Tensors) -> ModelFile {
    under(files, name, "model.diffusion_model.", tensors)
}

/// `tensors` with their keys under `prefix`.
fn under(files: &Files, name: &str, prefix: &str, tensors: &Tensors) -> ModelFile {
    let keys: Vec<String> = tensors.iter().map(|(k, ..)| format!("{prefix}{k}")).collect();
    let tensors: Vec<(&str, &str, &[usize])> = keys.iter().zip(tensors).map(|(k, (_, d, s))| (k.as_str(), *d, *s)).collect();
    files.file(name, &tensors)
}

/// The message `file` is refused with.
fn refusal(file: &ModelFile) -> String {
    match check_dit(file) {
        Err(EngineError::Unsupported(m)) => m,
        other => panic!("{}: {other:?}", file.name),
    }
}

#[test]
fn h3_int8_video_with_and_without_checkpoint_prefix() {
    let files = Files::new("h3_int8");
    let mut tensors: Tensors = vec![
        ("video_patch_proj.weight", "BF16", &[5376, 96]),
        ("audio_patch_proj.weight", "BF16", &[5376, 32]),
        ("blocks.0.attn.qkv_proj.weight", "I8", &[21504, 5376]),
        ("blocks.0.attn.qkv_proj.weight_scale", "F32", &[21504, 1]),
        ("blocks.0.attn.qkv_proj.comfy_quant", "U8", &[72]),
    ];
    assert_eq!(check_dit(&prefixed(&files, "checkpoint", &tensors)).unwrap(), Family::H3);
    assert_eq!(check_dit(&files.file("bare", &tensors)).unwrap(), Family::H3);
    tensors.truncate(3);
    assert!(refusal(&prefixed(&files, "missing_scale", &tensors)).contains("MiniMax H3 with I8 weights"));
}

#[test]
fn every_family_is_told_by_its_keys() {
    let files = Files::new("families");
    for (family, name, tensors) in families() {
        assert_eq!(check_dit(&files.file(name, &tensors)).unwrap(), family, "{name}");
    }
}

#[test]
fn h3_image_nvfp4_requires_both_scales() {
    let files = Files::new("h3-image-nvfp4");
    let tensors: Tensors = vec![
        ("video_patch_proj.weight", "F32", &[1]),
        ("condition_proj.weight", "BF16", &[1]),
        ("blocks.0.attn.qkv_proj.weight", "U8", &[1]),
        ("blocks.0.attn.qkv_proj.comfy_quant", "U8", &[1]),
        ("blocks.0.attn.qkv_proj.weight_scale", "F8_E4M3", &[1]),
        ("blocks.0.attn.qkv_proj.weight_scale_2", "F32", &[]),
    ];
    assert_eq!(check_dit(&files.file("fp4", &tensors)).unwrap(), Family::H3Image);
    for missing in [4, 5] {
        let mut broken = tensors.clone();
        broken.remove(missing);
        assert!(refusal(&files.file("missing", &broken)).contains("MiniMax-H3-Image"));
    }
}

#[test]
fn a_prefixed_checkpoint_is_the_same_family() {
    let files = Files::new("prefixed");
    for (family, name, tensors) in families() {
        // some of the fixtures have a prefix already
        if !tensors.iter().any(|(k, ..)| k.starts_with("model.diffusion_model.") || k.starts_with("net.")) {
            for prefix in ["model.diffusion_model.", "model.model.", "net.", "model."] {
                assert_eq!(check_dit(&under(&files, name, prefix, &tensors)).unwrap(), family, "{prefix}{name}");
            }
        }
    }
}

/// `tensors` with every quantized layer stored as `dtype`, without what goes beside it.
fn stored_as(tensors: &Tensors, dtype: &'static str) -> Tensors {
    tensors.iter().filter(|(k, ..)| !k.ends_with("weight_scale") && !k.ends_with("weight_s_rel"))
        .map(|(k, d, s)| (*k, if *d == "I8" { dtype } else { *d }, *s)).collect()
}

#[test]
fn weights_in_an_unknown_format_are_refused() {
    let files = Files::new("formats");
    for (family, name, tensors) in families() {
        // int8 without its scales
        if tensors.iter().any(|(_, d, _)| *d == "I8") {
            let m = refusal(&files.file(name, &stored_as(&tensors, "I8")));
            assert!(m.contains("with I8 weights that aren't in one of ComfyUI's quantized formats"), "{name}: {m}");
        }
        if family == Family::Sd {
            let other: Tensors = tensors.iter().map(|(k, _, s)| (*k, "I8", *s)).collect();
            assert!(refusal(&files.file(name, &other)).contains("I8 SD weights"), "{name}");
        }
        if name.starts_with("refrain") {
            let other: Tensors = tensors.iter().map(|(k, _, s)| (*k, "F32", *s)).collect();
            assert!(refusal(&files.file(name, &other)).contains("Refrain's BF16 and FP8 files"), "{name}");
        }
    }
}

#[test]
fn float_and_fp8_files_are_the_same_family() {
    let files = Files::new("dtypes");
    for (family, name, tensors) in families() {
        for dtype in ["BF16", "F16", "F32", "F8_E4M3", "F8_E5M2"] {
            assert_eq!(check_dit(&files.file(name, &stored_as(&tensors, dtype))).unwrap(), family, "{name} in {dtype}");
            if family == Family::Sd {
                let other: Tensors = tensors.iter().map(|(k, _, s)| (*k, dtype, *s)).collect();
                assert_eq!(check_dit(&files.file(name, &other)).unwrap(), family, "{name} in {dtype}");
            }
        }
    }
}

#[test]
fn unsupported_models_are_refused() {
    let files = Files::new("refused");
    let m = refusal(&files.file("seedvr2-7b", &[("blocks.35.mlp.vid.proj_out.weight", "I8", &[1])]));
    assert!(m.contains("SeedVR2 7B"), "{m}");
    let m = refusal(&files.file("other", &[("double_blocks.0.img_attn.qkv.weight", "BF16", &[1])]));
    assert!(m.contains("only runs Krea 2, Anima"), "{m}");
    for (family, name, mut tensors) in families() {
        if family == Family::Ming {
            // a model of the same layout with a pad token
            tensors.push(("cap_pad_token", "BF16", &[1]));
            let m = refusal(&files.file(name, &tensors));
            assert!(m.contains("only runs Krea 2, Anima"), "{m}");
        }
        if family == Family::Ideogram {
            // 4.0 has no reference projection
            let old: Tensors = tensors.iter().filter(|(k, ..)| !k.contains("ref")).copied().collect();
            let m = refusal(&files.file("ideogram4", &old));
            assert!(m.contains("Ideogram 4.0"), "{m}");
        }
    }
    // klein has no guidance, and Fill's input has the picture beside the noise
    let mut dev: Tensors = families().into_iter().find(|f| f.1 == "flux2-klein").unwrap().2;
    dev.push(("guidance_in.in_layer.weight", "BF16", &[1]));
    assert!(refusal(&files.file("flux2-other", &dev)).contains("FLUX.2 model"));
    let fill: Tensors = flux(true).into_iter().map(|(k, d, s)| (k, d, if k == "img_in.weight" { &[3072, 384][..] } else { s })).collect();
    assert!(refusal(&files.file("flux1-fill", &fill)).contains("Fill"));
    assert!(refusal(&files.file("sd3.5-large", &sd3(2432))).contains("Large"));
    let mut radiance = chroma();
    radiance.push(("nerf_image_embedder.embedder.0.weight", "BF16", &[1]));
    assert!(refusal(&files.file("chroma-radiance", &radiance)).contains("Radiance"));
    // the first 8 bytes of any other file are a header length far past its end
    for bytes in ["short", "not a safetensors file"] {
        let path = files.0.join("broken.safetensors");
        std::fs::write(&path, bytes).unwrap();
        let m = refusal(&model_file("broken", path));
        assert!(m.contains("not a readable safetensors file"), "{m}");
    }
}

#[test]
fn hyperflow_is_told_by_its_metadata() {
    let files = Files::new("hyperflow");
    let meta = |weights: &str| Some(json!({ "hyperflow": json!({ "blocks": 2, "weights": weights }).to_string() }));
    assert_eq!(check_dit(&files.with_metadata("int8", &[], meta("int8_convrot"))).unwrap(), Family::H3);
    let m = refusal(&files.with_metadata("other", &[], meta("bf16")));
    assert!(m.contains("int8 ConvRot HyperFlow H3 Flash"), "{m}");
    // its diffusers release has a config.json beside its shards
    std::fs::write(files.0.join("config.json"), br#"{"_class_name": "HyperFlowH3FlashTransformer3DModel"}"#).unwrap();
    let m = refusal(&files.file("shard", &[]));
    assert!(m.contains("diffusers folders"), "{m}");
}

#[test]
fn sd_checkpoints_are_sd1_or_sdxl() {
    let files = Files::new("sd");
    for (family, name, tensors) in families() {
        if family == Family::Sd {
            assert_eq!(sd_file_is_xl(&files.file(name, &tensors)).unwrap(), name == "sdxl");
        }
    }
    let unet = |channels: &'static [usize], context: &'static [usize]| -> Tensors {
        vec![
            ("input_blocks.0.0.weight", "F16", channels),
            ("time_embed.0.weight", "F16", &[1]),
            ("input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight", "F16", context),
        ]
    };
    let m = refusal(&files.file("inpainting", &unet(&[320, 9, 3, 3], &[320, 768])));
    assert!(m.contains("9 input channels"), "{m}");
    let m = refusal(&files.file("sd2", &unet(&[320, 4, 3, 3], &[320, 1024])));
    assert!(m.contains("not SD 2.x"), "{m}");
}

#[test]
fn sdxl_marker_keys_pick_the_schedule() {
    let files = Files::new("sdxl_markers");
    let (_, _, sdxl) = families().into_iter().find(|(_, name, _)| *name == "sdxl").unwrap();
    let with = |name: &str, keys: &[&'static str]| {
        let mut tensors = sdxl.clone();
        // markers are often empty tensors
        tensors.extend(keys.iter().map(|k| (*k, "F32", &[0usize][..])));
        files.file(name, &tensors)
    };
    assert!(!sd_file_is_zsnr(&with("eps", &[])).unwrap());
    assert!(!sd_file_is_zsnr(&with("v", &["v_pred"])).unwrap());
    let zsnr = with("zsnr", &["v_pred", "ztsnr"]);
    assert_eq!(check_dit(&zsnr).unwrap(), Family::Sd);
    assert!(sd_file_is_zsnr(&zsnr).unwrap());
    assert!(refusal(&with("edm", &["v_pred", "edm_vpred.sigma_max"])).contains("EDM"));
    assert!(refusal(&with("playground", &["edm_mean", "edm_std"])).contains("Playground"));
}

#[test]
fn int8_is_told_from_floats() {
    let files = Files::new("bf16");
    for (family, name, tensors) in families() {
        assert_eq!(has_float_blocks(&files.file(name, &tensors), family).unwrap(), name.ends_with("-bf16"), "{name}");
    }
}

#[test]
fn a_changed_file_is_read_again() {
    let files = Files::new("changed");
    for (family, name, tensors) in families() {
        assert_eq!(check_dit(&files.file("model", &tensors)).unwrap(), family, "{name}");
    }
}

#[test]
fn each_vae_is_told_from_every_other() {
    type Check = fn(&ModelFile) -> bool;
    let checks: [(&str, Check); 7] = [
        ("relayvsr", is_relayvsr_vae),
        ("seedvr2", is_seedvr2_vae),
        ("h3", is_h3_vae),
        ("qwen21", is_qwen21_vae),
        ("ming", is_ming_vae),
        ("sd", is_sd_vae),
        ("flux2", is_flux2_vae),
    ];
    // the check that takes each file; the Wan VAEs are none of these, and 2.1's is the one Krea 2 and Anima decode with
    let vaes: Vec<(Option<&str>, &str, Tensors)> = vec![
        (Some("relayvsr"), "relayvsr", vec![("lr_encoder.layers.0.weight", "F32", &[1]), ("condition_encoder.projection.weight", "F32", &[1])]),
        (Some("seedvr2"), "seedvr2", vec![("decoder.up_blocks.2.upsamplers.0.upscale_conv.weight", "F16", &[1])]),
        (Some("h3"), "h3-video", vec![("decoder.transformer_blocks.0.scale1", "F16", &[1]), ("encoder.conv_in.weight", "F16", &[1])]),
        (Some("h3"), "h3-audio", vec![("pre_block.attn.zero_k_bias", "F32", &[1])]),
        (Some("qwen21"), "qwen21", vec![
            ("decoder.upsamples.0.upsamples.0.residual.2.weight", "BF16", &[1]),
            ("decoder.head.2.weight", "BF16", &[16, 256, 1, 3, 3]),
        ]),
        (Some("ming"), "ming", vec![("decoder.upsamples.0.residual.2.weight", "BF16", &[1]), ("decoder.head.2.weight", "BF16", &[4, 96, 3, 3, 3])]),
        (Some("sd"), "sd", vec![("decoder.conv_in.weight", "F16", &[512, 4, 3, 3]), ("decoder.conv_out.weight", "F16", &[3, 128, 3, 3])]),
        (Some("sd"), "sd-checkpoint", vec![
            ("first_stage_model.decoder.conv_in.weight", "F16", &[512, 4, 3, 3]),
            ("first_stage_model.decoder.conv_out.weight", "F16", &[3, 128, 3, 3]),
        ]),
        (Some("flux2"), "flux2", vec![
            ("bn.running_mean", "F32", &[128]),
            ("decoder.conv_in.weight", "F32", &[512, 32, 3, 3]),
            ("decoder.conv_out.weight", "F32", &[3, 128, 3, 3]),
        ]),
        (None, "wan21", vec![("decoder.upsamples.0.residual.2.weight", "BF16", &[1]), ("decoder.head.2.weight", "BF16", &[3, 96, 3, 3, 3])]),
        (None, "wan22", vec![
            ("decoder.upsamples.0.upsamples.0.residual.2.weight", "BF16", &[1]),
            ("decoder.head.2.weight", "BF16", &[12, 256, 3, 3, 3]),
        ]),
    ];
    let files = Files::new("vaes");
    for (kind, name, tensors) in &vaes {
        let file = files.file(name, tensors);
        let found: Vec<&str> = checks.iter().filter(|(_, is)| is(&file)).map(|(k, _)| *k).collect();
        assert_eq!(found, kind.iter().copied().collect::<Vec<_>>(), "{name}");
        assert_eq!(has_h3_encoder(&file), *name == "h3-video", "{name}");
    }
    for (_, name, tensors) in families() {
        let file = files.file(&format!("dit-{name}"), &tensors);
        assert!(!checks.iter().any(|(_, is)| is(&file)), "{name}");
    }
    let missing = model_file("missing", files.0.join("missing.safetensors"));
    assert!(!checks.iter().any(|(_, is)| is(&missing)));
}

#[test]
fn text_encoders_that_share_a_type_are_told_apart() {
    let files = Files::new("encoders");
    let found = |f: ModelFile| (is_qwen3vl_8b(&f), is_qwen3_600m(&f), is_ming_te(&f));
    let qwen3vl_8b = files.file("qwen3vl-8b", &[
        ("model.layers.0.input_layernorm.weight", "BF16", &[4096]),
        ("model.visual.deepstack_merger_list.0.linear_fc1.weight", "BF16", &[1]),
    ]);
    assert_eq!(found(qwen3vl_8b), (true, false, false));
    assert_eq!(found(files.file("qwen3-600m", &[("model.layers.0.input_layernorm.weight", "BF16", &[1024])])), (false, true, false));
    assert_eq!(found(files.file("ming", &[("thinker.layers.1.mlp.image_gate.proj.weight", "BF16", &[1])])), (false, false, true));
    // neither's: another width, and a text model as wide as the 8B
    assert_eq!(found(files.file("width", &[("model.layers.0.input_layernorm.weight", "BF16", &[3584])])), (false, false, false));
    let qwen25 = files.file("qwen2.5-vl", &[
        ("model.layers.0.input_layernorm.weight", "BF16", &[3584]),
        ("model.layers.0.self_attn.q_proj.bias", "BF16", &[3584]),
        ("model.layers.27.input_layernorm.weight", "BF16", &[3584]),
        ("model.layers.0.self_attn.q_proj.weight", "F8_E4M3", &[1]),
    ]);
    assert!(is_qwen25vl(&qwen25) && check_qwen25vl(&qwen25).is_ok());
    assert_eq!(found(qwen25), (false, false, false));
    assert_eq!(found(files.file("no-vision", &[("model.layers.0.input_layernorm.weight", "BF16", &[4096])])), (false, false, false));
}

#[test]
fn qwen3_encoders_fit_their_models() {
    let files = Files::new("qwen3-encoders");
    let te = |name: &str, width: &'static [usize], vision: bool| {
        let mut t: Tensors = vec![
            ("model.layers.0.self_attn.q_norm.weight", "BF16", &[128]),
            ("model.layers.0.input_layernorm.weight", "BF16", width),
            ("model.layers.0.self_attn.q_proj.weight", "BF16", &[1]),
        ];
        if vision {
            t.push(("model.visual.deepstack_merger_list.0.linear_fc1.weight", "BF16", &[1]));
        }
        files.file(name, &t)
    };
    let (b4, b8, vl, b14) = (te("4b", &[2560], false), te("8b", &[4096], false), te("vl", &[2560], true), te("14b", &[5120], false));
    let mut tensors: Tensors = vec![("model.layers.0.post_attention_layernorm.weight", "BF16", &[5120]), ("model.layers.0.self_attn.q_proj.weight", "BF16", &[1])];
    let bare = files.file("mistral-bare", &tensors);
    tensors.push(("tekken_model", "U8", &[1]));
    let mistral = files.file("mistral", &tensors);
    let fits = |f: &ModelFile| [FluxArch::ZImage, FluxArch::Klein, FluxArch::Flux3, FluxArch::Flux2Dev].map(|a| check_qwen3(f, a).is_ok());
    assert_eq!(fits(&b4), [true, true, false, false]);
    assert_eq!(fits(&b8), [false, true, false, false]);
    assert_eq!(fits(&vl), [false, false, true, false]);
    assert_eq!(fits(&b14), [false; 4]);
    assert_eq!(fits(&mistral), [false, false, false, true]);
    assert!(check_qwen3(&bare, FluxArch::Flux2Dev).unwrap_err().to_string().contains("tekken_model"));
    assert_eq!([&b4, &b8, &mistral].map(flux2_encoder), [FluxArch::Klein, FluxArch::Klein, FluxArch::Flux2Dev]);
}

#[test]
fn sd_and_flux1_vaes_differ_in_their_channels() {
    let files = Files::new("flux1-vae");
    let vae = |name: &str, conv_in: &'static [usize]| files.file(name, &[("decoder.conv_in.weight", "F32", conv_in), ("decoder.conv_out.weight", "F32", &[3, 128, 3, 3])]);
    let (flux, sd) = (vae("ae", &[512, 16, 3, 3]), vae("sdxl", &[512, 4, 3, 3]));
    assert!(is_flux1_vae(&flux) && !is_sd_vae(&flux));
    assert!(is_sd_vae(&sd) && !is_flux1_vae(&sd));
}

#[test]
fn the_qwen3vl_8b_loads_in_every_known_format() {
    let files = Files::new("qwen3vl-formats");
    let int8 = files.file("int8", &[
        ("model.layers.0.self_attn.q_proj.weight", "I8", &[1]),
        ("model.layers.0.self_attn.q_proj.weight_scale", "F32", &[1]),
    ]);
    assert!(check_qwen3vl_8b(&int8).is_ok());
    // Comfy-Org's fp8 file, SwarmUI's default: fp8 layers with a scale each, a bf16 embedding
    let fp8 = files.file("fp8", &[
        ("model.layers.0.self_attn.q_proj.weight", "F8_E4M3", &[1]),
        ("model.layers.0.self_attn.q_proj.weight_scale", "F32", &[]),
        ("model.embed_tokens.weight", "BF16", &[1]),
    ]);
    assert!(check_qwen3vl_8b(&fp8).is_ok());
    // bf16 throughout
    let bf16 = files.file("bf16", &[("model.layers.0.self_attn.q_proj.weight", "BF16", &[1]), ("model.embed_tokens.weight", "BF16", &[1])]);
    assert!(check_qwen3vl_8b(&bf16).is_ok());
    let unknown = files.file("unknown", &[("model.layers.0.self_attn.q_proj.weight", "I8", &[1])]);
    let Err(EngineError::Unsupported(m)) = check_qwen3vl_8b(&unknown) else { panic!("int8 without scales was taken") };
    assert!(m.contains("Qwen3-VL 8B with I8 weights"), "{m}");
}

#[test]
fn only_whole_language_models_write_text() {
    let files = Files::new("writers");
    // Keep the architecture-defining widths. One row suffices for the projection and vocabulary checks.
    let whole: Vec<(&str, &str, &[usize])> = vec![
        ("model.language_model.layers.0.input_layernorm.weight", "BF16", &[2560]),
        ("model.language_model.layers.0.self_attn.q_norm.weight", "BF16", &[128]),
        ("model.language_model.layers.35.self_attn.q_proj.weight", "I8", &[1, 2560]),
        ("model.language_model.layers.35.self_attn.q_proj.weight_scale", "F32", &[1, 1]),
        ("model.language_model.embed_tokens.weight", "I8", &[1, 2560]),
        ("model.language_model.embed_tokens.weight_scale", "F32", &[1, 1]),
        ("model.language_model.norm.weight", "BF16", &[2560]),
    ];
    let file = files.mapped("whole", &whole);
    assert!(writes_text(&file) && !thinks(&file) && !is_tipo(&file));
    // Detection must not keep a mapping open or reuse a replaced header.
    files.mapped("whole", &whole[..2]);
    assert!(!writes_text(&file));
    files.mapped("whole", &whole);
    assert!(writes_text(&file));
    // without any one of them, as an encoder cut to the layers it conditions on
    for i in 0..whole.len() {
        let mut part = whole.clone();
        part.remove(i);
        assert!(!writes_text(&files.mapped(&format!("without-{i}"), &part)), "without {}", whole[i].0);
    }
    // Comfy-Org's fp8 Qwen3-VL 4B, quantized as it loads; without its vision tower it is a Qwen3 4B
    let whole: Vec<(&str, &str, &[usize])> = vec![
        ("model.layers.0.input_layernorm.weight", "BF16", &[2560]),
        ("model.layers.0.self_attn.q_norm.weight", "BF16", &[128]),
        ("model.layers.35.self_attn.q_proj.weight", "F8_E4M3", &[1, 2560]),
        ("model.embed_tokens.weight", "BF16", &[1, 2560]),
        ("model.norm.weight", "BF16", &[2560]),
        ("model.visual.deepstack_merger_list.0.linear_fc1.weight", "BF16", &[1, 4096]),
    ];
    let file = files.mapped("whole-fp8", &whole);
    assert!(writes_text(&file) && !thinks(&file) && !is_qwen3vl_8b(&file));
    for i in 0..whole.len() {
        let mut part = whole.clone();
        part.remove(i);
        assert!(!writes_text(&files.mapped(&format!("without-fp8-{i}"), &part)), "without {}", whole[i].0);
    }
    // Qwen3.5 9B
    let whole: Vec<(&str, &str, &[usize])> = vec![
        ("model.language_model.norm.weight", "BF16", &[4096]),
        ("model.language_model.layers.0.linear_attn.A_log", "F32", &[32]),
        ("model.language_model.layers.31.self_attn.q_norm.weight", "BF16", &[256]),
        ("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", "I8", &[1, 4096]),
        ("model.language_model.layers.0.linear_attn.in_proj_qkv.weight_scale", "F32", &[1, 1]),
        ("model.language_model.layers.31.self_attn.q_proj.weight", "I8", &[1, 4096]),
        ("model.language_model.layers.31.self_attn.q_proj.weight_scale", "F32", &[1, 1]),
        ("model.language_model.embed_tokens.weight", "I8", &[16, 4096]),
        ("model.language_model.embed_tokens.weight_scale", "F32", &[16, 1]),
        ("lm_head.weight", "I8", &[16, 4096]),
        ("lm_head.weight_scale", "F32", &[16, 1]),
    ];
    let file = files.mapped("whole35", &whole);
    assert!(writes_text(&file) && thinks(&file));
    for i in 0..whole.len() {
        let mut part = whole.clone();
        part.remove(i);
        assert!(!writes_text(&files.mapped(&format!("without35-{i}"), &part)), "without {}", whole[i].0);
    }
}

#[test]
fn wegen2_files_are_told_by_their_metadata() {
    let files = Files::new("wegen2");
    let format = |f: &str| Some(json!({ "wegen2": f }));
    let converted = files.with_metadata("converted", &[], format(diffusion::wegen2::FORMAT));
    assert!(wegen2_file(&converted.path));
    assert_eq!(inspect(&converted, |_| None).unwrap().extension, Some("wegen2"));
    assert!(inspect(&converted, |_| Some("unsupported GPU".into())).is_err());
    assert!(!wegen2_file(&files.with_metadata("other", &[], format("other")).path));
    assert!(!wegen2_file(&files.file("plain", &[]).path));
    // the normal loader points at the extension rather than listing the families
    let e = check_dit(&converted).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(e.contains("WeGen2 extension"), "{e}");
}

#[test]
fn ltx_2_5_is_told_from_older_versions() {
    let files = Files::new("ltx");
    let own: Tensors = vec![("patchify_proj.weight", "BF16", &[4096, 128]), ("audio_patchify_proj.weight", "BF16", &[2048, 128]), ("keyframes_abs_pos_embedding", "BF16", &[4096]),
        ("transformer_blocks.0.attn1.to_gate_logits.weight", "BF16", &[32, 4096]),
        ("transformer_blocks.0.attn1.to_q.weight", "BF16", &[4096, 4096])];
    let file = files.file("own", &own);
    assert_eq!(check_dit(&file).unwrap(), Family::Ltx);
    let found = inspect(&file, |_| None).unwrap();
    assert_eq!((found.family, found.defaults.len()), ("LTX 2.5", 3));
    assert_eq!(check_dit(&prefixed(&files, "checkpoint", &own)).unwrap(), Family::Ltx);
    let older = refusal(&files.file("older", &[("patchify_proj.weight", "BF16", &[2048, 128]), ("transformer_blocks.0.attn1.to_q.weight", "BF16", &[2048, 2048]),
        ("adaln_single.linear.weight", "BF16", &[12288, 2048])]));
    assert!(older.contains("LTX"), "{older}");
}

#[test]
fn magi2_files_are_told_by_their_metadata() {
    let files = Files::new("magi2");
    let pruned = files.with_metadata("pruned", &[], Some(json!({ "magi2": diffusion::magi2::FORMAT })));
    assert!(magi2_file(&pruned.path));
    let found = inspect(&pruned, |_| None).unwrap();
    assert_eq!((found.extension, found.defaults.len()), (Some("magi2"), 3));
    assert!(!magi2_file(&files.with_metadata("other", &[], Some(json!({ "magi2": "other" }))).path));
    let e = check_dit(&pruned).err().map(|e| e.to_string()).unwrap_or_default();
    // switched off unless MAGI2_UNLOCK is set
    assert!(e.contains(if diffusion::magi2::is_locked() { "MAGI2_UNLOCK" } else { "MAGI-2 extension" }), "{e}");
    let refused = inspect(&pruned, |class| crate::refused::reason(class, 120, true).map(String::from));
    assert_eq!(refused.is_err(), diffusion::magi2::is_locked());
}

#[test]
fn dreamlite2_is_told_by_its_layers() {
    let files = Files::new("dreamlite2");
    let keys = ["dl2_patch_embed.weight", "dl2_time_mlp.1.weight", "full_attention_blocks_before.0.attn1.to_q.weight"];
    let file = |name: &str, n: usize| files.file(name, &keys[..n].iter().map(|k| (*k, "BF16", &[0usize][..])).collect::<Vec<_>>());
    let model = file("dreamlite2_mobile", 3);
    assert!(dreamlite2_file(&model.path));
    assert!(!dreamlite2_file(&file("part", 2).path));
    // the normal loader points at the extension rather than listing the families
    let e = check_dit(&model).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(e.contains("DreamLite2 extension"), "{e}");
}

#[test]
fn beers_is_told_by_its_shards_together() {
    let files = Files::new("beers");
    let first = files.file("model-00001-of-00002", &[
        ("cheers_hi_gate.gate_fc1.weight", "BF16", &[0]),
        ("diffusion_head_high_post.layers.0.attn.qkv_proj.weight", "BF16", &[0]),
    ]);
    // the first shard alone is nothing: its sibling holds the time token
    assert!(!beers_file(&first.path));
    let second = files.file("model-00002-of-00002", &[("time_token.fc1.weight", "BF16", &[0])]);
    assert!(beers_file(&first.path));
    assert!(beers_file(&second.path));
    // the normal loader points at the extension rather than listing the families
    let e = check_dit(&second).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(e.contains("Beers extension"), "{e}");
    assert!(!beers_file(&files.file("other-00001-of-00001", &[("time_token.fc1.weight", "BF16", &[0])]).path));
}

#[test]
fn nemotron_files_are_told_by_their_metadata() {
    let files = Files::new("nemotron");
    let format = |f: &str| Some(json!({ "nemotron_image": f }));
    assert!(nemotron_file(&files.with_metadata("converted", &[], format(diffusion::nemotron::FORMAT)).path));
    assert!(!nemotron_file(&files.with_metadata("other", &[], format("other")).path));
    assert!(!nemotron_file(&files.file("plain", &[]).path));
}

#[test]
fn inspection_lists_default_companions_and_obeys_device_refusals() {
    let files = Files::new("inspection");
    for (family, name, tensors) in families() {
        let file = files.file(name, &tensors);
        if family == Family::Sd { continue; } // the header-only fixture has no CLIP payload
        let info = inspect(&file, |_| None).unwrap();
        assert!(!info.family.is_empty());
        if name.starts_with("refrain") { assert_eq!(info.family, "Refrain"); }
        if family == Family::Anima {
            assert!(info.defaults.contains(&diffusion::families::QWEN_IMAGE_VAE));
        }
        if family == Family::RelayVsr {
            assert!(inspect(&file, |_| Some("unsupported GPU".into())).is_err());
        }
    }
}
