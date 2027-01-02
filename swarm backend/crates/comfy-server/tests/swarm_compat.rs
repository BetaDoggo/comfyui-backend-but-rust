//! End-to-end tests that drive the server exactly the way SwarmUI's
//! `ComfyUIAPIAbstractBackend` does (see `AwaitJobLive` / `LoadValueSet`), using
//! workflows shaped like SwarmUI's `WorkflowGenerator` output for Krea 2, Anima,
//! MiniMax H3, MOSS Image, and Qwen Image 2.1. (The MOSS and Qwen 2.1 fixtures were
//! captured from a live SwarmUI via `ComfyGetGeneratedWorkflow`.)

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use base64::Engine as _;
use comfy_server::config::Config;
use comfy_server::encode;
use comfy_server::mock_engine::MockEngine;
use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};
use swarm_engine_api::*;
use tokio_tungstenite::tungstenite::Message;

const MODEL_FILES: &[&str] = &[
    "diffusion_models/krea2/krea2_fp8_scaled.safetensors",
    "diffusion_models/anima/anima-preview.safetensors",
    "diffusion_models/minimax_h3_fp8.safetensors",
    "text_encoders/qwen3vl_4b.safetensors",
    "text_encoders/qwen_3_600m.safetensors",
    "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "VAE/qwen_image_vae.safetensors",
    "VAE/minimax_h3_video_vae_int8.safetensors",
    "VAE/minimax_h3_audio_vae.safetensors",
    "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors",
    "VAE/MiniMaxH3/minimax_h3_image_vae_fp16.safetensors",
    "diffusion_models/moss_image_sft_int8.safetensors",
    "Stable-Diffusion/sensenova_u1.6_8b_mot_int8_convrot.safetensors",
    "Lora/sensenova_8step.safetensors",
    "diffusion_models/qwen_image_2.1_fp8.safetensors",
    "diffusion_models/qwen_image_edit_2511_int8_convrot.safetensors",
    "text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors",
    "text_encoders/qwen3.5_9b_int8_convrot.safetensors",
    "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
    "text_encoders/TIPO-v2.1-1B-A200M/model.safetensors",
    "diffusion_models/ming_image_0.2_design_int8_convrot.safetensors",
    "text_encoders/ming_image_0.1_ling_mini_2.0_int8_convrot.safetensors",
    "VAE/MingImage/ming_image_vae_bf16.safetensors",
    "VAE/Flux/flux2-vae.safetensors",
    "VAE/QwenImage/qwen_image_2.1_vae_bf16.safetensors",
    "Lora/anima/flat_color_style.safetensors",
    "Lora/qwen21_style.safetensors",
    "Lora/snapref_v2a.safetensors",
    "Lora/snapref_moss_v1_pre1.safetensors",
    "Embeddings/bad_hands.safetensors",
    "gligen/gligen_test.safetensors",
    "upscale_models/4x_test.safetensors",
    "upscale_models/nvidia-vfx/nvngx_vsr.dll",
    "upscale_models/nvidia-vfx/NVVideoEffects.dll",
    "latent_upscale_models/latent_up_test.safetensors",
    "clip_vision/clip_vision_test.safetensors",
    "clip_vision/sigclip_vision_patch14_384.safetensors",
    "controlnet/controlnet_test.safetensors",
    "Stable-Diffusion/svd_test.safetensors",
    "Stable-Diffusion/sd_xl_base_1.0.safetensors",
    "Stable-Diffusion/Refrain-BF16.safetensors",
    "Stable-Diffusion/v1-5-pruned-emaonly-fp16.safetensors",
    "controlnet/fake_union_controlnet.safetensors",
    "controlnet/fake_alimama_inpaint.safetensors",
    "controlnet/fake_qwen_diffpatch.safetensors",
    "controlnet/fake_anima_lllite.safetensors",
    "style_models/redux_test.safetensors",
    "model_patches/patch_test.safetensors",
    "yolov8/face_yolov8m.pt",
    "diffusion_models/Pixal3D/pixal3d_int8_convrot.safetensors",
    "diffusion_models/Nemotron-Labs-Image-30B-A3B-nvfp4.safetensors",
    "Stable-Diffusion/Beers-CPT/model-00001-of-00002.safetensors",
    "Stable-Diffusion/Beers-CPT/model-00002-of-00002.safetensors",
    "diffusion_models/WeGen2-nvfp4.safetensors",
    "Stable-Diffusion/magi2_one_set_27b.safetensors",
    "text_encoders/qwen3.5_27b_w4a8_int.safetensors",
    "VAE/magi2_video_vae.safetensors",
    "VAE/magi2_audio_vae.safetensors",
    "diffusion_models/ltx-2.5-22b-distilled-transformer-nvfp4.safetensors",
    "text_encoders/gemma4-12b-with-proj-ltx-2.5-nvfp4.safetensors",
    "VAE/ltx-2.5-video-vae-conv-bf16.safetensors",
    "VAE/ltx-2.5-audio-vae-bf16.safetensors",
    "Lora/magi2_turbo.safetensors",
    "diffusion_models/DreamLite2/dreamlite2_mobile.safetensors",
    "text_encoders/qwen3.5_0.8b.safetensors",
    "VAE/DreamLite2/taef2.safetensors",
    "clip_vision/dino_v3_L_naf_fp32.safetensors",
    "VAE/Pixal3D/trellis_2_shape_vae_bf16.safetensors",
    "VAE/Pixal3D/trellis_2_texture_vae_bf16.safetensors",
    "background_removal/birefnet.safetensors",
    "background_removal/isnetis.onnx",
    "diffusion_models/idol_fp16.safetensors",
    "clip_vision/dino_v3_vit_h_bf16.safetensors",
    "VAE/idol_decoder_fp16.safetensors",
    "diffusion_models/SeedVR2/seedvr2_3b_int8_convrot.safetensors",
    "VAE/SeedVR2/seedvr2_ema_vae_fp16.safetensors",
    "diffusion_models/RelayVSR/relayvsr_x2_lightx2v_int8_convrot.safetensors",
    "VAE/RelayVSR/relayvsr_flash_vae_x2_fp32.safetensors",
    "VAE/ayvae_2d.safetensors",
    "latent_upscale_models/steppe_ayvae_recursive_20M_1step.safetensors",
    "latent_translate_models/steppe_wan_2_1_to_ayvae_2d_100M_1step.safetensors",
];

struct TestServer {
    addr: SocketAddr,
    http: reqwest::Client,
    handle: tokio::task::JoinHandle<()>,
    root: PathBuf,
}

impl Drop for TestServer {
    fn drop(&mut self) {
        self.handle.abort();
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

impl TestServer {
    async fn start(step_ms: u64) -> Self {
        Self::start_with(step_ms, false).await
    }

    async fn start_with(step_ms: u64, advertise_todo_nodes: bool) -> Self {
        Self::start_engine(Arc::new(MockEngine::new(step_ms)), step_ms, advertise_todo_nodes).await
    }

    /// A mock that doesn't claim any backlog node through `custom_node`.
    async fn start_native(advertise_todo_nodes: bool) -> Self {
        Self::start_engine(Arc::new(MockEngine::native_only(0)), 0, advertise_todo_nodes).await
    }

    async fn start_engine(engine: Arc<dyn Engine>, step_ms: u64, advertise_todo_nodes: bool) -> Self {
        Self::configured(engine, |cfg| {
            cfg.mock_step_ms = step_ms;
            cfg.advertise_todo_nodes = advertise_todo_nodes;
        }).await
    }

    async fn configured(engine: Arc<dyn Engine>, configure: impl FnOnce(&mut Config)) -> Self {
        let root: PathBuf = std::env::temp_dir().join(format!("comfy-server-test-{}", uuid::Uuid::new_v4().simple()));
        for f in MODEL_FILES {
            let p = root.join("models").join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, b"not really weights").unwrap();
        }
        let mut cfg = Config::for_tests(&root);
        configure(&mut cfg);
        let (addr, handle) = comfy_server::spawn(&cfg, engine).await.unwrap();
        Self { addr, http: reqwest::Client::new(), handle, root }
    }

    fn url(&self, path: &str) -> String {
        format!("http://{}/{path}", self.addr)
    }

    async fn get(&self, path: &str) -> Value {
        self.http.get(self.url(path)).send().await.unwrap().json().await.unwrap()
    }

    async fn post(&self, path: &str, body: Value) -> reqwest::Response {
        self.http.post(self.url(path)).body(body.to_string()).send().await.unwrap()
    }
}

fn fixture(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name);
    with_test_media(std::fs::read_to_string(path).unwrap())
}

/// Replaces the `$IMAGE_B64` / `$AUDIO_B64` (...) placeholders with generated test media.
fn with_test_media(mut text: String) -> Value {
    if text.contains("$IMAGE_B64") {
        let img = ImageBatch::from_u8(1, 200, 300, 3, (0..200 * 300 * 3).map(|i| (i % 251) as u8).collect());
        text = text.replace("$IMAGE_B64", &base64::engine::general_purpose::STANDARD.encode(encode::png8(&img, 0).unwrap()));
    }
    if text.contains("$IMAGE2_B64") {
        let img = ImageBatch::from_u8(1, 96, 128, 3, (0..96 * 128 * 3).map(|i| (i % 199) as u8).collect());
        text = text.replace("$IMAGE2_B64", &base64::engine::general_purpose::STANDARD.encode(encode::png8(&img, 0).unwrap()));
    }
    if text.contains("$AUDIO_B64") {
        let a = AudioData { sample_rate: 16000, channels: vec![Arc::new((0..16000).map(|i| (i as f32 * 0.05).sin() * 0.3).collect())] };
        text = text.replace("$AUDIO_B64", &base64::engine::general_purpose::STANDARD.encode(encode::wav(&a)));
    }
    serde_json::from_str(&text).unwrap()
}

#[derive(Debug)]
struct Output {
    format: u32,
    node: String,
    bytes: Vec<u8>,
}

#[derive(Debug, Default)]
struct RunResult {
    prompt_id: String,
    outputs: Vec<Output>,
    previews: usize,
    message_types: Vec<String>,
    /// Every stage the engine reported, and the class of every node that ran.
    stages: Vec<String>,
    node_classes: Vec<String>,
    cached_nodes: Vec<String>,
    history: Value,
}

impl RunResult {
    fn history_entry(&self) -> &Value {
        &self.history[&self.prompt_id]
    }

    fn status(&self) -> &str {
        self.history_entry()["status"]["status_str"].as_str().unwrap_or("")
    }
}

/// A port of SwarmUI's `AwaitJobLive` loop (the parts that matter for compatibility).
async fn run_like_swarm(server: &TestServer, workflow: Value, mut on_progress: impl FnMut(&str)) -> RunResult {
    let client_id = uuid::Uuid::new_v4().to_string();
    let (mut ws, _) = tokio_tungstenite::connect_async(format!("ws://{}/ws?clientId={client_id}", server.addr)).await.unwrap();
    ws.send(Message::Text(json!({ "type": "feature_flags", "data": { "supports_preview_metadata": true } }).to_string().into())).await.unwrap();

    let resp = server.post("prompt", json!({ "prompt": workflow, "client_id": client_id })).await;
    let body: Value = resp.json().await.unwrap();
    assert!(body.get("error").is_none(), "prompt rejected: {body:#}");
    let prompt_id = body["prompt_id"].as_str().unwrap().to_string();

    let mut r = RunResult { prompt_id: prompt_id.clone(), ..Default::default() };
    let (mut is_me, mut receiving_outputs, mut current_node) = (false, false, String::new());
    loop {
        let msg = tokio::time::timeout(Duration::from_secs(120), ws.next()).await.expect("timed out waiting for websocket").unwrap().unwrap();
        match msg {
            Message::Text(text) => {
                // SwarmUI's JSON detection: first 8 bytes must be exactly `{"type":`.
                assert!(text.as_str().starts_with("{\"type\":"), "bad JSON framing: {text}");
                let v: Value = serde_json::from_str(&text).unwrap();
                let ty = v["type"].as_str().unwrap().to_string();
                if !is_me {
                    if ty == "execution_start" && v["data"]["prompt_id"] == prompt_id.as_str() {
                        is_me = true;
                    } else {
                        continue;
                    }
                }
                r.message_types.push(ty.clone());
                match ty.as_str() {
                    "executing" => {
                        if v["data"]["node"].is_null() {
                            break;
                        }
                        current_node = v["data"]["node"].as_str().unwrap().to_string();
                        r.node_classes.push(v["data"]["class_type"].as_str().unwrap().to_string());
                    }
                    "comfy_rust_stage" => {
                        assert_eq!((&v["data"]["prompt_id"], &v["data"]["node"]), (&json!(prompt_id), &json!(current_node)));
                        r.stages.push(v["data"]["stage"].as_str().unwrap().to_string());
                    }
                    "execution_cached" => r.cached_nodes = v["data"]["nodes"].as_array().unwrap().iter().map(|n| n.as_str().unwrap().to_string()).collect(),
                    "progress" => {
                        let max = v["data"]["max"].as_u64().unwrap();
                        receiving_outputs = matches!(max, 12345 | 12346 | 12347);
                        on_progress(&prompt_id);
                    }
                    _ => {}
                }
            }
            Message::Binary(data) => {
                let event = u32::from_be_bytes(data[0..4].try_into().unwrap());
                let format = u32::from_be_bytes(data[4..8].try_into().unwrap());
                if receiving_outputs {
                    // 3 is SwarmAddSaveMetadataWS's TEXT frame
                    assert!(event == 1 || event == 3 || event == 10, "unexpected output event {event}");
                    r.outputs.push(Output { format, node: current_node.clone(), bytes: data[8..].to_vec() });
                } else {
                    assert_eq!(event, 1, "previews should be PREVIEW_IMAGE events");
                    r.previews += 1;
                }
            }
            _ => {}
        }
    }
    r.history = server.get(&format!("history/{prompt_id}")).await;
    r
}

fn png_dims(bytes: &[u8]) -> (u32, u32) {
    let img = image::load_from_memory(bytes).unwrap();
    (img.width(), img.height())
}

/// `(min, max)` of the PNG's alpha channel, or `None` if it has no alpha.
fn png_alpha_range(bytes: &[u8]) -> Option<(u8, u8)> {
    let img = image::load_from_memory(bytes).unwrap();
    if !img.color().has_alpha() {
        return None;
    }
    let a: Vec<u8> = img.to_rgba8().pixels().map(|p| p[3]).collect();
    Some((*a.iter().min().unwrap(), *a.iter().max().unwrap()))
}

fn ffmpeg_available() -> bool {
    std::process::Command::new("ffmpeg").arg("-version").output().is_ok_and(|o| o.status.success())
}

#[tokio::test(flavor = "multi_thread")]
async fn object_info_has_what_swarm_reads() {
    let s = TestServer::start(0).await;
    let info = s.get("object_info").await;
    let obj = info.as_object().unwrap();
    // SwarmUI warns "missing the Swarm core nodes" without SwarmKSampler, and maps these nodes to features.
    for node in ["SwarmKSampler", "SwarmSaveImageWS", "SwarmLoadImageB64", "SwarmJustLoadTheModelPlease", "SwarmSaveAudioWS", "SwarmEmbedLoaderListProvider", "EmptyFlux2LatentImage", "SplitImageWithAlpha", "JoinImageWithAlpha"] {
        assert!(obj.contains_key(node), "missing {node}");
    }
    // AssignValuesFromRaw dereferences `category` on every node.
    for (k, v) in obj {
        assert!(v["category"].is_string(), "{k} has no category");
    }
    let unets: Vec<&str> = info["UNETLoader"]["input"]["required"]["unet_name"][0].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    assert!(unets.contains(&"krea2/krea2_fp8_scaled.safetensors") && unets.contains(&"minimax_h3_fp8.safetensors"), "{unets:?}");
    let loras = &info["LoraLoader"]["input"]["required"]["lora_name"][0];
    assert_eq!(loras, &json!(["anima/flat_color_style.safetensors", "magi2_turbo.safetensors", "qwen21_style.safetensors", "sensenova_8step.safetensors", "snapref_moss_v1_pre1.safetensors", "snapref_v2a.safetensors"]));
    // SwarmUI-SnapRef enables its parameters when SnapRef is listed, and sends its weight file's name as `adapter`
    assert_eq!(info["SnapRef"]["input"]["required"]["adapter"][0], json!(["snapref_moss_v1_pre1.safetensors", "snapref_v2a.safetensors"]));
    // SnapRef Moss lists its files in the LoRA folder as the node does, as `loras/<name>`
    assert_eq!(info["SnapRefMossAdvanced"]["input"]["required"]["adapter"][0], json!(["loras/snapref_moss_v1_pre1.safetensors"]));
    let samplers = &info["SwarmKSampler"]["input"]["required"]["sampler_name"][0];
    for s in ["euler", "ab3", "er_sde", "res_multistep"] {
        assert!(samplers.as_array().unwrap().contains(&json!(s)));
    }
    let clip_types = &info["CLIPLoader"]["input"]["required"]["type"][0];
    for t in ["krea2", "stable_diffusion", "minimax"] {
        assert!(clip_types.as_array().unwrap().contains(&json!(t)));
    }
    assert_eq!(s.get("embeddings").await, json!(["bad_hands"]));
    assert!(s.get("system_stats").await["devices"].is_array());
    assert!(s.get("features").await.is_object());
    assert_eq!(s.get("prompt").await["exec_info"]["queue_remaining"], 0);
    assert_eq!(s.get("api/object_info/SwarmKSampler").await["SwarmKSampler"]["name"], "SwarmKSampler");
}

/// A node the engine always refuses stays listed, for SwarmUI, with the reason for node editors.
#[tokio::test(flavor = "multi_thread")]
async fn object_info_marks_nodes_the_engine_refuses() {
    let info = TestServer::start_engine(RecordingEngine::new(), 0, false).await.get("object_info").await;
    let marked: Vec<&String> = info.as_object().unwrap().iter().filter(|(_, v)| !v["unsupported"].is_null()).map(|(k, _)| k).collect();
    assert_eq!(marked, ["FreeU"]);
    assert_eq!(info["FreeU"]["unsupported"], "no model here implements this option");
    assert!(info["FreeU"]["input"]["required"]["b1"].is_array());

    // so does a single choice, which the list keeps
    let field = |class: &str, input: &str| info[class]["input"]["required"][input].clone();
    let encoder = field("CLIPLoader", "type");
    assert_eq!(encoder[1]["unsupported_options"], json!({"sd3": "not here"}));
    assert!(encoder[0].as_array().unwrap().contains(&json!("sd3")));
    assert_eq!(field("SenseNovaConditioning", "task")[1]["unsupported_options"], json!({"interleave": "not here"}));
    assert_eq!(field("ConditioningSetMask", "set_cond_area")[1], json!({"unsupported_options": {"mask bounds": "not here"}}));
    let switch = ["required", "optional"].map(|group| info["SwarmKSampler"]["input"][group]["tile_sample"][1]["unsupported_options"].clone());
    assert!(switch.contains(&json!({"true": "not here"})));
    assert!(field("KSampler", "scheduler")[1]["unsupported_options"].is_null());
}

/// Two options of a dynamic list can have a sub-input of one name: the chosen one's choices and limits count.
#[tokio::test(flavor = "multi_thread")]
async fn a_dynamic_option_checks_its_own_inputs() {
    let server = TestServer::start(0).await;
    let run = |unit: &'static str, x: i64| {
        let server = &server;
        async move {
            let workflow = json!({
                "1": { "class_type": "EmptyImage", "inputs": { "width": 512, "height": 64, "batch_size": 1, "color": 255 } },
                "2": { "class_type": "ImageOffset", "inputs": { "image": ["1", 0], "unit": unit, "unit.offset_x": x, "unit.offset_y": 0, "repeat_x": 1, "repeat_y": 1 } },
                "3": { "class_type": "PreviewImage", "inputs": { "images": ["2", 0] } },
            });
            server.post("prompt", json!({ "prompt": workflow, "client_id": "t" })).await.status().as_u16()
        }
    };
    assert_eq!([run("pixels", 300).await, run("percent", 300).await, run("percent", 30).await], [200, 400, 200]);
}

/// SwarmUI's Comfy Workflow tab loads `/` in a frame.
#[tokio::test(flavor = "multi_thread")]
async fn node_editor_is_served_from_its_folder() {
    let plain = TestServer::start(0).await;
    let page = plain.http.get(plain.url("")).send().await.unwrap().text().await.unwrap();
    assert_eq!(page.matches("comfy-failed-to-load").count(), 1);

    let root = std::env::temp_dir().join(format!("comfy-canvas-test-{}", uuid::Uuid::new_v4()));
    let web = root.join("web");
    std::fs::create_dir_all(&web).unwrap();
    for (file, text) in [("index.html", "page"), ("canvas.js", "script"), ("canvas_bg.wasm", "binary"), ("other.txt", "no")] {
        std::fs::write(web.join(file), text).unwrap();
    }
    let mut cfg = Config::for_tests(&root);
    cfg.canvas_dir = Some(web);
    let (addr, _server) = comfy_server::spawn(&cfg, Arc::new(MockEngine::new(0))).await.unwrap();
    let get = |path: &str| plain.http.get(format!("http://{addr}/{path}")).send();
    let files = [("", "text/html; charset=utf-8", "page"), ("canvas.js", "text/javascript", "script"), ("canvas_bg.wasm", "application/wasm", "binary")];
    for (path, mime, text) in files {
        let r = get(path).await.unwrap();
        assert_eq!(r.headers()["content-type"], mime);
        assert_eq!(r.text().await.unwrap(), text);
    }
    assert_eq!(get("other.txt").await.unwrap().status(), 404);
    assert_eq!(get("queue").await.unwrap().status(), 200);
    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test(flavor = "multi_thread")]
async fn krea2_text_to_image() {
    let s = TestServer::start(0).await;
    let r = run_like_swarm(&s, fixture("krea2_t2i.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    assert_eq!(r.outputs.len(), 1);
    assert_eq!(r.outputs[0].format, 2, "PNG");
    assert_eq!(r.outputs[0].node, "9", "SwarmUI treats node 9 as the real output");
    assert_eq!(png_dims(&r.outputs[0].bytes), (1024, 1024));
    assert!(r.previews >= 1);
    assert_eq!(r.message_types.first().map(String::as_str), Some("execution_start"));
    assert!(r.message_types.contains(&"execution_success".to_string()));
}

#[tokio::test(flavor = "multi_thread")]
async fn added_metadata_reaches_swarm_before_the_image() {
    let s = TestServer::start(0).await;
    let mut workflow = fixture("krea2_t2i.json");
    // "99" sorts after the output "9", so only running metadata first puts it ahead
    workflow["99"] = json!({ "class_type": "SwarmAddSaveMetadataWS", "inputs": { "key": "ideogram_magic_prompt", "value": "{\"a\": \"b:c\"}" } });
    let r = run_like_swarm(&s, workflow, |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    assert_eq!(r.outputs.len(), 2);
    assert_eq!((r.outputs[0].node.as_str(), r.outputs[0].format), ("99", 0));
    assert_eq!(String::from_utf8_lossy(&r.outputs[0].bytes), "ideogram_magic_prompt:{\"a\": \"b:c\"}");
    assert_eq!(r.outputs[1].node, "9");
}

#[tokio::test(flavor = "multi_thread")]
async fn krea2_with_reference_image() {
    let s = TestServer::start(0).await;
    let r = run_like_swarm(&s, fixture("krea2_reference_image.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    assert_eq!(png_dims(&r.outputs[0].bytes), (768, 768));
}

#[tokio::test(flavor = "multi_thread")]
async fn anima_batch_with_lora() {
    let s = TestServer::start(0).await;
    let r = run_like_swarm(&s, fixture("anima_t2i_lora.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    assert_eq!(r.outputs.len(), 2, "batch of 2");
    for o in &r.outputs {
        assert_eq!(png_dims(&o.bytes), (832, 1216));
    }
}

async fn check_h3_video(workflow: Value) {
    let s = TestServer::start(0).await;
    let r = run_like_swarm(&s, workflow, |_| {}).await;
    if !ffmpeg_available() {
        assert_eq!(r.status(), "error", "without ffmpeg, mp4 output should fail cleanly");
        return;
    }
    assert_eq!(r.status(), "success", "{:#}", r.history);
    assert_eq!(r.stages, ["load_model", "load_text_encoder", "encode_prompt", "sample"], "what the Long Video extension shows");
    assert!(r.node_classes.iter().any(|c| c == "VAEDecodeTiled"), "{:?}", r.node_classes);
    assert_eq!(r.outputs.len(), 1);
    let o = &r.outputs[0];
    assert_eq!(o.format, 5, "mp4");
    assert_eq!(&o.bytes[4..8], b"ftyp");
    // Check the container actually has 22 frames of 448x256 video plus an audio track.
    let path = std::env::temp_dir().join(format!("h3-{}.mp4", uuid::Uuid::new_v4().simple()));
    std::fs::write(&path, &o.bytes).unwrap();
    let probe = std::process::Command::new("ffmpeg").args(["-i", path.to_str().unwrap(), "-map", "0:v", "-f", "null", "-"]).output().unwrap();
    let info = String::from_utf8_lossy(&probe.stderr);
    let _ = std::fs::remove_file(&path);
    assert!(info.contains("448x256"), "{info}");
    assert!(info.contains("Audio:"), "missing audio track: {info}");
    assert!(info.contains("frame=   22") || info.contains("frame=22"), "expected 22 frames: {info}");
}

#[tokio::test(flavor = "multi_thread")]
async fn minimax_h3_text_to_video_with_audio() {
    check_h3_video(fixture("minimax_h3_t2v.json")).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn minimax_h3_image_to_video_with_references() {
    check_h3_video(fixture("minimax_h3_i2v_refs.json")).await;
}

/// The Long Video extension's overlap: a reference video with its soundtrack.
#[tokio::test(flavor = "multi_thread")]
async fn minimax_h3_reference_video_with_its_soundtrack() {
    let mut w = fixture("minimax_h3_i2v_refs.json");
    let inputs = w["112"]["inputs"].as_object_mut().unwrap();
    inputs.remove("ref_audios.ref_audio_0");
    inputs.insert("ref_videos.ref_video_0".into(), json!(["110", 0]));
    inputs.insert("ref_video_audios.ref_video_audio_0".into(), json!(["111", 0]));
    check_h3_video(w).await;
}

/// SwarmUI's MiniMax H3 Image class: a one-frame latent, Prompt Images through
/// `SwarmMiniMaxH3ImageCollectReferences`, and a separate CLIP and image VAE.
#[tokio::test(flavor = "multi_thread")]
async fn minimax_h3_image_with_prompt_image() {
    let s = TestServer::start(0).await;
    let r = run_like_swarm(&s, fixture("minimax_h3_image_refs.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    assert_eq!(r.outputs.len(), 1);
    assert_eq!(png_dims(&r.outputs[0].bytes), (1024, 1024));
}

#[tokio::test(flavor = "multi_thread")]
async fn moss_image_text_to_image() {
    let s = TestServer::start(0).await;
    let r = run_like_swarm(&s, fixture("moss_t2i.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    assert_eq!(r.outputs.len(), 1);
    assert_eq!(png_dims(&r.outputs[0].bytes), (1024, 1024));
    assert_eq!(png_alpha_range(&r.outputs[0].bytes), None, "Flux 2 VAE is RGB");
}

/// Written from SwarmUI's workflow code: `EmptySD3LatentImage`, the `qwen_image` CLIP type with the 0.1 encoder's name, a
/// stock node for the negative, and an RGBA VAE.
#[tokio::test(flavor = "multi_thread")]
async fn ming_image_text_to_image() {
    let s = TestServer::start(0).await;
    let r = run_like_swarm(&s, fixture("ming_t2i.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    assert_eq!(r.outputs.len(), 1);
    assert_eq!(png_dims(&r.outputs[0].bytes), (1024, 1024));
    assert!(png_alpha_range(&r.outputs[0].bytes).is_some(), "RGBA PNG");
}

/// SwarmUI's SenseNova graph with a Prompt Image: the checkpoint's own CLIP and pixel_space VAE, HiDreamO1ReferenceImages
/// putting the picture on both prompts, the 8-step LoRA and a Sigma Shift.
#[tokio::test(flavor = "multi_thread")]
async fn sensenova_edit_carries_the_picture_on_both_prompts() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    let r = run_like_swarm(&s, fixture("sensenova_edit.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    assert_eq!(png_dims(&r.outputs[0].bytes), (1024, 1024));
    let seen = engine.seen.lock().unwrap();
    assert_eq!(seen.sample_shapes, [vec![1, 3, 1024, 1024]], "a pixel latent");
    for side in [&seen.positive, &seen.negative] {
        assert_eq!(side.len(), 1);
        let pics = &side[0].reference_images;
        assert_eq!((pics.len(), pics[0].width, pics[0].height), (1, 300, 200));
    }
    assert!(seen.model_patches[0].starts_with("Lora"), "{:?}", seen.model_patches);
    assert_eq!(seen.model_patches[1], "SenseNovaSampling { shift: 2.5 }");
}

/// SenseNova Conditioning runs only its image task here, which passes the prompts on; the others generate text first.
#[tokio::test(flavor = "multi_thread")]
async fn sensenova_conditioning_runs_the_image_task_only() {
    let s = TestServer::start(0).await;
    let mut wf = fixture("sensenova_edit.json");
    wf["202"] = json!({"class_type": "SenseNovaConditioning", "inputs": {"clip": ["4", 1], "conditioning": ["201", 0], "negative": ["201", 1], "task": "image", "max_tokens": 1024}});
    wf["10"]["inputs"]["positive"] = json!(["202", 0]);
    wf["10"]["inputs"]["negative"] = json!(["202", 2]);
    let r = run_like_swarm(&s, wf.clone(), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    wf["202"]["inputs"]["task"] = json!("image thinking");
    let r = run_like_swarm(&s, wf, |_| {}).await;
    assert_eq!(r.status(), "error");
    assert!(r.history.to_string().contains("image thinking task"), "{:#}", r.history);
}

#[tokio::test(flavor = "multi_thread")]
async fn sdxl_checkpoint_with_size_conditioning_and_clip_skip() {
    let s = TestServer::start(0).await;
    let r = run_like_swarm(&s, fixture("sdxl_t2i.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    assert_eq!(r.outputs.len(), 1);
    assert_eq!(png_dims(&r.outputs[0].bytes), (832, 1216));
}

#[tokio::test(flavor = "multi_thread")]
async fn sd15_checkpoint_img2img_with_swarm_prompt() {
    let s = TestServer::start(0).await;
    let r = run_like_swarm(&s, fixture("sd15_img2img.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    assert_eq!(png_dims(&r.outputs[0].bytes), (512, 768));
}

#[tokio::test(flavor = "multi_thread")]
async fn moss_image_with_prompt_image() {
    let s = TestServer::start(0).await;
    let r = run_like_swarm(&s, fixture("moss_prompt_image.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    assert_eq!(png_dims(&r.outputs[0].bytes), (1024, 1024));
}

#[tokio::test(flavor = "multi_thread")]
async fn qwen21_half_size_placeholder_latent_decodes_full_size_rgba() {
    let s = TestServer::start(0).await;
    let wf = fixture("qwen21_t2i_alpha.json");
    assert_eq!((wf["5"]["inputs"]["width"].as_u64(), wf["5"]["inputs"]["height"].as_u64()), (Some(512), Some(384)), "Swarm sends half size");
    let r = run_like_swarm(&s, wf, |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    assert_eq!(png_dims(&r.outputs[0].bytes), (1024, 768));
    let (lo, hi) = png_alpha_range(&r.outputs[0].bytes).expect("RGBA PNG");
    assert!(lo < 16 && hi > 240, "mock alpha gradient should survive ({lo}..{hi})");
}

#[tokio::test(flavor = "multi_thread")]
async fn qwen21_edit_with_two_reference_images() {
    let s = TestServer::start(0).await;
    let r = run_like_swarm(&s, fixture("qwen21_edit_two_images.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    assert_eq!(png_dims(&r.outputs[0].bytes), (1024, 1024));
}

/// Qwen-Image-Edit's own nodes: a 300x200 picture in the second input keeps its number, and is sized once for the text
/// encoder and once for the VAE. The first Edit model's node uses one size for both.
#[tokio::test(flavor = "multi_thread")]
async fn qwen_image_edit_nodes_size_and_number_their_pictures() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    let mut wf = fixture("qwen21_edit_two_images.json");
    for unused in ["103", "104", "105", "106", "107", "108", "109", "110"] {
        wf.as_object_mut().unwrap().remove(unused);
    }
    wf["4"]["inputs"]["unet_name"] = json!("qwen_image_edit_2511_int8_convrot.safetensors");
    wf["100"]["inputs"]["clip_name"] = json!("qwen_2.5_vl_7b_fp8_scaled.safetensors");
    wf["101"]["inputs"]["vae_name"] = json!("qwen_image_vae.safetensors");
    wf["5"] = json!({"class_type": "EmptySD3LatentImage", "inputs": {"batch_size": 1, "height": 1024, "width": 1024}});
    wf["6"] = json!({"class_type": "TextEncodeQwenImageEditPlus", "inputs": {"clip": ["100", 0], "prompt": "snow on the hills", "vae": ["101", 0], "image2": ["102", 0]}});
    wf["7"] = json!({"class_type": "TextEncodeQwenImageEdit", "inputs": {"clip": ["100", 0], "prompt": "", "vae": ["101", 0], "image": ["102", 0]}});
    wf["10"]["inputs"]["positive"] = json!(["6", 0]);
    wf["10"]["inputs"]["negative"] = json!(["7", 0]);
    let r = run_like_swarm(&s, wf, |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    assert_eq!(png_dims(&r.outputs[0].bytes), (1024, 1024));
    let seen = engine.seen.lock().unwrap();
    let mut edits = seen.qwen_edits.clone();
    edits.sort();
    assert_eq!(edits, [(false, vec![(1, 1254, 836)]), (true, vec![(2, 470, 314)])]);
    let size = |side: &[CondMeta]| side[0].reference_latents.iter().map(|l| (l.pixel.width, l.pixel.height)).collect::<Vec<_>>();
    assert_eq!(size(&seen.positive), [(1256, 840)]);
    assert_eq!(seen.negative[0].reference_latents.len(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn qwen21_refiner_upscale_keeps_alpha() {
    let s = TestServer::start(0).await;
    let r = run_like_swarm(&s, fixture("qwen21_refiner_upscale.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    assert_eq!(png_dims(&r.outputs[0].bytes), (1024, 1024));
    assert!(png_alpha_range(&r.outputs[0].bytes).is_some());
}

/// H3, MOSS and Qwen 2.1 have `LorasTargetTextEnc = false`, so SwarmUI sends `LoraLoaderModelOnly`
/// (inserted between the UNET loader and the sampler, exactly as captured from a live SwarmUI).
#[tokio::test(flavor = "multi_thread")]
async fn qwen21_model_only_lora() {
    let s = TestServer::start(0).await;
    let mut wf = fixture("qwen21_t2i_alpha.json");
    wf["2000"] = json!({"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["4", 0], "lora_name": "qwen21_style.safetensors", "strength_model": 0.8}});
    wf["10"]["inputs"]["model"] = json!(["2000", 0]);
    let r = run_like_swarm(&s, wf.clone(), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    assert_eq!(png_dims(&r.outputs[0].bytes), (1024, 768));

    wf["2000"]["inputs"]["lora_name"] = json!("missing.safetensors");
    let body: Value = s.post("prompt", json!({ "prompt": wf, "client_id": "x" })).await.json().await.unwrap();
    assert_eq!(body["node_errors"]["2000"]["errors"][0]["type"], "value_not_in_list", "{body:#}");
}

#[tokio::test(flavor = "multi_thread")]
async fn split_and_join_alpha_roundtrip() {
    let s = TestServer::start(0).await;
    let mut wf = fixture("qwen21_t2i_alpha.json");
    wf["20"] = json!({"class_type": "SplitImageWithAlpha", "inputs": {"image": ["8", 0]}});
    wf["21"] = json!({"class_type": "ImageScale", "inputs": {"image": ["20", 0], "width": 512, "height": 384, "upscale_method": "lanczos", "crop": "disabled"}});
    wf["22"] = json!({"class_type": "JoinImageWithAlpha", "inputs": {"image": ["21", 0], "alpha": ["20", 1]}});
    wf["9"]["inputs"]["images"] = json!(["22", 0]);
    let r = run_like_swarm(&s, wf, |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    assert_eq!(png_dims(&r.outputs[0].bytes), (512, 384));
    let (lo, hi) = png_alpha_range(&r.outputs[0].bytes).expect("RGBA PNG");
    assert!(lo < 16 && hi > 240, "alpha lost in split/join ({lo}..{hi})");
}

#[tokio::test(flavor = "multi_thread")]
async fn model_preload_and_loader_cache() {
    let s = TestServer::start(0).await;
    let first = run_like_swarm(&s, fixture("model_preload.json"), |_| {}).await;
    assert_eq!(first.status(), "success");
    assert!(first.outputs.is_empty());
    assert!(first.cached_nodes.is_empty());
    let second = run_like_swarm(&s, fixture("model_preload.json"), |_| {}).await;
    let mut cached = second.cached_nodes.clone();
    cached.sort();
    assert_eq!(cached, vec!["100", "101", "4"]);
    std::fs::write(s.root.join("models").join(MODEL_FILES[0]), b"changed placeholder").unwrap();
    let changed = run_like_swarm(&s, fixture("model_preload.json"), |_| {}).await;
    assert_eq!(changed.status(), "success");
    assert!(changed.cached_nodes.is_empty(), "a replaced file must invalidate loaders");
    s.post("free", json!({ "unload_models": true, "free_memory": true })).await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    let third = run_like_swarm(&s, fixture("model_preload.json"), |_| {}).await;
    assert!(third.cached_nodes.is_empty(), "free should drop cached loaders");
}

#[tokio::test(flavor = "multi_thread")]
async fn validation_errors_match_comfy_shape() {
    let s = TestServer::start(0).await;
    let mut wf = fixture("krea2_t2i.json");
    wf["4"]["inputs"]["unet_name"] = json!("does_not_exist.safetensors");
    wf["10"]["inputs"]["steps"] = json!(0);
    let resp = s.post("prompt", json!({ "prompt": wf, "client_id": "x" })).await;
    assert_eq!(resp.status(), 400);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["error"]["type"], "prompt_outputs_failed_validation");
    assert_eq!(body["node_errors"]["4"]["errors"][0]["type"], "value_not_in_list");
    assert_eq!(body["node_errors"]["10"]["errors"][0]["type"], "value_smaller_than_min");

    let mut wf = fixture("krea2_t2i.json");
    wf["8"]["class_type"] = json!("SomeCustomNode");
    let body: Value = s.post("prompt", json!({ "prompt": wf })).await.json().await.unwrap();
    assert_eq!(body["error"]["type"], "missing_node_type");

    let body: Value = s.post("prompt", json!({ "prompt": { "1": { "class_type": "VAELoader", "inputs": { "vae_name": "qwen_image_vae.safetensors" } } } })).await.json().await.unwrap();
    assert_eq!(body["error"]["type"], "prompt_no_outputs");
}

/// Wraps the mock engine and records the patches each heavy call receives.
#[derive(Default)]
struct Recorded {
    frees: Vec<(bool, bool)>,
    model_patches: Vec<String>,
    text_encoder_patches: Vec<String>,
    steppe: Vec<SteppeRequest>,
    vae_patches: Vec<String>,
    /// `(noise_mask, audio_noise_mask)` of every latent handed to `sample`, in order.
    sample_masks: Vec<(Option<Mask>, Option<Mask>)>,
    negative_models: Vec<String>,
    /// Durations (seconds) of every clip handed to `vae_encode_audio`.
    encoded_audio: Vec<f64>,
    /// Metadata of every positive conditioning entry handed to the last `sample`.
    positive: Vec<CondMeta>,
    negative: Vec<CondMeta>,
    /// `(sampler, seed, sigmas, cfg_conds, cfg_cond2_negative, nested)` of every `sample_custom`.
    custom_samples: Vec<(String, u64, Vec<f64>, f64, f64, bool)>,
    /// `(class, file inputs by name)` of every `custom_node` call.
    custom_nodes: Vec<(String, Vec<(String, String)>)>,
    /// Every `latent_op` (variant name) and `unsample` call, in order.
    latent_ops: Vec<String>,
    /// The latent shape of every `sample`, in order.
    sample_shapes: Vec<Vec<usize>>,
    /// The (video) noise mask of every `sample`, in order.
    noise_masks: Vec<Option<Mask>>,
    /// The text of every plain `encode_text`, in order.
    plain_texts: Vec<String>,
    /// Qwen-Image-Edit's text encodes: whether from the Plus node, and each picture's number, width and height.
    qwen_edits: Vec<(bool, Vec<(usize, u32, u32)>)>,
}

struct RecordingEngine {
    inner: MockEngine,
    seen: std::sync::Mutex<Recorded>,
    /// Makes the next `encode_text` panic (once).
    panic_next_encode: std::sync::atomic::AtomicBool,
}

impl RecordingEngine {
    fn new() -> Arc<Self> {
        Arc::new(Self { inner: MockEngine::new(0), seen: Default::default(), panic_next_encode: Default::default() })
    }
}

impl Engine for RecordingEngine {
    fn free_memory(&self, unload_models: bool, free_memory: bool) {
        self.seen.lock().unwrap().frees.push((unload_models, free_memory));
    }

    fn info(&self) -> EngineInfo {
        self.inner.info()
    }
    fn inspect_model(&self, file: &ModelFile) -> EngineResult<Option<ModelCompatibility>> {
        if file.name == "krea2/krea2_fp8_scaled.safetensors" {
            return Ok(Some(ModelCompatibility { family: "Krea 2", defaults: vec!["clip/qwen3vl_4b.safetensors", "VAE/qwen_image_vae.safetensors"], extension: None, notes: vec![] }));
        }
        Ok(None)
    }
    fn refuses_node(&self, class: &str) -> Option<String> {
        (class == "FreeU").then(|| "no model here implements this option".to_string())
    }
    fn refuses_option(&self, class: &str, input: &str, option: &str) -> Option<String> {
        let refused = [("CLIPLoader", "type", "sd3"), ("SwarmKSampler", "tile_sample", "true"), ("SenseNovaConditioning", "task", "interleave")];
        (refused.contains(&(class, input, option)) || input == "set_cond_area" && option != "default").then(|| "not here".to_string())
    }
    fn load_checkpoint(&self, r: &LoadCheckpoint) -> EngineResult<(ModelHandle, TextEncoderHandle, VaeHandle)> {
        self.inner.load_checkpoint(r)
    }
    fn load_diffusion_model(&self, r: &LoadDiffusionModel) -> EngineResult<ModelHandle> {
        self.inner.load_diffusion_model(r)
    }
    fn load_text_encoder(&self, r: &LoadTextEncoder) -> EngineResult<TextEncoderHandle> {
        self.inner.load_text_encoder(r)
    }
    fn load_vae(&self, r: &LoadVae) -> EngineResult<VaeHandle> {
        self.inner.load_vae(r)
    }
    fn encode_text(&self, r: &TextEncodeRequest) -> EngineResult<Conditioning> {
        if self.panic_next_encode.swap(false, std::sync::atomic::Ordering::SeqCst) {
            panic!("engine bug");
        }
        self.seen.lock().unwrap().text_encoder_patches = r.text_encoder.patches.iter().map(|p| format!("{p:?}")).collect();
        if let TextEncodeMode::Plain { text } = &r.mode {
            self.seen.lock().unwrap().plain_texts.push(text.clone());
        }
        if let TextEncodeMode::QwenImageEdit { images, plus, .. } = &r.mode {
            self.seen.lock().unwrap().qwen_edits.push((*plus, images.iter().map(|(n, b)| (*n, b.width, b.height)).collect()));
        }
        self.inner.encode_text(r)
    }
    fn empty_latent(&self, r: &EmptyLatentRequest) -> EngineResult<Latent> {
        self.inner.empty_latent(r)
    }
    fn sample(&self, r: &SampleRequest, progress: &mut dyn ProgressSink) -> EngineResult<Latent> {
        let (LatentSamples::Single(t) | LatentSamples::AudioVideo { video: t, .. }) = &r.latent.samples;
        self.seen.lock().unwrap().sample_shapes.push(t.shape.clone());
        self.seen.lock().unwrap().noise_masks.push(r.latent.noise_mask.clone());
        if let Some(file) = r.model_negative.as_ref().and_then(|m| m.source.as_ref()) {
            self.seen.lock().unwrap().negative_models.push(file.name.clone());
        }
        self.seen.lock().unwrap().sample_masks.push((r.latent.noise_mask.clone(), r.latent.audio_noise_mask.clone()));
        self.seen.lock().unwrap().positive = r.positive.entries.iter().map(|e| e.meta.clone()).collect();
        self.seen.lock().unwrap().negative = r.negative.entries.iter().map(|e| e.meta.clone()).collect();
        self.seen.lock().unwrap().model_patches = r
            .model
            .patches
            .iter()
            .map(|p| match p {
                ModelPatch::AttnTokenWeights { .. } => "AttnTokenWeights".to_string(),
                other => format!("{other:?}"),
            })
            .collect();
        self.inner.sample(r, progress)
    }
    fn vae_decode(&self, r: &VaeDecodeRequest, progress: &mut dyn ProgressSink) -> EngineResult<ImageBatch> {
        self.seen.lock().unwrap().vae_patches = r.vae.patches.iter().map(|p| format!("{p:?}")).collect();
        self.inner.vae_decode(r, progress)
    }
    fn relayvsr_latent_stride(&self, model: &ModelHandle) -> EngineResult<u32> {
        self.inner.relayvsr_latent_stride(model)
    }
    fn vsr_decode(&self, r: &VsrDecodeRequest, progress: &mut dyn ProgressSink) -> EngineResult<ImageBatch> {
        self.inner.vsr_decode(r, progress)
    }
    fn steppe_check(&self, model: &ModelFile, translator: bool) -> EngineResult<()> {
        self.inner.steppe_check(model, translator)
    }
    fn steppe(&self, r: &SteppeRequest, progress: &mut dyn ProgressSink) -> EngineResult<Latent> {
        self.seen.lock().unwrap().steppe.push(r.clone());
        self.inner.steppe(r, progress)
    }
    fn ayvae_check(&self, vae: &ModelFile) -> EngineResult<()> {
        self.inner.ayvae_check(vae)
    }
    fn ayvae_encode(&self, r: &AyVaeEncodeRequest, progress: &mut dyn ProgressSink) -> EngineResult<Latent> {
        self.inner.ayvae_encode(r, progress)
    }
    fn ayvae_decode(&self, r: &AyVaeDecodeRequest, progress: &mut dyn ProgressSink) -> EngineResult<ImageBatch> {
        self.inner.ayvae_decode(r, progress)
    }
    fn vae_encode(&self, r: &VaeEncodeRequest) -> EngineResult<Latent> {
        self.inner.vae_encode(r)
    }
    fn vae_decode_audio(&self, r: &VaeDecodeAudioRequest) -> EngineResult<AudioData> {
        self.inner.vae_decode_audio(r)
    }
    fn vae_encode_audio(&self, r: &VaeEncodeAudioRequest) -> EngineResult<Latent> {
        self.seen.lock().unwrap().encoded_audio.push(r.audio.duration_seconds());
        self.inner.vae_encode_audio(r)
    }
    fn audio_silence(&self, r: &AudioSilenceRequest) -> EngineResult<Latent> {
        self.inner.audio_silence(r)
    }
    fn latent_op(&self, op: &LatentOp) -> EngineResult<Latent> {
        let name = format!("{op:?}");
        self.seen.lock().unwrap().latent_ops.push(name.split([' ', '{', '(']).next().unwrap().to_string());
        self.inner.latent_op(op)
    }
    fn supports_custom_node(&self, class: &str) -> bool {
        self.inner.supports_custom_node(class)
    }
    fn custom_node(&self, r: &CustomNodeRequest, progress: &mut dyn ProgressSink) -> EngineResult<Vec<NodeValue>> {
        let files = r.inputs.iter().filter_map(|(k, v)| if let NodeValue::File(f) = v { Some((k.clone(), format!("{:?}/{}", f.folder, f.name))) } else { None }).collect();
        self.seen.lock().unwrap().custom_nodes.push((r.class_type.clone(), files));
        self.inner.custom_node(r, progress)
    }
    fn model_sigmas(&self, r: &ScheduleRequest) -> EngineResult<Sigmas> {
        self.inner.model_sigmas(r)
    }
    fn sample_custom(&self, r: &CustomSampleRequest, progress: &mut dyn ProgressSink) -> EngineResult<CustomSampleOutput> {
        let Guider::DualCfg { cfg_conds, cfg_cond2_negative, nested, .. } = &r.guider;
        self.seen.lock().unwrap().custom_samples.push((r.sampler.name.clone(), r.noise.seed, r.sigmas.0.clone(), *cfg_conds, *cfg_cond2_negative, *nested));
        self.inner.sample_custom(r, progress)
    }
    fn clip_vision_encode(&self, r: &ClipVisionEncodeRequest) -> EngineResult<ClipVisionOutput> {
        self.inner.clip_vision_encode(r)
    }
    fn unsample(&self, r: &UnsampleRequest, progress: &mut dyn ProgressSink) -> EngineResult<Latent> {
        self.seen.lock().unwrap().latent_ops.push(format!("Unsample({}..{})", r.start_at_step, r.steps));
        self.inner.unsample(r, progress)
    }
}

fn gif_frames(bytes: &[u8]) -> usize {
    use image::AnimationDecoder;
    image::codecs::gif::GifDecoder::new(std::io::Cursor::new(bytes)).unwrap().into_frames().count()
}

// The video fixtures below were captured from SwarmUI for MiniMax H3 (22 frames at 448x256),
// with the save format switched from h264-mp4 to GIF so they don't need ffmpeg.
// Route audio to a WAV output to exercise both branches without requesting a silent discard.
fn gif_fixture(name: &str) -> Value {
    let mut wf = fixture(name);
    let mut audio = Vec::new();
    for (id, node) in wf.as_object_mut().unwrap() {
        if node["class_type"] == "SwarmSaveAnimationWS" && node["inputs"]["format"] == "gif" {
            let link = node["inputs"].as_object_mut().unwrap().remove("audio").unwrap();
            audio.push((format!("audio_{id}"), json!({"class_type":"SwarmSaveAudioWS", "inputs":{"audio":link, "format":"wav"}})));
        }
    }
    wf.as_object_mut().unwrap().extend(audio);
    wf
}

#[tokio::test]
async fn gif_with_audio_returns_an_explicit_error() {
    let s = TestServer::start(0).await;
    let r = run_like_swarm(&s, fixture("h3_boomerang_trim.json"), |_| {}).await;
    assert_eq!(r.status(), "error");
    assert!(r.history.to_string().contains("gif cannot carry audio"));
}

#[tokio::test(flavor = "multi_thread")]
async fn h3_trim_then_boomerang() {
    let s = TestServer::start(0).await;
    // Trim Video Start Frames 2, End Frames 3, Video Boomerang. SwarmUI also leaves an unused
    // boomerang node on the untrimmed frames, which must not run or break anything.
    let r = run_like_swarm(&s, gif_fixture("h3_boomerang_trim.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    assert_eq!(r.outputs.len(), 2);
    let gif = r.outputs.iter().find(|o| o.format == 4).unwrap();
    assert_eq!(gif_frames(&gif.bytes), (22 - 2 - 3) * 2);
    assert!(r.outputs.iter().any(|o| o.format == 9 && o.bytes.starts_with(b"RIFF")));
}

#[tokio::test(flavor = "multi_thread")]
async fn h3_context_windows_reach_the_engine() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    // SwarmUI's Video Context Window group at its defaults: MiniMaxH3ContextWindows between the
    // sigma shift and the sampler.
    let r = run_like_swarm(&s, fixture("minimax_h3_context_windows.json"), |_| {}).await;
    assert!(r.status() == "success" || !ffmpeg_available(), "{:#}", r.history);
    let seen = engine.seen.lock().unwrap();
    assert_eq!(
        seen.model_patches,
        [
            "MiniMaxH3Shift { shift_video: 12.0, shift_audio: 3.0 }",
            "MiniMaxH3ContextWindows { context_length: 120, context_overlap: 24, fuse_method: \"pyramid\", freenoise: true, split_conds_to_windows: false }",
        ]
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn h3_riflex_reaches_the_engine() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    // the comfy-rust extension's RIFLEx Frequency: MiniMaxH3RIFLEx after the sigma shift
    let mut wf = fixture("minimax_h3_t2v.json");
    wf["120"] = json!({ "class_type": "MiniMaxH3RIFLEx", "inputs": { "model": ["103", 0], "k": 8 } });
    wf["10"]["inputs"]["model"] = json!(["120", 0]);
    let r = run_like_swarm(&s, wf.clone(), |_| {}).await;
    assert!(r.status() == "success" || !ffmpeg_available(), "{:#}", r.history);
    assert_eq!(
        engine.seen.lock().unwrap().model_patches,
        ["MiniMaxH3Shift { shift_video: 12.0, shift_audio: 3.0 }", "MiniMaxH3Riflex { k: 8 }"]
    );
    // H3's RoPE has frequencies 0 to 15
    wf["120"]["inputs"]["k"] = json!(16);
    let body: Value = s.post("prompt", json!({ "prompt": wf, "client_id": "x" })).await.json().await.unwrap();
    assert_eq!(body["node_errors"]["120"]["errors"][0]["type"], "value_bigger_than_max", "{body:#}");
}

#[tokio::test(flavor = "multi_thread")]
async fn h3_context_windows_validate_like_comfy() {
    let s = TestServer::start(0).await;
    // the node's minimums: 22 frames of length, 5 of overlap
    let mut wf = fixture("minimax_h3_context_windows.json");
    wf["106"]["inputs"]["context_length"] = json!(21);
    wf["106"]["inputs"]["context_overlap"] = json!(4);
    let resp = s.post("prompt", json!({ "prompt": wf, "client_id": "x" })).await;
    assert_eq!(resp.status(), 400);
    let body: Value = resp.json().await.unwrap();
    let errors = body["node_errors"]["106"]["errors"].as_array().unwrap();
    assert_eq!(errors.len(), 2, "{body:#}");
    assert!(errors.iter().all(|e| e["type"] == "value_smaller_than_min"), "{body:#}");
    let mut wf = fixture("minimax_h3_context_windows.json");
    wf["106"]["inputs"]["fuse_method"] = json!("average");
    let body: Value = s.post("prompt", json!({ "prompt": wf, "client_id": "x" })).await.json().await.unwrap();
    assert_eq!(body["node_errors"]["106"]["errors"][0]["type"], "value_not_in_list", "{body:#}");
}

#[tokio::test(flavor = "multi_thread")]
async fn h3_video_audio_input_is_encoded_and_kept() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    let r = run_like_swarm(&s, gif_fixture("h3_audio_input.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    let seen = engine.seen.lock().unwrap();
    // The 1 s test clip is already longer than SwarmEnsureAudio's 0.1 s minimum.
    assert_eq!(seen.encoded_audio, [1.0]);
    // SolidMask(0) on the audio half: sampling keeps the encoded audio, the video is free.
    let (video_mask, audio_mask) = &seen.sample_masks[0];
    assert!(video_mask.is_none());
    let audio_mask = audio_mask.as_ref().expect("audio noise mask");
    assert!(audio_mask.data.iter().all(|v| *v == 0.0));
}

#[tokio::test(flavor = "multi_thread")]
async fn h3_silent_prefix_and_suffix_mask_the_audio_ends() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    // Audio Silent Prefix Duration 0.5 s, Suffix 0.25 s.
    let r = run_like_swarm(&s, gif_fixture("h3_silent_prefix_suffix.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    let seen = engine.seen.lock().unwrap();
    let (video_mask, audio_mask) = &seen.sample_masks[0];
    assert!(video_mask.is_none());
    // 22 frames at 24 fps -> 37 audio latent frames at 40/s: 20 kept at the start, 10 at the end.
    let m = audio_mask.as_ref().expect("audio noise mask");
    assert_eq!(m.width, 37);
    assert!(m.data[..20].iter().all(|v| *v == 0.0) && m.data[27..].iter().all(|v| *v == 0.0));
    assert!(m.data[20..27].iter().all(|v| *v == 1.0));
}

#[tokio::test(flavor = "multi_thread")]
async fn h3_extend_chains_a_second_clip() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    // `a cat walks <extend:20> the cat runs`: frame-count math with SwarmCountFrames/IntAdd/
    // ImageWidth/ImageHeight feeding INT inputs, a second keyframed H3 run, then the clips
    // (and their audio, via AudioConcat) joined.
    let r = run_like_swarm(&s, gif_fixture("h3_extend.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    assert_eq!(engine.seen.lock().unwrap().sample_masks.len(), 2);
    assert_eq!(r.outputs.len(), 4);
    assert_eq!(r.outputs.iter().filter(|o| o.format == 9).count(), 2);
    let frames: Vec<usize> = r.outputs.iter().filter(|o| o.format == 4).map(|o| gif_frames(&o.bytes)).collect();
    // Intermediate first clip, then first clip + the 11 new frames of the extension.
    assert!(frames.contains(&22) && frames.contains(&33), "{frames:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn krea2_to_h3_with_video_end_image() {
    let s = TestServer::start(0).await;
    // Krea 2 image, then MiniMax H3 image-to-video with Video End Image: BatchImagesNode joins
    // the start and end images (different sizes) as text-encoder references.
    let r = run_like_swarm(&s, gif_fixture("krea2_i2v_end_image.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    assert_eq!(r.outputs.len(), 3);
    assert!(r.outputs.iter().any(|o| o.format == 9));
}

#[tokio::test(flavor = "multi_thread")]
async fn guidance_tweaks_reach_the_engine_in_graph_order() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    // Captured from SwarmUI: Krea 2 with every Alternate Guidance option, FreeU v2, Seamless Tileable
    // X-Only, CLIP Stop At Layer -2, EasyCache, attention backend, Sol-Attn sparse attention, Torch Compile.
    let r = run_like_swarm(&s, fixture("krea2_guidance_tweaks.json"), |_| {}).await;
    assert_eq!(r.status(), "success");
    assert_eq!(r.outputs.len(), 1);
    let seen = engine.seen.lock().unwrap();
    assert_eq!(
        seen.model_patches,
        [
            "FreeU { version: 2, b1: 1.1, b2: 1.2, s1: 0.9, s2: 0.2 }",
            "SelfAttentionGuidance { scale: 0.6, blur_sigma: 1.5 }",
            "PerturbedAttentionGuidance { scale: 3.0 }",
            "RescaleCfg { multiplier: 0.6 }",
            "RenormCfg { cfg_trunc: 100.0, renorm_cfg: 1.2 }",
            "CfgZeroStar",
            "Tcfg",
            "NormalizedAttentionGuidance { scale: 5.0, alpha: 0.4, tau: 2.0 }",
            "Tiling { axis: X }",
            "EasyCache { reuse_threshold: 0.3, start_percent: 0.0, end_percent: 1.0, verbose: false }",
            // SwarmUI's "pytorch attention" default becomes the engine's first backend.
            "AttentionBackend { backend: \"default\" }",
            "BlockSparseAttention(SparseAttention { method: SolAttn { tau: 1.3 }, start_percent: 0.2, end_percent: 1.0, dense_blocks: \"\", min_tokens: 12288, extra_tokens: 256, sink_conditioning: \"exact_kv_and_rows\", verbose: false })",
            "Compile { backend: \"inductor\" }",
            "AttnTokenWeights",
        ]
    );
    assert_eq!(seen.text_encoder_patches, ["StopAtLayer { layer: -2 }"]);
    assert_eq!(seen.vae_patches, ["Tiling { axis: X }"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn guidance_node_schemas_cover_swarm_inputs() {
    let s = TestServer::start(0).await;
    let info = s.get("object_info").await;
    // Swarm reads this list for its "Model Attention Backend" dropdown; its own default must validate.
    assert_eq!(info["ModelAttentionBackend"]["input"]["required"]["attention"][0], json!(["pytorch attention", "default", "flash"]));
    // V3 DynamicCombo rendering, as in stock ComfyUI.
    let sel = &info["BlockSparseAttention"]["input"]["required"]["selection"];
    assert_eq!(sel[0], "COMFY_DYNAMICCOMBO_V3");
    assert_eq!(sel[1]["options"][0]["key"], "sol-attn");
    assert_eq!(sel[1]["options"][0]["inputs"]["required"]["tau"][1]["default"], 1.3);

    // DynamicCombo sub-inputs are validated against the chosen option's spec.
    let mut wf = fixture("krea2_guidance_tweaks.json");
    let sparse = wf.as_object().unwrap().iter().find(|(_, n)| n["class_type"] == "BlockSparseAttention").unwrap().0.clone();
    wf[&sparse]["inputs"]["selection.tau"] = json!(9.0);
    let body: Value = s.post("prompt", json!({ "prompt": wf })).await.json().await.unwrap();
    assert_eq!(body["node_errors"][&sparse]["errors"][0]["type"], "value_bigger_than_max");
    wf[&sparse]["inputs"]["selection"] = json!("nope");
    let body: Value = s.post("prompt", json!({ "prompt": wf })).await.json().await.unwrap();
    assert_eq!(body["node_errors"][&sparse]["errors"][0]["type"], "value_not_in_list");
}

fn mask_at(m: &Mask, x: f64, y: f64) -> f32 {
    m.data[(y * m.height as f64) as usize * m.width as usize + (x * m.width as f64) as usize]
}

#[tokio::test(flavor = "multi_thread")]
async fn krea2_regional_prompting_masks_and_strengths() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    // Captured from SwarmUI: `a park <region:0,0,0.6,0.6> a red balloon <region:0.4,0.4,0.6,0.6,-0.5> a blue kite`,
    // Global Region Factor 0.3, Debug Regional Prompting on.
    let r = run_like_swarm(&s, fixture("krea2_regions.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    // The image plus a debug mask image for the background and each region.
    assert_eq!(r.outputs.len(), 4);
    let seen = engine.seen.lock().unwrap();
    // background, region 1, region 2, then the global prompt over everything.
    let strengths: Vec<f64> = seen.positive.iter().map(|m| m.mask.as_ref().expect("every entry is masked").strength).collect();
    assert_eq!(strengths.len(), 4);
    assert!((strengths[0] - 0.7).abs() < 1e-9 && (strengths[1] - 0.7).abs() < 1e-9 && (strengths[2] - 0.7).abs() < 1e-9 && (strengths[3] - 0.3).abs() < 1e-9, "{strengths:?}");
    let m: Vec<&Mask> = seen.positive.iter().map(|e| &e.mask.as_ref().unwrap().mask).collect();
    assert_eq!((m[0].width, m[0].height), (256, 256));
    // Region 2 has strength -0.5: its mask is inverted, 1.0 outside its box and 0.5 inside.
    // Top-left is inside region 1 and outside region 2: both cover it fully, so each gets half.
    assert_eq!((mask_at(m[1], 0.1, 0.1), mask_at(m[2], 0.1, 0.1), mask_at(m[0], 0.1, 0.1)), (0.5, 0.5, 0.0));
    // Bottom-right is inside region 2 only (at 0.5) and nothing else: region 2 keeps 0.5, background the rest.
    assert_eq!((mask_at(m[1], 0.9, 0.9), mask_at(m[2], 0.9, 0.9), mask_at(m[0], 0.9, 0.9)), (0.0, 0.5, 0.5));
    // The global prompt covers the whole image.
    assert!(m[3].data.iter().all(|v| *v == 1.0));
    // Regions turn on Differential Diffusion.
    assert!(seen.model_patches.iter().any(|p| p.starts_with("DifferentialDiffusion")), "{:?}", seen.model_patches);
}

#[tokio::test(flavor = "multi_thread")]
async fn krea2_gligen_boxes() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    // Captured from SwarmUI: GLIGEN Model set, `a park <region:0,0,0.5,0.5> a red balloon` at 1024x1024.
    let r = run_like_swarm(&s, fixture("krea2_gligen.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    let seen = engine.seen.lock().unwrap();
    assert_eq!(seen.positive.len(), 1);
    let boxes = &seen.positive[0].gligen;
    assert_eq!(boxes.len(), 1);
    let b = &boxes[0];
    assert_eq!((b.x, b.y, b.width, b.height), (0, 0, 512, 512));
    assert_eq!(b.model.kind, AddonKind::Gligen);
    assert_eq!(b.model.source.name, "gligen_test.safetensors");
    assert_eq!(b.text.entries.len(), 1);
}

/// Every implemented node's `/object_info` entry matches stock ComfyUI's (input names, order,
/// types, combo options, numeric specs, outputs, category). `tests/fixtures/stock_schemas.json`
/// is regenerated by `tools/snapshot_stock_schemas.py`.
#[tokio::test(flavor = "multi_thread")]
async fn stock_schema_parity() {
    fn norm(spec: &Value) -> Value {
        let ty = &spec[0];
        let o = spec.get(1).cloned().unwrap_or(json!({}));
        let mut keep = serde_json::Map::new();
        for k in ["default", "min", "max", "step"] {
            if let Some(v) = o.get(k) {
                // 100 and 100.0 are the same value to ComfyUI and SwarmUI.
                keep.insert(k.into(), v.as_f64().map(|f| json!(f)).unwrap_or_else(|| v.clone()));
            }
        }
        let ty = if ty == "COMBO" { o["options"].clone() } else { ty.clone() };
        if let Some(t) = o.get("template").filter(|t| t.get("input").is_none()) {
            // MatchType: `{template_id, allowed_types}`.
            keep.insert("template".into(), t.clone());
        } else if let Some(t) = o.get("template") {
            // Autogrow, by `prefix` or by `names`
            let input = t["input"]["required"].as_object().unwrap().iter().map(|(k, v)| json!([k, norm(v)])).collect::<Vec<_>>();
            keep.insert("template".into(), json!([t["prefix"], t["names"], t["min"], t["max"], input]));
        }
        if spec[0] == "COMFY_DYNAMICCOMBO_V3" {
            let opts: Vec<Value> = o["options"].as_array().unwrap().iter().map(|x| json!([x["key"], x["inputs"]["required"].as_object().map(|m| m.iter().map(|(k, v)| json!([k, norm(v)])).collect::<Vec<_>>())])).collect();
            keep.insert("options".into(), json!(opts));
        }
        // Model-file entries depend on the folders, not the schema; compare the fixed entries
        // (e.g. VAELoader's "pixel_space") of lists that hold files.
        let ty = match ty.as_array() {
            Some(a) => json!(a.iter().filter(|x| !x.as_str().is_some_and(|s| s.contains('.'))).collect::<Vec<_>>()),
            None => ty,
        };
        json!([ty, keep])
    }
    // Documented, intentional deviations.
    // SwarmKSampler also lists the hyperflow scheduler, so SwarmUI offers HyperFlow H3 Flash's grid.
    // LTXVEmptyLatentAudio's frame rate takes whole numbers as any FLOAT here does, without V3's type for both.
    let allowed = [("VAEDecodeTiled", "temporal_size"), ("LTXVEmptyLatentAudio", "frame_rate"), ("ModelAttentionBackend", "attention"), ("SwarmKSampler", "scheduler")];
    let stock: Value = serde_json::from_str(&std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/stock_schemas.json")).unwrap()).unwrap();
    let ours = TestServer::start(0).await.get("object_info").await;
    let mut problems = Vec::new();
    for (name, s) in stock.as_object().unwrap() {
        let Some(o) = ours.get(name) else { continue };
        for sec in ["required", "optional"] {
            let (si, oi) = (&s["input"][sec], &o["input"][sec]);
            let keys = |v: &Value| v.as_object().map(|m| m.keys().cloned().collect::<Vec<_>>()).unwrap_or_default();
            if keys(si) != keys(oi) {
                problems.push(format!("{name}.{sec}: stock {:?} vs ours {:?}", keys(si), keys(oi)));
                continue;
            }
            for k in keys(si) {
                if allowed.contains(&(name.as_str(), k.as_str())) {
                    continue;
                }
                if si[&k][0] == "INT" && si[&k][1]["max"].as_u64() == Some(u64::MAX) {
                    // The graph rejects values above i64::MAX. Compare every other field as usual.
                    let mut expected = si[&k].clone();
                    expected[1]["max"] = json!(i64::MAX);
                    assert_eq!(norm(&expected), norm(&oi[&k]), "{name}.{k}");
                    continue;
                }
                if norm(&si[&k]) != norm(&oi[&k]) {
                    problems.push(format!("{name}.{k}: stock {} vs ours {}", norm(&si[&k]), norm(&oi[&k])));
                }
            }
        }
        for f in ["output", "output_name", "category", "output_node"] {
            if s[f] != o[f] {
                problems.push(format!("{name}.{f}: stock {} vs ours {}", s[f], o[f]));
            }
        }
    }
    assert!(problems.is_empty(), "schema drift from stock ComfyUI:\n{}", problems.join("\n"));
}

// Inpainting fixtures were captured from SwarmUI with an init image and a Mask Image; the test
// suite substitutes its 300x200 pattern image for both, so the mask is that image's red channel.

#[tokio::test(flavor = "multi_thread")]
async fn qwen21_inpaint_with_blur_grow_and_color_correction() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    // Mask Blur 8, Mask Grow 16, Color Correction Behavior Linear2.
    let r = run_like_swarm(&s, fixture("qwen21_inpaint_blur_grow.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    // Recomposited into the init image.
    assert_eq!(png_dims(&r.outputs[0].bytes), (300, 200));
    let seen = engine.seen.lock().unwrap();
    assert!(seen.sample_masks[0].0.is_some(), "the sampled latent carries the noise mask");
    assert!(seen.model_patches.iter().any(|p| p.starts_with("DifferentialDiffusion")));
}

#[tokio::test(flavor = "multi_thread")]
async fn krea2_inpaint_crops_to_the_mask_and_recomposites() {
    let s = TestServer::start(0).await;
    // Mask Shrink Grow 16: threshold -> bounds -> crop image and mask -> scale to the model's
    // megapixels -> sample -> scale back -> composite with Uniform color correction.
    let r = run_like_swarm(&s, fixture("krea2_inpaint_crop.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    assert_eq!(png_dims(&r.outputs[0].bytes), (300, 200));
}

#[tokio::test(flavor = "multi_thread")]
async fn moss_init_noise_and_masked_reset_to_norm() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    // Init Image Noise 0.3, Init Image Reset To Norm 0.4 with a mask, Mask Behavior Simple Latent.
    let r = run_like_swarm(&s, fixture("moss_inpaint_noise_reset.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    let seen = engine.seen.lock().unwrap();
    assert_eq!(seen.latent_ops, ["BlendMasked"]);
    assert!(!seen.model_patches.iter().any(|p| p.starts_with("DifferentialDiffusion")), "Simple Latent mask behavior");
}

#[tokio::test(flavor = "multi_thread")]
async fn krea2_unsampler_runs_before_sampling() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    // Unsampler Prompt "a dog", Init Image Creativity 0.6 of 6 steps -> unsample stops 2 steps short.
    let r = run_like_swarm(&s, fixture("krea2_unsampler.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    assert_eq!(engine.seen.lock().unwrap().latent_ops, ["Unsample(2..6)"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn krea2_inpainting_encode_runs() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    // Use Inpainting Encode: VAEEncodeForInpaint (grow_mask_by 6) instead of VAEEncode.
    let r = run_like_swarm(&s, fixture("krea2_inpainting_encode.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    let seen = engine.seen.lock().unwrap();
    // SwarmUI follows VAEEncodeForInpaint with SetLatentNoiseMask on the raw mask, which replaces
    // the grown, rounded one (as it does in ComfyUI).
    let mask = seen.sample_masks[0].0.as_ref().expect("noise mask");
    assert_eq!((mask.width, mask.height), (300, 200));
    assert!(mask.data.iter().any(|v| *v != 0.0 && *v != 1.0), "the raw (unrounded) mask");
}

#[tokio::test(flavor = "multi_thread")]
async fn krea2_segment_refines_the_detected_region() {
    let s = TestServer::start(0).await;
    // `<segment:face,0.6,0.5>` with Save Segment Mask, Segment Mask Blur 4 / Grow 8: CLIPSeg mask,
    // threshold, bounds, crop, rescale, inpaint, recomposite. The mock segments the middle third.
    let r = run_like_swarm(&s, fixture("krea2_segment_text.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    // The segment mask image, then the final image.
    assert_eq!(r.outputs.len(), 2);
    for o in &r.outputs {
        assert_eq!(png_dims(&o.bytes), (1024, 1024));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn krea2_refiner_with_model_upscale() {
    let s = TestServer::start(0).await;
    // Refiner Upscale 2 with Refiner Upscale Method = model-4x...: upscale x4 with the model, then
    // scale to the 2x target, re-encode and refine (with Refiner Do Tiling).
    let r = run_like_swarm(&s, fixture("krea2_refine_model_upscale.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    // (Captured at 1024², shrunk to 256² to keep the test fast.)
    assert_eq!(png_dims(&r.outputs.last().unwrap().bytes), (512, 512));
}

#[tokio::test(flavor = "multi_thread")]
async fn krea2_refiner_with_latent_upscale_and_hypertile() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    let r = run_like_swarm(&s, fixture("krea2_refine_latent_upscale.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    let seen = engine.seen.lock().unwrap();
    assert_eq!(seen.latent_ops, ["UpscaleBy"]);
    assert!(seen.model_patches.iter().any(|p| p.starts_with("HyperTile")), "{:?}", seen.model_patches);
    assert_eq!(png_dims(&r.outputs.last().unwrap().bytes), (1536, 1536));
}

#[tokio::test(flavor = "multi_thread")]
async fn qwen21_remove_background_outputs_rgba() {
    let s = TestServer::start(0).await;
    let r = run_like_swarm(&s, fixture("qwen21_remove_background.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    let (lo, hi) = png_alpha_range(&r.outputs[0].bytes).expect("RGBA output");
    assert!(lo < 50 && hi > 200, "alpha {lo}..{hi}");
}

#[tokio::test(flavor = "multi_thread")]
async fn krea2_style_model_with_merge_strength_and_apply_start() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    // Use Style Model + Multiply Strength 0.8, Merge Strength 0.7, Apply Start 0.2: the plain
    // prompt for 0..0.2, then the styled prompt averaged with the plain one.
    let r = run_like_swarm(&s, fixture("krea2_style_model.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    let seen = engine.seen.lock().unwrap();
    let ranges: Vec<(f64, f64)> = seen.positive.iter().map(|m| (m.start_percent, m.end_percent)).collect();
    assert_eq!(ranges, [(0.0, 0.2), (0.2, 1.0)]);
    assert!(seen.positive[0].embedding_ops.is_empty());
    match &seen.positive[1].embedding_ops[..] {
        [EmbeddingOp::Style { model, vision, strength, strength_type }, EmbeddingOp::Average { from, to_strength }] => {
            assert_eq!(model.source.name, "redux_test.safetensors");
            assert_eq!(vision.model.source.name, "sigclip_vision_patch14_384.safetensors");
            assert_eq!((*strength, *strength_type, *to_strength), (0.8, StyleStrength::Multiply, 0.7));
            assert!(from.meta.embedding_ops.is_empty());
        }
        other => panic!("{other:?}"),
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn krea2_reference_only_prepends_the_reference() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    let r = run_like_swarm(&s, fixture("krea2_reference_only.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    let seen = engine.seen.lock().unwrap();
    assert!(seen.model_patches.iter().any(|p| p == "ReferenceOnly { batch: 2 }"), "{:?}", seen.model_patches);
    assert_eq!(seen.latent_ops, ["PrependReference", "FromBatch"]);
    // The reference frame is kept (mask 0), the generation is free (64x64 ones, as SwarmUI's node).
    let mask = seen.sample_masks[0].0.as_ref().expect("noise mask");
    assert_eq!((mask.count, mask.width, mask.height), (2, 64, 64));
    assert!(mask.data[..64 * 64].iter().all(|v| *v == 0.0) && mask.data[64 * 64..].iter().all(|v| *v == 1.0));
    // Only the generated image comes out.
    assert_eq!(r.outputs.len(), 1);
    assert_eq!(png_dims(&r.outputs[0].bytes), (1024, 1024));
}

/// `(controlnet file, union type, strength, start, end, has vae, has inpaint mask)` per hint.
fn hints(m: &CondMeta) -> Vec<(String, Option<String>, f64, f64, f64, bool, bool)> {
    m.controls
        .iter()
        .map(|h| (h.controlnet.source.name.clone(), h.controlnet.control_type.clone(), h.strength, h.start_percent, h.end_percent, h.vae.is_some(), h.inpaint_mask.is_some()))
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn krea2_two_controlnets_chain_with_union_type() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    // ControlNet One (strength 0.8, 0.1..0.9) then ControlNet Two (union, type depth, 0.5).
    let r = run_like_swarm(&s, fixture("krea2_controlnet_two_union.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    let seen = engine.seen.lock().unwrap();
    let want = vec![
        ("controlnet_test.safetensors".to_string(), None, 0.8, 0.1, 0.9, false, false),
        ("fake_union_controlnet.safetensors".to_string(), Some("depth".to_string()), 0.5, 0.0, 1.0, false, false),
    ];
    assert_eq!(hints(&seen.positive[0]), want);
    assert_eq!(hints(&seen.negative[0]), want);
}

#[tokio::test(flavor = "multi_thread")]
async fn krea2_alimama_inpainting_controlnet_gets_the_mask() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    let r = run_like_swarm(&s, fixture("krea2_controlnet_alimama.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    let seen = engine.seen.lock().unwrap();
    assert_eq!(hints(&seen.positive[0]), [("fake_alimama_inpaint.safetensors".to_string(), None, 0.9, 0.0, 1.0, true, true)]);
}

#[tokio::test(flavor = "multi_thread")]
async fn diffsynth_and_lllite_controlnets_patch_the_model() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    let r = run_like_swarm(&s, fixture("qwen21_controlnet_diffpatch.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    {
        let seen = engine.seen.lock().unwrap();
        let p = seen.model_patches.iter().find(|p| p.starts_with("DiffSynthControl")).expect("DiffSynth patch");
        assert!(p.contains("fake_qwen_diffpatch.safetensors") && p.contains("strength: 0.7") && p.contains("mask: None"), "{p}");
    }
    let r = run_like_swarm(&s, fixture("anima_controlnet_lllite.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    let seen = engine.seen.lock().unwrap();
    let p = seen.model_patches.iter().find(|p| p.starts_with("AnimaLLLite")).expect("LLLite patch");
    assert!(p.contains("fake_anima_lllite.safetensors") && p.contains("strength: 0.6") && p.contains("mask: Some") && p.contains("start_percent: 0.2"), "{p}");
}

#[tokio::test(flavor = "multi_thread")]
async fn refrain_patches_the_model_like_the_swarm_extension() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    // the extension waits for the loader, and puts it in place of SwarmUI's
    let info: Value = s.get("object_info").await;
    assert_eq!(info["RefrainSwarmLoader"]["input"]["required"]["passes"][1]["max"], json!(3));
    assert_eq!(info["RefrainPasses"]["input"]["required"]["passes"][1]["max"], json!(3));
    let r = run_like_swarm(&s, fixture("anima_refrain.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    let seen = engine.seen.lock().unwrap();
    assert!(seen.model_patches[0].starts_with("RefrainPasses") && seen.model_patches[1].starts_with("Lora"), "{:?}", seen.model_patches);
    let all = seen.model_patches.join("\n");
    for want in ["RefrainPasses { passes: 3 }", "roles: [\"char\", \"cs\", \"style\"]", "mode: \"mix\"", "two_characters: true", "0.9)", "1.25)", "fidelity: 0.8",
        "RefrainPlacement { first_right: true, divider: 0.4, all_blocks: true }"] {
        assert!(all.contains(want), "{want} missing from {all}");
    }
    assert_eq!(all.matches("ImageBatch(").count(), 3, "{all}");
}

#[tokio::test(flavor = "multi_thread")]
async fn refrain_leaves_out_and_refuses_what_the_node_does() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    // every picture at strength 0: the model alone, which has nothing to place
    let mut w = fixture("anima_refrain.json");
    for n in ["strength", "strength_2", "strength_3"] {
        w["105"]["inputs"][n] = json!(0.0);
    }
    w["106"]["inputs"]["layout"] = json!("Free");
    let r = run_like_swarm(&s, w, |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    assert!(!engine.seen.lock().unwrap().model_patches.iter().any(|p| p.starts_with("RefrainImages") || p.starts_with("RefrainPlacement")));
    // two characters with three character pictures, and a placement with one character
    let mut three = fixture("anima_refrain.json");
    three["105"]["inputs"]["mix_roles"] = json!("char,cs,cs");
    let mut one = fixture("anima_refrain.json");
    one["105"]["inputs"]["two_characters"] = json!(false);
    for (w, why) in [(three, "exactly two character pictures"), (one, "two characters on")] {
        let r = run_like_swarm(&s, w, |_| {}).await;
        assert_eq!(r.status(), "error", "{:#}", r.history);
        assert!(r.history.to_string().contains(why), "{:#}", r.history);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn snapref_patches_the_model_like_the_swarm_extension() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    let r = run_like_swarm(&s, fixture("anima_snapref.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    let seen = engine.seen.lock().unwrap();
    let p = seen.model_patches.iter().find(|p| p.starts_with("SnapRef")).expect("SnapRef patch");
    // the LoRA comes first, as the extension's step runs after the model loader
    assert!(seen.model_patches[0].starts_with("Lora"), "{:?}", seen.model_patches);
    for want in ["snapref_v2a.safetensors", "modes: [\"char\", \"char\"]", "mix: false", "ImageBatch(300x200x3, 1 frame(s)", "ImageBatch(128x96x3, 1 frame(s)", "1.25)", "fidelity: 0.8",
        "strength: 0.0", "ref_in_uncond: false", "stitch: false", "ref_guidance: None"] {
        assert!(p.contains(want), "{want} missing from {p}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn snapref_style_mode_takes_five_references() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    // SwarmUI-SnapRef's Style mode with five prompt images: image_3 to image_5 reuse the fixture's two pictures
    let mut w = fixture("anima_snapref.json");
    let n = &mut w["104"]["inputs"];
    n["mode"] = json!("style");
    for (i, src) in [(3, "102"), (4, "103"), (5, "102")] {
        n[format!("image_{i}")] = json!([src, 0]);
        n[format!("weight_{i}")] = json!(0.5 + i as f64 / 10.0);
    }
    let r = run_like_swarm(&s, w, |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    let seen = engine.seen.lock().unwrap();
    let p = seen.model_patches.iter().find(|p| p.starts_with("SnapRef")).expect("SnapRef patch");
    for want in ["modes: [\"style\", \"style\", \"style\", \"style\", \"style\"]", "0.8)", "0.9)", "1.0)"] {
        assert!(p.contains(want), "{want} missing from {p}");
    }
    assert_eq!(p.matches("ImageBatch(").count(), 5, "{p}");
}

/// MOSS Image with a SnapRef Moss (Advanced) node as the SwarmUI-SnapRef extension emits it: `inputs` on top of one
/// picture with its Load Image mask.
fn snapref_moss(inputs: serde_json::Value) -> serde_json::Value {
    let mut w = fixture("moss_t2i.json");
    w["103"] = with_test_media(json!({ "class_type": "SwarmLoadImageB64", "inputs": { "image_base64": "$IMAGE_B64" } }).to_string());
    let mut n = json!({ "model": ["102", 0], "vae": ["101", 0], "adapter": "loras/snapref_moss_v1_pre1.safetensors", "image_1": ["103", 0],
        "mask_1": ["103", 1], "weight_1": 1.0, "strength": 1.0, "fidelity": 1.0, "background": "auto" });
    n.as_object_mut().unwrap().extend(inputs.as_object().unwrap().clone());
    w["104"] = json!({ "class_type": "SnapRefMossAdvanced", "inputs": n });
    w["10"]["inputs"]["model"] = json!(["104", 0]);
    w
}

#[tokio::test(flavor = "multi_thread")]
async fn snapref_moss_patches_the_model_like_the_swarm_extension() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    let w = snapref_moss(json!({ "image_2": ["103", 0], "weight_2": 0.5, "image_3": ["103", 0], "weight_3": 0.0, "strength": 1.25, "fidelity": 0.75 }));
    let r = run_like_swarm(&s, w, |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    {
        let seen = engine.seen.lock().unwrap();
        let p = seen.model_patches.iter().find(|p| p.starts_with("SnapRefMoss")).expect("SnapRef Moss patch");
        // the third picture has weight 0 and is dropped; only the first has its mask connected
        for want in ["snapref_moss_v1_pre1.safetensors", "Some(Mask(300x200, 1 frame(s))), 1.0)", "None, 0.5)", "strength: 1.25", "fidelity: 0.75",
            "background: \"auto\"", "name: \"isnetis.onnx\""] {
            assert!(p.contains(want), "{want} missing from {p}");
        }
        assert_eq!(p.matches("ImageBatch(300x200").count(), 2, "{p}");
    }
    // strength 0: the model as it came
    let r = run_like_swarm(&s, snapref_moss(json!({ "strength": 0.0 })), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    let seen = engine.seen.lock().unwrap();
    assert!(!seen.model_patches.iter().any(|p| p.starts_with("SnapRefMoss")), "{:?}", seen.model_patches);
}

#[tokio::test(flavor = "multi_thread")]
async fn snapref_moss_takes_v4_modes_as_the_swarm_extension_sends_them() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    // SwarmUI-SnapRef looks for the node's `mode` input, in `optional` as the node appends it, before it sends v4 weights
    let info = s.get("object_info").await;
    for name in ["mode", "style_share", "mix_roles", "multi_character", "character_strength", "style_strength"] {
        assert!(info["SnapRefMossAdvanced"]["input"]["optional"][name].is_array(), "{name} missing from {info}");
    }
    assert_eq!(info["SnapRefMossAdvanced"]["input"]["optional"]["mode"][0], json!(["Auto", "Character", "Style", "Character & Style", "Mix"]));
    // Mix with two characters and two style pictures, as AddMoss writes it (Two Characters on, Mix Character Images 2)
    let r = run_like_swarm(&s, snapref_moss(json!({ "mode": "Mix", "style_share": -1.0, "character_strength": 1.0, "style_strength": 0.6,
        "mix_roles": "char,char,style,style", "multi_character": true })), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    let seen = engine.seen.lock().unwrap();
    let p = seen.model_patches.iter().find(|p| p.starts_with("SnapRefMoss")).expect("SnapRef Moss patch");
    for want in ["mode: Some(\"Mix\")", "style_share: Some(-1.0)", "mix_roles: Some(\"char,char,style,style\")", "multi_character: true",
        "character_strength: Some(1.0)", "style_strength: Some(0.6)"] {
        assert!(p.contains(want), "{want} missing from {p}");
    }
    // an unknown mode, and strengths out of range, are refused as the node's are: the combos and ranges at validation
    for (inputs, want) in [
        (json!({ "mode": "duo" }), "'duo' not in"),
        (json!({ "character_strength": 3.0 }), "character_strength"),
        (json!({ "style_share": 2.0 }), "style_share"),
    ] {
        let body: Value = s.post("prompt", json!({ "prompt": snapref_moss(inputs), "client_id": "test" })).await.json().await.unwrap();
        assert!(format!("{body:#}").contains(want), "{want} accepted: {body:#}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn skip_layer_guidance_follows_snapref_moss() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    // SnapRef Moss's evaluated setting: block 22 left out of the negative, every step
    let slg = |single: &str| {
        let mut w = snapref_moss(json!({}));
        w["105"] = json!({ "class_type": "SkipLayerGuidanceDiTSimple", "inputs": { "model": ["104", 0], "double_layers": "", "single_layers": single,
            "start_percent": 0.0, "end_percent": 1.0 } });
        w["10"]["inputs"]["model"] = json!(["105", 0]);
        w
    };
    let r = run_like_swarm(&s, slg("22"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    {
        let seen = engine.seen.lock().unwrap();
        let p = seen.model_patches.iter().find(|p| p.starts_with("SkipLayerGuidance")).expect("skip-layer patch");
        assert_eq!(p, "SkipLayerGuidance { double_layers: [], single_layers: [22], start_percent: 0.0, end_percent: 1.0 }");
        // after SnapRef Moss, as the extension chains them
        let at = |name: &str| seen.model_patches.iter().position(|p| p.starts_with(name)).unwrap();
        assert!(at("SnapRefMoss") < at("SkipLayerGuidance"), "{:?}", seen.model_patches);
    }
    // no layer: the model as it came
    let r = run_like_swarm(&s, slg(" , "), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    let seen = engine.seen.lock().unwrap();
    assert!(!seen.model_patches.iter().any(|p| p.starts_with("SkipLayerGuidance")), "{:?}", seen.model_patches);
}

/// The fixture with its SnapRef node replaced by SnapRef (Mix): `inputs` on top of the node's defaults.
fn snapref_mix(inputs: serde_json::Value) -> serde_json::Value {
    let mut w = fixture("anima_snapref.json");
    let mut n = json!({ "model": ["2000", 0], "clip": ["2000", 1], "vae": ["101", 0], "adapter": "snapref_v2a.safetensors",
        "character_mode": "Character", "character_strength": 1.0, "style_strength": 1.0, "fidelity": 1.0 });
    n.as_object_mut().unwrap().extend(inputs.as_object().unwrap().clone());
    w["104"] = json!({ "class_type": "SnapRefMixSockets", "inputs": n });
    w
}

#[tokio::test(flavor = "multi_thread")]
async fn snapref_mix_gives_each_picture_its_mode() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    let w = snapref_mix(json!({ "character_mode": "Character & Style", "character_strength": 1.25, "style_strength": 0.5, "fidelity": 0.8,
        "character": ["102", 0], "style": ["103", 0], "style_2": ["102", 0] }));
    let r = run_like_swarm(&s, w, |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    let seen = engine.seen.lock().unwrap();
    let p = seen.model_patches.iter().find(|p| p.starts_with("SnapRef")).expect("SnapRef patch");
    for want in ["snapref_v2a.safetensors", "modes: [\"cs\", \"style\", \"style\"]", "mix: true", "ImageBatch(300x200x3, 1 frame(s)",
        "ImageBatch(128x96x3, 1 frame(s)", "1.25)", "0.5)", "fidelity: 0.8", "strength: 0.0", "ref_megapixels: 1.0", "stitch: false"] {
        assert!(p.contains(want), "{want} missing from {p}");
    }
    assert_eq!(p.matches("ImageBatch(").count(), 3, "{p}");
}

#[tokio::test(flavor = "multi_thread")]
async fn snapref_mix_leaves_out_a_side_of_strength_zero() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    // style only: the character side is off, so the model reads one style picture
    let w = snapref_mix(json!({ "character_strength": 0.0, "character": ["102", 0], "style": ["103", 0] }));
    let r = run_like_swarm(&s, w, |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    {
        let seen = engine.seen.lock().unwrap();
        let p = seen.model_patches.iter().find(|p| p.starts_with("SnapRef")).expect("SnapRef patch");
        assert!(p.contains("modes: [\"style\"]") && p.matches("ImageBatch(").count() == 1, "{p}");
    }
    // nothing connected: the model as it came
    let r = run_like_swarm(&s, snapref_mix(json!({})), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    let seen = engine.seen.lock().unwrap();
    assert!(!seen.model_patches.iter().any(|p| p.starts_with("SnapRef")), "{:?}", seen.model_patches);
}

#[tokio::test(flavor = "multi_thread")]
async fn snapref_two_characters_reads_them_in_the_duo_modes() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    // SnapRef (Advanced) in char and cs: char_duo and duo, as the node's duo_mode
    for (mode, want) in [("char", "char_duo"), ("cs", "duo")] {
        let mut w = fixture("anima_snapref.json");
        w["104"]["inputs"]["mode"] = json!(mode);
        w["104"]["inputs"]["two_characters"] = json!(true);
        let r = run_like_swarm(&s, w, |_| {}).await;
        assert_eq!(r.status(), "success", "{:#}", r.history);
        let seen = engine.seen.lock().unwrap();
        let p = seen.model_patches.iter().rev().find(|p| p.starts_with("SnapRef")).expect("SnapRef patch");
        assert!(p.contains(&format!("modes: [\"{want}\", \"{want}\"]")), "{p}");
    }
    // Mix: the character pictures in their two-character mode, the style picture as it is
    let w = snapref_mix(json!({ "character": ["102", 0], "character_2": ["103", 0], "style": ["102", 0], "two_characters": true }));
    let r = run_like_swarm(&s, w, |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    let seen = engine.seen.lock().unwrap();
    let p = seen.model_patches.iter().rev().find(|p| p.starts_with("SnapRef")).expect("SnapRef patch");
    assert!(p.contains("modes: [\"char_duo\", \"char_duo\", \"style\"]") && p.contains("mix: true"), "{p}");
}

#[tokio::test(flavor = "multi_thread")]
async fn snapref_two_characters_refuses_like_the_node() {
    let s = TestServer::start(0).await;
    // a third picture
    let mut w = fixture("anima_snapref.json");
    w["104"]["inputs"]["two_characters"] = json!(true);
    w["104"]["inputs"]["image_3"] = json!(["102", 0]);
    let r = run_like_swarm(&s, w, |_| {}).await;
    assert_eq!(r.status(), "error");
    assert!(r.history.to_string().contains("one picture per character, 2 at most (3 given)"), "{:#}", r.history);
    // stitched
    let mut w = fixture("anima_snapref.json");
    w["104"]["inputs"]["two_characters"] = json!(true);
    w["104"]["inputs"]["multi_layout"] = json!("stitch");
    let r = run_like_swarm(&s, w, |_| {}).await;
    assert_eq!(r.status(), "error");
    assert!(r.history.to_string().contains("set multi_layout to separate"), "{:#}", r.history);
    // Mix with two pictures of each character
    let w = snapref_mix(json!({ "character": ["102", 0], "character_2": ["103", 0], "two_characters": true }));
    let mut w2 = w.clone();
    w2["104"]["inputs"]["character"] = json!(["105", 0]);
    w2["105"] = json!({ "class_type": "ImageBatch", "inputs": { "image1": ["102", 0], "image2": ["102", 0] } });
    let r = run_like_swarm(&s, w2, |_| {}).await;
    assert_eq!(r.status(), "error");
    assert!(r.history.to_string().contains("(3 given)"), "{:#}", r.history);
}

#[tokio::test(flavor = "multi_thread")]
async fn snapref_refuses_when_every_weight_is_zero() {
    let s = TestServer::start(0).await;
    let mut w = fixture("anima_snapref.json");
    w["104"]["inputs"]["weight_1"] = json!(0.0);
    w["104"]["inputs"]["weight_2"] = json!(0.0);
    let r = run_like_swarm(&s, w, |_| {}).await;
    assert_eq!(r.status(), "error");
    assert!(r.history.to_string().contains("every reference has weight 0"), "{:#}", r.history);
}

#[tokio::test(flavor = "multi_thread")]
async fn resize_image_mask_node_modes() {
    let s = TestServer::start(0).await;
    // SwarmUI emits `scale to multiple` (8) after a ControlNet preprocessor; check a few modes on
    // a 1000x600 mask (MaskToImage so the result can be saved).
    for (mode, extra, want) in [
        ("scale to multiple", json!({ "resize_type.multiple": 64 }), (960, 576)),
        ("scale longer dimension", json!({ "resize_type.longer_size": 500 }), (500, 300)),
        ("scale width", json!({ "resize_type.width": 250 }), (250, 150)),
        ("scale total pixels", json!({ "resize_type.megapixels": 0.25 }), (661, 397)),
    ] {
        let mut inputs = json!({ "input": ["1", 0], "resize_type": mode, "scale_method": "lanczos" });
        inputs.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        let wf = json!({
            "1": { "class_type": "SolidMask", "inputs": { "value": 1.0, "width": 1000, "height": 600 } },
            "2": { "class_type": "ResizeImageMaskNode", "inputs": inputs },
            "3": { "class_type": "MaskToImage", "inputs": { "mask": ["2", 0] } },
            "4": { "class_type": "SwarmSaveImageWS", "inputs": { "images": ["3", 0] } }
        });
        let r = run_like_swarm(&s, wf, |_| {}).await;
        assert_eq!(r.status(), "success", "{mode}: {:#}", r.history);
        assert_eq!(png_dims(&r.outputs[0].bytes), want, "{mode}");
    }
}

/// SwarmUI's `emitAsCustomAdvanced` (IP2P CFG 2), grafted onto the Krea 2 graph in place of
/// `SwarmKSampler` "10": RandomNoise + KSamplerSelect + a scheduler + SplitSigmas for the start
/// and end steps + DualCFGGuider -> SamplerCustomAdvanced.
fn custom_sampler_workflow(scheduler: Value, start: Option<u32>, end: Option<u32>) -> Value {
    let mut wf = fixture("krea2_t2i.json");
    let k = wf["10"]["inputs"].clone();
    wf["900"] = json!({ "class_type": "RandomNoise", "inputs": { "noise_seed": 7 } });
    wf["901"] = json!({ "class_type": "KSamplerSelect", "inputs": { "sampler_name": "dpmpp_2m" } });
    wf["902"] = scheduler;
    let mut sigmas = json!(["902", 0]);
    if let Some(s) = start {
        wf["903"] = json!({ "class_type": "SplitSigmas", "inputs": { "sigmas": sigmas, "step": s } });
        sigmas = json!(["903", 1]);
    }
    if let Some(e) = end {
        wf["904"] = json!({ "class_type": "SplitSigmas", "inputs": { "sigmas": sigmas, "step": e } });
        sigmas = json!(["904", 0]);
    }
    wf["905"] = json!({ "class_type": "DualCFGGuider", "inputs": {
        "model": k["model"], "cond1": k["positive"], "cond2": k["negative"], "negative": k["negative"],
        "cfg_conds": 4.0, "cfg_cond2_negative": 1.5, "style": "regular" } });
    wf["10"] = json!({ "class_type": "SamplerCustomAdvanced", "inputs": {
        "noise": ["900", 0], "guider": ["905", 0], "sampler": ["901", 0], "sigmas": sigmas, "latent_image": k["latent_image"] } });
    wf
}

#[tokio::test(flavor = "multi_thread")]
async fn custom_sampler_graph_reaches_the_engine() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    let basic = json!({ "class_type": "BasicScheduler", "inputs": { "model": ["4", 0], "scheduler": "simple", "steps": 4, "denoise": 1.0 } });
    let r = run_like_swarm(&s, custom_sampler_workflow(basic, Some(1), Some(3)), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    // The mock's 4-step schedule is [1, .75, .5, .25, 0]. SplitSigmas(1) keeps [.75, .5, .25, 0];
    // SwarmUI then splits *that* at the absolute end step 3, which keeps all 4 (as in ComfyUI).
    assert_eq!(engine.seen.lock().unwrap().custom_samples.pop().unwrap(), ("dpmpp_2m".into(), 7, vec![0.75, 0.5, 0.25, 0.0], 4.0, 1.5, false));

    // Partial denoise keeps the tail of a longer schedule (ComfyUI: int(4 / 0.5) = 8 steps).
    let basic = json!({ "class_type": "BasicScheduler", "inputs": { "model": ["4", 0], "scheduler": "simple", "steps": 4, "denoise": 0.5 } });
    let r = run_like_swarm(&s, custom_sampler_workflow(basic, None, None), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    assert_eq!(engine.seen.lock().unwrap().custom_samples.pop().unwrap().2, [0.5, 0.375, 0.25, 0.125, 0.0]);

    let karras = json!({ "class_type": "KarrasScheduler", "inputs": { "steps": 4, "sigma_max": 14.614642, "sigma_min": 0.0291675, "rho": 7.0 } });
    let r = run_like_swarm(&s, custom_sampler_workflow(karras, None, None), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    let k = engine.seen.lock().unwrap().custom_samples.pop().unwrap().2;
    assert_eq!(k.len(), 5);
    assert!((k[1] - 3.1686).abs() < 1e-3 && k[4] == 0.0, "{k:?}");

    let turbo = json!({ "class_type": "SDTurboScheduler", "inputs": { "model": ["4", 0], "steps": 2, "denoise": 1.0 } });
    let r = run_like_swarm(&s, custom_sampler_workflow(turbo, None, None), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    assert_eq!(engine.seen.lock().unwrap().custom_samples.pop().unwrap().2.len(), 3);
    assert_eq!(png_dims(&r.outputs[0].bytes), (1024, 1024));
}

#[tokio::test(flavor = "multi_thread")]
async fn save_audio_advanced_accepts_swarms_nested_format() {
    // SwarmUI's audio save without its custom nodes: `format` arrives as a nested dict.
    let s = TestServer::start(0).await;
    let r = run_like_swarm(&s, fixture("save_audio_advanced.json"), |_| {}).await;
    let has_ffmpeg = std::process::Command::new("ffmpeg").arg("-version").output().is_ok_and(|o| o.status.success());
    if !has_ffmpeg {
        eprintln!("ffmpeg not found; only checked that the nested format validates");
        assert!(r.history.to_string().contains("ffmpeg"), "{:#}", r.history);
        return;
    }
    assert_eq!(r.status(), "success", "{:#}", r.history);
    let h = r.history.to_string();
    assert!(h.contains("SwarmUI_1A2B__00001_.flac") && h.contains(r#""type":"output""#), "{h}");
}

#[tokio::test(flavor = "multi_thread")]
async fn kandinsky_style_video_latent_frame_swap() {
    // SwarmUI's Kandinsky 5 image-to-video tail: ReplaceVideoLatentFrames(index 0) then
    // NormalizeVideoLatentStart(4, 5), grafted onto the H3 video latent (7 latent frames).
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    let mut wf = gif_fixture("h3_boomerang_trim.json");
    wf["900"] = json!({ "class_type": "ReplaceVideoLatentFrames", "inputs": { "destination": ["104", 0], "source": ["104", 0], "index": 0 } });
    wf["901"] = json!({ "class_type": "NormalizeVideoLatentStart", "inputs": { "latent": ["900", 0], "start_frame_count": 4, "reference_frame_count": 5 } });
    // A source that doesn't fit at index -3 is skipped (ComfyUI warns and passes the destination on).
    wf["902"] = json!({ "class_type": "ReplaceVideoLatentFrames", "inputs": { "destination": ["901", 0], "source": ["104", 0], "index": -3 } });
    wf["8"]["inputs"]["samples"] = json!(["902", 0]);
    let r = run_like_swarm(&s, wf, |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    assert_eq!(engine.seen.lock().unwrap().latent_ops, ["ReplaceFrames", "NormalizeStart"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn image_only_checkpoint_loader_outputs_model_vision_and_vae() {
    let s = TestServer::start(0).await;
    let mut wf = fixture("krea2_t2i.json");
    wf["950"] = json!({ "class_type": "ImageOnlyCheckpointLoader", "inputs": { "ckpt_name": "svd_test.safetensors" } });
    wf["8"]["inputs"]["vae"] = json!(["950", 2]);
    let r = run_like_swarm(&s, wf, |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
}

#[tokio::test(flavor = "multi_thread")]
async fn other_architecture_nodes_go_through_custom_node() {
    // An engine that claims WanImageToVideo gets it routed through `custom_node` with the stock
    // schema (widget defaults filled in); the mock returns typed placeholders.
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    let info = s.get("object_info").await;
    assert_eq!(info["WanImageToVideo"]["input"]["required"]["length"], json!(["INT", { "default": 81, "min": 1, "max": 16384, "step": 4 }]));
    let mut wf = fixture("krea2_t2i.json");
    wf["900"] = json!({ "class_type": "WanImageToVideo", "inputs": { "positive": ["6", 0], "negative": ["7", 0], "vae": ["101", 0], "width": 256, "height": 256, "length": 9, "batch_size": 1 } });
    wf["10"]["inputs"]["positive"] = json!(["900", 0]);
    wf["10"]["inputs"]["negative"] = json!(["900", 1]);
    wf["10"]["inputs"]["latent_image"] = json!(["900", 2]);
    let r = run_like_swarm(&s, wf, |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    assert_eq!(engine.seen.lock().unwrap().custom_nodes, [("WanImageToVideo".to_string(), vec![])]);
    // A 9-frame 256x256 video latent decodes to 9 frames.
    assert_eq!(r.outputs.len(), 9);
    assert_eq!(png_dims(&r.outputs[0].bytes), (256, 256));
}

#[tokio::test(flavor = "multi_thread")]
async fn third_party_nodes_get_model_files_resolved() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    let info = s.get("object_info").await;
    // File lists come from this server's model roots.
    assert!(info["UnetLoaderGGUF"]["input"]["required"]["unet_name"][0].as_array().unwrap().contains(&json!("krea2/krea2_fp8_scaled.safetensors")));
    // SwarmUI's GGUF loader + IP-Adapter (unified loader, advanced apply) chain on the Krea 2 graph.
    let mut wf = fixture("krea2_t2i.json");
    wf["4"] = json!({ "class_type": "UnetLoaderGGUF", "inputs": { "unet_name": "krea2/krea2_fp8_scaled.safetensors" } });
    wf["900"] = json!({ "class_type": "SwarmLoadImageB64", "inputs": { "image_base64": "$IMAGE_B64" } });
    wf["901"] = json!({ "class_type": "IPAdapterUnifiedLoader", "inputs": { "model": ["4", 0], "preset": "PLUS (high strength)" } });
    wf["902"] = json!({ "class_type": "IPAdapterAdvanced", "inputs": { "model": ["901", 0], "ipadapter": ["901", 1], "image": ["900", 0], "weight": 0.8,
        "start_at": 0.0, "end_at": 1.0, "weight_type": "linear", "combine_embeds": "concat", "embeds_scaling": "V only" } });
    wf["102"]["inputs"]["model"] = json!(["902", 0]);
    let r = run_like_swarm(&s, with_test_media(wf.to_string()), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    let seen = engine.seen.lock().unwrap();
    let classes: Vec<&str> = seen.custom_nodes.iter().map(|(c, _)| c.as_str()).collect();
    assert_eq!(classes, ["UnetLoaderGGUF", "IPAdapterUnifiedLoader", "IPAdapterAdvanced"]);
    assert_eq!(seen.custom_nodes[0].1, [("unet_name".to_string(), "DiffusionModels/krea2/krea2_fp8_scaled.safetensors".to_string())]);
}

#[tokio::test(flavor = "multi_thread")]
async fn backlog_nodes_fail_validation_with_a_todo_message() {
    let s = TestServer::start_native(false).await;
    // A workflow using two backlog nodes (stock ComfyUI classes nothing here implements yet).
    let mut wf = fixture("krea2_t2i.json");
    wf["900"] = json!({ "class_type": "WanImageToVideo", "inputs": {} });
    wf["901"] = json!({ "class_type": "EmptyMochiLatentVideo", "inputs": {} });
    let resp = s.post("prompt", json!({ "prompt": wf, "client_id": "x" })).await;
    assert_eq!(resp.status(), 400);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["error"]["type"], "missing_node_type");
    let msg = body["error"]["message"].as_str().unwrap();
    assert!(msg.starts_with("This backend doesn't implement 2 node type(s)"), "{msg}");
    for node in ["EmptyMochiLatentVideo", "WanImageToVideo"] {
        assert!(msg.contains(&format!("- {node} (Other model architectures)")), "{node} missing from: {msg}");
    }

    // Unknown nodes outside the backlog keep ComfyUI's wording.
    let mut wf = fixture("krea2_t2i.json");
    wf["8"]["class_type"] = json!("SomeCustomNode");
    let body: Value = s.post("prompt", json!({ "prompt": wf })).await.json().await.unwrap();
    assert_eq!(body["error"]["message"], "Node 'SomeCustomNode' not found. The custom node may not be installed.");
}

#[tokio::test(flavor = "multi_thread")]
async fn backlog_nodes_are_only_advertised_on_request() {
    let plain = TestServer::start_native(false).await.get("object_info").await;
    assert!(plain.get("WanImageToVideo").is_none());
    assert!(plain.get("EmptyMochiLatentVideo").is_none());

    let s = TestServer::start_native(true).await;
    let info = s.get("object_info").await;
    // Stock ComfyUI schemas.
    assert_eq!(info["WanImageToVideo"]["input"]["required"]["width"][0], "INT");
    assert_eq!(info["EmptyMochiLatentVideo"]["input"]["required"]["length"][0], "INT");
    // Hand-written third-party schemas too.
    assert_eq!(info["IPAdapterUnifiedLoader"]["input"]["required"]["preset"][0][1], "STANDARD (medium strength)");
    // Implemented nodes keep this server's schema (model lists from our model roots).
    assert_eq!(info["UNETLoader"], plain["UNETLoader"]);
    let plain_count = plain.as_object().unwrap().len();
    assert!(info.as_object().unwrap().len() > plain_count + 40);
    // Still never executable.
    let mut wf = fixture("krea2_t2i.json");
    wf["900"] = json!({ "class_type": "LatentUpscaleBy", "inputs": {} });
    wf["900"] = json!({ "class_type": "WanImageToVideo", "inputs": {} });
    let resp = s.post("prompt", json!({ "prompt": wf })).await;
    assert_eq!(resp.status(), 400);
}

#[tokio::test(flavor = "multi_thread")]
async fn backlog_does_not_shadow_implemented_nodes() {
    let s = TestServer::start_native(false).await;
    let info = s.get("object_info").await;
    let todo = comfy_server::todo::TodoCatalog::get();
    let overlap: Vec<&String> = todo.nodes.keys().filter(|k| info.get(k.as_str()).is_some()).collect();
    assert!(overlap.is_empty(), "implemented nodes still listed in todo_nodes.json (remove them from tools/todo_catalog.py): {overlap:?}");
    for (k, n) in &todo.nodes {
        assert!(todo.areas.contains_key(&n.area), "{k} has unknown area {}", n.area);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn incomplete_tile_lists_report_the_missing_windows() {
    let s = TestServer::start(0).await;
    let wf = json!({
        "1": {"class_type": "EmptyImage", "inputs": {"width": 64, "height": 64, "batch_size": 1, "color": 255}},
        "2": {"class_type": "ImageMergeTileList", "inputs": {"image_list": ["1", 0], "final_width": 128, "final_height": 64, "overlap": 0}},
        "9": {"class_type": "SwarmSaveImageWS", "inputs": {"images": ["2", 0]}}
    });
    let r = run_like_swarm(&s, wf, |_| {}).await;
    assert_eq!(r.status(), "error");
    let msgs = r.history_entry()["status"]["messages"].as_array().unwrap();
    let err = msgs.iter().find(|m| m[0] == "execution_error").unwrap();
    assert_eq!(err[1]["node_id"], "2");
    assert!(err[1]["exception_message"].as_str().unwrap().contains("expected 2 tiles, received 1"));
}

#[tokio::test(flavor = "multi_thread")]
async fn frame_budget_errors_reach_history_and_leave_the_worker_usable() {
    let s = TestServer::configured(Arc::new(MockEngine::new(0)), |cfg| cfg.max_frame_batch_mib = 1).await;
    let graph = |node: Value| json!({
        "1": {"class_type": "EmptyImage", "inputs": {"width": 128, "height": 128, "batch_size": 1, "color": 255}},
        "2": node,
        "9": {"class_type": "SwarmSaveImageWS", "inputs": {"images": ["2", 0]}}
    });
    for node in [
        json!({"class_type": "SwarmVideoResampleFPS", "inputs": {"images": ["1", 0], "fps_in": 1., "fps_out": 6., "method": "linear"}}),
        json!({"class_type": "RepeatImageBatch", "inputs": {"image": ["1", 0], "amount": 6}}),
        json!({"class_type": "ImageScaleBy", "inputs": {"image": ["1", 0], "upscale_method": "area", "scale_by": 3.}}),
        json!({"class_type": "ImageScale", "inputs": {"image": ["1", 0], "upscale_method": "area", "width": 512, "height": 512, "crop": "disabled"}}),
    ] {
        let response = run_like_swarm(&s, graph(node), |_| {}).await;
        assert_eq!(response.status(), "error");
        let messages = response.history_entry()["status"]["messages"].as_array().unwrap();
        let error = messages.iter().find(|m| m[0] == "execution_error").unwrap();
        assert_eq!(error[1]["node_id"], "2");
        assert!(error[1]["exception_message"].as_str().unwrap().contains("--max-frame-batch-mib 1"), "{error}");
    }
    let ok = graph(json!({"class_type": "SwarmVideoBoomerang", "inputs": {"images": ["1", 0]}}));
    assert_eq!(run_like_swarm(&s, ok, |_| {}).await.status(), "success");
}

#[tokio::test(flavor = "multi_thread")]
async fn execution_error_reaches_history() {
    let s = TestServer::start(0).await;
    let wf = json!({
        "1": { "class_type": "SwarmLoadImageB64", "inputs": { "image_base64": "%%%not base64%%%" } },
        "9": { "class_type": "SwarmSaveImageWS", "inputs": { "images": ["1", 0] } }
    });
    let r = run_like_swarm(&s, wf, |_| {}).await;
    assert_eq!(r.status(), "error");
    // SwarmUI scans status.messages for execution_error and shows exception_message.
    let msgs = r.history_entry()["status"]["messages"].as_array().unwrap();
    let err = msgs.iter().find(|m| m[0] == "execution_error").expect("execution_error recorded");
    assert_eq!(err[1]["node_id"], "1");
    assert!(err[1]["exception_message"].as_str().unwrap().contains("base64"));
}

#[tokio::test(flavor = "multi_thread")]
async fn idle_timeout_releases_vram_without_unloading_models() {
    let engine = RecordingEngine::new();
    let s = TestServer::configured(engine.clone(), |cfg| cfg.idle_release_secs = Some(1)).await;
    let r = run_like_swarm(&s, fixture("krea2_t2i.json"), |_| {}).await;
    assert_eq!(r.status(), "success");
    tokio::time::timeout(Duration::from_secs(5), async {
        while engine.seen.lock().unwrap().frees.is_empty() {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    }).await.unwrap();
    assert_eq!(engine.seen.lock().unwrap().frees, [(false, true)]);
}

#[tokio::test(flavor = "multi_thread")]
async fn targeted_interrupt_closes_waiting_socket_and_publishes_history() {
    let s = TestServer::start(20).await;
    let mut wf = fixture("krea2_t2i.json");
    wf["10"]["inputs"]["steps"] = json!(500);
    let active: Value = s.post("prompt", json!({"prompt":wf})).await.json().await.unwrap();
    let cid = uuid::Uuid::new_v4().to_string();
    let (mut ws, _) = tokio_tungstenite::connect_async(format!("ws://{}/ws?clientId={cid}", s.addr)).await.unwrap();
    let queued: Value = s.post("prompt", json!({"prompt":wf, "client_id":cid})).await.json().await.unwrap();
    let id = queued["prompt_id"].as_str().unwrap();
    assert!(s.post("interrupt", json!({"prompt_id":id})).await.status().is_success());
    let mut events = vec![];
    tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            if let Message::Text(text) = ws.next().await.unwrap().unwrap() {
                let frame: Value = serde_json::from_str(&text).unwrap();
                if frame["data"]["prompt_id"] != id { continue; }
                events.push(frame["type"].as_str().unwrap().to_owned());
                if frame["type"] == "executing" && frame["data"]["node"].is_null() { break; }
            }
        }
    }).await.unwrap();
    assert_eq!(events, ["execution_start", "execution_interrupted", "executing"]);
    let history = s.get(&format!("history/{id}")).await;
    assert_eq!(history[id]["status"]["messages"][0][0], "execution_interrupted");
    assert_eq!(s.get("prompt").await["exec_info"]["queue_remaining"], 1);
    s.post("interrupt", json!({"prompt_id":active["prompt_id"]})).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn interrupt_stops_sampling() {
    let s = TestServer::start(20).await;
    let mut wf = fixture("krea2_t2i.json");
    wf["10"]["inputs"]["steps"] = json!(500);
    let http = s.http.clone();
    let interrupt_url = s.url("interrupt");
    let mut sent = false;
    let r = run_like_swarm(&s, wf, |pid| {
        if !sent {
            sent = true;
            let (http, url, pid) = (http.clone(), interrupt_url.clone(), pid.to_string());
            tokio::spawn(async move { http.post(url).body(json!({ "prompt_id": pid }).to_string()).send().await.unwrap() });
        }
    })
    .await;
    assert!(r.message_types.contains(&"execution_interrupted".to_string()), "{:?}", r.message_types);
    assert!(r.outputs.is_empty());
    assert_eq!(r.status(), "error");
}

#[tokio::test(flavor = "multi_thread")]
async fn upload_load_save_view_roundtrip() {
    let s = TestServer::start(0).await;
    let img = ImageBatch::from_u8(1, 40, 60, 3, vec![200; 40 * 60 * 3]);
    let part = reqwest::multipart::Part::bytes(encode::png8(&img, 0).unwrap()).file_name("init_image_sui_backend_0_1.png");
    let form = reqwest::multipart::Form::new().part("image", part).text("overwrite", "true");
    let up: Value = s.http.post(s.url("upload/image")).multipart(form).send().await.unwrap().json().await.unwrap();
    assert_eq!(up["name"], "init_image_sui_backend_0_1.png");
    assert_eq!(up["type"], "input");

    let wf = json!({
        "1": { "class_type": "LoadImage", "inputs": { "image": "init_image_sui_backend_0_1.png" } },
        "2": { "class_type": "SaveImage", "inputs": { "images": ["1", 0], "filename_prefix": "tests/SwarmUI_0001_" } }
    });
    let r = run_like_swarm(&s, wf, |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    // SwarmUI's fallback path: read history outputs, then GET /view for each file.
    let file = &r.history_entry()["outputs"]["2"]["images"][0];
    assert_eq!(file["type"], "output");
    let url = format!(
        "view?filename={}&type=output&subfolder={}",
        file["filename"].as_str().unwrap(),
        file["subfolder"].as_str().unwrap()
    );
    let bytes = s.http.get(s.url(&url)).send().await.unwrap().bytes().await.unwrap();
    assert_eq!(png_dims(&bytes), (60, 40));
    let traversal = s.http.get(s.url("view?filename=../../Cargo.toml&type=output")).send().await.unwrap();
    assert_ne!(traversal.status(), 200);
}

/// `RTXVideoSuperResolution` as the RTXVSRExtension sends it: a deblur pass at the input's size, then the upscale to
/// the scaled size rounded to a multiple of 8; and `nvngx_vsr.dll` listed as an upscale model, without the VFX runtime
/// beside it.
#[tokio::test(flavor = "multi_thread")]
async fn rtx_video_super_resolution_upscales() {
    let s = TestServer::start(0).await;
    let info = s.get("object_info").await;
    let upscalers = &info["UpscaleModelLoader"]["input"]["required"]["model_name"][0];
    assert_eq!(upscalers, &json!(["4x_test.safetensors", "nvidia-vfx/nvngx_vsr.dll"]));
    let rtx = &info["RTXVideoSuperResolution"]["input"]["required"];
    assert_eq!(rtx["quality"][1]["default"], "ULTRA");
    assert_eq!(rtx["deblur"][1]["default"], "OFF");

    let img = ImageBatch::from_u8(1, 40, 72, 3, (0..40 * 72 * 3).map(|i| (i % 211) as u8).collect());
    let b64 = base64::engine::general_purpose::STANDARD.encode(encode::png8(&img, 0).unwrap());
    let mut wf = json!({
        "1": { "class_type": "SwarmLoadImageB64", "inputs": { "image_base64": b64 } },
        "2": { "class_type": "RTXVideoSuperResolution", "inputs": { "images": ["1", 0], "scale": 1.5, "quality": "HIGH", "deblur": "LOW" } },
        "3": { "class_type": "SaveImage", "inputs": { "images": ["2", 0], "filename_prefix": "tests/rtxvsr" } }
    });
    let r = run_like_swarm(&s, wf.clone(), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    let images = r.history_entry()["outputs"]["3"]["images"].as_array().unwrap().clone();
    let url = format!("view?filename={}&type=output&subfolder={}", images[0]["filename"].as_str().unwrap(), images[0]["subfolder"].as_str().unwrap());
    let bytes = s.http.get(s.url(&url)).send().await.unwrap().bytes().await.unwrap();
    // 72 * 1.5 = 108 -> 13.5 * 8 rounds to 14 * 8; 40 * 1.5 = 60 -> 7.5 * 8 rounds to 8 * 8
    assert_eq!(png_dims(&bytes), (112, 64));

    // ComfyUI's node only knows these levels
    wf["2"]["inputs"]["quality"] = json!("EXTREME");
    let resp = s.post("prompt", json!({ "prompt": wf })).await;
    assert_eq!(resp.status(), 400);
}

/// The RelayVSR stage relayvsr-extension emits, on a 17-frame 40x72 clip: keyframes 0, 15 and 16 reach the sampler as a
/// [1, 48, 3, lh, lw] latent sized by the x2 model's latent stride of 8, and VSR Decode returns every frame at twice the
/// size.
#[tokio::test(flavor = "multi_thread")]
async fn relayvsr_samples_keyframes_and_decodes_every_frame() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    let img = ImageBatch::from_u8(1, 40, 72, 3, (0..40 * 72 * 3).map(|i| (i % 211) as u8).collect());
    let b64 = base64::engine::general_purpose::STANDARD.encode(encode::png8(&img, 0).unwrap());
    let mut wf = json!({
        "1": { "class_type": "SwarmLoadImageB64", "inputs": { "image_base64": b64 } },
        "3":{ "class_type": "UNETLoader", "inputs": { "unet_name": "RelayVSR/relayvsr_x2_lightx2v_int8_convrot.safetensors", "weight_dtype": "default" } },
        "4": { "class_type": "RelayVSRConditioning", "inputs": { "model": ["3", 0], "images": ["2", 0] } },
        "5": { "class_type": "KSampler", "inputs": { "model": ["3", 0], "seed": 7, "steps": 1, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple",
            "positive": ["4", 0], "negative": ["4", 0], "latent_image": ["4", 1], "denoise": 1.0 } },
        "6": { "class_type": "VAELoader", "inputs": { "vae_name": "RelayVSR/relayvsr_flash_vae_x2_fp32.safetensors" } },
        "7": { "class_type": "VSRDecode", "inputs": { "vae": ["6", 0], "samples": ["5", 0], "images": ["2", 0], "detail": 0.5 } },
        "8": { "class_type": "SaveImage", "inputs": { "images": ["7", 0], "filename_prefix": "tests/relayvsr" } }
    });
    // seventeen frames joined into one batch, as a video's frames reach the stage; node 2 is the clip
    let mut prev = json!(["1", 0]);
    for i in 0..16 {
        let id = if i == 15 { "2".to_string() } else { format!("{}", 10 + i) };
        wf[&id] = json!({ "class_type": "ImageBatch", "inputs": { "image1": prev, "image2": ["1", 0] } });
        prev = json!([id, 0]);
    }
    let r = run_like_swarm(&s, wf.clone(), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    {
        let seen = engine.seen.lock().unwrap();
        // 40 / 16 -> 3 patches of 2, 72 / 16 -> 5 patches of 2
        assert_eq!(seen.sample_shapes, [vec![1, 48, 3, 6, 10]]);
        let relay = seen.positive[0].relayvsr.as_ref().expect("the keyframes ride on the conditioning");
        assert_eq!((relay.keyframes.count, relay.frames), (3, 17));
    }
    let images = r.history_entry()["outputs"]["8"]["images"].as_array().unwrap().clone();
    assert_eq!(images.len(), 17, "{:#}", r.history);
    let url = format!("view?filename={}&type=output&subfolder={}", images[0]["filename"].as_str().unwrap(), images[0]["subfolder"].as_str().unwrap());
    let bytes = s.http.get(s.url(&url)).send().await.unwrap().bytes().await.unwrap();
    assert_eq!(png_dims(&bytes), (144, 80));

    // images that aren't the clip the latent was made from are refused
    wf["7"]["inputs"]["images"] = json!(["1", 0]);
    let r = run_like_swarm(&s, wf, |_| {}).await;
    assert_eq!(r.status(), "error", "{:#}", r.history);
}

/// The Steppe stage steppe-extension emits: a latent translated to AyVAE's space, upscaled there twice and decoded, with the
/// nodes' -1 and 0 read as the model's own settings.
#[tokio::test(flavor = "multi_thread")]
async fn steppe_translates_upscales_and_decodes() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    // each loader lists its own files, and not the other latent upscalers in the folder
    let names = |info: Value, class: &str, input: &str| info[class]["input"]["required"][input][0].clone();
    let info = s.get("object_info/SteppeLoadUpscaler").await;
    assert_eq!(names(info, "SteppeLoadUpscaler", "model_name"), json!(["steppe_ayvae_recursive_20M_1step.safetensors"]));
    let info = s.get("object_info/SteppeLoadTranslator").await;
    assert_eq!(names(info, "SteppeLoadTranslator", "model_name"), json!(["steppe_wan_2_1_to_ayvae_2d_100M_1step.safetensors"]));
    let info = s.get("object_info/SteppeLoadAyVAE").await;
    assert_eq!(names(info, "SteppeLoadAyVAE", "vae_name"), json!(["ayvae_2d.safetensors"]));

    let img = ImageBatch::from_u8(1, 64, 96, 3, (0..64 * 96 * 3).map(|i| (i % 233) as u8).collect());
    let b64 = base64::engine::general_purpose::STANDARD.encode(encode::png8(&img, 0).unwrap());
    let mut wf = json!({
        "1": { "class_type": "SwarmLoadImageB64", "inputs": { "image_base64": b64 } },
        "2": { "class_type": "SteppeLoadAyVAE", "inputs": { "vae_name": "ayvae_2d.safetensors", "dtype": "auto" } },
        "3": { "class_type": "SteppeAyVAEEncode", "inputs": { "ayvae": ["2", 0], "image": ["1", 0], "encode_alpha": false, "tiled": true, "tile_size": 0 } },
        "4": { "class_type": "SteppeLoadTranslator", "inputs": { "model_name": "steppe_wan_2_1_to_ayvae_2d_100M_1step.safetensors", "dtype": "auto", "compile": false } },
        "5": { "class_type": "SteppeTranslateLatent", "inputs": { "translator": ["4", 0], "latent": ["3", 0], "hff": -1.0, "guidance": 1.0, "steps": 0, "seed": 3 } },
        "6": { "class_type": "SteppeLoadUpscaler", "inputs": { "model_name": "steppe_ayvae_recursive_20M_1step.safetensors", "dtype": "auto", "compile": false } },
        "7": { "class_type": "SteppeUpscaleLatent", "inputs": { "upscaler": ["6", 0], "latent": ["5", 0], "spatial": true, "temporal": false, "hff": 0.6, "guidance": 2.0,
            "steps": 0, "seed": 7, "repeats": 2 } },
        "8": { "class_type": "SteppeAyVAEDecode", "inputs": { "ayvae": ["2", 0], "samples": ["7", 0], "effort": "high", "decode_alpha": false, "tiled": true, "tile_size": 0 } },
        "9": { "class_type": "SaveImage", "inputs": { "images": ["8", 0], "filename_prefix": "tests/steppe" } }
    });
    let r = run_like_swarm(&s, wf.clone(), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    {
        let seen = engine.seen.lock().unwrap();
        let [translate, upscale] = seen.steppe.as_slice() else { panic!("{:?}", seen.steppe) };
        assert_eq!(translate.task, SteppeTask::Translate);
        assert_eq!((translate.settings.hff, translate.settings.steps, translate.settings.shift, translate.settings.noise_scale), (None, None, None, None));
        // the released AyVAE goes along, as opacity is relative to it
        assert_eq!(translate.ayvae.as_ref().map(|f| f.name.as_str()), Some("ayvae_2d.safetensors"));
        assert_eq!(upscale.task, SteppeTask::Upscale { spatial: true, temporal: false, repeats: 2 });
        assert_eq!((upscale.settings.hff, upscale.settings.guidance, upscale.settings.seed), (Some(0.6), 2.0, 7));
    }
    let image = r.history_entry()["outputs"]["9"]["images"][0].clone();
    let url = format!("view?filename={}&type=output&subfolder={}", image["filename"].as_str().unwrap(), image["subfolder"].as_str().unwrap());
    let bytes = s.http.get(s.url(&url)).send().await.unwrap().bytes().await.unwrap();
    assert_eq!(png_dims(&bytes), (384, 256));

    // float32 isn't run here, and says so
    wf["6"]["inputs"]["dtype"] = json!("float32");
    let r = run_like_swarm(&s, wf, |_| {}).await;
    assert_eq!(r.status(), "error", "{:#}", r.history);
}

/// SwarmUI's SeedVR stage on a 9-frame clip with SeedVR Split Latent: `SeedVR2TemporalChunk` makes a list, the
/// conditioning and the sampler run once per chunk, and `SeedVR2TemporalMerge` takes the whole list back.
fn seedvr_split_workflow(chunking_mode: Value) -> Value {
    let img = ImageBatch::from_u8(1, 64, 96, 3, (0..64 * 96 * 3).map(|i| (i % 233) as u8).collect());
    let b64 = base64::engine::general_purpose::STANDARD.encode(encode::png8(&img, 0).unwrap());
    let mut wf = json!({
        "1": { "class_type": "SwarmLoadImageB64", "inputs": { "image_base64": b64 } },
        "20": { "class_type": "SeedVR2Preprocess", "inputs": { "resized_images": ["17", 0] } },
        "21": { "class_type": "UNETLoader", "inputs": { "unet_name": "SeedVR2/seedvr2_3b_int8_convrot.safetensors", "weight_dtype": "default" } },
        "22": { "class_type": "VAELoader", "inputs": { "vae_name": "SeedVR2/seedvr2_ema_vae_fp16.safetensors" } },
        "23": { "class_type": "VAEEncode", "inputs": { "pixels": ["20", 0], "vae": ["22", 0] } },
        "24": { "class_type": "SeedVR2TemporalChunk", "inputs": { "latent": ["23", 0], "temporal_overlap": 1, "chunking_mode": chunking_mode } },
        "25": { "class_type": "SeedVR2Conditioning", "inputs": { "model": ["21", 0], "vae_conditioning": ["24", 0] } },
        "26": { "class_type": "SwarmKSampler", "inputs": { "model": ["21", 0], "noise_seed": 51, "steps": 1, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple",
            "positive": ["25", 0], "negative": ["25", 1], "latent_image": ["24", 0], "start_at_step": 0, "end_at_step": 10000, "return_with_leftover_noise": "disable",
            "add_noise": "enable", "control_after_generate": "fixed", "var_seed": 0, "var_seed_strength": 0.0, "sigma_min": -1.0, "sigma_max": -1.0, "rho": 7.0,
            "previews": "none", "tile_sample": false, "tile_size": 1024, "model_negative": null } },
        "27": { "class_type": "SeedVR2TemporalMerge", "inputs": { "latents": ["26", 0], "temporal_overlap": ["24", 1] } },
        "28": { "class_type": "VAEDecode", "inputs": { "samples": ["27", 0], "vae": ["22", 0] } },
        "29": { "class_type": "SeedVR2PostProcessing", "inputs": { "images": ["28", 0], "original_resized_images": ["17", 0], "color_correction_method": "none" } },
        "30": { "class_type": "SaveImage", "inputs": { "images": ["29", 0], "filename_prefix": "tests/seedvr_split" } }
    });
    // nine frames joined into one batch, as a video's frames reach the stage
    let mut prev = json!(["1", 0]);
    for i in 0..8 {
        let id = format!("{}", 10 + i);
        wf[&id] = json!({ "class_type": "ImageBatch", "inputs": { "image1": prev, "image2": ["1", 0] } });
        prev = json!([id, 0]);
    }
    wf
}

#[tokio::test(flavor = "multi_thread")]
async fn seedvr_split_latent_samples_each_chunk_and_merges() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    // 3 latent frames in chunks of 2 (5 pixel frames) overlapping by 1: (0, 2) and (1, 3)
    let mut wf = seedvr_split_workflow(json!("manual"));
    wf["24"]["inputs"]["chunking_mode.frames_per_chunk"] = json!(5);
    let r = run_like_swarm(&s, wf, |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    {
        let seen = engine.seen.lock().unwrap();
        assert_eq!(seen.sample_shapes, [vec![1, 16, 2, 8, 12], vec![1, 16, 2, 8, 12]]);
        assert_eq!(seen.latent_ops, ["SliceFrames", "SliceFrames", "MergeChunks"]);
    }
    assert_eq!(r.history_entry()["outputs"]["30"]["images"].as_array().unwrap().len(), 9, "{:#}", r.history);

    // auto, with an engine that knows no limit: one chunk, sampled whole
    engine.seen.lock().unwrap().sample_shapes.clear();
    engine.seen.lock().unwrap().latent_ops.clear();
    let r = run_like_swarm(&s, seedvr_split_workflow(json!("auto")), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    let seen = engine.seen.lock().unwrap();
    assert_eq!(seen.sample_shapes, [vec![1, 16, 3, 8, 12]]);
    assert_eq!(seen.latent_ops, ["MergeChunks"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_panic_fails_the_prompt_and_the_worker_keeps_going() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    engine.panic_next_encode.store(true, std::sync::atomic::Ordering::SeqCst);
    let r = run_like_swarm(&s, fixture("krea2_t2i.json"), |_| {}).await;
    assert_eq!(r.status(), "error");
    assert!(r.history.to_string().contains("internal error in SwarmTextEncodeAdvanced: engine bug"), "{:#}", r.history);
    let r = run_like_swarm(&s, fixture("krea2_t2i.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
}

#[tokio::test(flavor = "multi_thread")]
async fn mask_threshold_with_min_above_max_matches_torch() {
    // Segment Threshold Max below the minimum: torch clamps everything to max, so the mask is all 1s.
    let s = TestServer::start(0).await;
    let wf = json!({
        "1": { "class_type": "SolidMask", "inputs": { "value": 0.5, "width": 8, "height": 8 } },
        "2": { "class_type": "SwarmMaskThreshold", "inputs": { "mask": ["1", 0], "min": 0.01, "max": 0.0 } },
        "3": { "class_type": "MaskToImage", "inputs": { "mask": ["2", 0] } },
        "4": { "class_type": "SwarmSaveImageWS", "inputs": { "images": ["3", 0] } },
    });
    let r = run_like_swarm(&s, wf, |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    let img = image::load_from_memory(&r.outputs[0].bytes).unwrap().to_luma8();
    assert!(img.pixels().all(|p| p[0] == 255));
}

#[tokio::test(flavor = "multi_thread")]
async fn pixal3d_image_to_3d_saves_a_glb() {
    let s = TestServer::start(0).await;
    // an opaque disc on a transparent square, the way the extension sends a cut-out photo
    let rgba: Vec<u8> = (0..64 * 64)
        .flat_map(|i| {
            let (x, y) = ((i % 64) as f32 - 31.5, (i / 64) as f32 - 31.5);
            [200, 120, 40, if x * x + y * y < 400.0 { 255 } else { 0 }]
        })
        .collect();
    let png = encode::png8(&ImageBatch::from_u8(1, 64, 64, 4, rgba), 0).unwrap();
    let workflow = json!({
        "1": { "class_type": "SwarmLoadImageB64", "inputs": { "image_base64": base64::engine::general_purpose::STANDARD.encode(png) } },
        "2": { "class_type": "Pixal3DImageTo3D", "inputs": {
            "image": ["1", 0], "mask": ["1", 1],
            "unet_name": "Pixal3D/pixal3d_int8_convrot.safetensors", "clip_vision_name": "dino_v3_L_naf_fp32.safetensors",
            "shape_vae_name": "Pixal3D/trellis_2_shape_vae_bf16.safetensors", "texture_vae_name": "Pixal3D/trellis_2_texture_vae_bf16.safetensors",
            "seed": 7, "filename_prefix": "3d/pixal3d"
        } }
    });
    let r = run_like_swarm(&s, workflow, |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history_entry());
    let saved = &r.history_entry()["outputs"]["2"]["3d"][0];
    assert_eq!(saved["type"], "output");
    assert_eq!(saved["subfolder"], "3d");
    let url = s.url(&format!("view?filename={}&subfolder=3d&type=output", saved["filename"].as_str().unwrap()));
    let resp = s.http.get(url).send().await.unwrap();
    assert_eq!(resp.headers()["content-type"], "model/gltf-binary");
    let bytes = resp.bytes().await.unwrap();
    assert_eq!(&bytes[..4], b"glTF");

    // the node's schema, as the extension reads it
    let info = s.get("object_info/Pixal3DImageTo3D").await;
    let required = &info["Pixal3DImageTo3D"]["input"]["required"];
    assert!(required["unet_name"][0].as_array().unwrap().contains(&json!("Pixal3D/pixal3d_int8_convrot.safetensors")));
    assert_eq!(required["resolution"][1]["step"], 128);
    assert!(info["Pixal3DImageTo3D"]["input"]["optional"]["mask"].is_array());
}

/// What SwarmUI's MagicPrompt extension asks of an OpenAI API backend: the models, then a reply.
#[tokio::test(flavor = "multi_thread")]
async fn chat_completions_answer_between_prompts() {
    let s = TestServer::start(20).await;
    let models = s.get("v1/models").await["data"].as_array().unwrap().clone();
    let models: Vec<(&str, bool)> = models.iter().map(|m| (m["id"].as_str().unwrap(), m["thinking"].as_bool().unwrap())).collect();
    // TIPO isn't a chat model, so OpenAI clients aren't offered it
    assert_eq!(models, [("qwen3.5_9b_int8_convrot.safetensors", true), ("qwen3vl_4b.safetensors", false), ("qwen3vl_8b_int8_convrot.safetensors", false)]);

    let ask = |text: &str, extra: Value| {
        let mut b = json!({
            "model": "qwen3vl_4b.safetensors", "temperature": 1.0, "max_tokens": 1000, "top_p": 0.9, "stream": false,
            "messages": [{ "role": "system", "content": "Enhance." }, { "role": "user", "content": text }],
        });
        b.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        b
    };
    // with a prompt running and another waiting, the reply comes before the waiting one
    let wf = fixture("krea2_t2i.json");
    let mut prompts = Vec::new();
    for _ in 0..2 {
        let r: Value = s.post("prompt", json!({ "prompt": wf })).await.json().await.unwrap();
        prompts.push(r["prompt_id"].as_str().expect("accepted").to_string());
    }
    let r: Value = s.post("v1/chat/completions", ask("a lake at dawn", json!({}))).await.json().await.unwrap();
    assert_eq!(r["choices"][0]["message"], json!({ "role": "assistant", "content": "a lake at dawn" }), "{r}");
    assert_eq!(r["choices"][0]["finish_reason"], "stop");
    assert_eq!(r["usage"], json!({ "prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9 }));
    assert!(s.get(&format!("history/{}", prompts[1])).await.get(&prompts[1]).is_none(), "the waiting prompt ran first");

    let r: Value = s.post("v1/chat/completions", ask("a lake at dawn", json!({ "max_tokens": 2 }))).await.json().await.unwrap();
    assert_eq!((&r["choices"][0]["message"]["content"], &r["choices"][0]["finish_reason"]), (&json!("a lake"), &json!("length")));
    let think = json!({ "chat_template_kwargs": { "enable_thinking": true } });
    let r = s.post("v1/chat/completions", ask("a lake", json!({ "model": "qwen3.5_9b_int8_convrot.safetensors", "chat_template_kwargs": think["chat_template_kwargs"] }))).await;
    assert_eq!(r.json::<Value>().await.unwrap()["choices"][0]["message"]["content"], "a lake");
    for (extra, status) in [
        (think, 400),
        (json!({ "stream": true }), 400),
        (json!({ "max_completion_tokens": 20 }), 400),
        (json!({ "model": "qwen_3_600m.safetensors" }), 404),
        (json!({ "model": "../x" }), 404),
        (json!({ "model": "TIPO-v2.1-1B-A200M/model.safetensors" }), 400),
    ] {
        let r = s.post("v1/chat/completions", ask("x", extra.clone())).await;
        assert_eq!(r.status().as_u16(), status, "{extra}");
        assert!(r.json::<Value>().await.unwrap()["error"]["message"].is_string());
    }
}

/// The Expand Prompt extension's TIPO mode: tags in, tags and a caption out.
#[tokio::test(flavor = "multi_thread")]
async fn tipo_expands_a_prompt() {
    let s = TestServer::start(0).await;
    let tipo = "TIPO-v2.1-1B-A200M/model.safetensors";
    assert_eq!(s.get("tipo").await, json!({ "models": [tipo] }));
    let r: Value = s.post("tipo", json!({ "model": tipo, "prompt": "scenery, lake", "caption": true, "length": "short", "aspect_ratio": 1.5 })).await.json().await.unwrap();
    assert_eq!(r["text"], "scenery, lake, tag 1, tag 2, tag 3\n\nA caption.", "{r}");
    assert_eq!((&r["tags"], &r["caption"], &r["finish_reason"]), (&json!(["tag 1", "tag 2", "tag 3"]), &json!("A caption."), &json!("stop")));
    let r: Value = s.post("tipo", json!({ "model": tipo, "prompt": "scenery", "max_tokens": 2 })).await.json().await.unwrap();
    assert_eq!((&r["text"], &r["finish_reason"]), (&json!("scenery, tag 1, tag 2"), &json!("length")));
    for (b, status) in [
        (json!({ "model": "qwen3vl_4b.safetensors", "prompt": "x" }), 404),
        (json!({ "model": tipo, "prompt": "x", "length": "medium" }), 400),
        (json!({ "model": tipo }), 400),
    ] {
        let r = s.post("tipo", b.clone()).await;
        assert_eq!(r.status().as_u16(), status, "{b}");
        assert!(r.json::<Value>().await.unwrap()["error"]["message"].is_string());
    }
}

/// The engine's own node for Nemotron-Labs-Image, as an extension would wire it: the node makes the images, SaveImage
/// keeps them.
#[tokio::test(flavor = "multi_thread")]
async fn nemotron_image_generate_makes_a_batch() {
    let s = TestServer::start(0).await;
    let mut wf = json!({
        "1": { "class_type": "NemotronImageGenerate", "inputs": {
            "unet_name": "Nemotron-Labs-Image-30B-A3B-nvfp4.safetensors", "prompt": "no humans, scenery, a lighthouse on a rocky coast",
            "width": 96, "height": 64, "seed": 3, "batch_size": 2, "temperature": 0.9
        } },
        "2": { "class_type": "SaveImage", "inputs": { "images": ["1", 0], "filename_prefix": "tests/nemotron" } }
    });
    let r = run_like_swarm(&s, wf.clone(), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    let images = r.history_entry()["outputs"]["2"]["images"].as_array().unwrap().clone();
    assert_eq!(images.len(), 2, "{:#}", r.history);
    let url = format!("view?filename={}&type=output&subfolder={}", images[0]["filename"].as_str().unwrap(), images[0]["subfolder"].as_str().unwrap());
    let bytes = s.http.get(s.url(&url)).send().await.unwrap().bytes().await.unwrap();
    assert_eq!(png_dims(&bytes), (96, 64));

    // sizes off the 16-pixel grid are refused, not rounded
    wf["1"]["inputs"]["width"] = json!(100);
    let r = run_like_swarm(&s, wf, |_| {}).await;
    assert_eq!(r.status(), "error", "{:#}", r.history);

    let info = s.get("object_info/NemotronImageGenerate").await;
    let required = &info["NemotronImageGenerate"]["input"]["required"];
    assert!(required["unet_name"][0].as_array().unwrap().contains(&json!("Nemotron-Labs-Image-30B-A3B-nvfp4.safetensors")));
    assert_eq!(required["width"][1]["step"], 16);

    // the extension's model preload: a workflow whose only output loads the file
    let load = json!({ "1": { "class_type": "NemotronImageLoad", "inputs": { "unet_name": "Nemotron-Labs-Image-30B-A3B-nvfp4.safetensors" } } });
    let r = run_like_swarm(&s, load, |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
}

/// The engine's own node for Beers-CPT, as its extension wires it: a shard in Stable-diffusion, SwarmUI's settings, and
/// prompt images by LoadImage into the `images` Autogrow for an edit.
#[tokio::test(flavor = "multi_thread")]
async fn beers_image_generate_makes_a_batch_and_edits() {
    let s = TestServer::start(0).await;
    let ckpt = "Beers-CPT/model-00001-of-00002.safetensors";
    let mut wf = json!({
        "1": { "class_type": "BeersImageGenerate", "inputs": {
            "ckpt_name": ckpt, "prompt": "no humans, scenery, a lighthouse on a rocky coast", "negative": "",
            "width": 96, "height": 64, "seed": 3, "batch_size": 2, "steps": 4, "cfg": 4.0, "image_cfg": 1.25, "shift": 3.0, "kappa": 0.35
        } },
        "2": { "class_type": "SaveImage", "inputs": { "images": ["1", 0], "filename_prefix": "tests/beers" } }
    });
    let r = run_like_swarm(&s, wf.clone(), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    let images = r.history_entry()["outputs"]["2"]["images"].as_array().unwrap().clone();
    assert_eq!(images.len(), 2, "{:#}", r.history);
    let url = format!("view?filename={}&type=output&subfolder={}", images[0]["filename"].as_str().unwrap(), images[0]["subfolder"].as_str().unwrap());
    let bytes = s.http.get(s.url(&url)).send().await.unwrap().bytes().await.unwrap();
    assert_eq!(png_dims(&bytes), (96, 64));

    // an edit: two prompt images of their own sizes, as the extension loads them
    for (name, w, h) in [("beers_picture_0.png", 60, 40), ("beers_picture_1.png", 32, 48)] {
        let img = ImageBatch::from_u8(1, h, w, 3, vec![90; (w * h * 3) as usize]);
        let part = reqwest::multipart::Part::bytes(encode::png8(&img, 0).unwrap()).file_name(name);
        let form = reqwest::multipart::Form::new().part("image", part).text("overwrite", "true");
        let up: Value = s.http.post(s.url("upload/image")).multipart(form).send().await.unwrap().json().await.unwrap();
        assert_eq!(up["name"], name);
    }
    let mut edit = wf.clone();
    edit["3"] = json!({ "class_type": "LoadImage", "inputs": { "image": "beers_picture_0.png" } });
    edit["4"] = json!({ "class_type": "LoadImage", "inputs": { "image": "beers_picture_1.png" } });
    edit["1"]["inputs"]["images.image_1"] = json!(["3", 0]);
    edit["1"]["inputs"]["images.image_2"] = json!(["4", 0]);
    edit["1"]["inputs"]["shift"] = json!(6.0);
    let r = run_like_swarm(&s, edit, |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    // the mock's grey is 8 levels lighter for each picture it got
    let out = &r.history_entry()["outputs"]["2"]["images"][0];
    let url = format!("view?filename={}&type=output&subfolder={}", out["filename"].as_str().unwrap(), out["subfolder"].as_str().unwrap());
    let bytes = s.http.get(s.url(&url)).send().await.unwrap().bytes().await.unwrap();
    let (img, _) = encode::decode_image(&bytes).unwrap();
    assert_eq!(img.frame_u8(0)[0], 128 + 2 * 8);

    // sizes off the 32-pixel grid are refused, not rounded
    wf["1"]["inputs"]["width"] = json!(80);
    let r = run_like_swarm(&s, wf, |_| {}).await;
    assert_eq!(r.status(), "error", "{:#}", r.history);

    let info = s.get("object_info/BeersImageGenerate").await;
    let node = &info["BeersImageGenerate"]["input"];
    assert!(node["required"]["ckpt_name"][0].as_array().unwrap().contains(&json!(ckpt)));
    assert_eq!(node["required"]["width"][1]["step"], 32);
    assert!(node["optional"]["images"].is_array(), "{:#}", info);

    // the extension's model preload: a workflow whose only output loads the model
    let load = json!({ "1": { "class_type": "BeersImageLoad", "inputs": { "ckpt_name": ckpt } } });
    let r = run_like_swarm(&s, load, |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
}

/// The engine's own node for DreamLite2, as its extension wires it: its three files, SwarmUI's settings, and prompt images
/// by LoadImage into the `images` Autogrow for an edit or composition.
#[tokio::test(flavor = "multi_thread")]
async fn dreamlite2_generate_makes_a_batch_and_edits() {
    let s = TestServer::start(0).await;
    let files = json!({ "unet_name": "DreamLite2/dreamlite2_mobile.safetensors", "clip_name": "qwen3.5_0.8b.safetensors", "vae_name": "DreamLite2/taef2.safetensors" });
    let mut inputs = files.clone();
    for (k, v) in json!({
        "prompt": "no humans, scenery, a lighthouse on a rocky coast", "negative": "", "width": 96, "height": 64, "seed": 3, "batch_size": 2,
        "steps": 4, "cfg": 1.0, "image_cfg": 1.0, "match_picture": true
    }).as_object().unwrap() {
        inputs[k] = v.clone();
    }
    let mut wf = json!({
        "1": { "class_type": "DreamLite2Generate", "inputs": inputs },
        "2": { "class_type": "SaveImage", "inputs": { "images": ["1", 0], "filename_prefix": "tests/dreamlite2" } }
    });
    let r = run_like_swarm(&s, wf.clone(), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    let images = r.history_entry()["outputs"]["2"]["images"].as_array().unwrap().clone();
    assert_eq!(images.len(), 2, "{:#}", r.history);

    // a composition: two prompt images of their own sizes, as the extension loads them
    for (name, w, h) in [("dreamlite2_picture_0.png", 60, 40), ("dreamlite2_picture_1.png", 32, 48)] {
        let img = ImageBatch::from_u8(1, h, w, 3, vec![90; (w * h * 3) as usize]);
        let part = reqwest::multipart::Part::bytes(encode::png8(&img, 0).unwrap()).file_name(name);
        let form = reqwest::multipart::Form::new().part("image", part).text("overwrite", "true");
        let up: Value = s.http.post(s.url("upload/image")).multipart(form).send().await.unwrap().json().await.unwrap();
        assert_eq!(up["name"], name);
    }
    let mut edit = wf.clone();
    edit["3"] = json!({ "class_type": "LoadImage", "inputs": { "image": "dreamlite2_picture_0.png" } });
    edit["4"] = json!({ "class_type": "LoadImage", "inputs": { "image": "dreamlite2_picture_1.png" } });
    edit["1"]["inputs"]["images.image_1"] = json!(["3", 0]);
    edit["1"]["inputs"]["images.image_2"] = json!(["4", 0]);
    let r = run_like_swarm(&s, edit, |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    // the mock's grey is 8 levels lighter for each picture it got
    let out = &r.history_entry()["outputs"]["2"]["images"][0];
    let url = format!("view?filename={}&type=output&subfolder={}", out["filename"].as_str().unwrap(), out["subfolder"].as_str().unwrap());
    let bytes = s.http.get(s.url(&url)).send().await.unwrap().bytes().await.unwrap();
    assert_eq!(png_dims(&bytes), (96, 64));
    let (img, _) = encode::decode_image(&bytes).unwrap();
    assert_eq!(img.frame_u8(0)[0], 128 + 2 * 8);

    // sizes off the 32-pixel grid are refused, not rounded
    wf["1"]["inputs"]["width"] = json!(80);
    let r = run_like_swarm(&s, wf, |_| {}).await;
    assert_eq!(r.status(), "error", "{:#}", r.history);

    // the extension's model preload: a workflow whose only output loads the model
    let r = run_like_swarm(&s, json!({ "1": { "class_type": "DreamLite2Load", "inputs": files } }), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
}

/// The engine's own node for WeGen2, as its extension wires it: the file in diffusion_models, SwarmUI's settings, and
/// prompt images by LoadImage into the `images` Autogrow for an edit or composition.
#[tokio::test(flavor = "multi_thread")]
async fn wegen2_image_generate_makes_a_batch_and_edits() {
    let s = TestServer::start(0).await;
    let file = "WeGen2-nvfp4.safetensors";
    let mut wf = json!({
        "1": { "class_type": "WeGen2ImageGenerate", "inputs": {
            "unet_name": file, "prompt": "no humans, scenery, a lighthouse on a rocky coast",
            "width": 96, "height": 64, "seed": 3, "batch_size": 2, "steps": 5, "cfg": 4.0, "image_cfg": 1.0
        } },
        "2": { "class_type": "SaveImage", "inputs": { "images": ["1", 0], "filename_prefix": "tests/wegen2" } }
    });
    let r = run_like_swarm(&s, wf.clone(), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    let images = r.history_entry()["outputs"]["2"]["images"].as_array().unwrap().clone();
    assert_eq!(images.len(), 2, "{:#}", r.history);
    let url = format!("view?filename={}&type=output&subfolder={}", images[0]["filename"].as_str().unwrap(), images[0]["subfolder"].as_str().unwrap());
    let bytes = s.http.get(s.url(&url)).send().await.unwrap().bytes().await.unwrap();
    assert_eq!(png_dims(&bytes), (96, 64));

    // an edit of two prompt images of their own sizes, as the extension loads them
    for (name, w, h) in [("wegen2_picture_0.png", 60, 40), ("wegen2_picture_1.png", 32, 48)] {
        let img = ImageBatch::from_u8(1, h, w, 3, vec![90; (w * h * 3) as usize]);
        let part = reqwest::multipart::Part::bytes(encode::png8(&img, 0).unwrap()).file_name(name);
        let form = reqwest::multipart::Form::new().part("image", part).text("overwrite", "true");
        let up: Value = s.http.post(s.url("upload/image")).multipart(form).send().await.unwrap().json().await.unwrap();
        assert_eq!(up["name"], name);
    }
    let mut edit = wf.clone();
    edit["3"] = json!({ "class_type": "LoadImage", "inputs": { "image": "wegen2_picture_0.png" } });
    edit["4"] = json!({ "class_type": "LoadImage", "inputs": { "image": "wegen2_picture_1.png" } });
    edit["1"]["inputs"]["images.image_1"] = json!(["3", 0]);
    edit["1"]["inputs"]["images.image_2"] = json!(["4", 0]);
    edit["1"]["inputs"]["image_cfg"] = json!(1.5);
    let r = run_like_swarm(&s, edit, |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    // the mock's grey is 8 levels lighter for each picture it got
    let out = &r.history_entry()["outputs"]["2"]["images"][0];
    let url = format!("view?filename={}&type=output&subfolder={}", out["filename"].as_str().unwrap(), out["subfolder"].as_str().unwrap());
    let bytes = s.http.get(s.url(&url)).send().await.unwrap().bytes().await.unwrap();
    let (img, _) = encode::decode_image(&bytes).unwrap();
    assert_eq!(img.frame_u8(0)[0], 128 + 2 * 8);

    // sizes off the 32-pixel grid are refused, not rounded
    wf["1"]["inputs"]["width"] = json!(80);
    let r = run_like_swarm(&s, wf, |_| {}).await;
    assert_eq!(r.status(), "error", "{:#}", r.history);

    let info = s.get("object_info/WeGen2ImageGenerate").await;
    let node = &info["WeGen2ImageGenerate"]["input"];
    assert!(node["required"]["unet_name"][0].as_array().unwrap().contains(&json!(file)));
    assert_eq!(node["required"]["width"][1]["step"], 32);
    assert!(node["optional"]["images"].is_array(), "{:#}", info);

    // the extension's model preload: a workflow whose only output loads the model
    let load = json!({ "1": { "class_type": "WeGen2ImageLoad", "inputs": { "unet_name": file } } });
    let r = run_like_swarm(&s, load, |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
}

/// SwarmUI's LTX 2.5 graph: a joint latent from two empty ones, its frame rate on the prompts, and both streams decoded.
fn ltx_graph() -> Value {
    json!({
        "1": { "class_type": "UNETLoader", "inputs": { "unet_name": "ltx-2.5-22b-distilled-transformer-nvfp4.safetensors", "weight_dtype": "default" } },
        "2": { "class_type": "CLIPLoader", "inputs": { "clip_name": "gemma4-12b-with-proj-ltx-2.5-nvfp4.safetensors", "type": "ltxv", "device": "default" } },
        "3": { "class_type": "VAELoader", "inputs": { "vae_name": "ltx-2.5-video-vae-conv-bf16.safetensors" } },
        "4": { "class_type": "SwarmLTXVAudioVAELoader", "inputs": { "vae_name": "ltx-2.5-audio-vae-bf16.safetensors" } },
        "5": { "class_type": "CLIPTextEncode", "inputs": { "clip": ["2", 0], "text": "waves on a rocky coast" } },
        "6": { "class_type": "CLIPTextEncode", "inputs": { "clip": ["2", 0], "text": "" } },
        "7": { "class_type": "LTXVConditioning", "inputs": { "positive": ["5", 0], "negative": ["6", 0], "frame_rate": 24 } },
        "8": { "class_type": "EmptyLTXVLatentVideo", "inputs": { "width": 128, "height": 64, "length": 17, "batch_size": 1 } },
        "9": { "class_type": "LTXVEmptyLatentAudio", "inputs": { "frames_number": 17, "frame_rate": 24, "batch_size": 1, "audio_vae": ["4", 0] } },
        "10": { "class_type": "LTXVConcatAVLatent", "inputs": { "video_latent": ["8", 0], "audio_latent": ["9", 0] } },
        "11": { "class_type": "SwarmKSampler", "inputs": { "model": ["1", 0], "positive": ["7", 0], "negative": ["7", 1], "latent_image": ["10", 0], "noise_seed": 1, "steps": 8,
            "cfg": 1.0, "sampler_name": "euler_ancestral", "scheduler": "ltx25", "start_at_step": 0, "end_at_step": 10000, "return_with_leftover_noise": "disable",
            "add_noise": "enable", "var_seed": 0, "var_seed_strength": 0.0, "sigma_min": -1.0, "sigma_max": -1.0, "rho": 7.0, "previews": "none", "tile_sample": false, "tile_size": 1024 } },
        "12": { "class_type": "LTXVSeparateAVLatent", "inputs": { "av_latent": ["11", 0] } },
        "13": { "class_type": "VAEDecodeTiled", "inputs": { "samples": ["12", 0], "vae": ["3", 0], "tile_size": 2048, "overlap": 256, "temporal_size": 64, "temporal_overlap": 16 } },
        "14": { "class_type": "LTXVAudioVAEDecode", "inputs": { "samples": ["12", 1], "audio_vae": ["4", 0] } },
        "15": { "class_type": "SaveImage", "inputs": { "images": ["13", 0], "filename_prefix": "tests/ltx" } },
        "16": { "class_type": "SwarmSaveAudioWS", "inputs": { "audio": ["14", 0], "format": "wav" } }
    })
}

#[tokio::test(flavor = "multi_thread")]
async fn ltx_video_with_sound() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    let r = run_like_swarm(&s, ltx_graph(), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    assert_eq!(r.history_entry()["outputs"]["15"]["images"].as_array().unwrap().len(), 17, "{:#}", r.history);
    let seen = engine.seen.lock().unwrap();
    assert_eq!(seen.sample_shapes, [vec![1, 128, 3, 2, 4]]);
    assert_eq!(seen.positive[0].frame_rate, Some(24.0));
}

/// A picture put in as the first frame: cropped to the clip, encoded, and kept by a mask of whole frames.
#[tokio::test(flavor = "multi_thread")]
async fn ltx_video_from_a_picture() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    let mut wf = ltx_graph();
    wf["20"] = json!({ "class_type": "EmptyImage", "inputs": { "width": 90, "height": 70, "batch_size": 1, "color": 5263440 } });
    wf["21"] = json!({ "class_type": "LTXVPreprocess", "inputs": { "image": ["20", 0], "img_compression": 0 } });
    wf["22"] = json!({ "class_type": "LTXVImgToVideoInplace", "inputs": { "vae": ["3", 0], "image": ["21", 0], "latent": ["8", 0], "strength": 0.75, "bypass": false } });
    wf["10"]["inputs"]["video_latent"] = json!(["22", 0]);
    let r = run_like_swarm(&s, wf.clone(), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    {
        let seen = engine.seen.lock().unwrap();
        assert_eq!(seen.latent_ops, ["ReplaceFrames"]);
        let mask = seen.noise_masks.last().unwrap().as_ref().unwrap();
        assert_eq!((mask.count, mask.data.as_slice()), (3, [0.25, 1.0, 1.0].as_slice()));
    }
    // bypassed, the clip starts from noise
    wf["22"]["inputs"]["bypass"] = json!(true);
    let r = run_like_swarm(&s, wf, |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    assert!(engine.seen.lock().unwrap().noise_masks.last().unwrap().is_none());
}

/// The engine's own node for MAGI-2, as its extension wires it: the clip's frames and sound into SwarmUI's video save.
#[tokio::test(flavor = "multi_thread")]
async fn magi2_generate_saves_a_video_with_sound() {
    let s = TestServer::start(0).await;
    let files = json!({ "unet_name": "magi2_one_set_27b.safetensors", "clip_name": "qwen3.5_27b_w4a8_int.safetensors",
        "vae_name": "magi2_video_vae.safetensors", "audio_vae_name": "magi2_audio_vae.safetensors" });
    let mut inputs = files.clone();
    for (k, v) in json!({ "prompt": "no humans, scenery, waves on a rocky coast", "width": 64, "height": 48, "frames": 7, "fps": "12.5", "seed": 3,
        "steps": 2, "video_shift": 7.0, "audio_shift": 3.0, "lora_name": "magi2_turbo.safetensors", "lora_strength": 1.0 }).as_object().unwrap() {
        inputs[k] = v.clone();
    }
    let mut wf = json!({
        "1": { "class_type": "Magi2Generate", "inputs": inputs },
        "2": { "class_type": "SaveImage", "inputs": { "images": ["1", 0], "filename_prefix": "tests/magi2" } },
        "3": { "class_type": "SwarmSaveAudioWS", "inputs": { "audio": ["1", 1], "format": "wav" } }
    });
    let r = run_like_swarm(&s, wf.clone(), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    // 7 frames become the 4k + 1 above
    assert_eq!(r.history_entry()["outputs"]["2"]["images"].as_array().unwrap().len(), 9, "{:#}", r.history);

    // sizes off the 16-pixel grid are refused, not rounded
    wf["1"]["inputs"]["width"] = json!(72);
    let r = run_like_swarm(&s, wf, |_| {}).await;
    assert_eq!(r.status(), "error", "{:#}", r.history);

    let load = json!({ "1": { "class_type": "Magi2Load", "inputs": files } });
    let r = run_like_swarm(&s, load, |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
}

#[tokio::test(flavor = "multi_thread")]
async fn triposplat_image_to_splat_saves_a_ply() {
    let s = TestServer::start(0).await;
    let rgba: Vec<u8> = (0..64 * 64)
        .flat_map(|i| {
            let (x, y) = ((i % 64) as f32 - 31.5, (i / 64) as f32 - 31.5);
            [40, 120, 200, if x * x + y * y < 400.0 { 255 } else { 0 }]
        })
        .collect();
    let png = encode::png8(&ImageBatch::from_u8(1, 64, 64, 4, rgba), 0).unwrap();
    // as the extension sends it: SwarmLoadImageB64's mask is 1 - alpha, so it is inverted first
    let workflow = json!({
        "1": { "class_type": "SwarmLoadImageB64", "inputs": { "image_base64": base64::engine::general_purpose::STANDARD.encode(png) } },
        "3": { "class_type": "InvertMask", "inputs": { "mask": ["1", 1] } },
        "2": { "class_type": "TripoSplatImageToSplat", "inputs": {
            "image": ["1", 0], "mask": ["3", 0],
            "unet_name": "idol_fp16.safetensors", "clip_vision_name": "dino_v3_vit_h_bf16.safetensors",
            "vae_name": "Flux/flux2-vae.safetensors", "decoder_name": "idol_decoder_fp16.safetensors",
            "seed": 7, "steps": 20, "cfg": 3.0, "num_gaussians": 262144, "filename_prefix": "3d/idol"
        } }
    });
    let r = run_like_swarm(&s, workflow.clone(), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history_entry());
    let saved = &r.history_entry()["outputs"]["2"]["3d"][0];
    assert_eq!(saved["subfolder"], "3d");
    let name = saved["filename"].as_str().unwrap();
    assert!(name.ends_with(".ply"), "{name}");
    let url = s.url(&format!("view?filename={name}&subfolder=3d&type=output"));
    let bytes = s.http.get(url).send().await.unwrap().bytes().await.unwrap();
    assert!(bytes.starts_with(b"ply
format binary_little_endian 1.0
"));

    // the node's schema, as the extension reads it
    let info = s.get("object_info/TripoSplatImageToSplat").await;
    let required = &info["TripoSplatImageToSplat"]["input"]["required"];
    assert!(required["unet_name"][0].as_array().unwrap().contains(&json!("idol_fp16.safetensors")));
    assert!(required["decoder_name"][0].as_array().unwrap().contains(&json!("idol_decoder_fp16.safetensors")));
    assert_eq!(required["num_gaussians"][1]["step"], 32);

    // a count that isn't a multiple of 32 is refused, not rounded
    let mut bad = workflow.clone();
    bad["2"]["inputs"]["num_gaussians"] = json!(262_145);
    let r = run_like_swarm(&s, bad, |_| {}).await;
    assert_ne!(r.status(), "success");
}

#[tokio::test(flavor = "multi_thread")]
async fn background_removal_nodes_make_a_mask() {
    let s = TestServer::start(0).await;
    // an opaque image: the mask has to come from the model
    let png = encode::png8(&ImageBatch::from_u8(1, 32, 32, 3, vec![90; 32 * 32 * 3]), 0).unwrap();
    let workflow = json!({
        "1": { "class_type": "SwarmLoadImageB64", "inputs": { "image_base64": base64::engine::general_purpose::STANDARD.encode(png) } },
        "2": { "class_type": "LoadBackgroundRemovalModel", "inputs": { "bg_removal_name": "birefnet.safetensors" } },
        "3": { "class_type": "RemoveBackground", "inputs": { "bg_removal_model": ["2", 0], "image": ["1", 0] } },
        "4": { "class_type": "MaskToImage", "inputs": { "mask": ["3", 0] } },
        "5": { "class_type": "SwarmSaveImageWS", "inputs": { "images": ["4", 0] } },
    });
    let r = run_like_swarm(&s, workflow, |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history_entry());
    let img = image::load_from_memory(&r.outputs[0].bytes).unwrap().to_luma8();
    assert_eq!((img.get_pixel(16, 16)[0], img.get_pixel(0, 0)[0]), (255, 0));

    // the loader lists the folder like ComfyUI's
    let info = s.get("object_info/LoadBackgroundRemovalModel").await;
    assert!(info["LoadBackgroundRemovalModel"]["input"]["required"]["bg_removal_name"][0].as_array().unwrap().contains(&json!("birefnet.safetensors")));
    let info = s.get("object_info/RemoveBackground").await;
    assert_eq!(info["RemoveBackground"]["output"][0], "MASK");

    // and its mask drives Pixal3D
    let png = encode::png8(&ImageBatch::from_u8(1, 64, 64, 3, vec![200; 64 * 64 * 3]), 0).unwrap();
    let workflow = json!({
        "1": { "class_type": "SwarmLoadImageB64", "inputs": { "image_base64": base64::engine::general_purpose::STANDARD.encode(png) } },
        "2": { "class_type": "LoadBackgroundRemovalModel", "inputs": { "bg_removal_name": "birefnet.safetensors" } },
        "3": { "class_type": "RemoveBackground", "inputs": { "bg_removal_model": ["2", 0], "image": ["1", 0] } },
        "4": { "class_type": "Pixal3DImageTo3D", "inputs": {
            "image": ["1", 0], "mask": ["3", 0],
            "unet_name": "Pixal3D/pixal3d_int8_convrot.safetensors", "clip_vision_name": "dino_v3_L_naf_fp32.safetensors",
            "shape_vae_name": "Pixal3D/trellis_2_shape_vae_bf16.safetensors", "texture_vae_name": "Pixal3D/trellis_2_texture_vae_bf16.safetensors",
            "seed": 7, "filename_prefix": "3d/pixal3d"
        } }
    });
    let r = run_like_swarm(&s, workflow, |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history_entry());
}


#[tokio::test(flavor = "multi_thread")]
async fn broke_anima_style_reference_patches_the_model_like_the_swarm_extension() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    let r = run_like_swarm(&s, fixture("anima_broke_style_ref.json"), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    let seen = engine.seen.lock().unwrap();
    let p = seen.model_patches.iter().find(|p| p.starts_with("StyleReference")).expect("style reference patch");
    assert!(seen.model_patches[0].starts_with("Lora"), "{:?}", seen.model_patches);
    for want in ["ImageBatch(300x200x3, 1 frame(s)", "stats_match: 0.45", "restyle: true", "reference_megapixels: 2.0"] {
        assert!(p.contains(want), "{want} missing from {p}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn broke_anima_style_reference_on_krea2_uses_its_caption() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    let mut w = fixture("anima_broke_style_ref.json");
    w["4"]["inputs"]["unet_name"] = json!("krea2/krea2_fp8_scaled.safetensors");
    w["100"]["inputs"] = json!({ "clip_name": "qwen3vl_4b.safetensors", "type": "krea2", "device": "default" });
    w["2000"]["inputs"]["lora_name"] = json!("qwen21_style.safetensors");
    w["10"]["inputs"]["sampler_name"] = json!("euler");
    let r = run_like_swarm(&s, w, |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    let seen = engine.seen.lock().unwrap();
    assert!(seen.model_patches.iter().any(|p| p.starts_with("StyleReference")), "{:?}", seen.model_patches);
    assert!(seen.plain_texts.iter().any(|t| t == "scenery with a detailed background, no people"), "{:?}", seen.plain_texts);
    assert!(!seen.plain_texts.iter().any(|t| t == "no humans, scenery, detailed background"), "{:?}", seen.plain_texts);
}

#[tokio::test(flavor = "multi_thread")]
async fn broke_anima_style_reference_at_zero_leaves_the_model_alone() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    let mut w = fixture("anima_broke_style_ref.json");
    w["104"]["inputs"]["stats_match"] = json!(0.0);
    let r = run_like_swarm(&s, w, |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    let seen = engine.seen.lock().unwrap();
    assert!(!seen.model_patches.iter().any(|p| p.starts_with("StyleReference")), "{:?}", seen.model_patches);
}

#[tokio::test(flavor = "multi_thread")]
async fn broke_anima_style_reference_defaults_to_one_megapixel() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    let mut w = fixture("anima_broke_style_ref.json");
    w["104"]["inputs"].as_object_mut().unwrap().remove("reference_megapixels");
    let r = run_like_swarm(&s, w, |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    let seen = engine.seen.lock().unwrap();
    let p = seen.model_patches.iter().find(|p| p.starts_with("StyleReference")).expect("style reference patch");
    assert!(p.contains("reference_megapixels: 1.0"), "{p}");
}

#[tokio::test(flavor = "multi_thread")]
async fn broke_anima_style_reference_refuses_megapixels_out_of_range() {
    let s = TestServer::start(0).await;
    let mut w = fixture("anima_broke_style_ref.json");
    w["104"]["inputs"]["reference_megapixels"] = json!(4.5);
    // rejected by the schema's max at submission, as ComfyUI does
    let body: Value = s.post("prompt", json!({ "prompt": w })).await.json().await.unwrap();
    assert_eq!(body["error"]["type"], "prompt_outputs_failed_validation", "{body:#}");
    assert!(body.to_string().contains("reference_megapixels"), "{body:#}");
}

/// `/object_info` gives ComfyUI's simple nodes as ComfyUI does, apart from file lists and what it adds for every node.
#[tokio::test(flavor = "multi_thread")]
async fn simple_node_schemas_are_comfyuis() {
    let stock: Value = serde_json::from_str(include_str!("../src/nodes/stock_nodes.json")).unwrap();
    let ours = TestServer::start(0).await.get("object_info").await;
    for (class, want) in stock.as_object().unwrap() {
        let got = &ours[class];
        for key in ["input", "input_order", "output", "output_name", "category", "display_name"] {
            let (mut got, mut want) = (got[key].clone(), want[key].clone());
            for v in [&mut got, &mut want] {
                if key == "input" {
                    for (_, spec) in v.as_object_mut().unwrap().values_mut().filter_map(Value::as_object_mut).flatten() {
                        let files = |v: &mut Value| v.as_array_mut().into_iter().for_each(|a| a.retain(|f| !f.as_str().is_some_and(|f| f.contains('.'))));
                        files(&mut spec[0]);
                        if spec[1]["options"].is_array() {
                            files(&mut spec[1]["options"]);
                            if spec[1]["options"] == json!([]) {
                                spec[1].as_object_mut().unwrap().remove("options");
                            }
                        }
                    }
                } else if key.starts_with("input_") {
                    v.as_object_mut().unwrap().retain(|_, names| names.as_array().is_some_and(|n| !n.is_empty()));
                }
            }
            if key == "input" {
                [&mut got, &mut want].into_iter().for_each(|v| v.as_object_mut().unwrap().retain(|_, s| s.as_object().is_some_and(|s| !s.is_empty())));
            }
            assert!(want.is_null() || got == want, "{class} {key}: {got} instead of {want}");
        }
    }
}

/// The text `PreviewAny` node `id` shows, one for each time it ran.
fn shown(r: &RunResult, id: &str) -> Value {
    r.history_entry()["outputs"][id]["text"].clone()
}

#[tokio::test]
async fn linked_h3_lengths_obey_the_same_limits_as_literals() {
    let s = TestServer::start(0).await;
    for length in [0, 1, 3600, 3601] {
        let wf = json!({
            "1": { "class_type": "PrimitiveInt", "inputs": { "value": length } },
            "2": { "class_type": "SwarmEmptyMiniMaxH3LatentAV", "inputs": { "width": 64, "height": 64, "length": ["1", 0] } },
            "3": { "class_type": "PreviewAny", "inputs": { "source": ["2", 0] } },
        });
        let r = run_like_swarm(&s, wf, |_| {}).await;
        if (1..=3600).contains(&length) {
            assert_eq!(r.status(), "success", "{:#}", r.history);
        } else {
            assert_eq!(r.status(), "error");
            let messages = r.history_entry()["status"]["messages"].as_array().unwrap();
            let err = messages.iter().find(|m| m[0] == "execution_error").unwrap();
            let bound = if length == 0 { "smaller than min of 1" } else { "bigger than max of 3600" };
            assert_eq!(err[1]["node_id"], "2");
            assert_eq!(err[1]["exception_message"], format!("length: Value {length} {bound}"));
        }
    }
}

/// Only the chosen side of a switch runs, with the condition a widget or another node's output.
#[tokio::test(flavor = "multi_thread")]
async fn switches_run_only_what_they_choose() {
    let s = TestServer::start(0).await;
    let wf = json!({
        "1": { "class_type": "PrimitiveInt", "inputs": { "value": 3 } },
        "2": { "class_type": "ComfyMathExpression", "inputs": { "expression": "a > 5", "values.a": ["1", 0] } },
        "3": { "class_type": "StringConcatenate", "inputs": { "string_a": "small", "string_b": "one", "delimiter": " " } },
        // fails if it runs
        "4": { "class_type": "JsonExtractString", "inputs": { "json_string": ["9", 0], "key": "a" } },
        "9": { "class_type": "StringFormat", "inputs": { "f_string": "{missing}" } },
        "5": { "class_type": "ComfySwitchNode", "inputs": { "switch": ["2", 2], "on_true": ["4", 0], "on_false": ["3", 0] } },
        "6": { "class_type": "PreviewAny", "inputs": { "source": ["5", 0] } },
        "7": { "class_type": "BranchNode", "inputs": { "branch": "b", "branch_names": { "__value__": ["a", "b"] }, "autogrow.branch0": ["4", 0], "autogrow.branch1": ["1", 0] } },
        "8": { "class_type": "PreviewAny", "inputs": { "source": ["7", 0] } },
    });
    let r = run_like_swarm(&s, wf.clone(), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    assert_eq!((shown(&r, "6"), shown(&r, "8")), (json!(["small one"]), json!(["3"])));
    assert!(!r.node_classes.iter().any(|c| c == "JsonExtractString" || c == "StringFormat"), "{:?}", r.node_classes);
    assert_eq!(r.node_classes.iter().filter(|c| *c == "PrimitiveInt").count(), 1);

    let mut other = wf;
    other["1"]["inputs"]["value"] = json!(6);
    let r = run_like_swarm(&s, other, |_| {}).await;
    assert_eq!(r.status(), "error");
    assert!(r.history.to_string().contains("no input 'missing'"), "{:#}", r.history);
}

/// A list runs the nodes after it once for each item, and latents are cut and joined through the engine.
#[tokio::test(flavor = "multi_thread")]
async fn lists_and_batches_pass_through_the_graph() {
    let s = TestServer::start(0).await;
    let latent = |w: u32, n: u32| json!({ "class_type": "EmptyLatentImage", "inputs": { "width": w, "height": 64, "batch_size": n } });
    let wf = json!({
        "1": { "class_type": "PrimitiveString", "inputs": { "value": "a" } },
        "2": { "class_type": "PrimitiveInt", "inputs": { "value": 7 } },
        "3": { "class_type": "CreateList", "inputs": { "inputs.input0": ["1", 0], "inputs.input1": ["2", 0] } },
        "4": { "class_type": "PreviewAny", "inputs": { "source": ["3", 0] } },
        "5": { "class_type": "GetItemFromList", "inputs": { "list": ["3", 0], "index": -1 } },
        "6": { "class_type": "PreviewAny", "inputs": { "source": ["5", 0] } },
        "10": latent(64, 3),
        "11": latent(64, 2),
        "12": latent(128, 1),
        "13": { "class_type": "CreateList", "inputs": { "inputs.input0": ["10", 0], "inputs.input1": ["11", 0], "inputs.input2": ["12", 0] } },
        "14": { "class_type": "RebatchLatents", "inputs": { "latents": ["13", 0], "batch_size": 2 } },
        "15": { "class_type": "PreviewAny", "inputs": { "source": ["14", 0] } },
        "20": { "class_type": "RegexExtract", "inputs": { "string": "x1 y2", "regex_pattern": "\\d", "mode": "All Matches", "case_insensitive": false, "multiline": false, "dotall": false, "group_index": 1 } },
        "21": { "class_type": "PreviewAny", "inputs": { "source": ["20", 1] } },
    });
    let r = run_like_swarm(&s, wf, |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    assert_eq!((shown(&r, "4"), shown(&r, "6"), shown(&r, "21")), (json!(["a", "7"]), json!(["7"]), json!(["1", "2"])));
    let sizes = ["64x64, batch of 2", "64x64, batch of 2", "64x64, batch of 1", "128x64, batch of 1"].map(|s| format!("LATENT for {s}"));
    assert_eq!(shown(&r, "15"), json!(sizes));
}

/// SwarmUI's workflow inputs, with the picture as SwarmUI fills it in, and the nodes that write files.
#[tokio::test(flavor = "multi_thread")]
async fn swarm_inputs_and_file_nodes() {
    let s = TestServer::start(0).await;
    let about = json!({ "title": "x", "description": "", "order_priority": 0.0, "is_advanced": false, "raw_id": "" });
    let node = |class: &str, inputs: Value| {
        let mut all = about.clone();
        all.as_object_mut().unwrap().extend(inputs.as_object().unwrap().clone());
        json!({ "class_type": class, "inputs": all })
    };
    let wf = json!({
        "1": node("SwarmInputInteger", json!({ "value": 5, "step": 1, "min": 0, "max": 10, "view_max": 10, "view_type": "big" })),
        "2": node("SwarmInputDropdown", json!({ "value": "b", "values": "a,b" })),
        "3": node("SwarmInputImage", json!({ "value": "$IMAGE_B64", "image": "gone.png", "auto_resize": true })),
        "4": { "class_type": "ImageCompare", "inputs": { "compare_view": "", "image_a": ["3", 0] } },
        "5": { "class_type": "StringFormat", "inputs": { "f_string": "{a}-{b}", "values.a": ["1", 0], "values.b": ["2", 1] } },
        "6": { "class_type": "SaveText", "inputs": { "text": ["5", 0], "filename_prefix": "notes/n", "format": "txt" } },
        "7": { "class_type": "CustomCombo", "inputs": { "choice": "mine", "index": 2, "option1": "his" } },
        "8": { "class_type": "PreviewAny", "inputs": { "source": ["7", 0] } },
        "9": { "class_type": "PreviewAny", "inputs": { "source": ["7", 1] } },
        "10": { "class_type": "GetImageSize", "inputs": { "image": ["3", 0] } },
        "11": { "class_type": "PreviewAny", "inputs": { "source": ["10", 0] } },
    });
    let r = run_like_swarm(&s, with_test_media(wf.to_string()), |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    assert_eq!((shown(&r, "8"), shown(&r, "9"), shown(&r, "11")), (json!(["mine"]), json!(["2"]), json!(["300"])));
    let out = &r.history_entry()["outputs"];
    assert_eq!((out["4"]["a_images"].as_array().unwrap().len(), &out["4"]["b_images"]), (1, &json!([])));
    assert_eq!(out["6"]["files"], json!([{ "filename": "n_00001.txt", "subfolder": "notes", "type": "output" }]));
    let saved = s.http.get(s.url("view?filename=n_00001.txt&subfolder=notes&type=output")).send().await.unwrap().text().await.unwrap();
    assert_eq!(saved, "5-b");
}

#[tokio::test]
async fn stale_links_and_large_counters_survive_two_jobs() {
    let s = TestServer::start(0).await;
    let dir = s.root.join("output");
    for name in ["series_99999_.png", "series_100000_.png"] {
        std::fs::write(dir.join(name), b"sentinel").unwrap();
    }
    let mut wf = json!({
        "1":{"class_type":"EmptyImage","inputs":{"width":8,"height":8,"batch_size":2,"color":255}},
        "2":{"class_type":"SaveImage","inputs":{"images":["1",0],"filename_prefix":"series","obsolete":["removed",0],"cycle":["2",0]}}
    });
    for _ in 0..2 {
        let r = run_like_swarm(&s, wf.clone(), |_| {}).await;
        assert_eq!(r.status(), "success", "{:#}", r.history);
        wf["2"]["inputs"].as_object_mut().unwrap().remove("obsolete");
    }
    for name in ["series_99999_.png", "series_100000_.png"] {
        assert_eq!(std::fs::read(dir.join(name)).unwrap(), b"sentinel");
    }
    for num in 100001..=100004 {
        assert!(dir.join(format!("series_{num}_.png")).is_file());
    }
    assert_eq!(s.get("prompt").await["exec_info"]["queue_remaining"], 0);
}

#[tokio::test]
async fn view_streams_empty_and_multi_chunk_files_with_their_exact_lengths() {
    let server = TestServer::start(0).await;
    for size in [0, 128 * 1024, 512 * 1024 + 13] {
        let data: Vec<u8> = (0..size).map(|i| (i % 251) as u8).collect();
        std::fs::write(server.root.join("output/chunked.webm"), &data).unwrap();
        let response = server.http.get(server.url("view?filename=chunked.webm")).send().await.unwrap();
        assert_eq!(response.status(), 200);
        assert_eq!(response.headers()["content-type"], "video/webm");
        assert_eq!(response.content_length(), Some(data.len() as u64));
        assert_eq!(response.bytes().await.unwrap().as_ref(), data);
    }
}

#[tokio::test]
async fn truncated_upload_never_publishes_the_first_complete_field() {
    let s = TestServer::start(0).await;
    let body = concat!(
        "--boundary\r\nContent-Disposition: form-data; name=\"image\"; filename=\"incomplete.png\"\r\n\r\npixels\r\n",
        "--boundary\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue"
    );
    let response = s.http.post(s.url("upload/image"))
        .header("Content-Type", "multipart/form-data; boundary=boundary")
        .body(body).send().await.unwrap();
    assert_eq!(response.status(), 400);
    assert!(!s.root.join("input/incomplete.png").exists());
}

#[tokio::test]
async fn ambiguous_uploads_are_rejected_before_writing() {
    let s = TestServer::start(0).await;
    let part = || reqwest::multipart::Part::bytes(vec![1]).file_name("same.png");
    let form = reqwest::multipart::Form::new().part("image", part()).part("image", part());
    let response = s.http.post(s.url("upload/image")).multipart(form).send().await.unwrap();
    assert_eq!(response.status(), 400);
    assert!(!s.root.join("input/same.png").exists());
}

#[tokio::test]
async fn concurrent_uploads_keep_both_files() {
    let s = TestServer::start(0).await;
    let s = &s;
    let upload = |byte: u8| async move {
        let part = reqwest::multipart::Part::bytes(vec![byte]).file_name("same.png");
        let form = reqwest::multipart::Form::new().part("image", part);
        let reply: Value = s.http.post(s.url("upload/image")).multipart(form).send().await.unwrap().json().await.unwrap();
        reply["name"].as_str().unwrap().to_string()
    };
    let (a, b) = tokio::join!(upload(1), upload(2));
    assert_ne!(a, b);
    for (name, byte) in [(a, 1), (b, 2)] {
        assert_eq!(std::fs::read(s.root.join("input").join(name)).unwrap(), [byte]);
    }
}

#[tokio::test]
async fn malformed_controls_do_not_partially_clear_or_delete_jobs() {
    let s = TestServer::start(0).await;
    let r = run_like_swarm(&s, fixture("krea2_t2i.json"), |_| {}).await;
    for route in ["queue", "history", "free"] {
        for body in ["{", "null", "[]", r#"{"clear":1}"#, r#"{"delete":"id"}"#] {
            let response = s.http.post(s.url(route)).body(body).send().await.unwrap();
            assert_eq!(response.status(), 400, "{route} {body}");
        }
    }
    for clear in [false, true] {
        let body = json!({"clear": clear, "delete": [r.prompt_id, 7]});
        assert_eq!(s.post("history", body).await.status(), 400);
        assert_eq!(s.get(&format!("history/{}", r.prompt_id)).await, r.history);
    }
    assert_eq!(s.post("free", json!({"free_memory":true,"unload_models":"yes"})).await.status(), 400);
    assert_eq!(s.post("history", json!({"delete":[r.prompt_id]})).await.status(), 200);
    assert_eq!(s.get(&format!("history/{}", r.prompt_id)).await, json!({}));
    let response = s.post("prompt", json!({"prompt_id":false, "prompt":{}})).await;
    assert_eq!(response.status(), 400);
    assert_eq!(response.json::<Value>().await.unwrap()["error"]["type"], "invalid_prompt_id");
}

#[tokio::test]
async fn invalid_interrupt_is_a_bad_request() {
    let s = TestServer::start(0).await;
    for body in ["{", "null", "[]", r#"{"prompt_id":5}"#, r#"{"prompt_id":"bad"}"#, r#"{"other":true}"#] {
        assert_eq!(s.http.post(s.url("interrupt")).body(body).send().await.unwrap().status(), 400, "{body}");
    }
    for body in ["", "{}", r#"{"prompt_id":"00000000000000000000000000000000"}"#] {
        assert_eq!(s.http.post(s.url("interrupt")).body(body).send().await.unwrap().status(), 200);
    }
}

#[tokio::test]
async fn stopping_server_releases_worker_and_engine() {
    let engine = Arc::new(MockEngine::new(0));
    let weak = Arc::downgrade(&engine);
    let server = TestServer::start_engine(engine, 0, false).await;
    let mut cfg = Config::for_tests(&server.root);
    cfg.port = server.addr.port();
    assert!(comfy_server::spawn(&cfg, Arc::new(MockEngine::new(0))).await.is_err());
    drop(server);
    tokio::time::timeout(Duration::from_secs(3), async {
        while weak.upgrade().is_some() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }).await.expect("engine outlived its server");
}

#[tokio::test]
async fn negative_model_reaches_the_engine_unchanged() {
    let engine = RecordingEngine::new();
    let s = TestServer::start_engine(engine.clone(), 0, false).await;
    let mut wf = fixture("krea2_t2i.json");
    wf["second"] = json!({"class_type":"UNETLoader","inputs":{"unet_name":"anima/anima-preview.safetensors","weight_dtype":"default"}});
    wf["10"]["inputs"]["model_negative"] = json!(["second", 0]);
    let r = run_like_swarm(&s, wf, |_| {}).await;
    assert_eq!(r.status(), "success", "{:#}", r.history);
    assert_eq!(engine.seen.lock().unwrap().negative_models, ["anima/anima-preview.safetensors"]);
}

#[tokio::test]
async fn compatibility_uses_catalog_and_fresh_companion_paths() {
    let s = TestServer::start_engine(RecordingEngine::new(), 0, false).await;
    let url = "compatibility/model?name=krea2%2Fkrea2_fp8_scaled.safetensors";
    assert_eq!(s.get(url).await["status"], "recognized");
    std::fs::remove_file(s.root.join("models/VAE/qwen_image_vae.safetensors")).unwrap();
    let check = s.get(url).await;
    assert_eq!(check["status"], "check");
    assert_eq!(check["missing"], json!(["VAE/qwen_image_vae.safetensors"]));
    assert_eq!(s.get("compatibility/model?name=..%2Fbad").await["status"], "missing");
}

#[tokio::test]
async fn preflight_skips_unused_paths_and_rejects_before_queueing() {
    let s = TestServer::start_engine(RecordingEngine::new(), 0, false).await;
    let mut wf = fixture("krea2_t2i.json");
    wf["200"] = json!({"class_type":"FreeU","inputs":{"model":["4",0],"b1":1.0,"b2":1.0,"s1":1.0,"s2":1.0}});
    wf["201"] = json!({"class_type":"ComfySwitchNode","inputs":{"switch":false,"on_true":["200",0],"on_false":["4",0]}});
    wf["102"]["inputs"]["model"] = json!(["201",0]);
    let body: Value = s.post("prompt/validate", json!({"prompt":wf})).await.json().await.unwrap();
    assert_eq!(body["valid"], true, "{body}");
    wf["201"]["inputs"]["switch"] = json!(true);
    wf["10"]["inputs"]["tile_sample"] = json!(true);
    for path in ["prompt/validate", "prompt"] {
        let response = s.post(path, json!({"prompt":wf})).await;
        assert_eq!(response.status(), 400);
        let error: Value = response.json().await.unwrap();
        assert_eq!(error["node_errors"]["200"]["errors"][0]["type"], "unsupported_node", "{error}");
        assert_eq!(error["node_errors"]["10"]["errors"][0]["type"], "unsupported_option");
    }
    wf["101"]["inputs"]["vae_name"] = json!("absent.safetensors");
    let err: Value = s.post("prompt", json!({"prompt":wf})).await.json().await.unwrap();
    assert_eq!(err["node_errors"]["101"]["errors"][0]["extra_info"]["code"], "missing_model");
    assert!(err["error"]["details"].as_str().unwrap().contains("refresh"));
    assert_eq!(s.get("history").await, json!({}));
    assert_eq!(s.get("prompt").await["exec_info"]["queue_remaining"], 0);
}
