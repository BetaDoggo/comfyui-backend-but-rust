//! HTTP routes, matching the ComfyUI server endpoints SwarmUI (and Comfy tooling) call.

use std::collections::HashMap;
use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::{Path, Query, State, WebSocketUpgrade};
use axum::http::{header, StatusCode};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json as AxJson, Router};
use serde_json::{json, Value as Json};
use swarm_engine_api::{Engine, ModelFolder};

mod media;
use media::{upload_image, view};

use crate::env::ServerEnv;
use crate::graph;
use crate::nodes::NodeRegistry;
use crate::queue::{AdmissionError, FreeRequest, PromptQueue, QueueItem};
use crate::ws::{server_feature_flags, Hub};

#[derive(Clone)]
pub struct AppState {
    pub registry: Arc<NodeRegistry>,
    pub env: Arc<ServerEnv>,
    pub queue: Arc<PromptQueue>,
    pub hub: Arc<Hub>,
    pub engine: Arc<dyn Engine>,
}

/// `canvas_dir` holds the node editor's files, served at the root.
pub fn router(state: AppState, canvas_dir: Option<&std::path::Path>) -> Router {
    let api = Router::new()
        .route("/ws", get(ws_handler))
        .route("/object_info", get(object_info))
        .route("/object_info/{class}", get(object_info_one))
        .route("/embeddings", get(embeddings))
        .route("/models", get(model_types))
        .route("/models/{folder}", get(models_in_folder))
        .route("/extensions", get(|| async { AxJson(json!([])) }))
        .route("/system_stats", get(system_stats))
        .route("/features", get(|| async { AxJson(server_feature_flags()) }))
        .route("/compatibility/model", get(check_model))
        .route("/prompt/validate", post(check_prompt))
        .route("/prompt", get(get_prompt).post(post_prompt))
        .route("/queue", get(get_queue).post(post_queue))
        .route("/interrupt", post(post_interrupt))
        .route("/free", post(post_free))
        .route("/history", get(get_history).post(post_history))
        .route("/history/{prompt_id}", get(get_history_one))
        .route("/view", get(view))
        .route("/upload/image", post(upload_image).layer(axum::extract::DefaultBodyLimit::max(crate::ws::UPLOAD_LIMIT)))
        .route("/v1/models", get(crate::chat::models))
        .route("/v1/chat/completions", post(crate::chat::chat_completions))
        .route("/tipo", get(crate::chat::tipo_models).post(crate::chat::tipo))
        .with_state(state);
    let page = match canvas_dir {
        Some(dir) => CANVAS_FILES.iter().fold(Router::new(), |r, &(route, file, mime)| {
            let path = dir.join(file);
            r.route(route, get(move || canvas_file(path, mime)))
        }),
        None => Router::new().route("/", get(index)),
    };
    page.merge(api.clone()).nest("/api", api).layer(axum::extract::DefaultBodyLimit::max(512 * 1024 * 1024))
}

/// Parses a JSON body leniently (SwarmUI posts some bodies without a JSON content type).
fn body_json(body: &Bytes) -> Json {
    serde_json::from_slice(body).unwrap_or(Json::Null)
}

/// The node editor's files: route, name in its folder and content type.
const CANVAS_FILES: [(&str, &str, &str); 3] = [
    ("/", "index.html", "text/html; charset=utf-8"),
    ("/canvas.js", "canvas.js", "text/javascript"),
    ("/canvas_bg.wasm", "canvas_bg.wasm", "application/wasm"),
];

/// Read on each request, so a rebuilt editor needs no restart.
async fn canvas_file(path: std::path::PathBuf, mime: &'static str) -> Response {
    match tokio::fs::read(&path).await {
        Ok(bytes) => ([(header::CONTENT_TYPE, mime), (header::CACHE_CONTROL, "no-cache")], bytes).into_response(),
        Err(_) => StatusCode::NOT_FOUND.into_response(),
    }
}

/// SwarmUI's Comfy Workflow tab looks for `comfy-failed-to-load`, and would wait forever without it.
async fn index() -> Html<&'static str> {
    Html("<!doctype html><title>comfy-server</title><h1>comfy-server</h1><p>ComfyUI-compatible API for SwarmUI. <span class='comfy-failed-to-load'>There is no node editor here: start the server with --canvas-dir to add one.</span></p>")
}

async fn ws_handler(State(s): State<AppState>, Query(q): Query<HashMap<String, String>>, ws: WebSocketUpgrade) -> Response {
    let sid = q.get("clientId").filter(|s| !s.is_empty()).cloned().unwrap_or_else(|| uuid::Uuid::new_v4().simple().to_string());
    let connection = s.hub.register(sid, s.queue.remaining());
    ws.max_message_size(512 * 1024 * 1024).on_upgrade(move |socket| connection.serve(socket))
}

/// Scanning folders and encoding a full schema both belong off the async runtime.
async fn json_response<T: serde::Serialize>(make: impl FnOnce() -> T + Send + 'static) -> Response {
    tokio::task::spawn_blocking(move || AxJson(make()).into_response()).await.unwrap_or_else(|e| {
        tracing::error!("preparing JSON response failed: {e}");
        StatusCode::INTERNAL_SERVER_ERROR.into_response()
    })
}

async fn object_info(State(s): State<AppState>) -> Response {
    json_response(move || s.registry.object_info(&s.env)).await
}

async fn object_info_one(State(s): State<AppState>, Path(class): Path<String>) -> Response {
    json_response(move || s.registry.object_info_for(&s.env, Some(&class))).await
}

async fn embeddings(State(s): State<AppState>) -> Response {
    json_response(move || {
        s.env.models.list(ModelFolder::Embeddings).into_iter()
            .map(|n| n.rsplit_once('.').map(|(a, _)| a.to_string()).unwrap_or(n)).collect::<Vec<_>>()
    }).await
}

async fn model_types() -> AxJson<Json> {
    AxJson(json!(ModelFolder::ALL.iter().map(|f| f.comfy_key()).collect::<Vec<_>>()))
}

async fn models_in_folder(State(s): State<AppState>, Path(folder): Path<String>) -> Response {
    match ModelFolder::from_comfy_key(&folder) {
        Some(f) => json_response(move || s.env.models.list(f)).await,
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn system_stats(State(s): State<AppState>) -> AxJson<Json> {
    let info = s.engine.info();
    AxJson(json!({
        "system": {
            "os": std::env::consts::OS,
            "ram_total": info.ram_total,
            "ram_free": info.ram_free,
            "comfyui_version": concat!("comfy-server-", env!("CARGO_PKG_VERSION")),
            "python_version": "n/a (native rust)",
            "pytorch_version": format!("{} {}", info.name, info.version),
            "embedded_python": false,
            "argv": std::env::args().collect::<Vec<_>>(),
        },
        "devices": info.devices.iter().map(|d| json!({
            "name": d.name, "type": d.kind, "index": d.index,
            "vram_total": d.vram_total, "vram_free": d.vram_free,
            "torch_vram_total": d.vram_total, "torch_vram_free": d.vram_free,
        })).collect::<Vec<_>>(),
    }))
}

async fn get_prompt(State(s): State<AppState>) -> AxJson<Json> {
    AxJson(json!({ "exec_info": { "queue_remaining": s.queue.remaining() } }))
}

#[derive(serde::Deserialize)]
struct ModelQuery { name: String }

async fn check_model(State(s): State<AppState>, Query(query): Query<ModelQuery>) -> Response {
    json_response(move || crate::preflight::model(&s.env, s.engine.as_ref(), &query.name)).await
}

struct ValidatedPrompt {
    body: Json,
    prompt_id: String,
    prompt: Json,
    outputs: Vec<String>,
}

fn validate_prompt(reg: &NodeRegistry, env: &ServerEnv, engine: &dyn Engine, bytes: Bytes) -> Result<ValidatedPrompt, Json> {
    // Release the raw body before building the graph. Both can contain large embedded media.
    let mut body = body_json(&bytes);
    drop(bytes);
    let Some(prompt) = body.get_mut("prompt").map(Json::take) else {
        let e = json!({ "error": { "type": "no_prompt", "message": "No prompt provided", "details": "No prompt provided", "extra_info": {} }, "node_errors": {} });
        return Err(e);
    };
    let prompt_id = match body.get("prompt_id") {
        Some(id) if !id.is_null() => match id.as_str().and_then(|id| uuid::Uuid::parse_str(id).ok()) {
            Some(u) => u.hyphenated().to_string(),
            None => {
                let e = json!({ "error": { "type": "invalid_prompt_id", "message": "prompt_id must be a valid UUID", "details": "", "extra_info": {} }, "node_errors": {} });
                return Err(e);
            }
        },
        _ => uuid::Uuid::new_v4().hyphenated().to_string(),
    };
    let resolved = graph::parse(&prompt).and_then(|g| {
        let schemas = reg.schemas_for(env, &g);
        let plan = graph::plan(g, &schemas)?;
        crate::preflight::workflow(&plan, reg, env, engine)?;
        Ok(plan.outputs)
    });
    let outputs = resolved.map_err(|e| {
        tracing::warn!("invalid prompt: {}", e.error);
        e.to_json()
    })?;
    Ok(ValidatedPrompt { body, prompt_id, prompt, outputs })
}

async fn check_prompt(State(s): State<AppState>, body: Bytes) -> Response {
    submit(s, body, true).await
}

async fn post_prompt(State(s): State<AppState>, body: Bytes) -> Response {
    submit(s, body, false).await
}

async fn submit(s: AppState, body: Bytes, check_only: bool) -> Response {
    let reg = s.registry.clone();
    let env = s.env.clone();
    // Keep parsing and validation off the async runtime. Only enqueue while the request is alive.
    let engine = s.engine.clone();
    let validated = tokio::task::spawn_blocking(move || validate_prompt(&reg, &env, engine.as_ref(), body)).await;
    let ValidatedPrompt { mut body, prompt_id, prompt, outputs } = match validated {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => return (StatusCode::BAD_REQUEST, AxJson(e)).into_response(),
        Err(_) => return StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    };
    if check_only {
        return AxJson(json!({"valid":true,"outputs":outputs,"node_errors":{}})).into_response();
    }
    let number = match body.get("number").and_then(Json::as_f64) {
        Some(n) => n as i64,
        None => s.queue.next_number(body.get("front").and_then(Json::as_bool).unwrap_or(false)),
    };
    let client_id = body.get("client_id").and_then(Json::as_str).map(str::to_string);
    let mut extra = body.get_mut("extra_data").map(Json::take).unwrap_or_else(|| json!({}));
    if let (Some(cid), Some(obj)) = (&client_id, extra.as_object_mut()) {
        obj.insert("client_id".into(), json!(cid));
    }
    if let Err(reason) = s.queue.admit(QueueItem { number, prompt_id: prompt_id.clone(), prompt, extra_data: extra, outputs, client_id }) {
        if reason == AdmissionError::Duplicate {
            return (StatusCode::CONFLICT, AxJson(json!({ "error": { "type": "duplicate_prompt_id", "message": "prompt_id already in use" }, "node_errors": {} }))).into_response();
        }
        return (StatusCode::TOO_MANY_REQUESTS, AxJson(json!({ "error": { "type": "queue_full", "message": "engine queue full" } }))).into_response();
    }
    s.hub.send_json("status", json!({ "status": { "exec_info": { "queue_remaining": s.queue.remaining() } } }), None);
    AxJson(json!({ "prompt_id": prompt_id, "number": number, "node_errors": {} })).into_response()
}

// A snapshot may contain hundreds of MiB of embedded media. Encode it off the async runtime.
async fn snapshot_response(snapshot: impl serde::Serialize + Send + 'static) -> Response {
    json_response(move || snapshot).await
}

async fn get_queue(State(s): State<AppState>) -> Response {
    snapshot_response(s.queue.queue_snapshot()).await
}

#[derive(Default, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
struct QueueEdit {
    clear: bool,
    delete: Vec<String>,
}

// SwarmUI can omit Content-Type. Deserialize the entire request before changing
// state, including every deletion ID. A struct alone would also accept arrays.
async fn control<T: serde::de::DeserializeOwned + Send + 'static>(body: Bytes) -> Result<T, StatusCode> {
    if body.iter().find(|b| !b.is_ascii_whitespace()) != Some(&b'{') {
        return Err(StatusCode::BAD_REQUEST);
    }
    tokio::task::spawn_blocking(move || serde_json::from_slice(&body))
        .await.map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?
        .map_err(|_| StatusCode::BAD_REQUEST)
}

async fn post_queue(State(s): State<AppState>, body: Bytes) -> Result<StatusCode, StatusCode> {
    let edit: QueueEdit = control(body).await?;
    if edit.clear {
        s.queue.clear_pending();
    } else if !edit.delete.is_empty() {
        s.queue.delete_pending(&edit.delete);
    }
    Ok(StatusCode::OK)
}

fn interrupt_id(body: &[u8]) -> Result<Option<String>, ()> {
    if body.is_empty() {
        return Ok(None);
    }
    let object: serde_json::Map<String, Json> = serde_json::from_slice(body).map_err(|_| ())?;
    if object.is_empty() {
        return Ok(None);
    }
    let raw = object.get("prompt_id").and_then(Json::as_str).ok_or(())?;
    Ok(Some(uuid::Uuid::parse_str(raw).map_err(|_| ())?.to_string()))
}

async fn post_interrupt(State(s): State<AppState>, body: Bytes) -> StatusCode {
    let id = match interrupt_id(&body) {
        Ok(id) => id,
        Err(()) => return StatusCode::BAD_REQUEST,
    };
    if let Some((item, data)) = s.queue.interrupt(id.as_deref()) {
        let sid = item.client_id.as_deref();
        // SwarmUI starts accepting events for an ID only after execution_start.
        s.hub.send_json("execution_start", json!({"prompt_id":item.prompt_id,"timestamp":data["timestamp"]}), sid);
        s.hub.send_json("execution_interrupted", data, sid);
        s.hub.send_json("executing", json!({"node":null,"prompt_id":item.prompt_id}), sid);
        s.hub.send_json("status", json!({"status":{"exec_info":{"queue_remaining":s.queue.remaining()}}}), None);
    }
    StatusCode::OK
}

async fn post_free(State(s): State<AppState>, body: Bytes) -> Result<StatusCode, StatusCode> {
    let req: FreeRequest = control(body).await?;
    if req.free_memory || req.unload_models {
        s.queue.request_free(req);
    }
    Ok(StatusCode::OK)
}

async fn get_history(State(s): State<AppState>, Query(q): Query<HashMap<String, String>>) -> Response {
    let max = q.get("max_items").and_then(|v| v.parse().ok());
    let offset = q.get("offset").and_then(|v| v.parse::<i64>().ok()).filter(|o| *o >= 0).map(|o| o as usize);
    snapshot_response(s.queue.history_snapshot(None, max, offset)).await
}

async fn get_history_one(State(s): State<AppState>, Path(id): Path<String>) -> Response {
    snapshot_response(s.queue.history_snapshot(Some(&id), None, None)).await
}

async fn post_history(State(s): State<AppState>, body: Bytes) -> Result<StatusCode, StatusCode> {
    let edit: QueueEdit = control(body).await?;
    if edit.clear {
        s.queue.clear_history();
    } else if !edit.delete.is_empty() {
        s.queue.delete_history(&edit.delete);
    }
    Ok(StatusCode::OK)
}
