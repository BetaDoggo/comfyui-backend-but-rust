//! `/v1/models` and `/v1/chat/completions`: the part of OpenAI's API that prompt-expanding clients use, such as the
//! Expand Prompt extension, over [`swarm_engine_api::Engine::generate_text`]. The models are the text encoder files that
//! can write text. `/tipo` is this server's own, over [`swarm_engine_api::Engine::tipo`], for TIPO, which expands a
//! prompt's tags and is no chat model: `GET /tipo` lists its files, and `/v1/models` leaves them out, so that OpenAI clients
//! don't offer them for a chat. A request runs on the worker thread between prompts, ahead of the queued ones, and stops
//! when its client goes away.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json as AxJson;
use serde_json::{json, Value as Json};
use swarm_engine_api::{
    ChatRole, ChatTurn, Engine, EngineError, EngineResult, ModelFile, ModelFolder, PreviewImage, ProgressSink, TextGenerateRequest, TextSampling, TipoLength, TipoRequest,
};

use crate::env::ServerEnv;
use crate::routes::AppState;

/// Tokens written when the request doesn't say, and those of a model that thinks first.
const MAX_TOKENS: u64 = 1024;
const MAX_THINKING_TOKENS: u64 = 6144;

/// What doesn't change the reply, so it may be left unread.
const HARMLESS: &[&str] = &["user", "metadata", "store", "service_tier", "keep_alive", "stream_options", "safety_identifier", "prompt_cache_key"];

fn seconds() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// OpenAI's error body.
fn error(status: StatusCode, message: impl Into<String>) -> Response {
    let kind = if status.is_client_error() { "invalid_request_error" } else { "server_error" };
    (status, AxJson(json!({ "error": { "message": message.into(), "type": kind, "param": null, "code": null } }))).into_response()
}

/// The text encoder folder's files that `keep` takes, by the names SwarmUI shows.
fn text_models(env: &ServerEnv, keep: impl Fn(&ModelFile) -> bool) -> Vec<ModelFile> {
    let names = env.models.list(ModelFolder::TextEncoders);
    names.iter().filter_map(|n| env.models.resolve(ModelFolder::TextEncoders, n)).filter(|f| keep(f)).collect()
}

// Keep file discovery and JSON encoding off the async runtime. An empty list
// is a successful answer, so it must be distinguishable from a failed task.
async fn model_response(list: impl FnOnce() -> Json + Send + 'static) -> Response {
    tokio::task::spawn_blocking(move || AxJson(list()).into_response()).await.unwrap_or_else(|e| {
        tracing::error!("text model discovery failed: {e}");
        error(StatusCode::INTERNAL_SERVER_ERROR, "text model discovery failed")
    })
}

/// `GET /v1/models`: the text encoders that can write text. TIPO's files aren't among them: see [`tipo_models`].
pub async fn models(State(s): State<AppState>) -> Response {
    model_response(move || {
        let engine = s.engine.as_ref();
        let list: Vec<Json> = text_models(&s.env, |f| engine.writes_text(f)).into_iter().map(|f| {
            // "thinking" isn't OpenAI's: whether the model takes enable_thinking
            json!({ "id": f.name, "object": "model", "created": 0, "owned_by": "comfy-rust", "thinking": engine.thinks(&f) })
        }).collect();
        json!({ "object": "list", "data": list })
    }).await
}

/// `GET /tipo`: TIPO's model files, for `POST /tipo`.
pub async fn tipo_models(State(s): State<AppState>) -> Response {
    model_response(move || {
        let names: Vec<String> = text_models(&s.env, |f| s.engine.is_tipo(f)).into_iter().map(|f| f.name).collect();
        json!({ "models": names })
    }).await
}

/// A message's text. Pictures and other parts are refused: the engine would answer without them.
fn message_text(content: &Json) -> Result<String, String> {
    match content {
        Json::String(t) => Ok(t.clone()),
        Json::Array(parts) => {
            let mut out = String::new();
            for p in parts {
                match (p["type"].as_str(), p["text"].as_str()) {
                    (Some("text"), Some(t)) => out.push_str(t),
                    (Some(t), _) => return Err(format!("message parts of type {t} aren't supported: this server takes text alone")),
                    _ => return Err("a message part without a type".into()),
                }
            }
            Ok(out)
        }
        _ => Err("a message's content must be text".into()),
    }
}

/// The request's model name and the rest of it, or what is wrong with it. `seed` is used when the request has none.
fn parse(body: &Json, seed: u64) -> Result<(String, TextGenerateRequest), String> {
    let o = body.as_object().ok_or("the body isn't a JSON object")?;
    let mut sampling = TextSampling { seed, ..Default::default() };
    let (mut model, mut turns, mut max_tokens, mut thinking) = (String::new(), Vec::new(), None, false);
    for (key, v) in o {
        // an explicit null is the same as leaving the key out
        if v.is_null() || HARMLESS.contains(&key.as_str()) {
            continue;
        }
        let number = || v.as_f64().ok_or(format!("{key} must be a number"));
        let whole = || v.as_u64().ok_or(format!("{key} must be a whole number, 0 or more"));
        match key.as_str() {
            "model" => model = v.as_str().ok_or("model must be a name")?.to_string(),
            "messages" => {
                for m in v.as_array().ok_or("messages must be a list")? {
                    let role = match m["role"].as_str() {
                        Some("system" | "developer") => ChatRole::System,
                        Some("user") => ChatRole::User,
                        Some("assistant") => ChatRole::Assistant,
                        r => return Err(format!("messages with the role {} aren't supported", r.unwrap_or("(none)"))),
                    };
                    turns.push(ChatTurn { role, text: message_text(&m["content"])? });
                }
            }
            "max_tokens" | "max_completion_tokens" => {
                let limit = whole()?;
                if max_tokens.is_some_and(|previous| previous != limit) {
                    return Err("max_tokens and max_completion_tokens disagree".into());
                }
                max_tokens = Some(limit);
            }
            "seed" => sampling.seed = v.as_i64().map(|s| s as u64).or(v.as_u64()).ok_or("seed must be a whole number")?,
            "temperature" => sampling.temperature = number()?,
            "top_p" => sampling.top_p = number()?,
            "presence_penalty" => sampling.presence_penalty = number()?,
            // not OpenAI's, but what local servers take
            "top_k" => sampling.top_k = u32::try_from(whole()?).map_err(|_| "top_k is too large")?,
            "min_p" => sampling.min_p = number()?,
            "repetition_penalty" => sampling.repetition_penalty = number()?,
            // as vLLM and llama.cpp take it
            "chat_template_kwargs" => {
                for (name, v) in v.as_object().ok_or("chat_template_kwargs must be an object")? {
                    match (name.as_str(), v.as_bool()) {
                        ("enable_thinking", Some(on)) => thinking = on,
                        ("enable_thinking", None) => return Err("enable_thinking must be true or false".into()),
                        _ => return Err(format!("chat_template_kwargs {name} isn't supported by this server")),
                    }
                }
            }
            "n" if v.as_u64() == Some(1) => {}
            "stream" | "logprobs" if v == &json!(false) => {}
            "frequency_penalty" if v.as_f64() == Some(0.0) => {}
            "response_format" if v["type"] == json!("text") => {}
            "stop" | "tools" if v.as_array().is_some_and(Vec::is_empty) => {}
            _ => return Err(format!("{key} = {v} isn't supported by this server")),
        }
    }
    if turns.iter().all(|t| t.role != ChatRole::User) {
        return Err("messages needs a user message".into());
    }
    let max_tokens = max_tokens.unwrap_or(if thinking { MAX_THINKING_TOKENS } else { MAX_TOKENS });
    if max_tokens == 0 {
        return Err("max_tokens must be at least 1".into());
    }
    let max_tokens = u32::try_from(max_tokens).map_err(|_| "max_tokens is too large")?;
    let model_file = ModelFile { folder: ModelFolder::TextEncoders, name: model.clone(), path: Default::default() };
    Ok((model, TextGenerateRequest { model: model_file, turns, max_tokens, thinking, sampling, patches: Vec::new(), images: Vec::new() }))
}

/// The engine's progress, which only hears whether the client is still there.
struct CallSink(Arc<AtomicBool>);

impl ProgressSink for CallSink {
    fn progress(&mut self, _: u32, _: u32) {}
    fn preview(&mut self, _: PreviewImage) {}
    fn interrupted(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }
}

struct CheckedModel {
    file: ModelFile,
    stamp: swarm_engine_api::handles::ModelFileStamp,
}

impl CheckedModel {
    fn resolve(paths: &crate::models::ModelPaths, name: &str) -> Option<Self> {
        let file = paths.resolve(ModelFolder::TextEncoders, name)?;
        let stamp = (&file.path.metadata().ok()?).into();
        Some(Self { file, stamp })
    }

    fn still_current(&self, paths: &crate::models::ModelPaths) -> bool {
        Self::resolve(paths, &self.file.name)
            .is_some_and(|now| now.file.path == self.file.path && now.stamp == self.stamp)
    }
}

/// Parse the body and check the model together, off the async runtime. The raw
/// bytes and the JSON tree can both contain long conversations.
async fn prepare<T: Send + 'static>(
    state: &AppState,
    body: Bytes,
    seed: u64,
    parse: fn(&Json, u64) -> Result<(String, T), String>,
    check: fn(&dyn Engine, &ModelFile) -> Result<bool, String>,
    missing: &'static str,
) -> Result<(String, T, CheckedModel), Response> {
    let (env, engine) = (state.env.clone(), state.engine.clone());
    let task = tokio::task::spawn_blocking(move || {
        let json = serde_json::from_slice(&body)
            .map_err(|e| (StatusCode::BAD_REQUEST, format!("the body isn't JSON: {e}")))?;
        drop(body);
        let (model, req) = parse(&json, seed).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
        drop(json);
        let not_found = || (StatusCode::NOT_FOUND, format!("'{model}' {missing}"));
        let file = CheckedModel::resolve(&env.models, &model).ok_or_else(not_found)?;
        if !check(engine.as_ref(), &file.file).map_err(|e| (StatusCode::BAD_REQUEST, e))? {
            return Err(not_found());
        }
        Ok((model, req, file))
    });
    match task.await {
        Ok(Ok(r)) => Ok(r),
        Ok(Err((status, message))) => Err(error(status, message)),
        Err(e) => {
            tracing::error!("text request preparation failed: {e}");
            Err(error(StatusCode::INTERNAL_SERVER_ERROR, "text request preparation failed"))
        }
    }
}

/// Run a text request on the generator thread. Cancellation covers both queue time and generation.
async fn run_text<T: Send + 'static>(
    state: &AppState,
    size: usize,
    operation: &'static str,
    model: CheckedModel,
    generate: impl FnOnce(&dyn Engine, &mut dyn ProgressSink) -> EngineResult<T> + Send + 'static,
) -> Result<T, Response> {
    let flag = Arc::new(AtomicBool::new(false));
    let env = state.env.clone();
    let (tx, rx) = tokio::sync::oneshot::channel();
    let Some(_request) = state.queue.call_until_drop(size, flag.clone(), Box::new(move |engine| {
        let result = if flag.load(Ordering::SeqCst) {
            Err(EngineError::Interrupted)
        } else if !model.still_current(&env.models) {
            Err(EngineError::InvalidInput(format!("'{}' changed while queued, please retry", model.file.name)))
        } else {
            generate(engine, &mut CallSink(flag))
        };
        let _ = tx.send(result);
    })) else {
        return Err(error(StatusCode::TOO_MANY_REQUESTS, "engine queue full"));
    };
    match rx.await {
        Ok(Ok(reply)) => Ok(reply),
        Ok(Err(EngineError::Interrupted)) => Err(error(StatusCode::SERVICE_UNAVAILABLE, "interrupted")),
        Ok(Err(e @ (EngineError::Unsupported(_) | EngineError::InvalidInput(_)))) => Err(error(StatusCode::BAD_REQUEST, e.to_string())),
        Ok(Err(e)) => {
            tracing::error!("{operation} failed: {e:?}");
            Err(error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))
        }
        Err(_) => Err(error(StatusCode::INTERNAL_SERVER_ERROR, format!("{operation} stopped without a reply"))),
    }
}

pub async fn chat_completions(State(s): State<AppState>, body: Bytes) -> Response {
    let size = body.len();
    let id = uuid::Uuid::new_v4();
    const MISSING: &str = "isn't a text encoder this server can write text with (GET /v1/models lists them)";
    let check = |engine: &dyn Engine, file: &ModelFile| {
        let writes = engine.writes_text(file);
        if !writes && engine.is_tipo(file) {
            return Err(format!("'{}' is TIPO. Use POST /tipo to expand a prompt, or update the Expand Prompt extension.", file.name));
        }
        Ok(writes)
    };
    let (model, mut req, file) = match prepare(&s, body, id.as_u64_pair().0, parse, check, MISSING).await {
        Ok(r) => r,
        Err(response) => return response,
    };
    req.model = file.file.clone();
    let reply = match run_text(&s, size, "text generation", file, move |engine, sink| engine.generate_text(&req, sink)).await {
        Ok(reply) => reply,
        Err(response) => return response,
    };
    AxJson(json!({
        "id": format!("chatcmpl-{}", id.simple()),
        "object": "chat.completion",
        "created": seconds(),
        "model": model,
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": reply.text.trim() },
            "logprobs": null,
            "finish_reason": if reply.ended { "stop" } else { "length" },
        }],
        "usage": {
            "prompt_tokens": reply.prompt_tokens,
            "completion_tokens": reply.tokens,
            "total_tokens": u64::from(reply.prompt_tokens) + u64::from(reply.tokens),
        },
    }))
    .into_response()
}

/// Tokens TIPO writes when the request doesn't say: KGen's.
const TIPO_MAX_TOKENS: u64 = 512;
/// TIPO's context, prompt included.
const TIPO_CONTEXT: u64 = 4096;

/// A `/tipo` request's model name and the rest of it. `seed` is used when the request has none. The sampling defaults are
/// KGen's TIPO node's.
fn parse_tipo(body: &Json, seed: u64) -> Result<(String, TipoRequest), String> {
    let o = body.as_object().ok_or("the body isn't a JSON object")?;
    let mut sampling = TextSampling { temperature: 0.5, top_k: 80, top_p: 0.95, min_p: 0.05, repetition_penalty: 1.17, presence_penalty: 0.0, seed };
    let (mut model, mut prompt, mut caption, mut length, mut aspect_ratio, mut max_tokens) = (None, None, false, TipoLength::Long, None, TIPO_MAX_TOKENS);
    for (key, v) in o {
        if v.is_null() {
            continue;
        }
        let number = || v.as_f64().ok_or(format!("{key} must be a number"));
        let whole = || v.as_u64().ok_or(format!("{key} must be a whole number, 0 or more"));
        match key.as_str() {
            "model" => model = Some(v.as_str().ok_or("model must be a name")?.to_string()),
            "prompt" => prompt = Some(v.as_str().ok_or("prompt must be text")?.to_string()),
            "caption" => caption = v.as_bool().ok_or("caption must be true or false")?,
            "length" => {
                length = match v.as_str() {
                    Some("very_short") => TipoLength::VeryShort,
                    Some("short") => TipoLength::Short,
                    Some("long") => TipoLength::Long,
                    Some("very_long") => TipoLength::VeryLong,
                    _ => return Err("length must be very_short, short, long or very_long".into()),
                }
            }
            "aspect_ratio" => {
                let r = number()?;
                if !(r.is_finite() && r > 0.0) {
                    return Err("aspect_ratio must be above 0".into());
                }
                aspect_ratio = Some(r);
            }
            "max_tokens" => max_tokens = whole()?,
            "seed" => sampling.seed = v.as_i64().map(|s| s as u64).or(v.as_u64()).ok_or("seed must be a whole number")?,
            "temperature" => sampling.temperature = number()?,
            "top_p" => sampling.top_p = number()?,
            "top_k" => sampling.top_k = u32::try_from(whole()?).map_err(|_| "top_k is too large")?,
            "min_p" => sampling.min_p = number()?,
            "repetition_penalty" => sampling.repetition_penalty = number()?,
            _ => return Err(format!("{key} isn't something /tipo takes")),
        }
    }
    let model = model.ok_or("model is needed")?;
    let prompt = prompt.ok_or("prompt is needed")?;
    if max_tokens == 0 || max_tokens >= TIPO_CONTEXT {
        return Err(format!("max_tokens must be from 1 to {}", TIPO_CONTEXT - 1));
    }
    let model_file = ModelFile { folder: ModelFolder::TextEncoders, name: model.clone(), path: Default::default() };
    Ok((model, TipoRequest { model: model_file, prompt, caption, length, aspect_ratio, sampling, max_tokens: max_tokens as u32 }))
}

/// `POST /tipo`: TIPO's expansion of an image prompt (see [`TipoRequest`]). Takes `model` and `prompt`, and `caption`,
/// `length`, `aspect_ratio`, `max_tokens`, `seed`, `temperature`, `top_k`, `top_p`, `min_p` and `repetition_penalty`.
pub async fn tipo(State(s): State<AppState>, body: Bytes) -> Response {
    let size = body.len();
    const MISSING: &str = "isn't a TIPO model file (GET /tipo lists them)";
    let check = |engine: &dyn Engine, file: &ModelFile| Ok(engine.is_tipo(file));
    let seed = uuid::Uuid::new_v4().as_u64_pair().0;
    let (model, mut req, file) = match prepare(&s, body, seed, parse_tipo, check, MISSING).await {
        Ok(r) => r,
        Err(response) => return response,
    };
    req.model = file.file.clone();
    let reply = match run_text(&s, size, "TIPO", file, move |engine, sink| engine.tipo(&req, sink)).await {
        Ok(reply) => reply,
        Err(response) => return response,
    };
    AxJson(json!({
        "model": model,
        "text": reply.text,
        "tags": reply.tags,
        "caption": reply.caption,
        "finish_reason": if reply.ended { "stop" } else { "length" },
        "usage": { "prompt_tokens": reply.prompt_tokens, "completion_tokens": reply.tokens },
    }))
    .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn discovery_failure_is_distinct_from_an_empty_list() {
        let empty = model_response(|| json!({ "models": [] })).await;
        assert_eq!(empty.status(), StatusCode::OK);
        let failed = model_response(|| panic!("private failure details")).await;
        assert_eq!(failed.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let bytes = axum::body::to_bytes(failed.into_body(), 1024).await.unwrap();
        let body: Json = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["error"]["type"], "server_error");
        assert_eq!(body["error"]["message"], "text model discovery failed");
    }

    #[test]
    fn queued_model_detects_changes_even_at_the_same_path() {
        let root = std::env::temp_dir().join(format!("queued-text-{}", uuid::Uuid::new_v4()));
        let dir = root.join("text_encoders");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.bin");
        std::fs::write(&path, b"first").unwrap();
        let paths = crate::models::ModelPaths::new(vec![root.clone()]);
        let model = CheckedModel::resolve(&paths, "test.bin").unwrap();
        assert!(model.still_current(&paths));
        std::fs::write(&path, b"replacement").unwrap();
        assert!(!model.still_current(&paths));
        std::fs::remove_dir_all(root).unwrap();
        assert!(!model.still_current(&paths));
    }

    fn with(extra: Json) -> Result<(String, TextGenerateRequest), String> {
        let mut b = json!({ "model": "qwen3vl_4b.safetensors", "messages": [{ "role": "user", "content": "a lake" }] });
        b.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        parse(&b, 7)
    }

    #[test]
    fn tipo_requests_are_read() {
        let (model, r) = parse_tipo(&json!({ "model": "TIPO/model.safetensors", "prompt": "scenery, lake" }), 7).unwrap();
        assert_eq!((model.as_str(), r.prompt.as_str(), r.caption, r.length, r.aspect_ratio, r.max_tokens), ("TIPO/model.safetensors", "scenery, lake", false,
            TipoLength::Long, None, 512));
        assert_eq!((r.sampling.temperature, r.sampling.top_k, r.sampling.repetition_penalty, r.sampling.seed), (0.5, 80, 1.17, 7));
        let b = json!({ "model": "t", "prompt": "", "caption": true, "length": "very_short", "aspect_ratio": 0.75, "seed": 3, "max_tokens": 100, "temperature": 1 });
        let (_, r) = parse_tipo(&b, 7).unwrap();
        assert_eq!((r.caption, r.length, r.aspect_ratio, r.sampling.seed, r.max_tokens, r.sampling.temperature), (true, TipoLength::VeryShort, Some(0.75), 3,
            100, 1.0));
        for (b, named) in [
            (json!({ "prompt": "x" }), "model"),
            (json!({ "model": "t" }), "prompt"),
            (json!({ "model": "t", "prompt": "x", "length": "medium" }), "length"),
            (json!({ "model": "t", "prompt": "x", "aspect_ratio": 0 }), "aspect_ratio"),
            (json!({ "model": "t", "prompt": "x", "max_tokens": 5000 }), "max_tokens"),
            (json!({ "model": "t", "prompt": "x", "ban_tags": "a" }), "ban_tags"),
        ] {
            let e = parse_tipo(&b, 7).expect_err(&b.to_string());
            assert!(e.contains(named), "{b}: {e}");
        }
    }

    #[test]
    fn magic_prompt_requests_are_read() {
        // what SwarmUI's MagicPrompt sends an OpenAI API backend
        let b = json!({
            "model": "qwen3vl_4b.safetensors",
            "messages": [{ "role": "system", "content": "Enhance." }, { "role": "user", "content": "a lake" }],
            "temperature": 1.0, "max_tokens": 1000, "top_p": 0.9, "stream": false,
        });
        let (model, r) = parse(&b, 7).unwrap();
        assert_eq!(model, "qwen3vl_4b.safetensors");
        assert_eq!(r.turns.iter().map(|t| (t.role, t.text.as_str())).collect::<Vec<_>>(), [(ChatRole::System, "Enhance."), (ChatRole::User, "a lake")]);
        assert_eq!((r.max_tokens, r.sampling.temperature, r.sampling.top_p, r.sampling.seed), (1000, 1.0, 0.9, 7));
        // and what it leaves out keeps its default
        assert_eq!(r.sampling.top_k, TextSampling::default().top_k);
        assert_eq!(with(json!({ "seed": 5 })).unwrap().1.sampling.seed, 5);
    }

    #[test]
    fn thinking_is_asked_for_in_the_template_arguments() {
        let (_, r) = with(json!({})).unwrap();
        assert_eq!((r.thinking, r.max_tokens as u64), (false, MAX_TOKENS));
        let (_, r) = with(json!({ "chat_template_kwargs": { "enable_thinking": true } })).unwrap();
        assert_eq!((r.thinking, r.max_tokens as u64), (true, MAX_THINKING_TOKENS));
        let (_, r) = with(json!({ "chat_template_kwargs": { "enable_thinking": true }, "max_tokens": 50 })).unwrap();
        assert_eq!((r.thinking, r.max_tokens), (true, 50));
        assert!(!with(json!({ "chat_template_kwargs": { "enable_thinking": false } })).unwrap().1.thinking);
    }

    #[test]
    fn token_limit_aliases_must_agree() {
        for other in [json!(null), json!(64)] {
            let (_, req) = with(json!({"max_tokens":64, "max_completion_tokens":other})).unwrap();
            assert_eq!(req.max_tokens, 64);
        }
        assert!(with(json!({"max_tokens":64, "max_completion_tokens":128})).unwrap_err().contains("disagree"));
    }

    #[test]
    fn what_would_be_dropped_is_refused() {
        for (extra, named) in [
            (json!({ "stream": true }), "stream"),
            (json!({ "n": 2 }), "n = 2"),
            (json!({ "stop": ["\n"] }), "stop"),
            (json!({ "frequency_penalty": 0.5 }), "frequency_penalty"),
            (json!({ "tools": [{ "type": "function" }] }), "tools"),
            (json!({ "response_format": { "type": "json_object" } }), "response_format"),
            (json!({ "something_new": 1 }), "something_new"),
            (json!({ "messages": [{ "role": "tool", "content": "x" }] }), "tool"),
            (json!({ "messages": [{ "role": "user", "content": [{ "type": "image_url", "image_url": { "url": "data:," } }] }] }), "image_url"),
            (json!({ "messages": [{ "role": "system", "content": "x" }] }), "user message"),
            (json!({ "chat_template_kwargs": { "enable_thinking": "yes" } }), "enable_thinking"),
            (json!({ "chat_template_kwargs": { "preserve_thinking": true } }), "preserve_thinking"),
            (json!({ "max_tokens": 0 }), "max_tokens"),
            (json!({ "max_tokens": -1 }), "max_tokens"),
        ] {
            let e = with(extra.clone()).expect_err(&extra.to_string());
            assert!(e.contains(named), "{extra}: {e}");
        }
        with(json!({ "stop": null, "user": "me", "n": 1, "frequency_penalty": 0, "tools": [], "response_format": { "type": "text" } })).unwrap();
        let parts = json!({ "messages": [{ "role": "user", "content": [{ "type": "text", "text": "a " }, { "type": "text", "text": "lake" }] }] });
        assert_eq!(with(parts).unwrap().1.turns[0].text, "a lake");
    }
}
