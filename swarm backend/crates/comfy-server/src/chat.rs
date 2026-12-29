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
    ChatRole, ChatTurn, EngineError, ModelFile, ModelFolder, PreviewImage, ProgressSink, TextGenerateRequest, TextSampling, TipoLength, TipoRequest,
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

/// `GET /v1/models`: the text encoders that can write text. TIPO's files aren't among them: see [`tipo_models`].
pub async fn models(State(s): State<AppState>) -> AxJson<Json> {
    let found = tokio::task::spawn_blocking(move || -> Vec<(ModelFile, bool)> {
        let engine = s.engine.as_ref();
        text_models(&s.env, |f| engine.writes_text(f)).into_iter().map(|f| { let thinks = engine.thinks(&f); (f, thinks) }).collect()
    });
    let found = found.await.unwrap_or_default();
    // "thinking" isn't OpenAI's: whether the model takes enable_thinking
    let list: Vec<Json> =
        found.iter().map(|(f, thinks)| json!({ "id": f.name, "object": "model", "created": 0, "owned_by": "comfy-rust", "thinking": thinks })).collect();
    AxJson(json!({ "object": "list", "data": list }))
}

/// `GET /tipo`: TIPO's model files, for `POST /tipo`.
pub async fn tipo_models(State(s): State<AppState>) -> AxJson<Json> {
    let found = tokio::task::spawn_blocking(move || text_models(&s.env, |f| s.engine.is_tipo(f)));
    let names: Vec<String> = found.await.unwrap_or_default().into_iter().map(|f| f.name).collect();
    AxJson(json!({ "models": names }))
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
            "max_tokens" | "max_completion_tokens" => max_tokens = Some(whole()?),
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

/// Dropped with the request's future, which happens early when the client disconnects.
struct Gone(Arc<AtomicBool>);

impl Drop for Gone {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

pub async fn chat_completions(State(s): State<AppState>, body: Bytes) -> Response {
    let size = body.len();
    let body: Json = match serde_json::from_slice(&body) {
        Ok(b) => b,
        Err(e) => return error(StatusCode::BAD_REQUEST, format!("the body isn't JSON: {e}")),
    };
    let id = uuid::Uuid::new_v4();
    let (model, mut req) = match parse(&body, id.as_u64_pair().0) {
        Ok(r) => r,
        Err(e) => return error(StatusCode::BAD_REQUEST, e),
    };
    let (env, engine) = (s.env.clone(), s.engine.clone());
    let name = model.clone();
    let file = tokio::task::spawn_blocking(move || {
        let f = env.models.resolve(ModelFolder::TextEncoders, &name);
        f.map(|f| (engine.writes_text(&f), engine.is_tipo(&f), f))
    });
    match file.await {
        Ok(Some((true, _, f))) => req.model = f,
        Ok(Some((false, true, _))) => {
            let why = "TIPO isn't a chat model: it only adds tags (and a caption) to a prompt, through POST /tipo, as the Expand Prompt button sends it \
                (an Expand Prompt extension from before TIPO sends it here instead: update it)";
            return error(StatusCode::BAD_REQUEST, format!("'{model}' is {why}"));
        }
        _ => return error(StatusCode::NOT_FOUND, format!("'{model}' isn't a text encoder this server can write text with (GET /v1/models lists them)")),
    }
    let gone = Gone(Arc::new(AtomicBool::new(false)));
    let flag = gone.0.clone();
    let (tx, rx) = tokio::sync::oneshot::channel();
    if !s.queue.call(size, Box::new(move |engine| {
        // the client may have left while other work ran
        let r = if flag.load(Ordering::SeqCst) { Err(EngineError::Interrupted) } else { engine.generate_text(&req, &mut CallSink(flag)) };
        let _ = tx.send(r);
    })) {
        return error(StatusCode::TOO_MANY_REQUESTS, "engine queue full");
    }
    let reply = match rx.await {
        Ok(Ok(r)) => r,
        Ok(Err(EngineError::Interrupted)) => return error(StatusCode::SERVICE_UNAVAILABLE, "interrupted"),
        Ok(Err(e @ (EngineError::Unsupported(_) | EngineError::InvalidInput(_)))) => return error(StatusCode::BAD_REQUEST, e.to_string()),
        Ok(Err(e)) => {
            tracing::error!("text generation failed: {e:?}");
            return error(StatusCode::INTERNAL_SERVER_ERROR, format!("{e}"));
        }
        Err(_) => return error(StatusCode::INTERNAL_SERVER_ERROR, "text generation stopped without a reply"),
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
            "total_tokens": reply.prompt_tokens + reply.tokens,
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
    let body: Json = match serde_json::from_slice(&body) {
        Ok(b) => b,
        Err(e) => return error(StatusCode::BAD_REQUEST, format!("the body isn't JSON: {e}")),
    };
    let (model, mut req) = match parse_tipo(&body, uuid::Uuid::new_v4().as_u64_pair().0) {
        Ok(r) => r,
        Err(e) => return error(StatusCode::BAD_REQUEST, e),
    };
    let (env, engine) = (s.env.clone(), s.engine.clone());
    let name = model.clone();
    let file = tokio::task::spawn_blocking(move || env.models.resolve(ModelFolder::TextEncoders, &name).filter(|f| engine.is_tipo(f)));
    match file.await {
        Ok(Some(f)) => req.model = f,
        _ => return error(StatusCode::NOT_FOUND, format!("'{model}' isn't a TIPO model file (GET /tipo lists them)")),
    }
    let gone = Gone(Arc::new(AtomicBool::new(false)));
    let flag = gone.0.clone();
    let (tx, rx) = tokio::sync::oneshot::channel();
    if !s.queue.call(size, Box::new(move |engine| {
        let r = if flag.load(Ordering::SeqCst) { Err(EngineError::Interrupted) } else { engine.tipo(&req, &mut CallSink(flag)) };
        let _ = tx.send(r);
    })) {
        return error(StatusCode::TOO_MANY_REQUESTS, "engine queue full");
    }
    let reply = match rx.await {
        Ok(Ok(r)) => r,
        Ok(Err(EngineError::Interrupted)) => return error(StatusCode::SERVICE_UNAVAILABLE, "interrupted"),
        Ok(Err(e @ (EngineError::Unsupported(_) | EngineError::InvalidInput(_)))) => return error(StatusCode::BAD_REQUEST, e.to_string()),
        Ok(Err(e)) => {
            tracing::error!("TIPO failed: {e:?}");
            return error(StatusCode::INTERNAL_SERVER_ERROR, format!("{e}"));
        }
        Err(_) => return error(StatusCode::INTERNAL_SERVER_ERROR, "TIPO stopped without a reply"),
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
