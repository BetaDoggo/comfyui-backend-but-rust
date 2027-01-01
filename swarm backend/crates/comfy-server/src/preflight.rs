//! Checks that need neither a generator nor a queue slot. A linked option
//! or a switch condition produced by another node is left to the executor.
use crate::env::ServerEnv;
use crate::graph::{self, InputRef, PromptError};
use crate::nodes::{NodeError, NodeRegistry};
use serde_json::{json, Value as Json};
use std::collections::{HashMap, HashSet};
use swarm_engine_api::{Engine, EngineError, ModelFolder};

pub fn model(env: &ServerEnv, engine: &dyn Engine, name: &str) -> Json {
    let name = name.replace('\\', "/");
    let file = [ModelFolder::Checkpoints, ModelFolder::DiffusionModels]
        .into_iter()
        .find_map(|f| env.models.list(f).iter().any(|n| n == &name).then(|| env.models.resolve(f, &name)).flatten());
    let Some(file) = file else {
        return json!({"status":"missing", "message":"Model not found. Check SwarmUI's model folders and refresh the model list."});
    };
    let info = match engine.inspect_model(&file) {
        Ok(Some(info)) => info,
        Ok(None) => return json!({"status":"unknown", "message":"This engine cannot check model headers."}),
        Err(e) => {
            return json!({"status":"unsupported", "message":format!("{e}. Choose another checkpoint or use a compatible ComfyUI backend.")})
        }
    };
    let missing: Vec<_> = info
        .defaults
        .iter()
        .copied()
        .filter(|path| {
            let Some((dir, name)) = path.split_once('/') else { return true };
            let folder = match dir {
                "clip" | "text_encoders" => ModelFolder::TextEncoders,
                "VAE" | "vae" => ModelFolder::Vae,
                _ => return true,
            };
            env.models.resolve(folder, name).is_none()
        })
        .collect();
    let mut messages = vec![format!("{} header recognized.", info.family)];
    if !missing.is_empty() {
        messages.push(format!(
            "Missing defaults: {}. Select compatible replacements or check your model folders.",
            missing.join(", ")
        ));
    }
    if let Some(ext) = info.extension {
        messages.push(format!("Requires the {ext} extension. Install with --extension {ext}."));
    }
    messages.extend(info.notes.iter().map(|s| s.to_string()));
    json!({"family":info.family, "status":if messages.len() == 1 { "recognized" } else { "check" },
        "missing": missing, "extension":info.extension, "message":messages.join(" ")})
}

pub fn workflow(plan: &graph::Plan, reg: &NodeRegistry, env: &ServerEnv, engine: &dyn Engine) -> Result<(), PromptError> {
    let mut pending = plan.outputs.clone();
    let mut seen = HashSet::new();
    let empty = HashMap::new();
    let mut errors = serde_json::Map::new();
    let mut details = Vec::new();
    while let Some(id) = pending.pop() {
        if !seen.insert(id.clone()) {
            continue;
        }
        let node = &plan.graph.nodes[&id];
        let (needed, _) = graph::ready_inputs(node, &empty);
        pending.extend(needed);
        let class = node.class_type.as_str();
        let mut issues = Vec::new();
        let mut issue = |kind: &str, input: &str, reason: String, action: String| {
            let message = format!("#{id} {class}: {reason}. {action}");
            details.push(message.clone());
            issues.push(json!({"type":kind,"message":message,"details":reason,
                "extra_info":{"input_name":input,"action":action}}));
        };
        if let Some(reason) = reg.refused.get(class) {
            issue("unsupported_node", "", reason.clone(), format!("Remove {class} or select a compatible ComfyUI backend."));
        } else {
            for (key, raw) in &node.inputs {
                let Some(InputRef::Literal(value)) = graph::classify(raw) else { continue };
                let value = value.get("__value__").unwrap_or(value);
                let option = match value {
                    Json::String(s) => s.as_str(),
                    Json::Bool(true) => "true",
                    Json::Bool(false) => "false",
                    _ => continue,
                };
                if let Some(map) = reg.refused_options.get(class).and_then(|fields| fields.get(key)) {
                    let choice = if option.eq_ignore_ascii_case("true") { "true" } else { option };
                    if let Some(why) = map.get(choice).and_then(Json::as_str) {
                        issue(
                            "unsupported_option",
                            key,
                            format!("{key} = {option}: {why}"),
                            format!("Change {key} or use a compatible ComfyUI backend."),
                        );
                    }
                }
                let folder = match (class, key.as_str()) {
                    ("CheckpointLoaderSimple", "ckpt_name") => ModelFolder::Checkpoints,
                    ("UNETLoader", "unet_name") => ModelFolder::DiffusionModels,
                    _ => continue,
                };
                if let Some(file) = env.models.resolve(folder, option) {
                    match engine.inspect_model(&file) {
                        Err(e) => issue(
                            "unsupported_model",
                            key,
                            e.to_string(),
                            "Choose a compatible checkpoint or switch to ComfyUI.".into(),
                        ),
                        Ok(Some(info)) => {
                            let Some(ext) = info.extension else { continue };
                            issue(
                                "requires_extension",
                                key,
                                format!("{} needs its own workflow", info.family),
                                format!("Install --extension {ext} and regenerate the workflow."),
                            );
                        }
                        _ => {}
                    }
                } else {
                    issue(
                        "missing_model",
                        key,
                        format!("Cannot find {option}"),
                        "Refresh the model list and select an available file.".into(),
                    );
                }
            }
        }
        if !issues.is_empty() {
            errors.insert(id, json!({"class_type":class,"errors":issues,"dependent_outputs":[]}));
        }
    }
    if errors.is_empty() {
        return Ok(());
    }
    Err(PromptError {
        error: json!({"type":"workflow_incompatible","message":details[0],"details":details.join("\n"),"extra_info":{}}),
        node_errors: Json::Object(errors),
    })
}

// Keep the original reason in history. SwarmUI also displays exception_message alone.
pub fn recovery(e: &NodeError) -> Option<(&'static str, &'static str)> {
    let msg = format!("{e:#}").to_ascii_lowercase();
    #[cfg(feature = "native")]
    let oom = match e {
        NodeError::Engine(EngineError::Internal(err)) | NodeError::Other(err) => native_engine::is_out_of_memory(err),
        _ => false,
    };
    #[cfg(not(feature = "native"))]
    let oom = false;
    if oom || msg.contains("cuda")
        && (msg.contains("out of memory") || msg.contains("out_of_memory") || msg.contains("memory allocation"))
    {
        Some(("vram", "Free VRAM on other backends or reduce the resolution, batch size or frame count."))
    } else if msg.contains("ffmpeg") && (msg.contains("not found") || msg.contains("no such file") || msg.contains("cannot find"))
    {
        Some(("ffmpeg", "Set --ffmpeg to the executable in ExtraArgs and restart the backend."))
    } else if msg.contains("model file") && msg.contains("not found") {
        Some(("missing_model", "Check SwarmUI's model folders, refresh the list and select an available file."))
    } else if matches!(e, NodeError::Engine(EngineError::Unsupported(_))) {
        Some(("unsupported", "Remove the unsupported setting or select a compatible ComfyUI backend."))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovery_identifies_common_failures_and_leaves_unrelated_errors_alone() {
        for (text, expected) in [
            ("CUDA_ERROR_OUT_OF_MEMORY", Some("vram")),
            ("running ffmpeg: No such file or directory", Some("ffmpeg")),
            ("model file not found: sample.safetensors", Some("missing_model")),
            ("ffmpeg failed: unsupported codec", None),
            ("CUDA invalid argument", None),
        ] {
            assert_eq!(recovery(&NodeError::Input(text.into())).map(|r| r.0), expected);
        }
        let unsupported = NodeError::Engine(EngineError::Unsupported("unsupported sampler".into()));
        assert_eq!(recovery(&unsupported).unwrap().0, "unsupported");
    }
}
