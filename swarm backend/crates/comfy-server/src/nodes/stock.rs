//! ComfyUI's own simple nodes: values, text, logic, pixels and lists, which need no engine. `stock_nodes.json` holds
//! their `/object_info` entries (and those of SwarmUI's `SwarmInput*`), written by `tools/snapshot_simple_nodes.py`.
//! The nodes themselves are in `text.rs`, `pixels.rs` and `lists.rs`, and are checked against ComfyUI's code by
//! `tests/simple_nodes.rs`.

use std::path::PathBuf;
use std::sync::OnceLock;

use serde_json::{Map, Value as Json};
use swarm_engine_api::ModelFolder;

use super::{input_err, ExecContext, NodeError, NodeInputs, NodeRegistry, NodeResult};
use crate::env::ServerEnv;
use crate::schema::{int, InputKind, NodeSchema};

fn entries() -> &'static Map<String, Json> {
    static ENTRIES: OnceLock<Map<String, Json>> = OnceLock::new();
    ENTRIES.get_or_init(|| serde_json::from_str(include_str!("stock_nodes.json")).expect("stock_nodes.json is invalid"))
}

/// The files of `dir`, newest first (as ComfyUI's `/internal/files` lists them), with `suffix` after each.
fn files(dir: &std::path::Path, suffix: &str) -> Vec<String> {
    let mut found: Vec<_> = std::fs::read_dir(dir)
        .map(|rd| rd.flatten().filter(|e| e.path().is_file()).map(|e| (e.metadata().and_then(|m| m.modified()).ok(), e.file_name().to_string_lossy().into_owned())).collect())
        .unwrap_or_default();
    found.sort_by(|a, b| b.cmp(a));
    found.into_iter().map(|(_, n)| format!("{n}{suffix}")).collect()
}

fn is_image(name: &str) -> bool {
    let name = name.to_lowercase();
    [".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"].iter().any(|e| name.ends_with(e))
}

fn schema(class: &str, env: &ServerEnv) -> NodeSchema {
    let mut s = NodeSchema::from_v1(class, &entries()[class]);
    let listed = match class {
        "LoadImageMask" | "SwarmInputImage" | "SwarmInputVideo" => {
            let mut all = files(&env.input_dir, "");
            all.sort();
            Some((if class == "SwarmInputVideo" { "video" } else { "image" }, all))
        }
        "LoadImageOutput" => Some(("image", files(&env.output_dir, " [output]").into_iter().filter(|n| is_image(n.trim_end_matches(" [output]"))).collect())),
        "SwarmInputCheckpoint" => Some(("value", env.models.list(ModelFolder::Checkpoints))),
        _ => None,
    };
    if let Some((name, list)) = listed {
        let input = s.inputs.iter_mut().find(|i| i.name == name).expect("stock_nodes.json has the input");
        if let Some(raw) = &mut input.raw_v1 {
            if raw[0].is_array() {
                raw[0] = list.clone().into();
            } else {
                raw[1]["options"] = list.clone().into();
            }
        }
        // SwarmUI fills `value` and leaves the file as it was in the editor, which may be gone
        input.kind = if class.starts_with("SwarmInput") && name != "value" { InputKind::String { default: String::new(), multiline: false } } else { InputKind::Combo { options: list, default: None } };
    }
    if class == "CustomCombo" {
        // its options are the editor's, so ComfyUI doesn't check the choice either
        s.inputs[0].kind = InputKind::String { default: String::new(), multiline: false };
        s.unlisted.push(int("index", 0, i64::MIN, i64::MAX).optional());
    }
    s
}

/// Registers `class` with its schema from `stock_nodes.json`.
pub fn add(r: &mut NodeRegistry, env: &ServerEnv, class: &'static str, exec: impl Fn(&NodeInputs, &mut ExecContext) -> NodeResult + Send + Sync + 'static) {
    r.add(env, move |env| schema(class, env), exec);
}

/// ComfyUI's `get_annotated_filepath`: a file of the input folder, or of the one `name` ends with (`"x.png [output]"`).
pub fn annotated_path(env: &ServerEnv, name: &str) -> Result<PathBuf, NodeError> {
    let (dir, name) = [(&env.output_dir, "[output]"), (&env.input_dir, "[input]"), (&env.temp_dir, "[temp]")]
        .into_iter()
        .find_map(|(d, tag)| Some((d, name.strip_suffix(tag)?.trim_end())))
        .unwrap_or((&env.input_dir, name));
    ServerEnv::safe_join(dir, "", name).ok_or_else(|| input_err("invalid file path"))
}

pub fn read_annotated(env: &ServerEnv, name: &str) -> Result<Vec<u8>, NodeError> {
    std::fs::read(annotated_path(env, name)?).map_err(|e| input_err(format!("can't read '{name}': {e}")))
}
