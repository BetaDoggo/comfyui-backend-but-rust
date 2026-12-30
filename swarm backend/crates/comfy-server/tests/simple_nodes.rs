//! ComfyUI's simple nodes against what ComfyUI's own code gave for the same inputs. The fixture, `simple_nodes.json`, is
//! written by `tools/snapshot_simple_nodes.py`.

use std::collections::HashMap;
use std::sync::Arc;

use base64::Engine as _;
use comfy_server::config::Config;
use comfy_server::env::ServerEnv;
use comfy_server::mock_engine::MockEngine;
use comfy_server::nodes::{EventSink, ExecContext, NodeInputs, NodeOutput, NodeRegistry};
use comfy_server::value::Value;
use serde_json::Value as Json;
use swarm_engine_api::{ImageBatch, Mask};

/// Cases where ours differs on purpose: the class, part of its inputs, and why.
const DIFFERENT: [(&str, &str, &str); 5] = [
    ("RegexExtract", "(x)?b", "a group that took no part is empty text here, where ComfyUI gives None or fails"),
    ("RegexExtract", "All Groups\",\"group_index\":2", "the same"),
    ("ComfyMathExpression", "10 ** 40", "whole numbers stop at 128 bits here"),
    ("LoadImageMask", "plain.png\",\"channel\":\"alpha", "without alpha the mask is the image's size here, not 64x64"),
    ("LoadImageOutput", "plain.png", "the same"),
];

struct Quiet;

impl EventSink for Quiet {
    fn progress(&mut self, _: &str, _: u32, _: u32) {}
    fn stage(&mut self, _: &str, _: &str, _: u32, _: u32) {}
    fn binary(&mut self, _: u32, _: Vec<u8>) {}
    fn interrupted(&self) -> bool {
        false
    }
}

fn bytes(v: &Json) -> Vec<u8> {
    base64::engine::general_purpose::STANDARD.decode(v.as_str().unwrap()).unwrap()
}

fn floats(v: &Json) -> Vec<f32> {
    bytes(v).chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}

fn scalar(v: &Json) -> Value {
    match v {
        Json::Bool(b) => Value::Bool(*b),
        Json::Number(n) if n.is_i64() => Value::Int(n.as_i64().unwrap()),
        Json::Number(n) => Value::Float(n.as_f64().unwrap()),
        Json::String(s) => Value::Str(s.clone()),
        other => panic!("unexpected {other}"),
    }
}

fn input(v: &Json, bank: &Json) -> Value {
    match v["t"].as_str() {
        None => scalar(v),
        Some("json") => Value::json(v["ty"].as_str().unwrap(), v["v"].clone()),
        Some(kind) => {
            let t = &bank[v["bank"].as_str().unwrap()];
            let s: Vec<u32> = t["shape"].as_array().unwrap().iter().map(|d| d.as_u64().unwrap() as u32).collect();
            match kind {
                "MASK" => Value::Mask(Mask { count: s[0], height: s[1], width: s[2], data: Arc::new(floats(&t["data"])) }),
                _ => Value::Image(ImageBatch::from_f32(s[0], s[1], s[2], s[3], floats(&t["data"]))),
            }
        }
    }
}

/// What differs between `got` and ComfyUI's `want`.
fn difference(got: &Value, want: &Json, tolerance: f64) -> Option<String> {
    let close = |a: f64, b: f64| a == b || (a - b).abs() <= tolerance * b.abs().max(1.0) || (a.is_nan() && b.is_nan());
    let (shape, data) = match got {
        Value::Image(b) => (vec![b.count, b.height, b.width, b.channels], (0..b.count).flat_map(|k| b.frame_f32(k).to_vec()).collect::<Vec<f32>>()),
        Value::Mask(m) => (vec![m.count, m.height, m.width], m.data.to_vec()),
        Value::Float(f) => return (!want.is_f64() || !close(*f, want.as_f64().unwrap())).then(|| format!("{f} instead of {want}")),
        Value::Int(i) => return (want.as_i64() != Some(*i)).then(|| format!("{i} instead of {want}")),
        Value::Bool(b) => return (want.as_bool() != Some(*b)).then(|| format!("{b} instead of {want}")),
        Value::Str(s) => return (want.as_str() != Some(s)).then(|| format!("{s:?} instead of {want}")),
        other => return (other.as_json() != Some(&want["v"])).then(|| format!("{:?} instead of {want}", other.as_json())),
    };
    if serde_json::json!(shape) != want["shape"] {
        return Some(format!("shape {shape:?} instead of {}", want["shape"]));
    }
    let expected = floats(&want["data"]);
    let stride = want["stride"].as_u64().unwrap() as usize;
    if stride == 0 || data.len().div_ceil(stride) != expected.len() {
        return Some(format!("{} samples for {} values at stride {stride}", expected.len(), data.len()));
    }
    let pairs = || data.iter().step_by(stride).zip(&expected);
    let off = pairs().filter(|(a, b)| !close(**a as f64, **b as f64)).count();
    let most = pairs().map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    (off > 0).then(|| format!("{off} of {} values differ, by up to {most}", expected.len()))
}

#[test]
fn simple_nodes_match_comfyui() {
    let fixture: Json = serde_json::from_str(include_str!("fixtures/simple_nodes.json")).unwrap();
    let dir = std::env::temp_dir().join(format!("comfy-simple-{}", uuid::Uuid::new_v4()));
    let cfg = Config::for_tests(&dir);
    let env = ServerEnv::from_config(&cfg).unwrap();
    for (name, data) in fixture["files"].as_object().unwrap() {
        std::fs::write(cfg.input_dir.join(name), bytes(data)).unwrap();
        std::fs::write(cfg.output_dir.join(name), bytes(data)).unwrap();
    }
    let engine = MockEngine::native_only(0);
    let nodes = NodeRegistry::native(&env);
    let mut failures = Vec::new();
    for case in fixture["cases"].as_array().unwrap() {
        let class = case["class"].as_str().unwrap();
        let (mut values, mut lists) = (HashMap::new(), HashMap::new());
        for (name, v) in case["inputs"].as_object().unwrap() {
            if v["t"] == "list" {
                let items: Vec<Value> = v["v"].as_array().unwrap().iter().map(|v| input(v, &fixture["bank"])).collect();
                values.insert(name.clone(), items[0].clone());
                lists.insert(name.clone(), items);
            } else {
                values.insert(name.clone(), input(v, &fixture["bank"]));
            }
        }
        let inputs = NodeInputs { node_id: "1".into(), class_type: class.into(), values, lists };
        let mut ctx = ExecContext { engine: &engine, env: &env, prompt_id: "p", node_id: "1".into(), events: &mut Quiet };
        let result = (nodes.get(class).unwrap_or_else(|| panic!("no {class}")).exec)(&inputs, &mut ctx);
        let mut fail = |what: String| {
            let inputs = case["inputs"].to_string();
            if !DIFFERENT.iter().any(|(c, part, _)| *c == class && inputs.contains(part)) {
                failures.push(format!("{class} {inputs}: {what}"));
            }
        };
        match (result, case["outputs"].as_array()) {
            (Err(_), None) => {}
            (Ok(_), None) => fail(format!("works, but ComfyUI says {}", case["error"])),
            (Err(e), Some(_)) => fail(format!("fails with {e}")),
            (Ok(NodeOutput { values, lists, .. }), Some(want)) => {
                for (slot, want) in want.iter().enumerate() {
                    let tolerance = case["tolerance"].as_f64().unwrap();
                    match (want["t"] == "list", lists.get(&slot)) {
                        (true, Some(got)) => {
                            let want = want["v"].as_array().unwrap();
                            if got.len() != want.len() {
                                fail(format!("output {slot} has {} items instead of {}", got.len(), want.len()));
                            }
                            got.iter().zip(want).filter_map(|(g, w)| difference(g, w, tolerance)).for_each(|d| fail(format!("output {slot}: {d}")));
                        }
                        (false, None) => difference(&values[slot], want, tolerance).into_iter().for_each(|d| fail(format!("output {slot}: {d}"))),
                        _ => fail(format!("output {slot} is a list in one of them only")),
                    }
                }
            }
        }
    }
    std::fs::remove_dir_all(&dir).ok();
    assert!(failures.is_empty(), "{} differ from ComfyUI:\n{}", failures.len(), failures.join("\n"));
}
