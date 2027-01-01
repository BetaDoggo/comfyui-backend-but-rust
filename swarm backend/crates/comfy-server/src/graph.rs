//! Parsing and validating ComfyUI "API format" prompts:
//! `{ "<node id>": { "class_type": "...", "inputs": { "<name>": <literal> | ["<node id>", <slot>] } } }`.
//!
//! Validation mirrors `execution.validate_prompt` closely enough that SwarmUI's
//! error display (it pretty-prints the whole error JSON) reads the same.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};

use serde_json::{json, Map, Value as Json};

use crate::schema::{types_compatible, InputKind, InputSpec, NodeSchema};
use crate::todo::TodoCatalog;
use crate::value::Value;

#[derive(Clone, Debug)]
pub struct GraphNode {
    pub class_type: String,
    pub inputs: Map<String, Json>,
}

#[derive(Clone, Debug)]
pub struct PromptGraph {
    pub nodes: BTreeMap<String, GraphNode>,
}

pub enum InputRef<'a> {
    Link { node: String, slot: usize },
    Literal(&'a Json),
}

/// ComfyUI treats `[ "<id>", <int> ]` as a link; `null` as "not provided".
pub fn classify(v: &Json) -> Option<InputRef<'_>> {
    match v {
        Json::Null => None,
        Json::Array(a) if a.len() == 2 && (a[0].is_string() || a[0].is_number()) && a[1].is_u64() => {
            let node = match &a[0] {
                Json::String(s) => s.clone(),
                other => other.to_string(),
            };
            Some(InputRef::Link { node, slot: a[1].as_u64().unwrap() as usize })
        }
        other => Some(InputRef::Literal(other)),
    }
}

/// `{"error": {...}, "node_errors": {...}}`, returned with HTTP 400.
#[derive(Debug)]
pub struct PromptError {
    pub error: Json,
    pub node_errors: Json,
}

impl PromptError {
    fn simple(ty: &str, message: &str, details: &str) -> Self {
        Self { error: err_item(ty, message, details, json!({})), node_errors: json!({}) }
    }

    pub fn to_json(&self) -> Json {
        json!({ "error": self.error, "node_errors": self.node_errors })
    }
}

fn err_item(ty: &str, message: &str, details: &str, extra: Json) -> Json {
    json!({ "type": ty, "message": message, "details": details, "extra_info": extra })
}

pub fn parse(prompt: &Json) -> Result<PromptGraph, PromptError> {
    let obj = prompt.as_object().ok_or_else(|| PromptError::simple("invalid_prompt", "Invalid prompt", "prompt must be an object of nodes"))?;
    let mut nodes = BTreeMap::new();
    for (id, node) in obj {
        let class_type = node.get("class_type").and_then(Json::as_str);
        let Some(class_type) = class_type else {
            return Err(PromptError::simple(
                "invalid_prompt",
                &format!("Cannot execute because a node is missing the class_type property.: Node ID '#{id}'"),
                "",
            ));
        };
        let mut inputs = node.get("inputs").and_then(Json::as_object).cloned().unwrap_or_default();
        // V3 DynamicCombo values may come nested (`"format": {"format": "mp3", "quality": "V0"}`,
        // as SwarmUI sends SaveAudioAdvanced); flatten them to `"format"` / `"format.quality"`.
        // Other objects are values of their own (a `BOUNDING_BOX`, a `CURVE`, an editor's `{"__value__": [...]}`).
        let nested: Vec<(String, Map<String, Json>)> =
            inputs.iter().filter_map(|(k, v)| Some((k.clone(), v.as_object().filter(|o| o.contains_key(k))?.clone()))).collect();
        for (name, obj) in nested {
            inputs.remove(&name);
            for (k, v) in obj {
                inputs.insert(if k == name { name.clone() } else { format!("{name}.{k}") }, v);
            }
        }
        nodes.insert(id.clone(), GraphNode { class_type: class_type.to_string(), inputs });
    }
    Ok(PromptGraph { nodes })
}

/// Converts a literal JSON value per the input spec (the same coercions ComfyUI applies).
pub fn convert_literal(spec: &InputSpec, v: &Json) -> Result<Value, Json> {
    let name = spec.name.as_str();
    let bad_type = |want: &str| {
        err_item("invalid_input_type", &format!("Failed to convert an input value to a {want} value"), &format!("{name}, {v}"), json!({ "input_name": name, "received_value": v }))
    };
    // ComfyUI's editor wraps list values this way, so that they aren't read as links
    let v = v.get("__value__").unwrap_or(v);
    if spec.mixed_types().is_some() {
        return match v {
            Json::Bool(b) => Ok(Value::Bool(*b)),
            Json::String(s) => Ok(Value::Str(s.clone())),
            Json::Number(n) if n.is_f64() => n.as_f64().filter(|v| v.is_finite()).map(Value::Float).ok_or_else(|| bad_type("FLOAT")),
            Json::Number(n) => n.as_i64().map(Value::Int).ok_or_else(|| bad_type("INT")),
            _ => Err(bad_type("number")),
        };
    }
    let as_f64 = |v: &Json| v.as_f64().or_else(|| v.as_str().and_then(|s| s.trim().parse::<f64>().ok())).filter(|x| x.is_finite());
    match &spec.kind {
        InputKind::Int { min, max, .. } => {
            let n = match v {
                Json::String(s) => s.trim().parse::<i64>().ok(),
                Json::Number(n) if n.is_f64() => n.as_f64()
                    .filter(|f| f.fract() == 0.0 && *f >= i64::MIN as f64 && *f < -(i64::MIN as f64)).map(|f| f as i64),
                _ => v.as_i64(),
            }.ok_or_else(|| bad_type("INT"))?;
            if n < *min || n > *max {
                let (kind, detail) = if n < *min {
                    ("value_smaller_than_min", format!("Value {n} smaller than min of {min}"))
                } else {
                    ("value_bigger_than_max", format!("Value {n} bigger than max of {max}"))
                };
                return Err(err_item(kind, &detail, name, json!({ "input_name": name, "received_value": v })));
            }
            Ok(Value::Int(n))
        }
        InputKind::Float { min, max, .. } => {
            let f = as_f64(v).ok_or_else(|| bad_type("FLOAT"))?;
            range_check(name, f, *min, *max, v)?;
            Ok(Value::Float(f))
        }
        InputKind::String { .. } => Ok(Value::Str(match v {
            Json::String(s) => s.clone(),
            other => other.to_string(),
        })),
        InputKind::Boolean { .. } => match v {
            Json::Bool(b) => Ok(Value::Bool(*b)),
            Json::String(s) if s.eq_ignore_ascii_case("true") => Ok(Value::Bool(true)),
            Json::String(s) if s.eq_ignore_ascii_case("false") => Ok(Value::Bool(false)),
            _ => Err(bad_type("BOOLEAN")),
        },
        InputKind::DynamicCombo { options } => {
            let keys: Vec<String> = options.iter().map(|(k, _)| k.clone()).collect();
            convert_literal(&InputSpec { kind: InputKind::Combo { options: keys, default: None }, ..spec.clone() }, v)
        }
        InputKind::Combo { options, .. } => {
            let s = match v {
                Json::String(s) => s.clone(),
                Json::Number(n) => n.to_string(),
                Json::Bool(b) => b.to_string(),
                _ => return Err(bad_type("COMBO")),
            };
            let norm = s.replace('\\', "/");
            match options.iter().find(|o| **o == s || o.replace('\\', "/") == norm) {
                Some(o) => Ok(Value::Str(o.clone())),
                None => {
                    let shown: Vec<&String> = options.iter().take(50).collect();
                    Err(err_item(
                        "value_not_in_list",
                        "Value not in list",
                        &format!("{name}: '{s}' not in {shown:?}{}", if options.len() > 50 { " ..." } else { "" }),
                        json!({ "input_name": name, "input_config": spec.to_v1(), "received_value": v }),
                    ))
                }
            }
        }
        InputKind::Link(t) if spec.editor_widget() => Ok(match v {
            Json::String(s) => Value::Str(s.clone()),
            other => Value::json(t, other.clone()),
        }),
        InputKind::Link(t) | InputKind::Autogrow { item: _, prefix: t, .. } | InputKind::MatchType { allowed: t, .. } => Err(err_item(
            "bad_linked_input",
            "Bad linked input, must be a length-2 list of [node_id, slot_index]",
            &format!("{name} (expects a {t} link)"),
            json!({ "input_name": name, "received_value": v }),
        )),
    }
}

fn range_check(name: &str, val: f64, min: f64, max: f64, raw: &Json) -> Result<(), Json> {
    if val < min {
        return Err(err_item("value_smaller_than_min", &format!("Value {val} smaller than min of {min}"), &format!("{name}"), json!({ "input_name": name, "received_value": raw })));
    }
    if val > max {
        return Err(err_item("value_bigger_than_max", &format!("Value {val} bigger than max of {max}"), &format!("{name}"), json!({ "input_name": name, "received_value": raw })));
    }
    Ok(())
}

/// The ComfyUI type a widget input accepts when something is linked into it.
fn widget_link_type(spec: &InputSpec) -> &str {
    if let Some(types) = spec.mixed_types() {
        return types;
    }
    match &spec.kind {
        InputKind::Int { .. } => "INT",
        InputKind::Float { .. } => "FLOAT,INT",
        InputKind::String { .. } => "STRING",
        InputKind::Boolean { .. } => "BOOLEAN",
        InputKind::Combo { .. } | InputKind::DynamicCombo { .. } => "COMBO,STRING",
        InputKind::Link(t) => t,
        InputKind::Autogrow { .. } => "*",
        InputKind::MatchType { .. } => crate::schema::MATCH_TYPE,
    }
}

/// Validates the graph; returns the output node ids to execute.
pub fn validate(graph: &PromptGraph, schemas: &HashMap<String, NodeSchema>) -> Result<Vec<String>, PromptError> {
    resolve(graph.clone(), schemas).map(|(_, outputs)| outputs)
}

pub fn resolve(graph: PromptGraph, schemas: &HashMap<String, NodeSchema>) -> Result<(PromptGraph, Vec<String>), PromptError> {
    plan(graph, schemas).map(|p| (p.graph, p.outputs))
}

/// Validation and the worker walk exactly the same edges. Lazy switches can
/// skip part of this order, but never add a dependency that wasn't checked.
#[derive(Debug)]
pub(crate) struct Plan {
    pub graph: PromptGraph,
    pub outputs: Vec<String>,
    pub order: Vec<String>,
    pub uses: HashMap<String, usize>,
}

/// Ignore obsolete inputs before traversing dependencies. Keep the original JSON for history.
pub(crate) fn plan(mut graph: PromptGraph, schemas: &HashMap<String, NodeSchema>) -> Result<Plan, PromptError> {
    for node in graph.nodes.values_mut() {
        if let Some(schema) = schemas.get(&node.class_type) {
            let obsolete: Vec<_> = node.inputs.keys()
                .filter(|name| schema.resolve_input(name, &node.inputs).is_none())
                .cloned().collect();
            for name in obsolete {
                node.inputs.shift_remove(&name);
            }
        }
    }
    let missing: Vec<(&String, &GraphNode)> = graph.nodes.iter().filter(|(_, n)| !schemas.contains_key(&n.class_type)).collect();
    if let Some(&(id, node)) = missing.first() {
        let message = TodoCatalog::get()
            .message(missing.iter().map(|(_, n)| n.class_type.as_str()))
            .unwrap_or_else(|| format!("Node '{}' not found. The custom node may not be installed.", node.class_type));
        let mut e = PromptError::simple("missing_node_type", &message, &format!("Node ID '#{id}'"));
        e.error["extra_info"] = json!({ "node_id": id, "class_type": node.class_type });
        return Err(e);
    }
    let mut outputs: Vec<String> = graph.nodes.iter().filter(|(_, n)| schemas[&n.class_type].output_node).map(|(id, _)| id.clone()).collect();
    // SwarmUI stamps metadata on the images it receives after it, so it has to come first
    outputs.sort_by_key(|id| graph.nodes[id].class_type != crate::nodes::ADD_METADATA);
    if outputs.is_empty() {
        return Err(PromptError::simple("prompt_no_outputs", "Prompt has no outputs", ""));
    }

    let mut node_errors: Map<String, Json> = Map::new();
    let mut uses = HashMap::new();
    let (order, cycles) = traverse(&outputs, |id| {
        let sources = validate_inputs(&graph, schemas, id, &mut node_errors);
        for src in &sources {
            *uses.entry(src.clone()).or_default() += 1;
        }
        sources
    });
    for id in cycles {
        let error = err_item("dependency_cycle_detected", "Dependency cycle detected", &id, json!({}));
        let entry = node_errors.entry(id.clone()).or_insert_with(|| json!({
            "errors": [], "dependent_outputs": [], "class_type": graph.nodes[&id].class_type
        }));
        entry["errors"].as_array_mut().unwrap().push(error);
    }
    if !node_errors.is_empty() {
        for out in &outputs {
            for id in execution_order(&graph, std::slice::from_ref(out)) {
                if let Some(entry) = node_errors.get_mut(&id) {
                    entry["dependent_outputs"].as_array_mut().unwrap().push(json!(out));
                }
            }
        }
        let details: Vec<String> = node_errors
            .iter()
            .flat_map(|(id, e)| {
                e["errors"].as_array().cloned().unwrap_or_default().into_iter().map(move |x| format!("{}: {} ({})", id, x["message"].as_str().unwrap_or(""), x["details"].as_str().unwrap_or("")))
            })
            .collect();
        return Err(PromptError {
            error: err_item("prompt_outputs_failed_validation", "Prompt outputs failed validation", &details.join("\n"), json!({})),
            node_errors: Json::Object(node_errors),
        });
    }
    Ok(Plan { graph, outputs, order, uses })
}

fn validate_inputs(
    graph: &PromptGraph,
    schemas: &HashMap<String, NodeSchema>,
    id: &str,
    node_errors: &mut Map<String, Json>,
) -> Vec<String> {
    let node = &graph.nodes[id];
    let schema = &schemas[&node.class_type];
    let mut errors = Vec::new();
    let mut sources = Vec::new();

    for spec in &schema.inputs {
        // Autogrow groups arrive as `"{name}.{prefix}{i}"` members; required means at least `min` of them.
        if let InputKind::Autogrow { min, item, .. } = &spec.kind {
            let prefix = format!("{}.", spec.name);
            let count = node.inputs.iter().filter(|(k, v)| k.starts_with(&prefix) && classify(v).is_some()).count();
            if !spec.optional && *min > 0 && !item.optional && count < (*min).max(1) as usize {
                errors.push(err_item("required_input_missing", "Required input is missing", &spec.name, json!({ "input_name": spec.name })));
            }
            continue;
        }
        let provided = node.inputs.get(&spec.name).and_then(classify);
        if provided.is_none() && !spec.optional && !spec.is_widget() && !spec.editor_widget() {
            errors.push(err_item("required_input_missing", "Required input is missing", &spec.name, json!({ "input_name": spec.name })));
        }
    }
    for (name, raw) in &node.inputs {
        let Some(spec) = schema.resolve_input(name, &node.inputs) else { continue }; // ComfyUI ignores unknown inputs
        match classify(raw) {
            None => {}
            Some(InputRef::Literal(v)) => {
                if let Err(mut e) = convert_literal(&spec, v) {
                    // SwarmUI prints the whole error. Avoid burying a missing file
                    // under the complete dropdown of unrelated model names.
                    if e["type"] == "value_not_in_list" {
                        let folder = match name.as_str() {
                            "ckpt_name" => Some("Stable-Diffusion or checkpoints"),
                            "unet_name" => Some("diffusion_models or Stable-Diffusion"),
                            "clip_name" | "clip_name1" | "clip_name2" => Some("clip or text_encoders"),
                            "vae_name" => Some("VAE"),
                            "lora_name" => Some("Lora or loras"),
                            _ => None,
                        };
                        if let Some(folder) = folder {
                            let value = e["extra_info"]["received_value"].clone();
                            let action = format!("Check {folder} in your model folders, refresh the model list and select an available file.");
                            e = err_item("value_not_in_list", "Model file not found", &format!("{name} = {value}. {action}"),
                                json!({"input_name":name,"received_value":value,"code":"missing_model","action":action}));
                        }
                    }
                    errors.push(e);
                }
            }
            Some(InputRef::Link { node: src, slot }) => {
                let Some(src_node) = graph.nodes.get(&src) else {
                    errors.push(err_item("bad_linked_input", "Linked node does not exist", &format!("{name}: node '{src}'"), json!({ "input_name": name })));
                    continue;
                };
                let src_schema = &schemas[&src_node.class_type];
                let Some(out) = src_schema.outputs.get(slot) else {
                    errors.push(err_item("bad_linked_input", "Linked output slot does not exist", &format!("{name}: {}[{slot}]", src_node.class_type), json!({ "input_name": name })));
                    continue;
                };
                let want = widget_link_type(&spec);
                if !types_compatible(&out.ty, want) {
                    errors.push(err_item(
                        "return_type_mismatch",
                        "Return type mismatch between linked nodes",
                        &format!("{name}, received_type({}) mismatch input_type({want})", out.ty),
                        json!({ "input_name": name, "received_type": out.ty, "linked_node": [src, slot] }),
                    ));
                    continue;
                }
                sources.push(src);
            }
        }
    }
    if !errors.is_empty() {
        node_errors.insert(id.to_string(), json!({ "errors": errors, "dependent_outputs": [], "class_type": node.class_type }));
    }
    sources
}

/// The nodes that `node` still waits for, and, once there are none, the node as it runs. A switch (ComfyUI's lazy
/// inputs) first waits for its condition only, and then runs without the inputs that it doesn't choose.
pub fn ready_inputs<'a>(node: &'a GraphNode, results: &HashMap<String, Vec<Vec<Value>>>) -> (Vec<String>, Cow<'a, GraphNode>) {
    let missing = |node: &GraphNode, skip: Option<&str>| -> Vec<String> {
        let links = node.inputs.iter().filter(|(k, _)| skip.is_none_or(|lazy| !k.starts_with(lazy)));
        links
            .filter_map(|(_, v)| match classify(v) {
                Some(InputRef::Link { node, .. }) if !results.contains_key(&node) => Some(node),
                _ => None,
            })
            .collect()
    };
    let lazy = match node.class_type.as_str() {
        "ComfySwitchNode" => "on_",
        "BranchNode" => "autogrow.",
        _ => return (missing(node, None), Cow::Borrowed(node)),
    };
    let first = missing(node, Some(lazy));
    if !first.is_empty() {
        return (first, Cow::Borrowed(node));
    }
    // every value of a condition, which is a list when its node made one
    let values = |name: &str| -> Vec<Json> {
        match node.inputs.get(name).and_then(classify) {
            Some(InputRef::Literal(v)) => vec![v.get("__value__").unwrap_or(v).clone()],
            Some(InputRef::Link { node, slot }) => {
                let list = results.get(&node).and_then(|o| o.get(slot)).map(Vec::as_slice).unwrap_or_default();
                list.iter()
                    .map(|v| match v {
                        Value::Bool(b) => json!(b),
                        Value::Str(s) => json!(s),
                        v => v.as_json().cloned().unwrap_or_default(),
                    })
                    .collect()
            }
            None => Vec::new(),
        }
    };
    let chosen: Vec<String> = if lazy == "on_" {
        let on = |v: &Json| v == true || v.as_str().is_some_and(|s| s.eq_ignore_ascii_case("true"));
        let mut switch = values("switch");
        if switch.is_empty() {
            switch.push(json!(false));
        }
        switch.iter().map(|v| if on(v) { "on_true".into() } else { "on_false".into() }).collect()
    } else {
        let names = values("branch_names");
        let at = |b: &Json| names.iter().find_map(|n| n.as_array()?.iter().position(|n| n == b));
        values("branch").iter().filter_map(at).map(|i| format!("autogrow.branch{i}")).collect()
    };
    // Omitted branches can hold large literal inputs. Clone only the chosen inputs.
    let inputs = node.inputs.iter()
        .filter(|(key, _)| !key.starts_with(lazy) || chosen.contains(key))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    let selected = GraphNode { class_type: node.class_type.clone(), inputs };
    (missing(&selected, None), Cow::Owned(selected))
}

/// Depth-first postorder without a Rust call frame per graph node. Only
/// encountering a node on the active path indicates a cycle, not a shared input.
fn traverse(outputs: &[String], mut sources: impl FnMut(&str) -> Vec<String>) -> (Vec<String>, Vec<String>) {
    enum Visit { Enter(String), Leave(String) }
    let mut work: Vec<_> = outputs.iter().rev().cloned().map(Visit::Enter).collect();
    let mut active = HashSet::new();
    let mut seen = HashSet::new();
    let mut order = Vec::new();
    let mut cycles = Vec::new();
    while let Some(step) = work.pop() {
        match step {
            Visit::Enter(id) if active.contains(&id) => cycles.push(id),
            Visit::Enter(id) if seen.insert(id.clone()) => {
                active.insert(id.clone());
                let deps = sources(&id);
                work.push(Visit::Leave(id));
                work.extend(deps.into_iter().rev().map(Visit::Enter));
            }
            Visit::Enter(_) => {}
            Visit::Leave(id) => {
                active.remove(&id);
                order.push(id);
            }
        }
    }
    (order, cycles)
}

/// Topological execution order covering everything the given outputs depend on.
pub fn execution_order(graph: &PromptGraph, outputs: &[String]) -> Vec<String> {
    traverse(outputs, |id| {
        graph.nodes.get(id).into_iter().flat_map(|node| node.inputs.values()).filter_map(|raw| match classify(raw) {
            Some(InputRef::Link { node, .. }) => Some(node),
            _ => None,
        }).collect()
    }).0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{float, int, link, MAX_SEED};

    #[test]
    fn numeric_literals_preserve_precision_or_fail() {
        let seed = int("seed", 0, 0, MAX_SEED);
        for value in [json!("9007199254740993"), json!(9007199254740993u64)] {
            assert!(matches!(convert_literal(&seed, &value), Ok(Value::Int(9007199254740993))));
        }
        for value in [json!("NaN"), json!("inf"), json!(u64::MAX), json!(-1)] {
            assert!(convert_literal(&seed, &value).is_err(), "{value}");
        }
        assert!(convert_literal(&float("value", 0., 0., 1., 0.01), &json!("NaN")).is_err());
    }

    #[test]
    fn deep_graph_has_a_stable_order_and_reports_cycles_without_recursing() {
        let schemas = HashMap::from([
            ("Out".into(), NodeSchema::new("Out", "Out", "").input(link("x", "IMAGE")).output_node()),
            ("Step".into(), NodeSchema::new("Step", "Step", "").input(link("x", "IMAGE")).output("IMAGE", "image")),
            ("Src".into(), NodeSchema::new("Src", "Src", "").output("IMAGE", "image")),
        ]);
        let mut nodes = BTreeMap::new();
        nodes.insert("0".into(), GraphNode { class_type: "Src".into(), inputs: Map::new() });
        for i in 1..=12_000 {
            let class_type = if i == 12_000 { "Out" } else { "Step" };
            nodes.insert(i.to_string(), GraphNode {
                class_type: class_type.into(),
                inputs: Map::from_iter([("x".into(), json!([(i - 1).to_string(), 0]))]),
            });
        }
        let plan_ok = plan(PromptGraph { nodes }, &schemas).unwrap();
        assert!(plan_ok.order.iter().enumerate().all(|(i, id)| *id == i.to_string()));
        assert_eq!(plan_ok.order.len(), 12_001);
        let mut graph = plan_ok.graph;
        graph.nodes.get_mut("1").unwrap().inputs.insert("x".into(), json!(["11999", 0]));
        let error = plan(graph, &schemas).unwrap_err();
        assert_eq!(error.node_errors["11999"]["errors"][0]["type"], "dependency_cycle_detected");
        assert_eq!(error.node_errors["11999"]["dependent_outputs"], json!(["12000"]));
    }

    #[test]
    fn errors_only_name_reachable_outputs() {
        let schemas = HashMap::from([
            ("Out".into(), NodeSchema::new("Out", "Out", "").input(link("x", "IMAGE")).output_node()),
            ("Src".into(), NodeSchema::new("Src", "Src", "").input(int("count", 1, 0, 5)).output("IMAGE", "image")),
        ]);
        let graph = parse(&json!({
            "x":{"class_type":"Src","inputs":{"count":6}},
            "y":{"class_type":"Src","inputs":{"count":7}},
            "a":{"class_type":"Out","inputs":{"x":["x",0]}},
            "b":{"class_type":"Out","inputs":{"x":["y",0]}},
            "c":{"class_type":"Out","inputs":{"x":["x",0]}}
        })).unwrap();
        let errors = validate(&graph, &schemas).unwrap_err().node_errors;
        assert_eq!(errors["x"]["dependent_outputs"], json!(["a", "c"]));
        assert_eq!(errors["y"]["dependent_outputs"], json!(["b"]));
    }
}
