//! Map linked values and list inputs to a single node invocation.
use super::*;
use crate::nodes::NodeInputs;
use crate::schema::InputKind;

impl Executor {
    /// How many times a node runs: once for an `INPUT_IS_LIST` node, else once per item of its
    /// longest linked list (0 when one is empty, as ComfyUI skips the node then).
    pub(super) fn runs(node: &graph::GraphNode, schema: &NodeSchema, results: &Results) -> usize {
        if schema.is_input_list {
            return 1;
        }
        let mut runs = 1;
        for raw in node.inputs.values() {
            let Some(InputRef::Link { node: src, slot }) = classify(raw) else { continue };
            if let Some(items) = results.get(&src).and_then(|outputs| outputs.get(slot)) {
                if items.is_empty() {
                    return 0;
                }
                runs = runs.max(items.len());
            }
        }
        runs
    }

    /// The node's inputs for run `run`: item `run` of each linked list (or its last), or whole lists
    /// for an `INPUT_IS_LIST` node.
    pub(super) fn resolve_inputs(
        &self,
        id: &str,
        node: &graph::GraphNode,
        schema: &NodeSchema,
        results: &Results,
        run: usize,
    ) -> Result<NodeInputs, NodeError> {
        let mut values = HashMap::new();
        let mut lists = HashMap::new();
        for (name, raw) in &node.inputs {
            let Some(spec) = schema.resolve_input(name, &node.inputs) else { continue };
            match classify(raw) {
                None => {}
                Some(InputRef::Literal(v)) => {
                    let val = graph::convert_literal(&spec, v).map_err(|e| NodeError::Input(e["details"].as_str().unwrap_or("bad input").to_string()))?;
                    if schema.is_input_list {
                        lists.insert(name.clone(), vec![val.clone()]);
                    }
                    values.insert(name.clone(), val);
                }
                Some(InputRef::Link { node: src, slot }) => {
                    let list = results
                        .get(&src)
                        .and_then(|o| o.get(slot))
                        .ok_or_else(|| NodeError::Input(format!("input '{name}' links to {src}[{slot}] which produced no value")))?;
                    if list.is_empty() {
                        if !schema.is_input_list {
                            return Err(NodeError::Input(format!("empty input list for '{name}'")));
                        }
                        lists.insert(name.clone(), Vec::new());
                        continue;
                    }
                    let value = &list[run.min(list.len() - 1)];
                    let check = |v: &Value| -> Result<(), NodeError> {
                        if spec.mixed_types().is_some() {
                            return Ok(());
                        }
                        let literal = match (&spec.kind, v) {
                            (InputKind::Int { .. } | InputKind::Float { .. }, Value::Int(i)) => json!(i),
                            (InputKind::Int { .. } | InputKind::Float { .. }, Value::Float(f)) => json!(f),
                            _ => return Ok(()),
                        };
                        graph::convert_literal(&spec, &literal).map(|_| ()).map_err(|e| {
                            let message = e["message"].as_str().unwrap_or("bad input");
                            NodeError::Input(format!("{name}: {message}"))
                        })
                    };
                    if schema.is_input_list {
                        list.iter().try_for_each(check)?;
                    } else {
                        check(value)?;
                    }
                    values.insert(name.clone(), value.clone());
                    if schema.is_input_list {
                        lists.insert(name.clone(), list.clone());
                    }
                }
            }
        }
        for spec in &schema.inputs {
            if !values.contains_key(&spec.name) && !lists.contains_key(&spec.name) {
                if let Some(d) = spec.default_json() {
                    if let Ok(v) = graph::convert_literal(spec, &d) {
                        values.insert(spec.name.clone(), v);
                    }
                }
            }
            // Defaults for the chosen DynamicCombo option's sub-inputs (`"name.sub"`).
            if let (InputKind::DynamicCombo { options }, Some(Value::Str(chosen))) = (&spec.kind, values.get(&spec.name).cloned()) {
                for sub in options.iter().filter(|(k, _)| *k == chosen).flat_map(|(_, inputs)| inputs) {
                    let key = format!("{}.{}", spec.name, sub.name);
                    if let (false, Some(d)) = (values.contains_key(&key), sub.default_json()) {
                        if let Ok(v) = graph::convert_literal(sub, &d) {
                            values.insert(key, v);
                        }
                    }
                }
            }
        }
        Ok(NodeInputs { node_id: id.to_string(), class_type: node.class_type.clone(), values, lists })
    }
}
