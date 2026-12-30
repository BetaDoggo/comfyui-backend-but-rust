//! Runs queued prompts on the worker thread, emitting the same websocket event
//! sequence ComfyUI does:
//!
//! `execution_start` → `execution_cached` → (`executing` → `progress`* → binary* → `executed`?)*
//! → `execution_success` | `execution_error` | `execution_interrupted` → `executing {node: null}`
//!
//! SwarmUI keys off `executing` with a null node to stop listening and fetch `/history`,
//! where it looks for `execution_error` in `status.messages`.
//!
//! Every output slot holds a list of values, one item unless a node made more, with ComfyUI's
//! list semantics: an `output_is_list` slot holds the items the node returned, a node fed lists runs
//! once per item of its longest input list (shorter lists repeat their last item) and its outputs
//! collect one item per run, and an `INPUT_IS_LIST` node runs once with every input's whole list.
//! Of a switch's inputs, only the chosen one runs, as with ComfyUI's lazy inputs.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{json, Map, Value as Json};
use swarm_engine_api::Engine;

use crate::env::ServerEnv;
use crate::graph::{self, classify, InputRef};
use crate::nodes::{EventSink, ExecContext, NodeError, NodeInputs, NodeRegistry};
use crate::queue::{FreeRequest, HistoryEntry, PromptQueue, QueueItem, SharedHistory, Work};
use crate::schema::{InputKind, NodeSchema};
use crate::value::Value;
use crate::ws::Hub;

fn panic_message(p: &Box<dyn std::any::Any + Send>) -> String {
    p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned()).unwrap_or_else(|| "panic".into())
}

/// How long the engine waits for work before it gives VRAM back; IDLE_RELEASE_SECS, 0 to never.
fn idle_after() -> Option<Duration> {
    let secs = std::env::var("IDLE_RELEASE_SECS").ok().and_then(|s| s.parse().ok()).unwrap_or(300);
    (secs > 0).then_some(Duration::from_secs(secs))
}

/// The `ui` of a node that ran once per item: its lists joined, as ComfyUI merges them.
fn merge_ui(prev: Json, next: Json) -> Json {
    match (prev, next) {
        (Json::Object(mut a), Json::Object(b)) => {
            for (k, v) in b {
                match (a.get_mut(&k), v) {
                    (Some(Json::Array(x)), Json::Array(y)) => x.extend(y),
                    (_, v) => {
                        a.insert(k, v);
                    }
                }
            }
            Json::Object(a)
        }
        (_, next) => next,
    }
}

fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

type Results = HashMap<String, Vec<Vec<Value>>>;

/// Release values after the last possible use. A lazy branch can be skipped
/// entirely, in which case its own input links no longer count as consumers.
/// Output nodes still run independently, even when a switch skips their link.
fn release_inputs(
    id: &str,
    graph: &graph::PromptGraph,
    schemas: &HashMap<String, NodeSchema>,
    uses: &mut HashMap<String, usize>,
    results: &mut Results,
) {
    let mut pending = vec![&graph.nodes[id]];
    while let Some(node) = pending.pop() {
        for raw in node.inputs.values() {
            let Some(InputRef::Link { node: src, .. }) = classify(raw) else { continue };
            let Some(remaining) = uses.get_mut(&src) else { continue };
            *remaining -= 1;
            if *remaining != 0 {
                continue;
            }
            uses.remove(&src);
            if let Some(slots) = results.get_mut(&src) {
                // Keep a completion marker for repeated edges and independently scheduled outputs.
                slots.clear();
            } else {
                let skipped = &graph.nodes[&src];
                if !schemas[&skipped.class_type].output_node {
                    pending.push(skipped);
                }
            }
        }
    }
}

pub struct Executor {
    pub registry: Arc<NodeRegistry>,
    pub engine: Arc<dyn Engine>,
    pub env: Arc<ServerEnv>,
    pub queue: Arc<PromptQueue>,
    pub hub: Arc<Hub>,
    /// Loader outputs reused across prompts, keyed by class + literal inputs.
    cache: Mutex<HashMap<String, Vec<Value>>>,
    catalog_generation: Mutex<Option<u64>>,
    adapters: crate::models::AdapterFiles,
}

struct PromptEvents<'a> {
    hub: &'a Hub,
    queue: &'a PromptQueue,
    sid: Option<String>,
    prompt_id: String,
}

impl EventSink for PromptEvents<'_> {
    fn progress(&mut self, node: &str, value: u32, max: u32) {
        self.hub.send_json("progress", json!({ "value": value, "max": max, "prompt_id": self.prompt_id, "node": node }), self.sid.as_deref());
    }

    fn stage(&mut self, node: &str, name: &str, value: u32, max: u32) {
        let data = json!({ "stage": name, "value": value, "max": max, "prompt_id": self.prompt_id, "node": node });
        self.hub.send_json("comfy_rust_stage", data, self.sid.as_deref());
    }

    fn binary(&mut self, event: u32, payload: Vec<u8>) {
        self.hub.send_binary(event, &payload, self.sid.as_deref());
    }

    fn media_frame(&mut self, event: u32, format: u32, bytes: &[u8], preview: bool) {
        self.hub.send_media(event, format, bytes, self.sid.as_deref(), preview);
    }

    fn preview_frame(&mut self, event: u32, payload: Vec<u8>) {
        self.hub.send_preview(event, &payload, self.sid.as_deref());
    }

    fn interrupted(&self) -> bool {
        self.queue.is_interrupted()
    }
}

impl Executor {
    pub fn new(registry: Arc<NodeRegistry>, engine: Arc<dyn Engine>, env: Arc<ServerEnv>, queue: Arc<PromptQueue>, hub: Arc<Hub>) -> Self {
        Self { registry, engine, env, queue, hub, cache: Mutex::new(HashMap::new()), catalog_generation: Mutex::new(None), adapters: Default::default() }
    }

    fn recover(&self, operation: impl FnOnce()) {
        if let Err(p) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(operation)) {
            self.cache.lock().unwrap_or_else(|e| e.into_inner()).clear();
            tracing::error!("engine worker recovered: {}", panic_message(&p));
        }
    }

    // Text calls and graph jobs share the same resident encoders. Both must
    // observe file replacements before using a model cached by its path.
    fn execution_env(&self) -> ServerEnv {
        let started = std::time::Instant::now();
        let env = ServerEnv { models: self.env.models.catalog(Some(self.adapters.clone())), ..(*self.env).clone() };
        let generation = env.models.generation();
        let previous = *self.catalog_generation.lock().unwrap();
        if previous.is_some() && (previous != generation || self.adapters.changed(&self.env.models)) {
            tracing::debug!(reason = if previous != generation { "model catalog" } else { "used adapter" }, "invalidating resident models");
            self.adapters.clear();
            self.cache.lock().unwrap_or_else(|e| e.into_inner()).clear();
            self.engine.free_memory(true, true);
        }
        *self.catalog_generation.lock().unwrap() = generation;
        tracing::debug!(elapsed_us = started.elapsed().as_micros() as u64, "catalog validation complete");
        env
    }

    /// Runs on the dedicated worker until the router shuts down.
    pub fn run_forever(&self) {
        let mut wait = None;
        loop {
            match self.queue.next_shared_work(wait) {
                None => {
                    self.recover(|| self.engine.idle());
                    wait = None;
                }
                Some(Work::Shutdown) => break,
                Some(Work::Free(FreeRequest { unload_models, free_memory })) => {
                    if unload_models {
                        self.adapters.clear();
                        self.cache.lock().unwrap_or_else(|e| e.into_inner()).clear();
                    }
                    self.recover(|| self.engine.free_memory(unload_models, free_memory));
                }
                Some(Work::Call(call)) => {
                    self.recover(|| {
                        self.execution_env();
                        call(self.engine.as_ref());
                    });
                    wait = idle_after();
                }
                Some(Work::Prompt(item)) => {
                    let entry = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.run_shared_prompt(&item))).unwrap_or_else(|p| {
                        self.cache.lock().unwrap_or_else(|e| e.into_inner()).clear();
                        let reason = panic_message(&p);
                        tracing::error!("prompt {} failed: {reason}", item.prompt_id);
                        let data = json!({ "prompt_id": item.prompt_id, "node_id": "", "node_type": "", "executed": [],
                            "exception_message": reason, "exception_type": "RuntimeError", "traceback": [],
                            "current_inputs": {}, "current_outputs": {}, "timestamp": now_ms() });
                        self.hub.send_json("execution_error", data.clone(), item.client_id.as_deref());
                        HistoryEntry { item: item.clone(), status_str: "error".into(), completed: false,
                            messages: vec![("execution_error".into(), data)], outputs: Map::new(), meta: Map::new() }
                    });
                    // Like ComfyUI's `task_done` then `executing None`: history must exist before
                    // the client sees the end marker, since SwarmUI fetches `/history` right away.
                    let sid = item.client_id.clone();
                    let pid = item.prompt_id.clone();
                    self.queue.finish_shared(entry);
                    self.hub.send_json("executing", json!({ "node": null, "prompt_id": pid }), sid.as_deref());
                    self.broadcast_status();
                    wait = idle_after();
                }
            }
        }
    }

    pub fn broadcast_status(&self) {
        self.hub.send_json("status", json!({ "status": { "exec_info": { "queue_remaining": self.queue.remaining() } } }), None);
    }

    fn cache_key(node: &graph::GraphNode) -> Option<String> {
        if node.inputs.values().any(|v| matches!(classify(v), Some(InputRef::Link { .. }))) {
            return None;
        }
        let inputs = serde_json::to_string(&node.inputs).ok()?;
        (inputs.len() <= 64 * 1024).then(|| format!("{}|{inputs}", node.class_type))
    }

    /// How many times a node runs: once for an `INPUT_IS_LIST` node, else once per item of its
    /// longest linked list (0 when one is empty, as ComfyUI skips the node then).
    fn runs(node: &graph::GraphNode, schema: &NodeSchema, results: &Results) -> usize {
        if schema.is_input_list {
            return 1;
        }
        let lens: Vec<usize> = node
            .inputs
            .values()
            .filter_map(|raw| match classify(raw) {
                Some(InputRef::Link { node: src, slot }) => results.get(&src).and_then(|o| o.get(slot)).map(Vec::len),
                _ => None,
            })
            .collect();
        if lens.contains(&0) {
            0
        } else {
            lens.into_iter().max().unwrap_or(1).max(1)
        }
    }

    /// The node's inputs for run `run`: item `run` of each linked list (or its last), or whole lists
    /// for an `INPUT_IS_LIST` node.
    fn resolve_inputs(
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

    /// Map the node over its inputs, collecting each output slot and merging UI updates.
    fn execute_node(
        &self,
        node: &graph::GraphNode,
        schema: &NodeSchema,
        results: &Results,
        ctx: &mut ExecContext<'_>,
    ) -> Result<(Vec<Vec<Value>>, Option<Json>), NodeError> {
        let def = self.registry.get(&node.class_type).expect("validated");
        let runs = Self::runs(node, schema, results);
        let mut slots = vec![Vec::new(); schema.outputs.len()];
        let mut ui = None;
        for run in 0..runs {
            ctx.check_interrupt()?;
            let id = ctx.node_id.clone();
            let inputs = self.resolve_inputs(&id, node, schema, results, run)?;
            tracing::debug!("executing {id} ({}){}", node.class_type, if runs > 1 { format!(", item {} of {runs}", run + 1) } else { String::new() });
            // A panicking node must fail this prompt without killing the worker.
            let started = std::time::Instant::now();
            let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (def.exec)(&inputs, ctx)))
                .map_err(|p| NodeError::Other(anyhow::anyhow!("internal error in {}: {}", node.class_type, panic_message(&p))))?;
            ctx.check_interrupt()?;
            tracing::debug!(node = %id, class = %node.class_type, elapsed_us = started.elapsed().as_micros() as u64, success = out.is_ok(), "node execution");
            let out = out?;
            if runs == 1 && def.cacheable && out.lists.is_empty() {
                if let Some(key) = Self::cache_key(node) {
                    let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
                    if cache.len() >= 256 {
                        tracing::debug!(evicted = cache.len(), "loader cache capacity reached");
                        cache.clear();
                    }
                    cache.insert(key, out.values.clone());
                }
            }
            if slots.len() < out.values.len() {
                slots.resize(out.values.len(), Vec::new());
            }
            for (i, v) in out.values.into_iter().enumerate() {
                if !out.lists.contains_key(&i) {
                    slots[i].push(v);
                }
            }
            for (i, items) in out.lists {
                if let Some(slot) = slots.get_mut(i) {
                    slot.extend(items);
                }
            }
            if let Some(next) = out.ui {
                ui = Some(match ui.take() {
                    Some(prev) => merge_ui(prev, next),
                    None => next,
                });
            }
        }
        Ok((slots, ui))
    }

    /// Executes one prompt and returns its history entry. The caller stores it and then
    /// sends the closing `executing {node: null}`.
    pub fn run_prompt(&self, item: &QueueItem) -> HistoryEntry {
        self.run_shared_prompt(&Arc::new(item.clone())).map_item(Arc::unwrap_or_clone)
    }

    fn run_shared_prompt(&self, item: &Arc<QueueItem>) -> SharedHistory {
        crate::encode::with_queue(&self.queue, || self.execute_prompt(item))
    }

    fn execute_prompt(&self, item: &Arc<QueueItem>) -> SharedHistory {
        let sid = item.client_id.clone();
        let pid = item.prompt_id.clone();
        let mut messages: Vec<(String, Json)> = Vec::new();
        let mut outputs_ui: Map<String, Json> = Map::new();
        let mut meta: Map<String, Json> = Map::new();
        let send = |messages: &mut Vec<(String, Json)>, event: &str, data: Json, record: bool| {
            self.hub.send_json(event, data.clone(), sid.as_deref());
            if record {
                messages.push((event.to_string(), data));
            }
        };

        send(&mut messages, "execution_start", json!({ "prompt_id": pid, "timestamp": now_ms() }), true);

        let finish = |status: &str, completed: bool, messages: Vec<(String, Json)>, outputs: Map<String, Json>, meta: Map<String, Json>| {
            HistoryEntry { item: item.clone(), outputs, status_str: status.to_string(), completed, messages, meta }
        };

        // Re-resolve against the current catalog in case a model changed while queued.
        let env = self.execution_env();
        let resolved = graph::parse(&item.prompt).and_then(|g| {
            let schemas = self.registry.schemas_for(&env, &g);
            graph::plan(g, &schemas).map(|plan| (plan, schemas))
        });
        let (graph::Plan { graph, outputs, order, mut uses }, schemas) = match resolved {
            Ok(g) => g,
            Err(e) => {
                let data = json!({ "prompt_id": pid, "node_id": "", "node_type": "", "executed": [], "exception_message": e.error["message"], "exception_type": "ValueError", "traceback": [], "current_inputs": {}, "current_outputs": {}, "timestamp": now_ms() });
                send(&mut messages, "execution_error", data, true);
                return finish("error", false, messages, outputs_ui, meta);
            }
        };

        // Loader nodes with unchanged literal inputs are reused, and reported as cached.
        let mut results: Results = HashMap::new();
        let mut cached_ids = Vec::new();
        let mut lookups = 0usize;
        {
            let cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            for id in &order {
                let node = &graph.nodes[id];
                let cacheable = self.registry.get(&node.class_type).is_some_and(|d| d.cacheable);
                if let Some(key) = cacheable.then(|| Self::cache_key(node)).flatten() {
                    lookups += 1;
                    if let Some(v) = cache.get(&key) {
                        results.insert(id.clone(), v.iter().map(|x| vec![x.clone()]).collect());
                        cached_ids.push(id.clone());
                    }
                }
            }
        }
        tracing::debug!(hits = cached_ids.len(), misses = lookups - cached_ids.len(), "loader cache lookups");
        send(&mut messages, "execution_cached", json!({ "nodes": cached_ids, "prompt_id": pid, "timestamp": now_ms() }), true);

        let mut executed: Vec<String> = cached_ids;
        let mut events = PromptEvents { hub: &self.hub, queue: &self.queue, sid: sid.clone(), prompt_id: pid.clone() };

        // Depth first from the outputs, in the order of `execution_order`, but without what a switch doesn't choose.
        let mut waiting: Vec<&String> = outputs.iter().rev().collect();
        while let Some(id) = waiting.last().copied() {
            if results.contains_key(id) {
                waiting.pop();
                continue;
            }
            let (missing, node) = graph::ready_inputs(&graph.nodes[id], &results);
            if !missing.is_empty() {
                waiting.extend(missing.iter().rev().map(|src| graph.nodes.get_key_value(src).expect("validated").0));
                continue;
            }
            waiting.pop();
            let node = node.as_ref();
            let schema = &schemas[&node.class_type];

            if self.queue.is_interrupted() {
                let data = json!({ "prompt_id": pid, "node_id": id, "node_type": node.class_type, "executed": executed, "timestamp": now_ms() });
                send(&mut messages, "execution_interrupted", data, true);
                return finish("error", false, messages, outputs_ui, meta);
            }
            // the class isn't ComfyUI's: clients that show what is happening would otherwise need the graph
            self.hub.send_json("executing", json!({ "node": id, "display_node": id, "prompt_id": pid, "class_type": node.class_type }), sid.as_deref());
            meta.insert(id.clone(), json!({ "node_id": id, "display_node": id, "parent_node": null, "real_node_id": id }));

            let mut ctx = ExecContext { engine: self.engine.as_ref(), env: &env, prompt_id: &pid, node_id: id.clone(), events: &mut events };
            match self.execute_node(node, schema, &results, &mut ctx) {
                Ok((slots, ui)) => {
                    if let Some(ui) = ui {
                        self.hub.send_json("executed", json!({ "node": id, "display_node": id, "output": ui, "prompt_id": pid }), sid.as_deref());
                        outputs_ui.insert(id.clone(), ui);
                    }
                    // Count all validated links, including both sides of a switch. At
                    // completion the unchosen side can no longer be requested either.
                    release_inputs(id, &graph, &schemas, &mut uses, &mut results);
                    results.insert(id.clone(), if uses.contains_key(id) { slots } else { Vec::new() });
                    executed.push(id.clone());
                }
                Err(e) if e.is_interrupt() => {
                    tracing::info!("prompt {pid} interrupted at node {id}");
                    let data = json!({ "prompt_id": pid, "node_id": id, "node_type": node.class_type, "executed": executed, "timestamp": now_ms() });
                    send(&mut messages, "execution_interrupted", data, true);
                    return finish("error", false, messages, outputs_ui, meta);
                }
                Err(e) => {
                    tracing::warn!("prompt {pid} failed at node {id} ({}): {e:#}", node.class_type);
                    let data = json!({
                        "prompt_id": pid,
                        "node_id": id,
                        "node_type": node.class_type,
                        "executed": executed,
                        "exception_message": format!("{e:#}"),
                        "exception_type": e.exception_type(),
                        "traceback": [],
                        "current_inputs": {},
                        "current_outputs": {},
                        "timestamp": now_ms(),
                    });
                    send(&mut messages, "execution_error", data, true);
                    return finish("error", false, messages, outputs_ui, meta);
                }
            }
        }
        send(&mut messages, "execution_success", json!({ "prompt_id": pid, "timestamp": now_ms() }), true);
        finish("success", true, messages, outputs_ui, meta)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::mock_engine::MockEngine;
    use crate::nodes::NodeOutput;
    use crate::schema::link;

    fn item(id: &str, prompt: Json) -> QueueItem {
        QueueItem {
            number: 0, prompt_id: id.into(), prompt, outputs: vec!["4".into()], extra_data: Json::Null, client_id: None,
        }
    }

    #[test]
    fn unrelated_adapter_changes_keep_loaders_hot() {
        use swarm_engine_api::ModelFolder;
        let root = std::env::temp_dir().join(format!("adapter-cache-{}", uuid::Uuid::new_v4()));
        let env = Arc::new(ServerEnv::from_config(&Config::for_tests(&root)).unwrap());
        let dir = root.join("models/loras");
        std::fs::create_dir_all(&dir).unwrap();
        let used = dir.join("used.bin");
        std::fs::write(&used, b"one").unwrap();
        let ex = Executor::new(Arc::new(NodeRegistry::default()), Arc::new(MockEngine::new(0)),
            env, Arc::new(PromptQueue::new(1)), Arc::new(Hub::default()));
        ex.execution_env().models.resolve(ModelFolder::Loras, "used.bin").unwrap();
        ex.cache.lock().unwrap().insert("loader".into(), vec![Value::Int(1)]);
        std::fs::write(dir.join("other.bin"), b"new").unwrap();
        assert_eq!(ex.execution_env().models.list(ModelFolder::Loras).len(), 2);
        assert!(ex.cache.lock().unwrap().contains_key("loader"));
        std::fs::write(used, b"replacement").unwrap();
        ex.execution_env();
        assert!(ex.cache.lock().unwrap().is_empty());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn queued_text_calls_invalidate_loaders_on_file_changes() {
        let root = std::env::temp_dir().join(format!("call-cache-{}", uuid::Uuid::new_v4()));
        let env = Arc::new(ServerEnv::from_config(&Config::for_tests(&root)).unwrap());
        let folder = root.join("models/text_encoders");
        std::fs::create_dir_all(&folder).unwrap();
        let file = folder.join("test.bin");
        std::fs::write(&file, b"first").unwrap();
        let queue = Arc::new(PromptQueue::new(1));
        let ex = Arc::new(Executor::new(Arc::new(NodeRegistry::default()), Arc::new(MockEngine::new(0)),
            env, queue.clone(), Arc::new(Hub::default())));
        let worker = std::thread::spawn({
            let ex = ex.clone();
            move || ex.run_forever()
        });
        let call = || {
            let (tx, rx) = std::sync::mpsc::channel();
            assert!(queue.call(1, Box::new(move |_| tx.send(()).unwrap())));
            rx.recv_timeout(Duration::from_secs(5)).unwrap();
        };
        call();
        ex.cache.lock().unwrap().insert("loader".into(), vec![Value::Int(1)]);
        call();
        assert!(ex.cache.lock().unwrap().contains_key("loader"));
        std::fs::write(file, b"updated").unwrap();
        call();
        queue.shutdown();
        worker.join().unwrap();
        assert!(ex.cache.lock().unwrap().is_empty());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn planning_panic_finishes_history_and_worker_continues() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let root = std::env::temp_dir().join(format!("worker-test-{}", uuid::Uuid::new_v4()));
        let env = Arc::new(ServerEnv::from_config(&Config::for_tests(&root)).unwrap());
        let mut registry = NodeRegistry::default();
        let fail = Arc::new(AtomicBool::new(false));
        let trigger = fail.clone();
        registry.add(&env, move |_| {
            if trigger.swap(false, Ordering::SeqCst) {
                panic!("simulated schema failure");
            }
            NodeSchema::new("Out", "Out", "").output_node()
        }, |_, _| Ok(NodeOutput::empty()));
        fail.store(true, Ordering::SeqCst);
        let queue = Arc::new(PromptQueue::new(2));
        let ex = Executor::new(Arc::new(registry), Arc::new(MockEngine::new(0)), env, queue.clone(), Arc::new(Hub::default()));
        for id in ["first", "second"] {
            assert!(queue.push(item(id, json!({"4":{"class_type":"Out","inputs":{}}}))));
        }
        let worker = std::thread::spawn(move || ex.run_forever());
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while queue.remaining() != 0 && !worker.is_finished() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        queue.shutdown();
        worker.join().unwrap();
        let history = queue.history_json(None, None, None);
        std::fs::remove_dir_all(root).unwrap();
        assert_eq!(queue.remaining(), 0);
        assert_eq!(history["first"]["status"]["status_str"], "error");
        assert_eq!(history["first"]["status"]["messages"][0][0], "execution_error");
        assert_eq!(history["second"]["status"]["completed"], true);
    }

    #[test]
    fn linked_values_obey_destination_bounds() {
        let root = std::env::temp_dir().join(format!("linked-test-{}", uuid::Uuid::new_v4()));
        let env = Arc::new(ServerEnv::from_config(&Config::for_tests(&root)).unwrap());
        let ex = Executor::new(Arc::new(NodeRegistry::default()), Arc::new(MockEngine::new(0)), env, Arc::new(PromptQueue::new(1)), Arc::new(Hub::default()));
        let graph = graph::parse(&json!({"4":{"class_type":"Out","inputs":{"x":["1",0]}}})).unwrap();
        let schema = NodeSchema::new("Out", "Out", "").input(crate::schema::int("x", 0, 0, i64::MAX));
        let resolve = |schema: &NodeSchema, values: Vec<Value>| {
            let results = HashMap::from([("1".into(), vec![values])]);
            ex.resolve_inputs("4", &graph.nodes["4"], schema, &results, 0)
        };
        for x in [0, 9007199254740993, i64::MAX] {
            let inputs = resolve(&schema, vec![Value::Int(x)]).unwrap();
            assert_eq!(inputs.int("x").unwrap(), x);
        }
        assert!(resolve(&schema, vec![Value::Int(-1)]).is_err());
        let list = schema.input_list();
        assert!(resolve(&list, vec![Value::Int(0), Value::Int(-1)]).is_err());
        let float = NodeSchema::new("Out", "Out", "").input(crate::schema::float("x", 0., 0., 1., 0.1));
        for x in [f64::NAN, f64::INFINITY, 1.01] {
            assert!(resolve(&float, vec![Value::Float(x)]).is_err());
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn shared_results_survive_until_the_last_consumer() {
        let graph = graph::parse(&json!({
            "src":{"class_type":"Source","inputs":{}},
            "a":{"class_type":"Pair","inputs":{"x":["src",0],"y":["src",0]}},
            "b":{"class_type":"Out","inputs":{"x":["src",0]}}
        })).unwrap();
        let schemas = [
            NodeSchema::new("Source", "Source", "").output("INT", "x"),
            NodeSchema::new("Pair", "Pair", "").input(link("x", "INT")).input(link("y", "INT")).output_node(),
            NodeSchema::new("Out", "Out", "").input(link("x", "INT")).output_node(),
        ].into_iter().map(|s| (s.class.clone(), s)).collect();
        let graph::Plan { graph, mut uses, .. } = graph::plan(graph, &schemas).unwrap();
        let mut results = Results::from([("src".into(), vec![vec![Value::Int(7)]])]);
        assert_eq!(uses["src"], 3);
        release_inputs("a", &graph, &schemas, &mut uses, &mut results);
        assert_eq!(uses["src"], 1);
        assert!(matches!(results["src"][0][0], Value::Int(7)));
        release_inputs("b", &graph, &schemas, &mut uses, &mut results);
        assert!(uses.is_empty());
        assert!(results["src"].is_empty());
    }

    #[test]
    fn skipped_branches_release_upstream_values_but_keep_independent_outputs_live() {
        let g = graph::parse(&json!({
            "src":{"class_type":"Source","inputs":{}},
            "branch":{"class_type":"Step","inputs":{"x":["src",0]}},
            "deep":{"class_type":"Step","inputs":{"x":["branch",0]}},
            "other":{"class_type":"Source","inputs":{}},
            "save":{"class_type":"Save","inputs":{"x":["other",0]}},
            "switch":{"class_type":"ComfySwitchNode","inputs":{
                "switch":true,"on_true":["src",0],"on_false":["deep",0]
            }},
            "second":{"class_type":"ComfySwitchNode","inputs":{
                "switch":true,"on_true":["switch",0],"on_false":["save",0]
            }}
        })).unwrap();
        let schemas = [
            NodeSchema::new("Source", "Source", "").output("INT", "x"),
            NodeSchema::new("Step", "Step", "").input(link("x", "INT")).output("INT", "x"),
            NodeSchema::new("Save", "Save", "").input(link("x", "INT")).output("INT", "x").output_node(),
            NodeSchema::new("ComfySwitchNode", "Switch", "")
                .input(crate::schema::boolean("switch", false))
                .input(link("on_true", "INT")).input(link("on_false", "INT")).output("INT", "x").output_node(),
        ].into_iter().map(|s| (s.class.clone(), s)).collect();
        let graph::Plan { graph, mut uses, .. } = graph::plan(g, &schemas).unwrap();
        let mut results = Results::from([
            ("src".into(), vec![vec![Value::Int(7)]]),
            ("other".into(), vec![vec![Value::Int(8)]]),
        ]);
        let (missing, chosen) = graph::ready_inputs(&graph.nodes["switch"], &results);
        assert!(missing.is_empty());
        assert!(!chosen.inputs.contains_key("on_false"));
        release_inputs("switch", &graph, &schemas, &mut uses, &mut results);
        assert!(results["src"].is_empty());
        assert!(!uses.contains_key("branch"));
        results.insert("switch".into(), vec![vec![Value::Int(7)]]);
        release_inputs("second", &graph, &schemas, &mut uses, &mut results);
        assert_eq!(uses["other"], 1);
        assert!(!results["other"].is_empty());
        release_inputs("save", &graph, &schemas, &mut uses, &mut results);
        assert!(results["other"].is_empty() && uses.is_empty());
    }

    #[test]
    fn empty_list_propagates_through_skipped_nodes() {
        let root = std::env::temp_dir().join(format!("list-test-{}", uuid::Uuid::new_v4()));
        let env = Arc::new(ServerEnv::from_config(&Config::for_tests(&root)).unwrap());
        let mut registry = NodeRegistry::default();
        registry.add(&env, |_| NodeSchema::new("Empty", "Empty", "").output_list("INT", "x"),
            |_, _| Ok(NodeOutput::one(Value::Int(0)).with_list(0, vec![])));
        registry.add(&env, |_| NodeSchema::new("Map", "Map", "").input(link("x", "INT")).output("INT", "x"),
            |_, _| panic!("empty lists must skip mapped nodes"));
        registry.add(&env, |_| NodeSchema::new("Collect", "Collect", "").input(link("x", "INT")).input_list().output_node(),
            |i, _| {
                assert!(i.list("x")?.is_empty());
                let mut out = NodeOutput::empty();
                out.ui = Some(json!({"count":0}));
                Ok(out)
            });
        let prompt = json!({
            "1":{"class_type":"Empty","inputs":{}},
            "2":{"class_type":"Map","inputs":{"x":["1",0]}},
            "3":{"class_type":"Map","inputs":{"x":["2",0]}},
            "4":{"class_type":"Collect","inputs":{"x":["3",0]}}
        });
        let ex = Executor::new(Arc::new(registry), Arc::new(MockEngine::new(0)), env, Arc::new(PromptQueue::new(1)), Arc::new(Hub::default()));
        let entry = ex.run_prompt(&item("test", prompt));
        std::fs::remove_dir_all(root).unwrap();
        assert!(entry.completed, "{:?}", entry.messages);
        assert_eq!(entry.outputs["4"]["count"], 0);
    }
}
