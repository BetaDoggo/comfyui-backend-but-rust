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

mod cache;
mod inputs;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{json, Map, Value as Json};
use swarm_engine_api::Engine;

use crate::env::ServerEnv;
use crate::graph::{self, classify, InputRef};
use crate::nodes::{EventSink, ExecContext, NodeError, NodeRegistry};
use crate::queue::{FreeRequest, HistoryEntry, PromptQueue, QueueItem, SharedHistory, Work};
use crate::schema::NodeSchema;
use crate::value::Value;
use crate::ws::Hub;

#[cfg(any(feature = "native", test))]
fn stage_fraction(done: usize, total: usize) -> (u32, u32) {
    let max = total.clamp(1, 10_000);
    ((done.min(total) as u128 * max as u128 / total.max(1) as u128) as u32, max as u32)
}

#[test]
fn progress_never_signals_binary_media() {
    assert_eq!(stage_fraction(1, 5), (1, 5));
    assert_eq!(stage_fraction(12346, 12346), (10000, 10000));
    assert_eq!(stage_fraction(0, 0), (0, 1));
}

fn panic_message(p: &Box<dyn std::any::Any + Send>) -> String {
    p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned()).unwrap_or_else(|| "panic".into())
}

/// How long the engine waits for work before it gives VRAM back; IDLE_RELEASE_SECS, 0 to never.
fn idle_after(explicit: Option<u64>) -> Option<Duration> {
    let secs = explicit.or_else(|| std::env::var("IDLE_RELEASE_SECS").ok()?.parse().ok()).unwrap_or(300);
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

pub(crate) fn now_ms() -> u64 {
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
    pub(crate) idle_release_secs: Option<u64>,
    /// Loader outputs reused across prompts, keyed by class + literal inputs.
    cache: Mutex<cache::LoaderCache>,
    catalog_generation: Mutex<Option<u64>>,
    resolved_files: crate::models::ResolvedFiles,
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
        Self { registry, engine, env, queue, hub, idle_release_secs: None, cache: Default::default(), catalog_generation: Mutex::new(None), resolved_files: Default::default() }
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
        let env = ServerEnv { models: self.env.models.catalog(Some(self.resolved_files.clone())), ..(*self.env).clone() };
        let generation = env.models.generation();
        let previous = *self.catalog_generation.lock().unwrap();
        if previous.is_some() && (previous != generation || self.resolved_files.changed(&self.env.models)) {
            tracing::debug!(reason = if previous != generation { "model catalog" } else { "model lookup" }, "invalidating resident models");
            self.resolved_files.clear();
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
                    self.recover(|| {
                        if self.idle_release_secs.is_some() {
                            self.engine.free_memory(false, true);
                        } else {
                            self.engine.idle();
                        }
                    });
                    wait = None;
                }
                Some(Work::Shutdown) => break,
                Some(Work::Free(FreeRequest { unload_models, free_memory })) => {
                    if unload_models {
                        self.resolved_files.clear();
                        self.cache.lock().unwrap_or_else(|e| e.into_inner()).clear();
                    }
                    self.recover(|| self.engine.free_memory(unload_models, free_memory));
                }
                Some(Work::Call(call)) => {
                    self.recover(|| {
                        self.execution_env();
                        call(self.engine.as_ref());
                    });
                    wait = idle_after(self.idle_release_secs);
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
                    wait = idle_after(self.idle_release_secs);
                }
            }
        }
    }

    pub fn broadcast_status(&self) {
        self.hub.send_json("status", json!({ "status": { "exec_info": { "queue_remaining": self.queue.remaining() } } }), None);
    }

    /// SwarmUI reads the standard progress fraction. Keep stage names for API
    /// clients and reserve its special media maxima for actual binary outputs.
    #[cfg(feature = "native")]
    fn node_observer(&self, ctx: &ExecContext, sid: Option<String>) -> impl FnMut(&'static str, usize, usize) -> bool + 'static {
        let (queue, hub) = (self.queue.clone(), self.hub.clone());
        let (pid, id) = (ctx.prompt_id.to_owned(), ctx.node_id.clone());
        let mut last = None;
        move |stage, done, total| {
            if queue.is_interrupted() { return false; }
            if total == 0 { return true; }
            let now = std::time::Instant::now();
            if done != 0 && done.saturating_add(1) < total && last.is_some_and(|t| now.duration_since(t) < Duration::from_millis(100)) {
                return true;
            }
            last = Some(now);
            let (value, max) = stage_fraction(done, total);
            hub.send_json("progress", json!({"stage":stage, "value":value, "max":max,
                "node":id, "prompt_id":pid}), sid.as_deref());
            true
        }
    }

    /// Map the node over its inputs, collecting each output slot and merging UI updates.
    fn execute_node(
        &self,
        _sid: Option<&str>,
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
            #[cfg(feature = "native")]
            let observer = self.node_observer(ctx, _sid.map(str::to_owned));
            let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                #[cfg(feature = "native")]
                return native_engine::observe(observer, || (def.exec)(&inputs, ctx));
                #[cfg(not(feature = "native"))]
                (def.exec)(&inputs, ctx)
            }))
                .map_err(|p| NodeError::Other(anyhow::anyhow!("internal error in {}: {}", node.class_type, panic_message(&p))))?;
            ctx.check_interrupt()?;
            tracing::debug!(node = %id, class = %node.class_type, elapsed_us = started.elapsed().as_micros() as u64, success = out.is_ok(), "node execution");
            let out = out?;
            if runs == 1 && def.cacheable && out.lists.is_empty() {
                if let Some(key) = Self::cache_key(node) {
                    let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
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
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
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
            match self.execute_node(sid.as_deref(), node, schema, &results, &mut ctx) {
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
                    let recovery = crate::preflight::recovery(&e);
                    if matches!(&e, NodeError::Engine(swarm_engine_api::EngineError::Internal(_)) | NodeError::Other(_))
                        && matches!(recovery, Some(("vram", _)))
                    {
                        // Release after node temporaries have dropped. Never replay a partially executed graph.
                        self.queue.request_free(FreeRequest { unload_models: false, free_memory: true });
                    }
                    let message = recovery.map_or_else(|| format!("{e:#}"), |(_, action)| format!("{e:#}\n{action}"));
                    let data = json!({
                        "prompt_id": pid,
                        "node_id": id,
                        "node_type": node.class_type,
                        "executed": executed,
                        "exception_message": message,
                        "recovery": recovery.map(|(code, action)| json!({"code":code,"action":action})),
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
mod tests;
