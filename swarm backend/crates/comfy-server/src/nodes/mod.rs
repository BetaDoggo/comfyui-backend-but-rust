//! Node registry and the plumbing nodes use to read inputs and talk to the engine.
//!
//! Each ComfyUI node class is registered with a schema function (for
//! `/object_info` and validation) and an execute function that turns the
//! node's resolved inputs into either an engine call or pure bookkeeping.

mod colour;
mod conditioning;
mod controlnet;
mod custom_sampling;
mod frames;
mod generic;
mod guidance;
mod ideogram;
mod ideogram_prompts;
mod imageprompt;
mod inpaint;
mod lists;
mod loaders;
mod masks;
mod media;
mod output;
mod pixels;
mod sampling;
mod relayvsr;
mod steppe;
mod stock;
mod seedvr;
mod segment;
mod refrain;
mod snapref;
mod broke_style_ref;
mod text;
mod three_d;
mod beers;
mod dreamlite2;
mod wegen2;
mod ltxv;
mod magi2;
mod nemotron;
mod nvidia_vsr;
mod video;
mod vae;

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use serde_json::{Map, Value as Json};
use swarm_engine_api::{
    AddonHandle, AddonKind, AudioData, ClipVisionOutput, Conditioning, Engine, EngineError, ImageBatch, Latent, LoraHook, Mask, ModelHandle, PreviewImage, ProgressSink, TextEncoderHandle,
    VaeHandle, VideoClip,
};

use crate::encode;
use crate::env::ServerEnv;
use crate::schema::NodeSchema;
use crate::todo::TodoCatalog;
use crate::value::Value;

#[derive(Debug, thiserror::Error)]
pub enum NodeError {
    #[error("{0}")]
    Input(String),
    #[error(transparent)]
    Engine(#[from] EngineError),
    #[error(transparent)]
    Other(#[from] anyhow::Error),
}

impl NodeError {
    pub fn is_interrupt(&self) -> bool {
        matches!(self, NodeError::Engine(EngineError::Interrupted))
    }

    /// The Python-ish exception type name ComfyUI would report.
    pub fn exception_type(&self) -> &'static str {
        match self {
            NodeError::Input(_) => "ValueError",
            NodeError::Engine(EngineError::Interrupted) => "comfy.model_management.InterruptProcessingException",
            NodeError::Engine(EngineError::Unsupported(_)) => "NotImplementedError",
            NodeError::Engine(EngineError::InvalidInput(_)) => "ValueError",
            NodeError::Engine(EngineError::Internal(_)) | NodeError::Other(_) => "RuntimeError",
        }
    }
}

pub type NodeResult = Result<NodeOutput, NodeError>;

pub fn input_err(msg: impl Into<String>) -> NodeError {
    NodeError::Input(msg.into())
}

#[derive(Default)]
pub struct NodeOutput {
    pub values: Vec<Value>,
    /// The `ui` dict ComfyUI reports in the `executed` message and `/history` outputs
    /// (e.g. `{"images": [{"filename": ..., "subfolder": ..., "type": "output"}]}`).
    pub ui: Option<Json>,
    /// The items of `output_is_list` slots, by slot; `values` holds the first item there.
    pub lists: HashMap<usize, Vec<Value>>,
}

impl NodeOutput {
    pub fn values(values: Vec<Value>) -> Self {
        Self { values, ..Self::default() }
    }

    pub fn one(value: Value) -> Self {
        Self { values: vec![value], ..Self::default() }
    }

    /// Slot `slot` as a list of `items` (an `output_is_list` output).
    pub fn with_list(mut self, slot: usize, items: Vec<Value>) -> Self {
        if let Some(first) = items.first() {
            if self.values.len() <= slot {
                self.values.resize(slot + 1, first.clone());
            }
            self.values[slot] = first.clone();
        }
        self.lists.insert(slot, items);
        self
    }

    pub fn empty() -> Self {
        Self::default()
    }
}

type SchemaFn = Box<dyn Fn(&ServerEnv) -> NodeSchema + Send + Sync>;
type ExecFn = Box<dyn Fn(&NodeInputs, &mut ExecContext) -> NodeResult + Send + Sync>;

pub struct NodeDef {
    pub schema: SchemaFn,
    pub exec: ExecFn,
    /// Loader-style nodes whose outputs depend only on their literal inputs. The executor
    /// reuses their outputs across prompts (like ComfyUI's cache), reporting them as cached.
    pub cacheable: bool,
}

#[derive(Default)]
pub struct NodeRegistry {
    nodes: BTreeMap<String, Arc<NodeDef>>,
    /// Why the engine refuses every use of a node, by class (see `Engine::refuses_node`).
    pub(crate) refused: BTreeMap<String, String>,
    /// Why the engine refuses single choices, by class and input (see `Engine::refuses_option`).
    pub(crate) refused_options: BTreeMap<String, BTreeMap<String, Map<String, Json>>>,
}

/// The input definitions of a node's `/object_info` entry, by name.
fn input_fields(info: &mut Json) -> impl Iterator<Item = (&String, &mut Json)> {
    info["input"].as_object_mut().into_iter().flat_map(|groups| groups.values_mut()).filter_map(Json::as_object_mut).flatten()
}

/// The choices of an input definition: a list's, a dynamic list's keys, or a switch's two.
fn choices(field: &Json) -> Vec<String> {
    if field[0] == "BOOLEAN" {
        return vec!["false".into(), "true".into()];
    }
    let list = field[0].as_array().or_else(|| field[1]["options"].as_array());
    list.into_iter().flatten().filter_map(|c| c.as_str().or_else(|| c["key"].as_str())).map(str::to_string).collect()
}

impl NodeRegistry {
    /// All nodes this server supports: the native ones, plus the backlog nodes `engine` claims
    /// (see `generic.rs`).
    pub fn standard(env: &ServerEnv, engine: &dyn Engine) -> Self {
        let env = &env.for_schema();
        let mut r = Self::native(env);
        let added = generic::register_supported(&mut r, env, engine);
        if !added.is_empty() {
            tracing::info!("engine handles {} more node class(es) through custom_node", added.len());
        }
        r.refused = r.nodes.keys().filter_map(|class| Some((class.clone(), engine.refuses_node(class)?))).collect();
        for (class, def) in &r.nodes {
            let mut info = (def.schema)(env).to_v1();
            for (input, field) in input_fields(&mut info) {
                let why: Map<String, Json> =
                    choices(field).into_iter().filter_map(|c| engine.refuses_option(class, input, &c).map(|why| (c, why.into()))).collect();
                if !why.is_empty() {
                    r.refused_options.entry(class.clone()).or_default().insert(input.clone(), why);
                }
            }
        }
        r
    }

    /// Only the natively implemented nodes.
    pub fn native(env: &ServerEnv) -> Self {
        let env = &env.for_schema();
        let mut r = Self::default();
        loaders::register(&mut r, env);
        masks::register(&mut r, env);
        conditioning::register(&mut r, env);
        guidance::register(&mut r, env);
        inpaint::register(&mut r, env);
        sampling::register(&mut r, env);
        vae::register(&mut r, env);
        media::register(&mut r, env);
        output::register(&mut r, env);
        video::register(&mut r, env);
        segment::register(&mut r, env);
        imageprompt::register(&mut r, env);
        controlnet::register(&mut r, env);
        custom_sampling::register(&mut r, env);
        three_d::register(&mut r, env);
        nemotron::register(&mut r, env);
        ideogram::register(&mut r, env);
        beers::register(&mut r, env);
        dreamlite2::register(&mut r, env);
        wegen2::register(&mut r, env);
        ltxv::register(&mut r, env);
        magi2::register(&mut r, env);
        refrain::register(&mut r, env);
        snapref::register(&mut r, env);
        snapref::register_moss(&mut r, env);
        broke_style_ref::register(&mut r, env);
        seedvr::register(&mut r, env);
        relayvsr::register(&mut r, env);
        steppe::register(&mut r, env);
        nvidia_vsr::register(&mut r, env);
        text::register(&mut r, env);
        pixels::register(&mut r, env);
        lists::register(&mut r, env);
        r
    }

    fn insert(&mut self, env: &ServerEnv, schema: SchemaFn, exec: ExecFn, cacheable: bool) {
        let class = schema(env).class;
        self.nodes.insert(class, Arc::new(NodeDef { schema, exec, cacheable }));
    }

    pub fn add(
        &mut self,
        env: &ServerEnv,
        schema: impl Fn(&ServerEnv) -> NodeSchema + Send + Sync + 'static,
        exec: impl Fn(&NodeInputs, &mut ExecContext) -> NodeResult + Send + Sync + 'static,
    ) {
        self.insert(env, Box::new(schema), Box::new(exec), false);
    }

    pub fn add_cacheable(
        &mut self,
        env: &ServerEnv,
        schema: impl Fn(&ServerEnv) -> NodeSchema + Send + Sync + 'static,
        exec: impl Fn(&NodeInputs, &mut ExecContext) -> NodeResult + Send + Sync + 'static,
    ) {
        self.insert(env, Box::new(schema), Box::new(exec), true);
    }

    pub fn get(&self, class: &str) -> Option<Arc<NodeDef>> {
        self.nodes.get(class).cloned()
    }

    pub fn classes(&self) -> impl Iterator<Item = &String> {
        self.nodes.keys()
    }

    /// Schemas for every node, rendered fresh (model lists are rescanned each call).
    pub fn schemas(&self, env: &ServerEnv) -> HashMap<String, NodeSchema> {
        let env = &env.for_schema();
        self.nodes.iter().map(|(k, d)| (k.clone(), (d.schema)(env))).collect()
    }

    pub fn schemas_for(&self, env: &ServerEnv, graph: &crate::graph::PromptGraph) -> HashMap<String, NodeSchema> {
        let env = &env.for_schema();
        let mut schemas = HashMap::new();
        for node in graph.nodes.values() {
            if let Some(def) = self.nodes.get(&node.class_type) {
                schemas.entry(node.class_type.clone()).or_insert_with(|| (def.schema)(env));
            }
        }
        schemas
    }

    pub fn object_info(&self, env: &ServerEnv) -> Json {
        self.object_info_for(env, None)
    }

    pub fn object_info_for(&self, env: &ServerEnv, class: Option<&str>) -> Json {
        let env = &env.for_schema();
        let mut m = Map::new();
        for (k, d) in &self.nodes {
            if class.is_some_and(|name| name != k) {
                continue;
            }
            let mut info = (d.schema)(env).to_v1();
            if let Some(why) = self.refused.get(k) {
                info["unsupported"] = why.as_str().into();
            }
            if let Some(refused) = self.refused_options.get(k) {
                for (input, field) in input_fields(&mut info) {
                    if let (Some(why), Some(field)) = (refused.get(input), field.as_array_mut()) {
                        if field.len() < 2 {
                            field.push(Json::Object(Map::new()));
                        }
                        field[1]["unsupported_options"] = Json::Object(why.clone());
                    }
                }
            }
            m.insert(k.clone(), info);
        }
        if env.advertise_todo_nodes {
            for (k, n) in &TodoCatalog::get().nodes {
                if class.is_some_and(|name| name != k) {
                    continue;
                }
                if let (false, Some(info)) = (m.contains_key(k), &n.object_info) {
                    m.insert(k.clone(), info.clone());
                }
            }
        }
        Json::Object(m)
    }
}

/// A node's resolved inputs: literals converted to [`Value`]s per the schema, links
/// replaced by upstream outputs, and missing widgets filled with their defaults.
pub struct NodeInputs {
    pub node_id: String,
    pub class_type: String,
    pub values: HashMap<String, Value>,
    /// For an `INPUT_IS_LIST` node, every input's whole list; `values` holds the first items.
    pub lists: HashMap<String, Vec<Value>>,
}

macro_rules! typed_getters {
    ($req:ident, $opt:ident, $variant:ident, $ty:ty) => {
        pub fn $req(&self, name: &str) -> Result<&$ty, NodeError> {
            match self.values.get(name) {
                Some(Value::$variant(v)) => Ok(v),
                Some(other) => Err(input_err(format!("input '{name}' expected {} but got {}", stringify!($variant), other.type_name()))),
                None => Err(input_err(format!("required input '{name}' is missing"))),
            }
        }

        pub fn $opt(&self, name: &str) -> Result<Option<&$ty>, NodeError> {
            match self.values.get(name) {
                None => Ok(None),
                Some(_) => self.$req(name).map(Some),
            }
        }
    };
}

impl NodeInputs {
    /// An input's whole list, on an `INPUT_IS_LIST` node (one item elsewhere).
    pub fn list(&self, name: &str) -> Result<Vec<Value>, NodeError> {
        self.list_ref(name).map(<[Value]>::to_vec)
    }

    /// Borrow list inputs when the node only reads them.
    pub fn list_ref(&self, name: &str) -> Result<&[Value], NodeError> {
        match (self.lists.get(name), self.values.get(name)) {
            (Some(l), _) => Ok(l),
            (None, Some(v)) => Ok(std::slice::from_ref(v)),
            (None, None) => Err(input_err(format!("required input '{name}' is missing"))),
        }
    }

    typed_getters!(model, opt_model, Model, ModelHandle);
    typed_getters!(clip, opt_clip, Clip, TextEncoderHandle);
    typed_getters!(vae, opt_vae, Vae, VaeHandle);
    typed_getters!(conditioning, opt_conditioning, Conditioning, Conditioning);
    typed_getters!(latent, opt_latent, Latent, Latent);
    typed_getters!(image, opt_image, Image, ImageBatch);
    typed_getters!(mask, opt_mask, Mask, Mask);
    typed_getters!(audio, opt_audio, Audio, AudioData);
    typed_getters!(video, opt_video, Video, VideoClip);
    typed_getters!(hooks, opt_hooks, Hooks, Vec<LoraHook>);
    typed_getters!(clip_vision_output, opt_clip_vision_output, ClipVision, ClipVisionOutput);

    /// An add-on model input of the given kind (GLIGEN, CONTROL_NET, ...).
    pub fn addon(&self, name: &str, kind: AddonKind) -> Result<&AddonHandle, NodeError> {
        match self.values.get(name) {
            Some(Value::Addon(a)) if a.kind == kind => Ok(a),
            Some(other) => Err(input_err(format!("input '{name}' should be {}, got {}", kind.comfy_type(), other.type_name()))),
            None => Err(input_err(format!("required input '{name}' is missing"))),
        }
    }

    /// A [`Value::Other`] input of ComfyUI type `ty` carrying a `T` (`SIGMAS`, `NOISE`, ...).
    pub fn other<T: std::any::Any>(&self, name: &str, ty: &str) -> Result<&T, NodeError> {
        match self.values.get(name) {
            Some(Value::Other { ty: t, data }) if t == ty => data.downcast_ref::<T>().ok_or_else(|| input_err(format!("input '{name}' holds an unexpected {ty} payload"))),
            Some(other) => Err(input_err(format!("input '{name}' expected {ty} but got {}", other.type_name()))),
            None => Err(input_err(format!("required input '{name}' is missing"))),
        }
    }

    pub fn get(&self, name: &str) -> Option<&Value> {
        self.values.get(name)
    }

    pub fn int(&self, name: &str) -> Result<i64, NodeError> {
        match self.values.get(name) {
            Some(Value::Int(v)) => Ok(*v),
            Some(Value::Float(v)) if v.fract() == 0.0 && *v >= i64::MIN as f64 && *v < -(i64::MIN as f64) => Ok(*v as i64),
            Some(other) => Err(input_err(format!("input '{name}' expected INT but got {}", other.type_name()))),
            None => Err(input_err(format!("required input '{name}' is missing"))),
        }
    }

    pub fn uint(&self, name: &str) -> Result<u32, NodeError> {
        u32::try_from(self.int(name)?).map_err(|_| input_err(format!("{name} is outside the unsigned 32-bit range")))
    }

    pub fn float(&self, name: &str) -> Result<f64, NodeError> {
        match self.values.get(name) {
            Some(Value::Float(v)) if v.is_finite() => Ok(*v),
            Some(Value::Int(v)) => Ok(*v as f64),
            Some(other) => Err(input_err(format!("input '{name}' expected FLOAT but got {}", other.type_name()))),
            None => Err(input_err(format!("required input '{name}' is missing"))),
        }
    }

    pub fn string(&self, name: &str) -> Result<&str, NodeError> {
        match self.values.get(name) {
            Some(Value::Str(v)) => Ok(v),
            Some(other) => Err(input_err(format!("input '{name}' expected STRING but got {}", other.type_name()))),
            None => Err(input_err(format!("required input '{name}' is missing"))),
        }
    }

    pub fn opt_string(&self, name: &str) -> Result<Option<&str>, NodeError> {
        match self.values.get(name) {
            None => Ok(None),
            Some(_) => self.string(name).map(Some),
        }
    }

    pub fn boolean(&self, name: &str) -> Result<bool, NodeError> {
        match self.values.get(name) {
            Some(Value::Bool(v)) => Ok(*v),
            Some(Value::Str(s)) => Ok(matches!(s.as_str(), "true" | "True" | "enable")),
            Some(other) => Err(input_err(format!("input '{name}' expected BOOLEAN but got {}", other.type_name()))),
            None => Err(input_err(format!("required input '{name}' is missing"))),
        }
    }

    /// Members of an Autogrow group (`"{group}.{prefix}{i}"`), ordered by index.
    pub fn group(&self, group: &str) -> Vec<(u32, &Value)> {
        let prefix = format!("{group}.");
        let mut out: Vec<(u32, &Value)> = self
            .values
            .iter()
            .filter_map(|(k, v)| {
                let member = k.strip_prefix(&prefix)?;
                let digits: String = member.chars().rev().take_while(|c| c.is_ascii_digit()).collect::<Vec<_>>().into_iter().rev().collect();
                Some((digits.parse().ok()?, v))
            })
            .collect();
        out.sort_by_key(|(i, _)| *i);
        out
    }
}

/// What the executor provides to nodes for sending live data to the SwarmUI client.
pub trait EventSink: Send {
    /// `{"type": "progress", "data": {"value", "max", "prompt_id", "node"}}`.
    fn progress(&mut self, node: &str, value: u32, max: u32);
    /// `{"type": "comfy_rust_stage", "data": {"stage", "value", "max", "prompt_id", "node"}}`. ComfyUI has no such message,
    /// and SwarmUI skips types it doesn't know.
    fn stage(&mut self, node: &str, name: &str, value: u32, max: u32);
    /// A binary websocket frame: 4-byte big-endian event id, then `payload`.
    fn binary(&mut self, event: u32, payload: Vec<u8>);
    /// Media carries a format code before the file bytes. A socket sink can frame both in one pass.
    fn media_frame(&mut self, event: u32, format: u32, bytes: &[u8], preview: bool) {
        let mut payload = Vec::with_capacity(bytes.len() + 4);
        payload.extend_from_slice(&format.to_be_bytes());
        payload.extend_from_slice(bytes);
        if preview {
            self.preview_frame(event, payload);
        } else {
            self.binary(event, payload);
        }
    }
    fn preview_frame(&mut self, event: u32, payload: Vec<u8>) {
        self.binary(event, payload);
    }
    fn interrupted(&self) -> bool;
}

/// ComfyUI `BinaryEventTypes.PREVIEW_IMAGE`.
pub const EVENT_PREVIEW_IMAGE: u32 = 1;
/// Fake progress `max` values that tell SwarmUI the next binary frame is a final output.
pub const SWARM_OUTPUT_IMAGE: u32 = 12345;
pub const SWARM_OUTPUT_VIDEO: u32 = 12346;
pub const SWARM_OUTPUT_TEXT: u32 = 12347;
/// The class SwarmUI adds metadata with, which [`crate::graph::validate`] runs before the other outputs.
pub const ADD_METADATA: &str = "SwarmAddSaveMetadataWS";

/// Per-node execution context.
pub struct ExecContext<'a> {
    pub engine: &'a dyn Engine,
    pub env: &'a ServerEnv,
    pub prompt_id: &'a str,
    pub node_id: String,
    pub events: &'a mut dyn EventSink,
}

impl ExecContext<'_> {
    /// Sends a final output to SwarmUI the way the `SwarmSave*WS` nodes do:
    /// a `progress` with `max = special_id`, then a `PREVIEW_IMAGE` binary frame whose
    /// payload is a 4-byte big-endian format code followed by the file bytes.
    ///
    /// Format codes SwarmUI understands: 1 jpg, 2 png, 3 webp, 4 gif, 5 mp4, 6 webm, 7 mov,
    /// 8 mp3, 9 wav, 10 flac, 11 ogg. For batches, `code | (index << 4)`.
    pub fn send_output(&mut self, special_id: u32, format_code: u32, bytes: &[u8]) {
        self.send_result(special_id, EVENT_PREVIEW_IMAGE, format_code, bytes);
    }

    fn send_result(&mut self, special_id: u32, event: u32, format_code: u32, bytes: &[u8]) {
        self.events.progress(&self.node_id, special_id, special_id);
        self.events.media_frame(event, format_code, bytes, false);
    }

    pub fn check_interrupt(&self) -> Result<(), NodeError> {
        if self.events.interrupted() {
            Err(EngineError::Interrupted.into())
        } else {
            Ok(())
        }
    }
}

impl ProgressSink for ExecContext<'_> {
    fn progress(&mut self, value: u32, max: u32) {
        let node = self.node_id.clone();
        self.events.progress(&node, value, max);
    }

    fn stage(&mut self, name: &str, value: u32, max: u32) {
        let node = self.node_id.clone();
        self.events.stage(&node, name, value, max);
    }

    fn preview(&mut self, image: PreviewImage) {
        let (code, bytes) = match image {
            PreviewImage::Jpeg(b) => (1u32, b),
            PreviewImage::Png(b) => (2u32, b),
            PreviewImage::Rgb(batch) => match encode::jpeg(&batch, 0, 85) {
                Ok(b) => (1u32, b),
                Err(e) => {
                    tracing::warn!("failed to encode preview: {e:#}");
                    return;
                }
            },
        };
        self.events.media_frame(EVENT_PREVIEW_IMAGE, code, &bytes, true);
    }

    fn interrupted(&self) -> bool {
        self.events.interrupted()
    }
}
