//! Literal loader results survive across jobs until invalidated or evicted.
use super::{classify, graph, Executor, HashMap, InputRef, Value};

const CAPACITY: usize = 256;

#[derive(Default)]
pub(super) struct LoaderCache {
    entries: HashMap<String, Entry>,
    clock: u64,
}

struct Entry {
    values: Vec<Value>,
    touched: u64,
}

impl LoaderCache {
    pub(super) fn clear(&mut self) {
        self.entries.clear();
    }

    pub(super) fn get(&mut self, key: &str) -> Option<&Vec<Value>> {
        let entry = self.entries.get_mut(key)?;
        self.clock += 1;
        entry.touched = self.clock;
        Some(&entry.values)
    }

    pub(super) fn insert(&mut self, key: String, values: Vec<Value>) {
        self.clock += 1;
        self.entries.insert(key, Entry { values, touched: self.clock });
        // Scan only on overflow. This keeps hits constant-time without a second copy of each key.
        if self.entries.len() > CAPACITY {
            let oldest = self.entries.values().map(|e| e.touched).min().unwrap();
            self.entries.retain(|_, e| e.touched != oldest);
            tracing::debug!(evicted = 1, "loader cache capacity reached");
        }
    }

    #[cfg(test)]
    pub(super) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

impl Executor {
    pub(super) fn cache_key(node: &graph::GraphNode) -> Option<String> {
        if node.inputs.values().any(|v| matches!(classify(v), Some(InputRef::Link { .. }))) {
            return None;
        }
        // SwarmUI may rebuild a graph with a different field order. Only
        // canonicalize the input map, never reorder a list of model files.
        let ordered: std::collections::BTreeMap<_, _> = node.inputs.iter().collect();
        let inputs = serde_json::to_string(&ordered).ok()?;
        (inputs.len() <= 64 * 1024).then(|| format!("{}|{inputs}", node.class_type))
    }
}

#[test]
fn equivalent_loader_inputs_reuse_a_key_but_different_settings_do_not() {
    let key = |inputs: serde_json::Value| Executor::cache_key(&graph::GraphNode {
        class_type: "UNETLoader".into(), inputs: inputs.as_object().unwrap().clone(),
    });
    use serde_json::json;
    let first = key(json!({"unet_name":"a","weight_dtype":"default"}));
    assert_eq!(first, key(json!({"weight_dtype":"default","unet_name":"a"})));
    assert_ne!(first, key(json!({"unet_name":"a","weight_dtype":"fp8_e4m3fn"})));
    assert_ne!(first, key(json!({"unet_name":"b","weight_dtype":"default"})));
}

#[test]
fn overflow_preserves_recent_hits_and_replacements() {
    let mut cache = LoaderCache::default();
    for i in 0..CAPACITY {
        cache.insert(i.to_string(), vec![]);
    }
    assert!(cache.get("0").is_some());
    cache.insert("1".into(), vec![Value::Int(4)]);
    assert!(cache.get("2").is_some());
    cache.insert("extra".into(), vec![]);
    assert_eq!(cache.entries.len(), CAPACITY);
    assert!(cache.get("3").is_none());
    assert!(cache.get("0").is_some());
    assert!(matches!(cache.get("1").unwrap().as_slice(), [Value::Int(4)]));
}
