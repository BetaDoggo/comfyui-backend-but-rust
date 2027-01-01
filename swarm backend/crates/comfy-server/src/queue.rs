//! The prompt queue and history (ComfyUI's `PromptQueue`).

use std::borrow::Borrow;
use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use serde::{Serialize, Serializer};
use serde_json::{Map, Value as Json};
use swarm_engine_api::Engine;

#[derive(Clone, Debug)]
pub struct QueueItem {
    pub number: i64,
    pub prompt_id: String,
    pub prompt: Json,
    pub extra_data: Json,
    pub outputs: Vec<String>,
    pub client_id: Option<String>,
}

// ComfyUI's tuple form, also embedded as "prompt" in history.
impl Serialize for QueueItem {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        (self.number, &self.prompt_id, &self.prompt, &self.extra_data, &self.outputs).serialize(serializer)
    }
}

impl QueueItem {
    pub fn to_json(&self) -> Json {
        serde_json::to_value(self).expect("JSON prompt")
    }
}

/// Library callers own their prompt. The background worker shares it with queue snapshots.
#[derive(Clone, Debug)]
pub struct HistoryEntry<T = QueueItem> {
    pub item: T,
    pub outputs: Map<String, Json>,
    pub status_str: String,
    pub completed: bool,
    pub messages: Vec<(String, Json)>,
    pub meta: Map<String, Json>,
}

impl<T: Borrow<QueueItem>> Serialize for HistoryEntry<T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;

        #[derive(Serialize)]
        struct Status<'a> {
            status_str: &'a str,
            completed: bool,
            messages: &'a [(String, Json)],
        }
        let status = Status { status_str: &self.status_str, completed: self.completed, messages: &self.messages };
        let mut entry = serializer.serialize_struct("HistoryEntry", 4)?;
        entry.serialize_field("prompt", self.item.borrow())?;
        entry.serialize_field("outputs", &self.outputs)?;
        entry.serialize_field("status", &status)?;
        entry.serialize_field("meta", &self.meta)?;
        entry.end()
    }
}

pub(crate) type SharedHistory = HistoryEntry<Arc<QueueItem>>;

impl<T: Borrow<QueueItem>> HistoryEntry<T> {
    pub(crate) fn map_item<U>(self, map: impl FnOnce(T) -> U) -> HistoryEntry<U> {
        let Self { item, outputs, status_str, completed, messages, meta } = self;
        HistoryEntry { item: map(item), outputs, status_str, completed, messages, meta }
    }

    pub fn to_json(&self) -> Json {
        serde_json::to_value(self).expect("JSON history entry")
    }
}

// Snapshot only the handles under the queue lock. Large media can then be
// serialized directly into the HTTP response while the worker makes progress.
pub(crate) struct QueueSnapshot {
    running: Option<Arc<QueueItem>>,
    pending: Vec<Arc<QueueItem>>,
}

impl Serialize for QueueSnapshot {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct View<'a> {
            queue_running: Vec<&'a QueueItem>,
            queue_pending: Vec<&'a QueueItem>,
        }
        View {
            queue_running: self.running.iter().map(AsRef::as_ref).collect(),
            queue_pending: self.pending.iter().map(AsRef::as_ref).collect(),
        }.serialize(serializer)
    }
}

pub(crate) struct HistorySnapshot(Vec<Arc<SharedHistory>>);

impl Serialize for HistorySnapshot {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_map(self.0.iter().map(|entry| (&entry.item.prompt_id, entry.as_ref())))
    }
}

/// Work the worker thread should do besides running prompts.
#[derive(Clone, Copy, Debug, Default, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FreeRequest {
    pub unload_models: bool,
    pub free_memory: bool,
}

/// Work outside any prompt, such as a chat reply. It answers whoever asked for it itself.
pub type Call = Box<dyn FnOnce(&dyn Engine) + Send>;

pub enum Work<T = QueueItem> {
    Shutdown,
    Prompt(T),
    Call(Call),
    Free(FreeRequest),
}

const MAX_PENDING: usize = 256;
const PENDING_BYTES: usize = 512 << 20;
const HISTORY_BYTES: usize = 256 << 20;
const CALL_BURST: usize = 4;

// Approximate retained heap size without serializing large embedded media again.
fn json_size(value: &Json) -> usize {
    std::mem::size_of::<Json>() + match value {
        Json::String(s) => s.capacity(),
        Json::Array(a) => a.iter().map(json_size).sum(),
        Json::Object(o) => map_size(o),
        _ => 0,
    }
}

fn map_size(o: &Map<String, Json>) -> usize {
    o.iter().map(|(k, v)| k.capacity() + 32 + json_size(v)).sum()
}

impl QueueItem {
    fn size(&self) -> usize {
        json_size(&self.prompt) + json_size(&self.extra_data) + self.outputs.iter().map(String::len).sum::<usize>()
            + self.prompt_id.len() + self.client_id.as_ref().map_or(0, String::len)
    }
}

struct PendingCall {
    bytes: usize,
    cancelled: Option<Arc<AtomicBool>>,
    call: Call,
}

/// Owned by the HTTP request. Cancellation immediately gives back queue space.
/// A call already taken by the worker checks the same flag during generation.
pub(crate) struct CallGuard<'a> {
    queue: &'a PromptQueue,
    flag: Arc<AtomicBool>,
}

impl Drop for CallGuard<'_> {
    fn drop(&mut self) {
        self.flag.store(true, Ordering::SeqCst);
        let mut inner = self.queue.inner.lock().unwrap();
        let index = inner.calls.iter().position(|c| c.cancelled.as_ref().is_some_and(|f| Arc::ptr_eq(f, &self.flag)));
        let removed = index.and_then(|i| inner.calls.remove(i));
        drop(inner);
        drop(removed);
    }
}

#[derive(Default)]
struct Inner {
    stopped: bool,
    call_streak: usize,
    pending: Vec<(usize, Arc<QueueItem>)>,
    calls: VecDeque<PendingCall>,
    running: Option<Arc<QueueItem>>,
    history: VecDeque<(usize, Arc<SharedHistory>)>,
    next_number: i64,
    free: Option<FreeRequest>,
}

impl Inner {
    fn accepts(&self, bytes: usize) -> bool {
        let used = self.pending.iter().map(|p| p.0).chain(self.calls.iter().map(|c| c.bytes)).sum::<usize>();
        !self.stopped && self.pending.len() + self.calls.len() < MAX_PENDING && bytes <= PENDING_BYTES.saturating_sub(used)
    }
}

#[derive(Debug, PartialEq)]
pub(crate) enum AdmissionError { Duplicate, Full }

pub struct PromptQueue {
    inner: Mutex<Inner>,
    cv: Condvar,
    max_history: usize,
    interrupt: AtomicBool,
}

impl PromptQueue {
    pub fn new(max_history: usize) -> Self {
        Self {
            inner: Mutex::new(Inner::default()),
            cv: Condvar::new(),
            max_history,
            interrupt: AtomicBool::new(false),
        }
    }

    pub fn next_number(&self, front: bool) -> i64 {
        let mut g = self.inner.lock().unwrap();
        let n = g.next_number;
        g.next_number += 1;
        if front {
            -n
        } else {
            n
        }
    }

    pub fn push(&self, item: QueueItem) -> bool {
        self.admit(item).is_ok()
    }

    pub(crate) fn admit(&self, item: QueueItem) -> Result<(), AdmissionError> {
        let size = item.size();
        let mut g = self.inner.lock().unwrap();
        if g.pending.iter().any(|(_, p)| p.prompt_id == item.prompt_id)
            || g.running.as_ref().is_some_and(|p| p.prompt_id == item.prompt_id)
            || g.history.iter().any(|(_, h)| h.item.prompt_id == item.prompt_id)
        {
            return Err(AdmissionError::Duplicate);
        }
        if !g.accepts(size) {
            return Err(AdmissionError::Full);
        }
        let pos = g.pending.partition_point(|(_, p)| p.number <= item.number);
        g.pending.insert(pos, (size, Arc::new(item)));
        self.cv.notify_one();
        Ok(())
    }

    pub fn call(&self, bytes: usize, call: Call) -> bool {
        self.enqueue_call(PendingCall { bytes, call, cancelled: None })
    }

    pub(crate) fn call_until_drop(&self, bytes: usize, flag: Arc<AtomicBool>, call: Call) -> Option<CallGuard<'_>> {
        self.enqueue_call(PendingCall { bytes, call, cancelled: Some(flag.clone()) })
            .then(|| CallGuard { queue: self, flag })
    }

    fn enqueue_call(&self, pending: PendingCall) -> bool {
        let mut g = self.inner.lock().unwrap();
        if !g.accepts(pending.bytes) {
            return false;
        }
        g.calls.push_back(pending);
        self.cv.notify_one();
        true
    }

    pub fn shutdown(&self) {
        let mut g = self.inner.lock().unwrap();
        g.stopped = true;
        self.interrupt.store(true, Ordering::SeqCst);
        g.pending.clear();
        g.calls.clear();
        self.cv.notify_all();
    }

    /// Return owned work, waiting up to `wait` or indefinitely if omitted.
    pub fn next_work(&self, wait: Option<Duration>) -> Option<Work> {
        self.next_shared_work(wait).map(|work| match work {
            Work::Prompt(item) => Work::Prompt(Arc::unwrap_or_clone(item)),
            Work::Call(call) => Work::Call(call),
            Work::Free(free) => Work::Free(free),
            Work::Shutdown => Work::Shutdown,
        })
    }

    pub(crate) fn next_shared_work(&self, wait: Option<Duration>) -> Option<Work<Arc<QueueItem>>> {
        // An idle timeout beyond the platform clock's range is effectively unbounded.
        let deadline = wait.and_then(|w| Instant::now().checked_add(w));
        let mut g = self.inner.lock().unwrap();
        loop {
            if g.stopped {
                return Some(Work::Shutdown);
            }
            if let Some(f) = g.free.take() {
                return Some(Work::Free(f));
            }
            if g.pending.is_empty() || g.call_streak < CALL_BURST {
                if let Some(c) = g.calls.pop_front() {
                    g.call_streak = g.call_streak.saturating_add(1);
                    return Some(Work::Call(c.call));
                }
            }
            if !g.pending.is_empty() {
                let (_, item) = g.pending.remove(0);
                g.call_streak = 0;
                g.running = Some(item.clone());
                self.interrupt.store(false, Ordering::SeqCst);
                return Some(Work::Prompt(item));
            }
            g = match deadline {
                Some(d) => {
                    let left = d.saturating_duration_since(Instant::now());
                    if left.is_zero() {
                        return None;
                    }
                    self.cv.wait_timeout(g, left).unwrap().0
                }
                None => self.cv.wait(g).unwrap(),
            };
        }
    }

    pub fn finish(&self, entry: HistoryEntry) {
        self.finish_shared(entry.map_item(Arc::new));
    }

    pub(crate) fn finish_shared(&self, entry: SharedHistory) {
        let mut g = self.inner.lock().unwrap();
        g.running = None;
        self.record(&mut g, entry);
    }

    fn record(&self, g: &mut Inner, entry: SharedHistory) {
        let size = entry.item.size() + map_size(&entry.outputs) + map_size(&entry.meta)
            + entry.messages.iter().map(|(k, v)| k.len() + json_size(v)).sum::<usize>();
        if let Some(pos) = g.history.iter().position(|(_, h)| h.item.prompt_id == entry.item.prompt_id) {
            g.history.remove(pos);
        }
        g.history.push_back((size, Arc::new(entry)));
        let mut bytes = g.history.iter().map(|h| h.0).sum::<usize>();
        // Always keep the latest accepted result available for the client's follow-up GET.
        while g.history.len() > self.max_history || (bytes > HISTORY_BYTES && g.history.len() > 1) {
            bytes -= g.history.pop_front().unwrap().0;
        }
    }

    pub fn request_free(&self, req: FreeRequest) {
        let mut g = self.inner.lock().unwrap();
        let cur = g.free.unwrap_or_default();
        g.free = Some(FreeRequest { unload_models: cur.unload_models || req.unload_models, free_memory: cur.free_memory || req.free_memory });
        self.cv.notify_all();
    }

    /// Only a targeted interrupt can remove pending work. Publish history under
    /// the same lock so a worker cannot start it or reuse its ID in between.
    pub fn interrupt(&self, prompt_id: Option<&str>) -> Option<(Arc<QueueItem>, Json)> {
        let mut g = self.inner.lock().unwrap();
        if g.running.as_ref().is_some_and(|r| prompt_id.is_none_or(|id| r.prompt_id == id)) {
            self.interrupt.store(true, Ordering::SeqCst);
            return None;
        }
        let id = prompt_id?;
        let pos = g.pending.iter().position(|(_, p)| p.prompt_id == id)?;
        let (_, item) = g.pending.remove(pos);
        let data = serde_json::json!({"prompt_id":id, "node_id":null, "node_type":null,
            "executed":[], "timestamp":crate::executor::now_ms()});
        self.record(&mut g, HistoryEntry {
            item: item.clone(), outputs: Map::new(), meta: Map::new(), status_str: "error".into(),
            completed: false, messages: vec![("execution_interrupted".into(), data.clone())],
        });
        Some((item, data))
    }

    pub fn is_interrupted(&self) -> bool {
        self.interrupt.load(Ordering::SeqCst)
    }

    pub fn delete_pending(&self, ids: &[String]) {
        let ids: HashSet<_> = ids.iter().map(String::as_str).collect();
        self.inner.lock().unwrap().pending.retain(|(_, p)| !ids.contains(p.prompt_id.as_str()));
    }

    pub fn clear_pending(&self) {
        let _removed = std::mem::take(&mut self.inner.lock().unwrap().pending);
    }

    pub fn remaining(&self) -> usize {
        let g = self.inner.lock().unwrap();
        g.pending.len() + g.running.is_some() as usize
    }

    pub(crate) fn queue_snapshot(&self) -> QueueSnapshot {
        let g = self.inner.lock().unwrap();
        QueueSnapshot {
            running: g.running.clone(),
            pending: g.pending.iter().map(|(_, item)| item.clone()).collect(),
        }
    }

    pub fn queue_json(&self) -> Json {
        serde_json::to_value(self.queue_snapshot()).expect("JSON queue")
    }

    pub(crate) fn history_snapshot(&self, prompt_id: Option<&str>, max_items: Option<usize>, offset: Option<usize>) -> HistorySnapshot {
        let g = self.inner.lock().unwrap();
        let entries = match prompt_id {
            Some(id) => g.history.iter().find(|(_, h)| h.item.prompt_id == id).map(|(_, h)| h.clone()).into_iter().collect(),
            None => {
                let total = g.history.len();
                let max = max_items.unwrap_or(total);
                let start = offset.unwrap_or_else(|| total.saturating_sub(max));
                g.history.iter().skip(start).take(max).map(|(_, h)| h.clone()).collect()
            }
        };
        HistorySnapshot(entries)
    }

    pub fn history_json(&self, prompt_id: Option<&str>, max_items: Option<usize>, offset: Option<usize>) -> Json {
        serde_json::to_value(self.history_snapshot(prompt_id, max_items, offset)).expect("JSON history")
    }

    pub fn delete_history(&self, ids: &[String]) {
        let ids: HashSet<_> = ids.iter().map(String::as_str).collect();
        self.inner.lock().unwrap().history.retain(|(_, h)| !ids.contains(h.item.prompt_id.as_str()));
    }

    pub fn clear_history(&self) {
        let _removed = std::mem::take(&mut self.inner.lock().unwrap().history);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn queued(id: &str, number: i64) -> QueueItem {
        QueueItem {
            number, prompt_id: id.into(), prompt: json!({"1":{"inputs":{"media":"payload"}}}),
            outputs: vec!["1".into()], extra_data: json!({"client_id":"client"}), client_id: Some("client".into()),
        }
    }

    fn completed<T>(item: T) -> HistoryEntry<T> {
        HistoryEntry {
            item, status_str: "success".into(), completed: true, outputs: Map::new(), meta: Map::new(),
            messages: vec![("execution_success".into(), json!({"timestamp": 1}))],
        }
    }

    #[test]
    fn cancelling_pending_work_keeps_the_running_job_and_its_flag() {
        let q = PromptQueue::new(5);
        for id in ["active", "waiting", "next"] { q.admit(queued(id, 0)).unwrap(); }
        let Some(Work::Prompt(active)) = q.next_work(None) else { panic!() };
        assert_eq!(q.interrupt(Some("waiting")).unwrap().0.prompt_id, "waiting");
        assert!(!q.is_interrupted());
        assert_eq!(q.remaining(), 2);
        assert!(q.interrupt(Some("waiting")).is_none());
        assert_eq!(q.admit(queued("waiting", 0)), Err(AdmissionError::Duplicate));
        q.interrupt(Some("active"));
        assert!(q.is_interrupted());
        q.finish(completed(active));
        let Some(Work::Prompt(next)) = q.next_work(None) else { panic!() };
        assert_eq!(next.prompt_id, "next");
        assert!(!q.is_interrupted());
    }

    #[test]
    fn prompt_id_is_reserved_until_history_eviction() {
        let q = PromptQueue::new(1);
        let submit = || q.admit(queued("same", 0));
        submit().unwrap();
        assert_eq!(submit(), Err(AdmissionError::Duplicate));
        let Some(Work::Prompt(item)) = q.next_shared_work(Some(Duration::ZERO)) else { panic!() };
        assert_eq!(submit(), Err(AdmissionError::Duplicate));
        q.finish_shared(completed(item));
        assert_eq!(submit(), Err(AdmissionError::Duplicate));
        q.clear_history();
        submit().unwrap();
    }

    #[test]
    fn snapshots_share_media_and_preserve_comfy_wire_format_after_eviction() {
        let queue = PromptQueue::new(1);
        assert!(queue.push(queued("later", 2)));
        assert!(queue.push(queued("first", 1)));
        let Some(Work::Prompt(item)) = queue.next_shared_work(Some(Duration::ZERO)) else { panic!() };
        let snapshot = queue.queue_snapshot();
        assert!(Arc::ptr_eq(snapshot.running.as_ref().unwrap(), &item));
        queue.finish_shared(completed(item.clone()));
        let history = queue.history_snapshot(Some("first"), None, None);
        assert!(Arc::ptr_eq(&history.0[0].item, &item));
        let Some(Work::Prompt(next)) = queue.next_work(Some(Duration::ZERO)) else { panic!() };
        queue.finish(completed(next));
        assert_eq!(queue.history_json(Some("first"), None, None), json!({}));

        let first = json!([1, "first", {"1":{"inputs":{"media":"payload"}}}, {"client_id":"client"}, ["1"]]);
        let encoded = serde_json::to_vec(&snapshot).unwrap();
        assert_eq!(serde_json::from_slice::<Json>(&encoded).unwrap(), json!({
            "queue_running": [first], "queue_pending": [queued("later", 2)]
        }));
        let encoded = serde_json::to_vec(&history).unwrap();
        assert_eq!(serde_json::from_slice::<Json>(&encoded).unwrap(), json!({"first":{
            "prompt": first, "outputs": {}, "meta": {},
            "status": {"status_str":"success","completed":true,"messages":[["execution_success",{"timestamp":1}]]}
        }}));
        assert_eq!(queue.queue_json(), json!({"queue_running": [], "queue_pending": []}));
    }

    #[test]
    fn history_offsets_and_replacement_keep_completion_order() {
        let queue = PromptQueue::new(3);
        for (n, id) in ["a", "b", "c", "b"].into_iter().enumerate() {
            queue.finish(completed(queued(id, n as i64)));
        }
        let latest = queue.history_json(None, Some(2), None);
        assert_eq!(latest.as_object().unwrap().keys().collect::<Vec<_>>(), ["c", "b"]);
        assert_eq!(latest["b"]["prompt"][0], 3);
        assert_eq!(queue.history_json(None, Some(1), Some(1)), json!({"c":latest["c"]}));
        assert_eq!(queue.history_json(None, None, Some(4)), json!({}));
        assert_eq!(queue.history_json(None, Some(0), None), json!({}));
    }

    #[test]
    fn disconnected_calls_release_pending_space_and_interrupt_active_work() {
        let queue = PromptQueue::new(2);
        let flag = Arc::new(AtomicBool::new(false));
        let guard = queue.call_until_drop(PENDING_BYTES, flag.clone(), Box::new(|_| unreachable!())).unwrap();
        assert!(!queue.push(queued("waiting", 0)));
        drop(guard);
        assert!(queue.push(queued("waiting", 0)));
        assert!(matches!(queue.next_work(Some(Duration::ZERO)), Some(Work::Prompt(_))));
        assert!(flag.load(Ordering::SeqCst));

        let active = Arc::new(AtomicBool::new(false));
        let guard = queue.call_until_drop(1, active.clone(), Box::new(|_| {})).unwrap();
        assert!(matches!(queue.next_work(Some(Duration::ZERO)), Some(Work::Call(_))));
        assert!(!active.load(Ordering::SeqCst));
        drop(guard);
        assert!(active.load(Ordering::SeqCst));
    }

    #[test]
    fn prompts_get_a_turn_and_shutdown_wakes_worker() {
        let queue = PromptQueue::new(2);
        assert!(!queue.call(PENDING_BYTES + 1, Box::new(|_| {})));
        for _ in 0..CALL_BURST + 1 {
            assert!(queue.call(1, Box::new(|_| {})));
        }
        assert!(queue.push(QueueItem {
            number: 0, prompt_id: "p".into(), prompt: json!({}), outputs: vec![], extra_data: Json::Null, client_id: None,
        }));
        for _ in 0..CALL_BURST {
            assert!(matches!(queue.next_work(Some(Duration::ZERO)), Some(Work::Call(_))));
        }
        assert!(matches!(queue.next_work(Some(Duration::ZERO)), Some(Work::Prompt(_))));
        queue.interrupt(Some("other"));
        assert!(!queue.is_interrupted());
        queue.shutdown();
        assert!(queue.is_interrupted());
        assert!(matches!(queue.next_work(Some(Duration::MAX)), Some(Work::Shutdown)));
        assert!(!queue.call(1, Box::new(|_| {})));
    }
}
