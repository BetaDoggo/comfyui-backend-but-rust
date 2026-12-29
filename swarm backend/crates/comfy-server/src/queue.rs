//! The prompt queue and history (ComfyUI's `PromptQueue`).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Map, Value as Json};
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

impl QueueItem {
    /// ComfyUI's tuple form: `[number, prompt_id, prompt, extra_data, outputs_to_execute]`.
    pub fn to_json(&self) -> Json {
        json!([self.number, self.prompt_id, self.prompt, self.extra_data, self.outputs])
    }
}

#[derive(Clone, Debug)]
pub struct HistoryEntry {
    pub item: QueueItem,
    pub outputs: Map<String, Json>,
    pub status_str: String,
    pub completed: bool,
    pub messages: Vec<(String, Json)>,
    pub meta: Map<String, Json>,
}

impl HistoryEntry {
    pub fn to_json(&self) -> Json {
        json!({
            "prompt": self.item.to_json(),
            "outputs": self.outputs,
            "status": {
                "status_str": self.status_str,
                "completed": self.completed,
                "messages": self.messages.iter().map(|(k, v)| json!([k, v])).collect::<Vec<_>>(),
            },
            "meta": self.meta,
        })
    }
}

/// Work the worker thread should do besides running prompts.
#[derive(Clone, Copy, Debug, Default)]
pub struct FreeRequest {
    pub unload_models: bool,
    pub free_memory: bool,
}

/// Work outside any prompt, such as a chat reply. It answers whoever asked for it itself.
pub type Call = Box<dyn FnOnce(&dyn Engine) + Send>;

pub enum Work {
    Shutdown,
    Prompt(QueueItem),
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

#[derive(Default)]
struct Inner {
    stopped: bool,
    call_streak: usize,
    pending: Vec<(usize, QueueItem)>,
    calls: VecDeque<(usize, Call)>,
    running: Option<QueueItem>,
    history: VecDeque<(usize, HistoryEntry)>,
    next_number: i64,
    free: Option<FreeRequest>,
}

impl Inner {
    fn accepts(&self, bytes: usize) -> bool {
        let used = self.pending.iter().map(|p| p.0).chain(self.calls.iter().map(|c| c.0)).sum::<usize>();
        !self.stopped && self.pending.len() + self.calls.len() < MAX_PENDING && bytes <= PENDING_BYTES.saturating_sub(used)
    }
}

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
        let size = item.size();
        let mut g = self.inner.lock().unwrap();
        if !g.accepts(size) {
            return false;
        }
        let pos = g.pending.partition_point(|(_, p)| p.number <= item.number);
        g.pending.insert(pos, (size, item));
        self.cv.notify_one();
        true
    }

    pub fn call(&self, bytes: usize, call: Call) -> bool {
        let mut g = self.inner.lock().unwrap();
        if !g.accepts(bytes) {
            return false;
        }
        g.calls.push_back((bytes, call));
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

    /// Blocks until there is something to do.
    /// The next work, waiting up to `wait` for it (for ever without one).
    pub fn next_work(&self, wait: Option<Duration>) -> Option<Work> {
        let deadline = wait.map(|w| Instant::now() + w);
        let mut g = self.inner.lock().unwrap();
        loop {
            if g.stopped {
                return Some(Work::Shutdown);
            }
            if let Some(f) = g.free.take() {
                return Some(Work::Free(f));
            }
            if g.pending.is_empty() || g.call_streak < CALL_BURST {
                if let Some((_, c)) = g.calls.pop_front() {
                    g.call_streak = g.call_streak.saturating_add(1);
                    return Some(Work::Call(c));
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
        let size = entry.item.size() + map_size(&entry.outputs) + map_size(&entry.meta)
            + entry.messages.iter().map(|(k, v)| k.len() + json_size(v)).sum::<usize>();
        let mut g = self.inner.lock().unwrap();
        g.running = None;
        if let Some(pos) = g.history.iter().position(|(_, h)| h.item.prompt_id == entry.item.prompt_id) {
            g.history.remove(pos);
        }
        g.history.push_back((size, entry));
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

    /// `POST /interrupt`: with a prompt id, only interrupts if that prompt is the one running.
    pub fn interrupt(&self, prompt_id: Option<&str>) {
        let g = self.inner.lock().unwrap();
        match (&g.running, prompt_id) {
            (Some(r), Some(id)) if r.prompt_id == id => self.interrupt.store(true, Ordering::SeqCst),
            (Some(_), None) => self.interrupt.store(true, Ordering::SeqCst),
            _ => {}
        }
    }

    pub fn is_interrupted(&self) -> bool {
        self.interrupt.load(Ordering::SeqCst)
    }

    pub fn delete_pending(&self, ids: &[String]) {
        self.inner.lock().unwrap().pending.retain(|(_, p)| !ids.contains(&p.prompt_id));
    }

    pub fn clear_pending(&self) {
        self.inner.lock().unwrap().pending.clear();
    }

    pub fn remaining(&self) -> usize {
        let g = self.inner.lock().unwrap();
        g.pending.len() + g.running.is_some() as usize
    }

    pub fn queue_json(&self) -> Json {
        let g = self.inner.lock().unwrap();
        json!({
            "queue_running": g.running.iter().map(QueueItem::to_json).collect::<Vec<_>>(),
            "queue_pending": g.pending.iter().map(|(_, p)| p.to_json()).collect::<Vec<_>>(),
        })
    }

    pub fn history_json(&self, prompt_id: Option<&str>, max_items: Option<usize>, offset: Option<usize>) -> Json {
        let g = self.inner.lock().unwrap();
        let mut out = Map::new();
        match prompt_id {
            Some(id) => {
                if let Some((_, h)) = g.history.iter().find(|(_, h)| h.item.prompt_id == id) {
                    out.insert(id.to_string(), h.to_json());
                }
            }
            None => {
                let total = g.history.len();
                let max = max_items.unwrap_or(total);
                let start = offset.unwrap_or_else(|| total.saturating_sub(max));
                for (_, h) in g.history.iter().skip(start).take(max) {
                    out.insert(h.item.prompt_id.clone(), h.to_json());
                }
            }
        }
        Json::Object(out)
    }

    pub fn delete_history(&self, ids: &[String]) {
        self.inner.lock().unwrap().history.retain(|(_, h)| !ids.contains(&h.item.prompt_id));
    }

    pub fn clear_history(&self) {
        self.inner.lock().unwrap().history.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert!(matches!(queue.next_work(None), Some(Work::Shutdown)));
        assert!(!queue.call(1, Box::new(|_| {})));
    }
}
