//! Websocket client registry and message framing.
//!
//! Framing matters: SwarmUI decides whether a frame is JSON by checking that its
//! first 8 bytes are exactly `{"type":`, so `type` must always be serialized
//! first. Binary frames are a 4-byte big-endian event id followed by the payload.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use axum::extract::ws::{Message, WebSocket};
use futures_util::{SinkExt, StreamExt};
use serde::Serialize;
use serde_json::{json, Value as Json};
use tokio::sync::{mpsc, oneshot, OwnedSemaphorePermit, Semaphore};

/// Encodes `{"type": event, "data": data}` with `type` first.
pub fn encode_json(event: &str, data: &Json) -> String {
    // Struct field order keeps SwarmUI's required prefix independent of JSON map ordering.
    #[derive(Serialize)]
    struct Frame<'a> {
        r#type: &'a str,
        data: &'a Json,
    }
    serde_json::to_string(&Frame { r#type: event, data }).expect("JSON websocket frame")
}

pub fn encode_binary(event: u32, payload: &[u8]) -> Vec<u8> {
    encode_frame(event, None, payload)
}

fn encode_frame(event: u32, format: Option<u32>, payload: &[u8]) -> Vec<u8> {
    let header = if format.is_some() { 8 } else { 4 };
    let mut out = Vec::with_capacity(header + payload.len());
    out.extend_from_slice(&event.to_be_bytes());
    if let Some(code) = format {
        out.extend_from_slice(&code.to_be_bytes());
    }
    out.extend_from_slice(payload);
    out
}

const CLIENT_BYTES: usize = 256 << 20;
const PREVIEW_BYTES: usize = 8 << 20;
const CLIENT_MESSAGES: usize = 512;

// Hold permits through socket write, including the frame currently in flight.
struct Outbound {
    message: Message,
    _bytes: OwnedSemaphorePermit,
    _preview: Option<OwnedSemaphorePermit>,
}

struct Client {
    conn_id: u64,
    tx: mpsc::Sender<Outbound>,
    bytes: Arc<Semaphore>,
    preview: Arc<Semaphore>,
    // Dropping the client also cancels a stalled socket write.
    _close: oneshot::Sender<()>,
}

impl Client {
    fn enqueue(&self, message: &Message, preview: bool) -> bool {
        let slot = if preview {
            // A stale preview must never take the last slot or byte reserved for final output.
            if self.tx.capacity() <= 1 || matches!(message, Message::Binary(data) if data.len() > PREVIEW_BYTES) {
                return true;
            }
            let Ok(slot) = self.preview.clone().try_acquire_owned() else { return true };
            Some(slot)
        } else {
            None
        };
        // A single large final video may occupy the entire budget. Reserve room for control frames.
        let charge = match message {
            Message::Text(text) if text.len() > 4096 => text.len(),
            Message::Binary(data) if !preview => data.len(),
            _ => 0,
        }.min(CLIENT_BYTES);
        let Ok(bytes) = self.bytes.clone().try_acquire_many_owned(charge as u32) else { return preview };
        self.tx.try_send(Outbound { message: message.clone(), _bytes: bytes, _preview: slot }).is_ok() || preview
    }
}

#[derive(Default)]
struct Registry {
    clients: HashMap<String, Client>,
    next_conn: u64,
}

#[derive(Default)]
pub struct Hub {
    registry: Arc<Mutex<Registry>>,
}

/// Owns the registration even before the upgrade callback runs. Dropping a failed
/// upgrade or a cancelled connection removes only its own generation of the sid.
pub(crate) struct Connection {
    registry: Arc<Mutex<Registry>>,
    sid: String,
    conn_id: u64,
    rx: mpsc::Receiver<Outbound>,
    closed: oneshot::Receiver<()>,
}

impl Drop for Connection {
    fn drop(&mut self) {
        let mut reg = self.registry.lock().unwrap();
        if reg.clients.get(&self.sid).is_some_and(|c| c.conn_id == self.conn_id) {
            reg.clients.remove(&self.sid);
        }
    }
}

impl Hub {
    fn send_to(&self, sid: Option<&str>, msg: Message, preview: bool) {
        let mut reg = self.registry.lock().unwrap();
        let deliver = |id: &str, client: &Client| {
            if client.enqueue(&msg, preview) {
                return true;
            }
            tracing::warn!("disconnecting stalled websocket {id}: delivery backlog exceeded");
            false
        };
        if let Some(id) = sid {
            if reg.clients.get(id).is_some_and(|client| !deliver(id, client)) {
                reg.clients.remove(id);
            }
        } else {
            reg.clients.retain(|id, client| deliver(id, client));
        }
    }

    pub fn send_preview(&self, event: u32, payload: &[u8], sid: Option<&str>) {
        self.send_to(sid, Message::Binary(encode_binary(event, payload).into()), true);
    }

    /// Sends to one client (`sid`) or broadcasts (`None`).
    pub fn send_json(&self, event: &str, data: Json, sid: Option<&str>) {
        self.send_to(sid, Message::Text(encode_json(event, &data).into()), false);
    }

    pub fn send_binary(&self, event: u32, payload: &[u8], sid: Option<&str>) {
        self.send_to(sid, Message::Binary(encode_binary(event, payload).into()), false);
    }

    /// Write both header words into the same allocation as the media.
    pub(crate) fn send_media(&self, event: u32, format: u32, bytes: &[u8], sid: Option<&str>, preview: bool) {
        if preview && bytes.len() > PREVIEW_BYTES - 8 {
            return;
        }
        self.send_to(sid, Message::Binary(encode_frame(event, Some(format), bytes).into()), preview);
    }

    pub fn client_count(&self) -> usize {
        self.registry.lock().unwrap().clients.len()
    }

    /// Register before sending the upgrade response. A client may submit its
    /// prompt on another connection as soon as it receives the HTTP 101.
    pub(crate) fn register(&self, sid: String, queue_remaining: usize) -> Connection {
        let (tx, rx) = mpsc::channel::<Outbound>(CLIENT_MESSAGES);
        let (close, closed) = oneshot::channel();
        let status = json!({ "status": { "exec_info": { "queue_remaining": queue_remaining } }, "sid": sid });
        let status = Message::Text(encode_json("status", &status).into());
        let mut reg = self.registry.lock().unwrap();
        reg.next_conn += 1;
        let conn_id = reg.next_conn;
        let client = Client {
            conn_id, tx, _close: close,
            bytes: Arc::new(Semaphore::new(CLIENT_BYTES)),
            preview: Arc::new(Semaphore::new(1)),
        };
        client.enqueue(&status, false);
        reg.clients.insert(sid.clone(), client);
        Connection { registry: self.registry.clone(), sid, conn_id, rx, closed }
    }

    /// Runs one already upgraded websocket connection until it closes.
    pub async fn serve(&self, socket: WebSocket, sid: String, queue_remaining: usize) {
        self.register(sid, queue_remaining).serve(socket).await
    }
}

impl Connection {
    pub(crate) async fn serve(mut self, socket: WebSocket) {
        let (mut sink, mut stream) = socket.split();
        let writer = async {
            while let Some(frame) = self.rx.recv().await {
                if sink.send(frame.message).await.is_err() {
                    break;
                }
            }
        };
        let reader = async {
            let mut first = true;
            while let Some(Ok(msg)) = stream.next().await {
                match msg {
                    Message::Text(text) if first => {
                        first = false;
                        if serde_json::from_str::<Json>(&text).is_ok_and(|v| v["type"] == "feature_flags") {
                            let reply = Message::Text(encode_json("feature_flags", &server_feature_flags()).into());
                            let reg = self.registry.lock().unwrap();
                            let Some(client) = reg.clients.get(&self.sid) else { break };
                            if client.conn_id != self.conn_id || !client.enqueue(&reply, false) {
                                break;
                            }
                        }
                    }
                    Message::Close(_) => break,
                    _ => {}
                }
            }
        };
        tokio::select! { _ = writer => (), _ = reader => (), _ = &mut self.closed => () }
    }
}

/// What `GET /features` and the websocket `feature_flags` reply report.
pub fn server_feature_flags() -> Json {
    json!({
        "supports_preview_metadata": false,
        "max_upload_size": UPLOAD_LIMIT,
    })
}

pub const UPLOAD_LIMIT: usize = 100 * 1024 * 1024;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swarm_framing_preserves_prefix_and_big_endian_headers() {
        let data = json!({"node":"123", "details":"line\nbreak"});
        let encoded = encode_json("progress", &data);
        assert!(encoded.starts_with("{\"type\":"));
        assert_eq!(serde_json::from_str::<Json>(&encoded).unwrap(), json!({"type":"progress","data":data}));
        let bytes = [0, 255, 1];
        assert_eq!(encode_frame(0x01020304, Some(0x05060708), &bytes), [1, 2, 3, 4, 5, 6, 7, 8, 0, 255, 1]);
        assert_eq!(encode_binary(1, &bytes), [0, 0, 0, 1, 0, 255, 1]);
    }

    #[test]
    fn prompt_events_wait_for_the_socket_and_cancelled_upgrades_clean_up() {
        let hub = Hub::default();
        let mut conn = hub.register("early".into(), 2);
        hub.send_json("execution_start", json!({"prompt_id":"p"}), Some("early"));
        hub.send_json("executing", json!({"node":null}), Some("early"));
        for ty in ["status", "execution_start", "executing"] {
            let Message::Text(text) = conn.rx.try_recv().unwrap().message else { panic!() };
            assert_eq!(serde_json::from_str::<Json>(&text).unwrap()["type"], ty);
        }
        drop(conn);
        assert_eq!(hub.client_count(), 0);
    }

    #[test]
    fn replaced_connection_cannot_unregister_the_new_socket() {
        let hub = Hub::default();
        let mut old = hub.register("same".into(), 0);
        let new = hub.register("same".into(), 0);
        assert!(matches!(old.closed.try_recv(), Err(oneshot::error::TryRecvError::Closed)));
        drop(old);
        hub.send_json("progress", json!({}), Some("same"));
        assert_eq!(new.rx.len(), 2);
        drop(new);
        assert_eq!(hub.client_count(), 0);
    }

    #[test]
    fn stalled_client_sheds_previews_then_disconnects_on_failed_delivery() {
        let hub = Hub::default();
        let (tx, mut rx) = mpsc::channel(2);
        let (close, mut closed) = oneshot::channel();
        let client = Client {
            conn_id: 1, tx, _close: close,
            bytes: Arc::new(Semaphore::new(16)), preview: Arc::new(Semaphore::new(1)),
        };
        hub.registry.lock().unwrap().clients.insert("test".into(), client);
        for _ in 0..20 {
            hub.send_media(1, 1, &[0; 4], None, true);
        }
        assert_eq!(rx.len(), 1);
        // The final frame needs the whole delivery budget, even while a preview is outstanding.
        hub.send_media(1, 5, &[1; 8], None, false);
        assert_eq!(rx.len(), 2);
        drop(rx.try_recv().unwrap());
        hub.send_binary(1, &[2; 5], None);
        assert_eq!(hub.client_count(), 0);
        assert!(matches!(closed.try_recv(), Err(oneshot::error::TryRecvError::Closed)));
    }
}
