//! Websocket client registry and message framing.
//!
//! Framing matters: SwarmUI decides whether a frame is JSON by checking that its
//! first 8 bytes are exactly `{"type":`, so `type` must always be serialized
//! first. Binary frames are a 4-byte big-endian event id followed by the payload.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use axum::extract::ws::{Message, WebSocket};
use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Map, Value as Json};
use tokio::sync::{mpsc, oneshot, OwnedSemaphorePermit, Semaphore};

/// Encodes `{"type": event, "data": data}` with `type` first.
pub fn encode_json(event: &str, data: &Json) -> String {
    let mut m = Map::new();
    m.insert("type".into(), json!(event));
    m.insert("data".into(), data.clone());
    Json::Object(m).to_string()
}

pub fn encode_binary(event: u32, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + 4);
    out.extend_from_slice(&event.to_be_bytes());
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
pub struct Hub {
    clients: Mutex<HashMap<String, Client>>,
    next_conn: Mutex<u64>,
}

impl Hub {
    fn send_to(&self, sid: Option<&str>, msg: Message, preview: bool) {
        self.clients.lock().unwrap().retain(|id, client| {
            if sid.is_some_and(|s| s != id) || client.enqueue(&msg, preview) {
                return true;
            }
            tracing::warn!("disconnecting stalled websocket {id}: delivery backlog exceeded");
            false
        });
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

    pub fn client_count(&self) -> usize {
        self.clients.lock().unwrap().len()
    }

    /// Runs one websocket connection until it closes.
    pub async fn serve(&self, socket: WebSocket, sid: String, queue_remaining: usize) {
        let (mut sink, mut stream) = socket.split();
        let (tx, mut rx) = mpsc::channel::<Outbound>(CLIENT_MESSAGES);
        let (close, closed) = oneshot::channel();
        let conn_id = {
            let mut n = self.next_conn.lock().unwrap();
            *n += 1;
            *n
        };
        // Reusing a clientId replaces the old connection, like ComfyUI.
        let client = Client {
            conn_id, tx, _close: close,
            bytes: Arc::new(Semaphore::new(CLIENT_BYTES)),
            preview: Arc::new(Semaphore::new(1)),
        };
        let status = json!({ "status": { "exec_info": { "queue_remaining": queue_remaining } }, "sid": sid });
        client.enqueue(&Message::Text(encode_json("status", &status).into()), false);
        self.clients.lock().unwrap().insert(sid.clone(), client);

        let writer = async {
            while let Some(frame) = rx.recv().await {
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
                            self.send_json("feature_flags", server_feature_flags(), Some(&sid));
                        }
                    }
                    Message::Close(_) => break,
                    _ => {}
                }
            }
        };
        tokio::select! { _ = writer => (), _ = reader => (), _ = closed => () }
        {
            let mut clients = self.clients.lock().unwrap();
            if clients.get(&sid).is_some_and(|c| c.conn_id == conn_id) {
                clients.remove(&sid);
            }
        }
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
    fn stalled_client_sheds_previews_then_disconnects_on_failed_delivery() {
        let hub = Hub::default();
        let (tx, mut rx) = mpsc::channel(2);
        let (close, mut closed) = oneshot::channel();
        let client = Client {
            conn_id: 1, tx, _close: close,
            bytes: Arc::new(Semaphore::new(16)), preview: Arc::new(Semaphore::new(1)),
        };
        hub.clients.lock().unwrap().insert("test".into(), client);
        for _ in 0..20 {
            hub.send_preview(1, &[0; 4], None);
        }
        assert_eq!(rx.len(), 1);
        // The final frame needs the whole delivery budget, even while a preview is outstanding.
        hub.send_binary(1, &[1; 12], None);
        assert_eq!(rx.len(), 2);
        drop(rx.try_recv().unwrap());
        hub.send_binary(1, &[2; 5], None);
        assert_eq!(hub.client_count(), 0);
        assert!(matches!(closed.try_recv(), Err(oneshot::error::TryRecvError::Closed)));
    }
}
