//! A ComfyUI-API-compatible server that SwarmUI can add as a "ComfyUI API By URL"
//! backend. It validates and executes ComfyUI prompts by lowering each node into
//! calls on a [`swarm_engine_api::Engine`].

pub mod chat;
pub mod config;
pub mod encode;
pub mod env;
pub mod executor;
pub mod graph;
pub mod mock_engine;
pub mod models;
pub mod nodes;
mod preflight;
pub mod python;
pub mod queue;
pub mod resample;
pub mod routes;
pub mod schema;
pub mod todo;
pub mod value;
pub mod ws;

use std::net::SocketAddr;
use std::sync::Arc;

use swarm_engine_api::Engine;

use crate::config::Config;
use crate::env::ServerEnv;
use crate::executor::Executor;
use crate::nodes::NodeRegistry;
use crate::queue::PromptQueue;
use crate::routes::AppState;
use crate::ws::Hub;

// Owned by the router only. The executor holds the queue but never holds this guard.
struct Worker {
    queue: Arc<PromptQueue>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.queue.shutdown();
        if let Some(thread) = self.thread.take() {
            // A running kernel can take time to notice cancellation. Keep Tokio responsive.
            let _ = std::thread::Builder::new().name("engine-shutdown".into()).spawn(move || {
                if thread.join().is_err() {
                    tracing::error!("engine worker terminated unexpectedly");
                }
            });
        }
    }
}

/// Builds the app state and starts the worker thread. Returns the axum router.
pub fn build(cfg: &Config, engine: Arc<dyn Engine>) -> anyhow::Result<axum::Router> {
    let mut env = ServerEnv::from_config(cfg)?;
    env.attention_backends = engine.info().attention_backends;
    let env = Arc::new(env);
    let registry = Arc::new(NodeRegistry::standard(&env, engine.as_ref()));
    let queue = Arc::new(PromptQueue::new(cfg.max_history));
    let hub = Arc::new(Hub::default());
    let mut executor = Executor::new(registry.clone(), engine.clone(), env.clone(), queue.clone(), hub.clone());
    executor.idle_release_secs = cfg.idle_release_secs;
    let thread = std::thread::Builder::new().name("engine-worker".into()).spawn(move || executor.run_forever())?;
    let canvas_dir = cfg.canvas_dir.as_deref().filter(|dir| {
        let found = dir.join("index.html").is_file();
        if !found {
            tracing::warn!("no node editor in {}: SwarmUI's Comfy Workflow tab won't load", dir.display());
        }
        found
    });
    let worker = Arc::new(Worker { queue: queue.clone(), thread: Some(thread) });
    Ok(routes::router(AppState { registry, env, queue, hub, engine }, canvas_dir).layer(axum::Extension(worker)))
}

/// Binds and serves in the background; returns the bound address (use port 0 in tests).
pub async fn spawn(cfg: &Config, engine: Arc<dyn Engine>) -> anyhow::Result<(SocketAddr, tokio::task::JoinHandle<()>)> {
    let listener = tokio::net::TcpListener::bind((cfg.listen.as_str(), cfg.port)).await?;
    let addr = listener.local_addr()?;
    let app = build(cfg, engine)?;
    let handle = tokio::spawn(async move {
        if let Err(e) = axum::serve(listener, app).await {
            tracing::error!("server error: {e}");
        }
    });
    Ok((addr, handle))
}
