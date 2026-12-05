use std::io::IsTerminal;
use std::sync::Arc;

use clap::Parser;
use comfy_server::config::Config;
use comfy_server::mock_engine::MockEngine;
use swarm_engine_api::Engine;

fn make_engine(cfg: &Config) -> anyhow::Result<Arc<dyn Engine>> {
    if (cfg.legacy_offload || cfg.comfy_memory_mode) && cfg.engine != "native" {
        anyhow::bail!("--legacy-offload and --comfy-memory-mode need --engine native");
    }
    if cfg.sol3 && cfg.engine != "native" {
        anyhow::bail!("--sol3 needs --engine native");
    }
    if cfg.fp4_yolo && cfg.engine != "native" {
        anyhow::bail!("--fp4-yolo needs --engine native");
    }
    if cfg.fp4_yolo && cfg.no_quant {
        anyhow::bail!("--fp4-yolo and --no-quant contradict each other");
    }
    match cfg.engine.as_str() {
        "mock" => Ok(Arc::new(if cfg.mock_native_only { MockEngine::native_only(cfg.mock_step_ms) } else { MockEngine::new(cfg.mock_step_ms) })),
        #[cfg(feature = "native")]
        "native" => {
            // Serves every family the diffusion library runs; the checkpoint picks which.
            let options = native_engine::NativeOptions {
                reserve_vram_mb: cfg.reserve_vram.unwrap_or(512),
                comfy_memory: (!cfg.legacy_offload).then(|| cfg.reserve_vram.unwrap_or(native_engine::COMFY_HEADROOM_MB)),
                max_side: cfg.max_side,
                live_previews: cfg.live_previews,
                int8_weights: !cfg.no_quant,
                lossy: cfg.lossy,
                fp4_yolo: cfg.fp4_yolo,
                override_attention: cfg.override_attention,
                sol3: cfg.sol3.then(|| native_engine::Sol3Options {
                    dense_steps: cfg.sol3_dense_steps.unwrap_or(1),
                    dense_first_blocks: cfg.sol3_dense_blocks.unwrap_or(1),
                    min_tokens: cfg.sol3_min_tokens.unwrap_or(4096),
                }),
                ..Default::default()
            };
            Ok(Arc::new(native_engine::NativeEngine::new(&options)?))
        }
        #[cfg(not(feature = "native"))]
        "native" => anyhow::bail!("this build has no native engine; rebuild with --features native"),
        other => anyhow::bail!("unknown --engine {other} (mock | native)"),
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_ansi(std::io::stdout().is_terminal())
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info,comfy_server=info".into()))
        .init();
    let cfg = Config::parse();

    let engine = make_engine(&cfg)?;

    let (addr, handle) = comfy_server::spawn(&cfg, engine).await?;
    tracing::info!("comfy-server listening on http://{addr} ({} engine)", cfg.engine);
    tracing::info!("model roots: {:?}, model path files: {:?}", cfg.models_roots, cfg.extra_model_paths);
    tracing::info!("in SwarmUI: Server -> Backends -> add 'ComfyUI API By URL' with address http://{addr}");
    handle.await?;
    Ok(())
}
