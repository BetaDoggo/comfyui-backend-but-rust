use std::io::IsTerminal;
use std::sync::Arc;

use clap::Parser;
use comfy_server::config::Config;
use comfy_server::mock_engine::MockEngine;
use swarm_engine_api::Engine;

// Keep the usual reserve on small GPUs. Cap the desktop allowance on large cards.
#[cfg(any(feature = "native", test))]
fn auto_headroom(bytes: usize) -> usize {
    (bytes / (32 * 1024 * 1024)).clamp(256, 1024)
}

#[test]
fn capacity_reserve_has_a_floor_and_a_cap() {
    for (gib, expected) in [(6, 256), (8, 256), (16, 512), (24, 768), (48, 1024)] {
        assert_eq!(auto_headroom(gib << 30), expected);
    }
    assert!(Config::try_parse_from(["server", "--auto-vram", "--reserve-vram", "0"]).is_err());
    assert!(Config::try_parse_from(["server", "--auto-vram", "--legacy-offload"]).is_err());
}

fn make_engine(cfg: &Config) -> anyhow::Result<Arc<dyn Engine>> {
    if cfg.auto_vram && cfg.engine != "native" {
        anyhow::bail!("--auto-vram needs --engine native");
    }
    if (cfg.legacy_offload || cfg.comfy_memory_mode) && cfg.engine != "native" {
        anyhow::bail!("--legacy-offload and --comfy-memory-mode need --engine native");
    }
    if !(cfg.prune_refs >= 0.0 && cfg.prune_refs.is_finite()) {
        anyhow::bail!("--prune-refs takes a threshold of 0 or more, not {}", cfg.prune_refs);
    }
    if cfg.ref_kv_refresh > 1 && (cfg.sol3 || cfg.spark) {
        anyhow::bail!("--ref-kv-refresh with --sol3 or --spark: the reused keys and values don't take sparse attention");
    }
    if cfg.h3_compact && (cfg.sol3 || cfg.spark) {
        anyhow::bail!("--h3-compact with --sol3 or --spark: the shared buffers don't take sparse attention");
    }
    if cfg.h3_compact().is_some() && cfg.engine != "native" {
        anyhow::bail!("--h3-compact and --no-h3-compact need --engine native");
    }
    if (cfg.sol3 || cfg.spark) && cfg.engine != "native" {
        anyhow::bail!("--sol3 and --spark need --engine native");
    }
    let (keep, warmup) = (cfg.spark_keep.unwrap_or(20.0), cfg.spark_warmup.unwrap_or(20.0));
    if !(keep > 0.0 && keep <= 100.0) || !(0.0..=100.0).contains(&warmup) {
        anyhow::bail!("--spark-keep takes a percent above 0 up to 100, and --spark-warmup one from 0 to 100");
    }
    if cfg.gpu_profile.is_some() && cfg.engine != "native" {
        anyhow::bail!("--gpu-profile needs --engine native");
    }
    if cfg.max_pinned_ram.is_some() && cfg.engine != "native" {
        anyhow::bail!("--max-pinned-ram needs --engine native");
    }
    if cfg.fp16_shortcuts().is_some() && cfg.engine != "native" {
        anyhow::bail!("--fp16-shortcuts and --no-fp16-shortcuts need --engine native");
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
            if let Some(mib) = cfg.max_pinned_ram {
                native_engine::set_max_pinned_ram(mib)?;
            }
            let mut default_int8_attention = true;
            let mut fp16_shortcuts = cfg.fp16_shortcuts();
            if let Some(path) = &cfg.gpu_profile {
                let profile = native_engine::install_gpu_profile(path)?;
                if cfg.auto_attention {
                    default_int8_attention = profile.attention == "int8";
                    eprintln!("GPU profile selected {} as the default attention backend", profile.attention);
                }
                if cfg.auto_fp16_shortcuts {
                    fp16_shortcuts = Some(profile.fp16_shortcuts.ok_or_else(|| anyhow::anyhow!("--auto-fp16-shortcuts requires sm_75"))?);
                }
            }
            // Serves every family the diffusion library runs; the checkpoint picks which.
            let headroom = if cfg.auto_vram {
                let (_, bytes) = native_engine::gpu_memory()?;
                let mib = auto_headroom(bytes);
                eprintln!("Automatic VRAM reserve: {mib} MiB");
                mib
            } else {
                cfg.reserve_vram.unwrap_or(native_engine::COMFY_HEADROOM_MB)
            };
            let options = native_engine::NativeOptions {
                reserve_vram_mb: cfg.reserve_vram.unwrap_or(512),
                comfy_memory: (!cfg.legacy_offload).then_some(headroom),
                live_previews: cfg.live_previews,
                int8_weights: !cfg.no_quant,
                lossy: cfg.lossy,
                default_int8_attention,
                fp16_shortcuts,
                prune_refs: cfg.prune_refs,
                ref_kv_refresh: cfg.ref_kv_refresh,
                h3_compact: cfg.h3_compact(),
                fp4_yolo: cfg.fp4_yolo,
                override_attention: cfg.override_attention,
                sol3: cfg.sol3.then(|| native_engine::Sol3Options {
                    dense_steps: cfg.sol3_dense_steps.unwrap_or(1),
                    dense_first_blocks: cfg.sol3_dense_blocks.unwrap_or(1),
                    min_tokens: cfg.sol3_min_tokens.unwrap_or(4096),
                }),
                spark: cfg.spark.then(|| native_engine::SparkOptions {
                    keep: keep / 100.0,
                    warmup: warmup / 100.0,
                    min_tokens: cfg.spark_min_tokens.unwrap_or(12288),
                    reblock: !cfg.spark_no_reblock,
                    reweight: !cfg.spark_no_reweight,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_limit_is_validated_before_engine_startup() {
        let parse = |mib: &str| Config::try_parse_from(["comfy-server", "--max-frame-batch-mib", mib]);
        assert_eq!(parse("1").unwrap().max_frame_batch_mib, 1);
        assert!(parse("0").is_err());
        assert!(parse(&usize::MAX.to_string()).is_err());
        assert!(parse("1.5").is_err());
    }

    #[test]
    fn pin_limit_is_optional_and_native_only() {
        let parse = |args: &[&str]| Config::try_parse_from(std::iter::once("comfy-server").chain(args.iter().copied()));
        assert_eq!(parse(&[]).unwrap().max_pinned_ram, None);
        assert_eq!(parse(&["--engine", "native", "--max-pinned-ram", "4096"]).unwrap().max_pinned_ram, Some(4096));
        assert!(parse(&["--max-pinned-ram=-1"]).is_err());
        let mock = parse(&["--engine", "mock", "--max-pinned-ram", "0"]).unwrap();
        assert_eq!(mock.max_pinned_ram, Some(0));
        assert!(make_engine(&mock).err().unwrap().to_string().contains("--max-pinned-ram"));
    }
}
