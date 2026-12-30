//! H3 video options are checked before opening checkpoints or creating CUDA streams.
use super::Args;
use anyhow::{bail, ensure, Result};
use diffusion::h3::{SparseAttn, SparseMethod, SparseSinks};
use diffusion::samplers::ModelSampling;

impl Args {
    /// Also checked when --h3 detects an image-only checkpoint.
    pub(crate) fn reject_video_options(&self) -> Result<()> {
        let flags = [
            (self.first_frame.is_some(), "--first-frame"),
            (self.last_frame.is_some(), "--last-frame"),
            (!self.ref_video.is_empty(), "--ref-video"),
            (!self.ref_audio.is_empty(), "--ref-audio"),
            (self.context_windows.is_some(), "--context-windows"),
            (self.frames.is_some(), "--frames"),
            (self.riflex.is_some(), "--riflex"),
            (self.ref_kv_refresh.is_some(), "--ref-kv-refresh"),
            (self.prune_refs.is_some(), "--prune-refs"),
            (self.h3_compact, "--h3-compact"),
            (self.no_h3_compact, "--no-h3-compact"),
            (self.sparse.is_some(), "--sparse"),
        ];
        if let Some((_, name)) = flags.iter().find(|(present, _)| *present) {
            bail!("{name} requires a MiniMax H3 video checkpoint (--h3)");
        }
        Ok(())
    }

    pub(crate) fn check_sparse(&self) -> Result<()> {
        let mode = self.sparse.as_deref();
        let flags = [
            (self.sparse_tau.is_some(), "--sparse-tau", mode == Some("sol"), "sol"),
            (self.sparse_keep.is_some(), "--sparse-keep", matches!(mode, Some("sla" | "spark")), "sla or spark"),
            (self.sparse_start.is_some(), "--sparse-start", matches!(mode, Some("sol" | "sla")), "sol or sla"),
            (self.sparse_extra_tokens.is_some(), "--sparse-extra-tokens", matches!(mode, Some("sol" | "sla")), "sol or sla"),
            (self.sol3_dense_steps.is_some(), "--sol3-dense-steps", mode == Some("sol3"), "sol3"),
            (self.sol3_dense_blocks.is_some(), "--sol3-dense-blocks", mode == Some("sol3"), "sol3"),
            (self.spark_warmup.is_some(), "--spark-warmup", mode == Some("spark"), "spark"),
            (self.spark_no_reblock, "--spark-no-reblock", mode == Some("spark"), "spark"),
            (self.spark_no_reweight, "--spark-no-reweight", mode == Some("spark"), "spark"),
        ];
        if let Some((_, flag, _, required)) = flags.iter().find(|(set, _, applies, _)| *set && !*applies) {
            bail!("{flag} needs --sparse {required}");
        }
        ensure!(self.sparse_min_tokens.is_none() || mode.is_some(), "--sparse-min-tokens needs --sparse");
        if let Some(tau) = self.sparse_tau {
            ensure!(tau.is_finite() && tau >= 0.0, "--sparse-tau must be finite and non-negative");
        }
        if let Some(percent) = self.sparse_keep {
            ensure!(percent > 0.0 && percent <= 100.0, "--sparse-keep takes a percent above 0 up to 100");
        }
        if let Some(start) = self.sparse_start {
            ensure!((0.0..=1.0).contains(&start), "--sparse-start must be between 0 and 1");
        }
        if let Some(warmup) = self.spark_warmup {
            ensure!((0.0..=100.0).contains(&warmup), "--spark-warmup must be between 0 and 100");
        }
        if let Some(tokens) = self.sparse_extra_tokens {
            ensure!(tokens <= 256 && tokens % 64 == 0, "--sparse-extra-tokens takes 0 to 256 in steps of 64");
        }
        Ok(())
    }

    pub(crate) fn sparse_attention(&self, ms: ModelSampling) -> Result<Option<SparseAttn>> {
        let method = match self.sparse.as_deref() {
            None => return Ok(None),
            Some("sol") => SparseMethod::Sol { tau: self.sparse_tau.unwrap_or(1.3) },
            Some("sla") => SparseMethod::TopK { ratio: self.sparse_keep.unwrap_or(10.0) / 100.0 },
            Some("sol3") => SparseMethod::Sol3 {
                dense_steps: self.sol3_dense_steps.unwrap_or(1),
                dense_first_blocks: self.sol3_dense_blocks.unwrap_or(1),
            },
            Some("spark") => SparseMethod::Spark {
                keep: self.sparse_keep.unwrap_or(20.0) / 100.0,
                warmup: self.spark_warmup.unwrap_or(20.0) / 100.0,
                reblock: !self.spark_no_reblock,
                reweight: !self.spark_no_reweight,
            },
            Some(name) => bail!("unknown --sparse method {name} (sol, sla, sol3 or spark)"),
        };
        let sol3 = matches!(method, SparseMethod::Sol3 { .. });
        let own_prefix = sol3 || matches!(method, SparseMethod::Spark { .. });
        Ok(Some(SparseAttn {
            method,
            sigma_start: ms.percent_to_sigma(self.sparse_start.unwrap_or(0.2)),
            sigma_end: ms.percent_to_sigma(1.0),
            min_tokens: self.sparse_min_tokens.unwrap_or(if sol3 { 4096 } else { 12288 }),
            dense_blocks: Vec::new(),
            sinks: SparseSinks::ExactKvAndRows,
            extra_tokens: if own_prefix { 0 } else { self.sparse_extra_tokens.unwrap_or(256) },
            verbose: true,
        }))
    }
}
