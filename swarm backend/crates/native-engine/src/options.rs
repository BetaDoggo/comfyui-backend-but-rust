//! Native backend configuration. Validate before allocating a generator.
use diffusion::h3;

/// The VRAM ComfyUI keeps free without `--reserve-vram`.
pub const COMFY_HEADROOM_MB: usize = diffusion::comfy_memory::DEFAULT_HEADROOM_MB;

pub struct NativeOptions {
    /// VRAM (MB) to leave untouched for the desktop and other applications.
    pub reserve_vram_mb: usize,
    /// `Some(headroom MB)`: ComfyUI's DynamicVRAM memory management, the default; `None` is the legacy planner
    /// (`--legacy-offload`).
    pub comfy_memory: Option<usize>,
    /// Largest side (pixels, at 1:1) of a generation.
    pub max_side: usize,
    pub threads: usize,
    /// Send latent previews while sampling.
    pub live_previews: bool,
    /// Quantize bf16 Anima and MOSS Image blocks to int8 ConvRot as they load (the default); false runs them in bf16.
    pub int8_weights: bool,
    /// Int8 attention on every block of a checkpoint that marks which blocks take it (`--override-attention`).
    pub override_attention: bool,
    /// Default for dense attention when the workflow has no attention patch.
    pub default_int8_attention: bool,
    /// Faster paths whose images aren't byte-identical to the default ones (`--lossy`, see `LoadOptions::lossy`).
    pub lossy: bool,
    /// None selects the GPU default (on for Turing). See `LoadOptions::fp16_shortcuts`.
    pub fp16_shortcuts: Option<bool>,
    /// `--prune-refs`: MiniMax H3 drops a reference video's tokens that barely change (`LoadOptions::prune_refs`; 0 off).
    pub prune_refs: f32,
    /// `--ref-kv-refresh`: MiniMax H3 reuses the keyframes' and references' keys and values between refreshes every this
    /// many evaluations (`LoadOptions::ref_kv_refresh`; 0 or 1 off).
    pub ref_kv_refresh: usize,
    /// `--h3-compact` and `--no-h3-compact`: MiniMax H3's shared buffers (`LoadOptions::h3_compact`; None by length).
    pub h3_compact: Option<bool>,
    /// Sol³ sparse attention on every MiniMax H3 generation (`--sol3`).
    pub sol3: Option<Sol3Options>,
    /// Spark-H3 sparse attention on every MiniMax H3 generation (`--spark`), mutually exclusive with `sol3`.
    pub spark: Option<SparkOptions>,
    /// `--fp4-yolo`: Anima's bf16 blocks load with NVFP4 projections, and its attention is FP4 unless a generation picks
    /// a backend.
    pub fp4_yolo: bool,
}

/// MagoNodes' `MagoSol3Attention` inputs, applied to every MiniMax H3 model.
#[derive(Clone, Copy, Debug)]
pub struct Sol3Options {
    pub dense_steps: usize,
    pub dense_first_blocks: usize,
    pub min_tokens: usize,
}

impl Sol3Options {
    pub(super) fn sparse(&self) -> h3::SparseAttn {
        sparse(h3::SparseMethod::Sol3 { dense_steps: self.dense_steps, dense_first_blocks: self.dense_first_blocks }, self.min_tokens)
    }
}

/// Spark-H3's `MiniMax H3 Spark Attention` node inputs, applied to every MiniMax H3 model: `keep` is its topk_ratio,
/// `warmup` its warmup_ratio; `reblock` and `reweight` off are its ablation modes.
#[derive(Clone, Copy, Debug)]
pub struct SparkOptions {
    pub keep: f64,
    pub warmup: f64,
    pub min_tokens: usize,
    pub reblock: bool,
    pub reweight: bool,
}

impl SparkOptions {
    pub(super) fn sparse(&self) -> h3::SparseAttn {
        sparse(h3::SparseMethod::Spark { keep: self.keep, warmup: self.warmup, reblock: self.reblock, reweight: self.reweight }, self.min_tokens)
    }
}

impl Default for NativeOptions {
    fn default() -> Self {
        Self { reserve_vram_mb: 512, comfy_memory: Some(COMFY_HEADROOM_MB), max_side: 2048, threads: 6, live_previews: false, int8_weights: true, override_attention: false, default_int8_attention: true, lossy: false, fp16_shortcuts: None, prune_refs: 0.0, ref_kv_refresh: 0, h3_compact: None, sol3: None, spark: None, fp4_yolo: false }
    }
}

fn sparse(method: h3::SparseMethod, min_tokens: usize) -> h3::SparseAttn {
    h3::SparseAttn {
        method,
        // Set from the schedule by SparseAttn::for_schedule.
        sigma_start: f32::INFINITY,
        sigma_end: f32::NEG_INFINITY,
        min_tokens,
        dense_blocks: Vec::new(),
        sinks: h3::SparseSinks::ExactKvAndRows,
        extra_tokens: 0,
        verbose: true,
    }
}

impl NativeOptions {
    pub(super) fn checked_max_pixels(&self) -> anyhow::Result<usize> {
        anyhow::ensure!(self.max_side > 0, "--max-side must be positive");
        anyhow::ensure!(self.prune_refs.is_finite() && self.prune_refs >= 0.0, "--prune-refs must be finite and nonnegative");
        if self.sol3.is_some() || self.spark.is_some() {
            anyhow::ensure!(self.sol3.is_none() || self.spark.is_none(), "--sol3 and --spark are mutually exclusive");
            anyhow::ensure!(self.ref_kv_refresh <= 1, "sparse attention cannot reuse reference keys and values");
            anyhow::ensure!(self.h3_compact != Some(true), "sparse attention cannot use compact H3 buffers");
        }
        if let Some(s) = self.spark {
            anyhow::ensure!(s.keep > 0.0 && s.keep <= 1.0 && (0.0..=1.0).contains(&s.warmup), "invalid Spark keep or warmup fraction");
        }
        self.max_side.checked_mul(self.max_side).ok_or_else(|| anyhow::anyhow!("--max-side is too large"))
    }
}

#[test]
fn rejects_invalid_options_before_generator_setup() {
    let mut o = NativeOptions::default();
    assert_eq!(o.checked_max_pixels().unwrap(), 2048 * 2048);
    o.max_side = usize::MAX;
    assert!(o.checked_max_pixels().is_err());
    o.max_side = 512;
    o.spark = Some(SparkOptions { keep: 0.2, warmup: 0.2, min_tokens: 0, reblock: true, reweight: true });
    assert!(o.checked_max_pixels().is_ok());
    o.h3_compact = Some(true);
    assert!(o.checked_max_pixels().is_err());
    o.h3_compact = None;
    o.ref_kv_refresh = 2;
    assert!(o.checked_max_pixels().is_err());
    o.ref_kv_refresh = 1;
    o.sol3 = Some(Sol3Options { dense_steps: 1, dense_first_blocks: 1, min_tokens: 0 });
    assert!(o.checked_max_pixels().is_err());
    o.sol3 = None;
    o.spark.as_mut().unwrap().keep = f64::NAN;
    assert!(o.checked_max_pixels().is_err());
}
