//! H3 attention settings shared by the CLI, native server and CUDA implementation.

/// ComfyUI's `BlockSparseAttention` on the blocks' self-attention, through comfy-kitchen's Sol-Attn kernels.
#[derive(Clone, Debug, PartialEq)]
pub struct SparseAttn {
    pub method: SparseMethod,
    /// Sparse while the video sigma is in `sigma_end..=sigma_start`, dense outside.
    pub sigma_start: f32,
    pub sigma_end: f32,
    /// Shorter sequences stay dense.
    pub min_tokens: usize,
    /// Blocks that always run dense, by their index in the checkpoint.
    pub dense_blocks: Vec<usize>,
    pub sinks: SparseSinks,
    /// Unrouted tokens each query block attends exactly: 0, or a multiple of 64 up to 256.
    pub extra_tokens: usize,
    /// Log, once per sequence length, whether the attention ran sparse.
    pub verbose: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SparseMethod {
    /// The training-free adaptive threshold, in sigmas of each query block's score distribution.
    Sol { tau: f32 },
    /// SLA-style: keep this fraction of the key blocks of every query block.
    TopK { ratio: f64 },
    /// Sol³ (csrc/sol3_attn.cu), as MagoNodes' `MagoSol3Attention` runs it: dense for the first `dense_steps` steps of
    /// the schedule and in the first `dense_first_blocks` blocks, by position. Every row before the video is its
    /// protected prefix, so `sinks` and `extra_tokens` don't apply.
    Sol3 { dense_steps: usize, dense_first_blocks: usize },
    /// Spark-H3 (csrc/spark_attn.cu), as its ComfyUI node runs it on the "fidelity" preset: dense for the first `warmup`
    /// share of the schedule's steps, rounded up; then each head's video rows reordered by Spark's landmark tree
    /// (`reblock`) and the video's 64-row key blocks routed top-k, `keep` of them for each query block, each query
    /// attending the rest through their summaries around the mean video query (`reweight`, else their plain means). Every
    /// row before the video, and the video's last partial block, is exact, so `sinks` and `extra_tokens` don't apply.
    Spark { keep: f64, warmup: f64, reblock: bool, reweight: bool },
}

/// What of the packed text and audio rows stays exact.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SparseSinks {
    Off,
    /// Every query attends the text and audio rows exactly.
    ExactKv,
    /// That, and the audio query rows attend everything exactly.
    ExactKvAndRows,
}
