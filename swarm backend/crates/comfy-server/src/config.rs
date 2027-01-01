use std::path::PathBuf;

use clap::Parser;

fn frame_batch_mib(value: &str) -> Result<usize, String> {
    let mib = value.parse::<usize>().map_err(|_| "expected a positive whole number of MiB")?;
    crate::env::FrameLimit::new(mib).map_err(|e| e.to_string())?;
    Ok(mib)
}

/// Command-line configuration. Defaults mirror ComfyUI (`127.0.0.1:8188`).
#[derive(Parser, Debug, Clone)]
#[command(name = "comfy-server", about = "ComfyUI-compatible API server for SwarmUI, backed by a native Rust engine")]
pub struct Config {
    /// Use measured INT8 tiles from a local diffusion --benchmark-gpu run.
    #[arg(long, value_name = "FILE")]
    pub gpu_profile: Option<PathBuf>,
    /// Use the measured attention default unless a workflow selects a backend (can change pixels).
    #[arg(long, requires = "gpu_profile", conflicts_with_all = ["override_attention", "fp4_yolo"])]
    pub auto_attention: bool,
    /// Select Turing FP16 shortcuts by measured speed (can change pixels).
    #[arg(long, requires = "gpu_profile", conflicts_with_all = ["fp16_shortcuts", "no_fp16_shortcuts"])]
    pub auto_fp16_shortcuts: bool,
    #[arg(long, default_value = "127.0.0.1")]
    pub listen: String,

    #[arg(long, default_value_t = 8188)]
    pub port: u16,

    /// Model root(s), laid out like SwarmUI's `Models/` folder (or ComfyUI's `models/`).
    /// Point this at the same folder SwarmUI uses so model names line up. Repeatable.
    #[arg(long = "models-root", default_value = "data/models")]
    pub models_roots: Vec<PathBuf>,

    /// ComfyUI `extra_model_paths` YAML, such as the one SwarmUI writes for its self-started
    /// ComfyUI. Searched before `--models-root`. Repeatable.
    #[arg(long = "extra-model-paths-config")]
    pub extra_model_paths: Vec<PathBuf>,

    #[arg(long, default_value = "data/output")]
    pub output_dir: PathBuf,

    #[arg(long, default_value = "data/input")]
    pub input_dir: PathBuf,

    #[arg(long, default_value = "data/temp")]
    pub temp_dir: PathBuf,

    /// ffmpeg binary used for mp4/webm/mov/mp3/flac/ogg encoding and video input decoding.
    #[arg(long, default_value = "ffmpeg")]
    pub ffmpeg: String,

    /// Maximum size in MiB of one expanded CPU frame batch. Does not cap total RAM or VRAM.
    #[arg(long, default_value_t = 4096, value_name = "MiB", value_parser = frame_batch_mib)]
    pub max_frame_batch_mib: usize,

    /// The `web` folder of a comfy-canvas checkout: the node editor served at `/`, which SwarmUI shows in its Comfy
    /// Workflow tab. Without it there is no editor.
    #[arg(long, overrides_with = "canvas_dir")]
    pub canvas_dir: Option<PathBuf>,

    /// Which engine runs generations: `mock`, or `native` (needs a build with `--features native`).
    #[arg(long, default_value = "mock")]
    pub engine: String,

    /// native engine: VRAM (MB) to leave untouched for the desktop and other applications. Default 256, as ComfyUI's
    /// `--reserve-vram`, or 512 with `--legacy-offload`.
    #[arg(long)]
    pub reserve_vram: Option<usize>,

    /// Size DynamicVRAM headroom from the selected GPU's capacity.
    #[arg(long, conflicts_with_all = ["reserve_vram", "legacy_offload"])]
    pub auto_vram: bool,

    /// Move weights to RAM after this many idle seconds, 0 to keep them resident.
    #[arg(long)]
    pub idle_release_secs: Option<u64>,

    /// Native engine process limit for CUDA page-locked host RAM. 0 disables pinning.
    /// Omit for the usual automatic policy. This does not cap total system RAM.
    #[arg(long, value_name = "MiB")]
    pub max_pinned_ram: Option<usize>,

    /// native engine: plan block residency from activation estimates, the older offloading, instead of the default
    /// ComfyUI DynamicVRAM policy (weights fault into VRAM as they run while there is room, and activations push
    /// them back out).
    #[arg(long, default_value_t = false)]
    pub legacy_offload: bool,

    /// The default now; kept so existing launch arguments still work.
    #[arg(long, hide = true, default_value_t = false, conflicts_with = "legacy_offload")]
    pub comfy_memory_mode: bool,

    /// Does nothing, as pictures have no size limit; kept so existing launch arguments still work.
    #[arg(long, hide = true)]
    pub max_side: Option<usize>,

    /// native engine: send latent previews while sampling. Off by default.
    #[arg(long, default_value_t = false)]
    pub live_previews: bool,

    /// native engine: run bf16 Anima and MOSS Image checkpoints in bf16. By default they are quantized to int8 ConvRot as
    /// they load, for speed. Int8 checkpoints run as stored either way.
    #[arg(long, default_value_t = false)]
    pub no_quant: bool,

    /// native engine: faster paths whose images aren't byte-identical to the default ones. Anima's int8
    /// cross-attention skips the prompt's zero padding (exact in the math), MOSS Image's int8 blocks use a fast SiTU
    /// activation, and WeGen2's attention and shared experts are int8.
    #[arg(long, default_value_t = false)]
    pub lossy: bool,

    /// Native engine only. Use scaled fp16 for large bf16 products, and int8 for pi-H3's NVFP4 linears.
    /// On by default on Turing (sm_75). Rounding can change generated images.
    #[arg(long, visible_alias = "fp16-shortcut", conflicts_with = "no_fp16_shortcuts")]
    pub fp16_shortcuts: bool,
    /// Native engine only. Disable fp16 shortcuts, including on Turing.
    #[arg(long)]
    pub no_fp16_shortcuts: bool,

    /// native engine: Anima's FP4 test, both halves. bf16 Anima checkpoints load with their projections over the image's
    /// tokens in NVFP4 (the rest int8), and attention is FP4 unless a generation picks another backend. Int8 Anima
    /// checkpoints, and LoRAs or SnapRef on Anima, are refused while it is on; other models are unaffected. Needs an RTX
    /// 50-series GPU. Faster, and further from the bf16 model than int8
    #[arg(long, default_value_t = false)]
    pub fp4_yolo: bool,

    /// native engine: int8 attention on every block of a checkpoint that marks which blocks take it (Ming-Image). By
    /// default the blocks it leaves out use flash attention, as in ComfyUI
    #[arg(long)]
    pub override_attention: bool,

    /// native engine: MiniMax H3 drops a reference video's tokens that change by less than this many standard deviations
    /// of its latent from their last kept copy (the first latent frame stays whole). Not byte-identical; 0 is off.
    #[arg(long, default_value_t = 0.0, value_name = "TAU")]
    pub prune_refs: f32,

    /// native engine: MiniMax H3 computes the keyframes' and references' keys and values every N evaluations of each
    /// prompt side and reuses them in between, from page-locked RAM. Not byte-identical; 0 or 1 is off. Not with --sol3 or
    /// --spark.
    #[arg(long, default_value_t = 0, value_name = "N")]
    pub ref_kv_refresh: usize,

    /// Native engine only. MiniMax H3's NVFP4 video checkpoint on a GPU without native FP4: always share buffers and run the
    /// MLP in two parts, to use less VRAM. By default only above 16384 tokens. Not with --sol3 or --spark.
    #[arg(long, conflicts_with = "no_h3_compact")]
    pub h3_compact: bool,
    /// Native engine only. Never share MiniMax H3's buffers, even for a long clip, which then needs more VRAM.
    #[arg(long)]
    pub no_h3_compact: bool,

    /// native engine: Sol³ sparse attention on every MiniMax H3 generation, as MagoNodes' Sol³ Sparse Attention node.
    /// A workflow with its own sparse attention node is refused while this is on.
    #[arg(long, default_value_t = false, conflicts_with = "spark")]
    pub sol3: bool,

    /// With --sol3: the first steps of each schedule that keep dense attention. Default 1.
    #[arg(long, requires = "sol3")]
    pub sol3_dense_steps: Option<usize>,

    /// With --sol3: the leading transformer blocks that keep dense attention on every step. Default 1.
    #[arg(long, requires = "sol3")]
    pub sol3_dense_blocks: Option<usize>,

    /// With --sol3: sequences shorter than this many tokens keep dense attention. Default 4096.
    #[arg(long, requires = "sol3")]
    pub sol3_min_tokens: Option<usize>,

    /// native engine: Spark-H3 sparse attention on every MiniMax H3 generation, as its MiniMax H3 Spark Attention node
    /// on the fidelity preset. A workflow with its own sparse attention node is refused while this is on.
    #[arg(long, default_value_t = false)]
    pub spark: bool,

    /// With --spark: percent of the video's key blocks each query block attends exactly. Default 20.
    #[arg(long, requires = "spark", value_name = "PERCENT")]
    pub spark_keep: Option<f64>,

    /// With --spark: percent of each schedule's steps, rounded up, that keep dense attention first. Default 20.
    #[arg(long, requires = "spark", value_name = "PERCENT")]
    pub spark_warmup: Option<f64>,

    /// With --spark: sequences shorter than this many tokens keep dense attention. Default 12288.
    #[arg(long, requires = "spark")]
    pub spark_min_tokens: Option<usize>,

    /// With --spark: keep the video's own row order instead of reordering each head's rows by Spark's landmark tree.
    #[arg(long, requires = "spark")]
    pub spark_no_reblock: bool,

    /// With --spark: summarise the blocks a query doesn't route by their plain means instead of around the mean video
    /// query.
    #[arg(long, requires = "spark")]
    pub spark_no_reweight: bool,

    /// Mock engine only: artificial delay per sampling step, so progress/previews are visible.
    #[arg(long, default_value_t = 40)]
    pub mock_step_ms: u64,

    /// Mock engine only: don't claim the backlog nodes through `custom_node` (other model
    /// families, third-party packs), so `/object_info` lists only natively implemented nodes.
    #[arg(long, default_value_t = false)]
    pub mock_native_only: bool,

    /// How many finished prompts to keep in `/history`.
    #[arg(long, default_value_t = 1000)]
    pub max_history: usize,

    /// Also list the `todo_nodes.json` classes the engine doesn't claim in `/object_info`
    /// (with their schemas). SwarmUI then enables the matching features, so their workflows
    /// can be generated and inspected; running them still fails validation.
    #[arg(long, default_value_t = false)]
    pub advertise_todo_nodes: bool,
}

impl Config {
    pub fn fp16_shortcuts(&self) -> Option<bool> {
        (self.fp16_shortcuts || self.no_fp16_shortcuts).then_some(self.fp16_shortcuts)
    }

    /// None leaves it to the clip's length.
    pub fn h3_compact(&self) -> Option<bool> {
        (self.h3_compact || self.no_h3_compact).then_some(self.h3_compact)
    }

    /// Config for tests: everything under one temp directory, no mock delay.
    pub fn for_tests(root: &std::path::Path) -> Self {
        Self {
            gpu_profile: None,
            auto_fp16_shortcuts: false,
            auto_attention: false,
            listen: "127.0.0.1".into(),
            port: 0,
            models_roots: vec![root.join("models")],
            extra_model_paths: Vec::new(),
            output_dir: root.join("output"),
            input_dir: root.join("input"),
            temp_dir: root.join("temp"),
            ffmpeg: "ffmpeg".into(),
            max_frame_batch_mib: 4096,
            canvas_dir: None,
            engine: "mock".into(),
            reserve_vram: None,
            auto_vram: false,
            idle_release_secs: None,
            max_pinned_ram: None,
            legacy_offload: false,
            comfy_memory_mode: false,
            max_side: None,
            live_previews: false,
            no_quant: false,
            lossy: false,
            fp16_shortcuts: false,
            no_fp16_shortcuts: false,
            fp4_yolo: false,
            override_attention: false,
            prune_refs: 0.0,
            ref_kv_refresh: 0,
            h3_compact: false,
            no_h3_compact: false,
            sol3: false,
            sol3_dense_steps: None,
            sol3_dense_blocks: None,
            sol3_min_tokens: None,
            spark: false,
            spark_keep: None,
            spark_warmup: None,
            spark_min_tokens: None,
            spark_no_reblock: false,
            spark_no_reweight: false,
            mock_step_ms: 0,
            mock_native_only: false,
            max_history: 100,
            advertise_todo_nodes: false,
        }
    }
}

#[test]
fn h3_compact_flags() {
    let parse = |flags: &[&str]| Config::try_parse_from(std::iter::once("test").chain(flags.iter().copied()));
    assert_eq!(parse(&[]).unwrap().h3_compact(), None);
    assert_eq!(parse(&["--h3-compact"]).unwrap().h3_compact(), Some(true));
    assert_eq!(parse(&["--no-h3-compact"]).unwrap().h3_compact(), Some(false));
    assert_eq!(parse(&["--h3-compact", "--no-h3-compact"]).unwrap_err().kind(), clap::error::ErrorKind::ArgumentConflict);
}

#[test]
fn fp16_shortcut_flags() {
    let parse = |flags: &[&str]| Config::try_parse_from(std::iter::once("test").chain(flags.iter().copied()));
    assert_eq!(parse(&[]).unwrap().fp16_shortcuts(), None);
    assert_eq!(parse(&["--fp16-shortcuts"]).unwrap().fp16_shortcuts(), Some(true));
    assert_eq!(parse(&["--fp16-shortcut"]).unwrap().fp16_shortcuts(), Some(true));
    assert_eq!(parse(&["--no-fp16-shortcuts"]).unwrap().fp16_shortcuts(), Some(false));
    assert_eq!(parse(&["--fp16-shortcuts", "--no-fp16-shortcuts"]).unwrap_err().kind(), clap::error::ErrorKind::ArgumentConflict);
}

#[test]
fn gpu_calibration_flags() {
    let parse = |flags: &[&str]| Config::try_parse_from(std::iter::once("test").chain(flags.iter().copied()));
    let cfg = parse(&[]).unwrap();
    assert!(cfg.gpu_profile.is_none() && !cfg.auto_attention && !cfg.auto_fp16_shortcuts);
    assert!(parse(&["--auto-fp16-shortcuts"]).is_err());
    assert!(parse(&["--auto-attention"]).is_err());
    assert!(parse(&["--gpu-profile", "p", "--auto-attention", "--auto-fp16-shortcuts"]).is_ok());
    assert!(parse(&["--gpu-profile", "p", "--auto-attention", "--fp4-yolo"]).is_err());
    assert!(parse(&["--gpu-profile", "p", "--auto-fp16-shortcuts", "--fp16-shortcuts"]).is_err());
}
