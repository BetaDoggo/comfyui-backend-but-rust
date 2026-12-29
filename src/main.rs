//! The `diffusion` CLI: every model family the library runs, from the command line. docs/USAGE.md lists the flags.

use anyhow::{bail, Context, Result};
use clap::Parser;
use diffusion::samplers::ModelSampling;
use diffusion::pipeline::Prompt;
use diffusion::families::{self, Defaults};
use diffusion::{pipeline, st};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;


#[derive(Parser, Debug, Clone)]
#[command(version, about = "ComfyUI-compatible generation from quantized checkpoints; Krea 2 unless a model flag picks another \
    family (docs/USAGE.md)")]
// The flags in the `mode` group pick the model or tool that runs, so clap refuses any two of them together.
struct Args {
    /// Text prompt
    #[arg(short, long, default_value = "a red fox sitting in a snowy forest, golden hour, photograph")]
    prompt: String,
    /// Seed (same noise as ComfyUI's KSampler for the same seed)
    #[arg(short, long, default_value_t = 42)]
    seed: u64,
    #[arg(long, default_value_t = 1024)]
    width: usize,
    #[arg(long, default_value_t = 1024)]
    height: usize,
    /// Steps (default 8; 12 on Ming-Image and Ideogram 4.6; 20 on SD 1.x and SDXL; the distilled grid's own on MiniMax-H3-Image)
    #[arg(long)]
    steps: Option<usize>,
    /// Sampling shift (default the family's: 1.15 on Krea 2, 3 on Anima, 5 on MOSS Image, 0.69 on Qwen Image 2.1, 3.16 on
    /// Ming-Image).
    /// Refused where the model fixes its own, as on MiniMax H3
    #[arg(long)]
    shift: Option<f64>,
    /// File with one prompt per line (models are loaded once for all of them)
    #[arg(long)]
    prompt_file: Option<PathBuf>,
    /// Images per prompt (seed, seed+1, ...)
    #[arg(short = 'n', long, default_value_t = 1)]
    count: usize,
    /// Images of a prompt sampled together, through the model at once. Each keeps its seed's noise; the sampler's own
    /// noise is one tensor for the batch, as in ComfyUI
    #[arg(long, default_value_t = 1)]
    batch: usize,
    /// Output path; with several images, "_<i>" is inserted before the extension
    #[arg(short, long, default_value = "output.png")]
    out: PathBuf,
    /// Folder holding Stable-diffusion/, clip/ and VAE/ (default: $MODELS_ROOT, else ./models)
    #[arg(long)]
    models: Option<PathBuf>,
    /// Diffusion model, instead of the default file in the models folder
    #[arg(long)]
    dit: Option<PathBuf>,
    /// Text encoder, instead of the default file in the models folder
    #[arg(long)]
    te: Option<PathBuf>,
    /// VAE, instead of the default file in the models folder
    #[arg(long)]
    vae: Option<PathBuf>,
    /// VRAM (MB) to leave untouched for the desktop / other apps (default 256, as ComfyUI's --reserve-vram; 512 with
    /// --legacy-offload)
    #[arg(long)]
    reserve_vram: Option<usize>,
    /// Limit CUDA page-locked host RAM across all models and transfers. 0 disables pinning.
    /// Omit for the usual automatic policy. This does not cap total system RAM.
    #[arg(long, value_name = "MiB")]
    max_pinned_ram: Option<usize>,
    /// Force the number of DiT blocks kept resident in VRAM (needs --legacy-offload)
    #[arg(long)]
    resident_blocks: Option<usize>,
    /// Cast buffers for streamed blocks (the streaming ring's slots with --legacy-offload)
    #[arg(long, default_value_t = 2)]
    slots: usize,
    /// Plan block residency from activation estimates, our older offloading, instead of the default ComfyUI
    /// DynamicVRAM policy (weights fault into VRAM as they run while there is room, activations push them back out)
    #[arg(long)]
    legacy_offload: bool,
    /// The default now; kept so existing command lines still work
    #[arg(long, hide = true, conflicts_with = "legacy_offload")]
    comfy_memory_mode: bool,
    /// Loader threads
    #[arg(long, default_value_t = 6)]
    threads: usize,
    /// FlashAttention tile variant (0: 128x64, 1: 128x32)
    #[arg(long, default_value_t = 0)]
    attn_variant: i32,
    /// Attention for the DiT blocks: "int8" (SageAttention-style INT8 attention from comfy-kitchen,
    /// fastest) or "flash" (bf16 FlashAttention-2, matches ComfyUI's default numerics most closely). Anima also takes
    /// "fp4", a test of NVFP4 attention on RTX 50-series FP4 tensor cores.
    /// Default int8 for every model but WeGen2, which takes flash; on Ming-Image, for the blocks its checkpoint marks for
    /// it
    #[arg(long)]
    attention: Option<String>,
    /// Int8 attention on every block of a checkpoint that marks which blocks take it (Ming-Image): the blocks it leaves
    /// out use flash otherwise
    #[arg(long, conflicts_with = "attention")]
    override_attention: bool,
    /// Use the noise stored in a ComfyUI reference dump (tools/ref_dump.py) instead of the seed
    #[arg(long)]
    ref_noise: Option<PathBuf>,
    /// Write intermediate tensors (safetensors) for parity checks
    #[arg(long)]
    dump: Option<PathBuf>,
    /// Run Anima instead of Krea 2 (--dit and --te then default to the Anima files, --shift to 3)
    #[arg(long, group = "mode")]
    anima: bool,
    /// Anima: record each block's mean image token and mean token norm, per step, averaged over every image of the
    /// run, to this safetensors file (activation steering, see docs/STEERING.md)
    #[arg(long)]
    steer_record: Option<PathBuf>,
    /// Anima: steer the image tokens with this vector (tools/steer_build.py) or map (tools/steer_fit.py) file.
    /// Repeatable as FILE[:ALPHA[:STEPS[:BLOCKS]]], each part defaulting to --steer-alpha, --steer-steps, --steer-blocks
    #[arg(long)]
    steer: Vec<String>,
    /// Steering strength, in multiples of the vector file's `norm` (tools/steer_build.py: the recorded difference)
    #[arg(long, default_value_t = 1.0, allow_hyphen_values = true)]
    steer_alpha: f32,
    /// Blocks steered, "a-b" with b exclusive (default every block)
    #[arg(long)]
    steer_blocks: Option<String>,
    /// Steps steered, "a-b" with b exclusive, counted from 0
    #[arg(long, default_value = "0-3")]
    steer_steps: String,
    /// Don't rescale steered tokens back to their norm
    #[arg(long)]
    steer_no_preserve: bool,
    /// Anima: start from this picture (PNG, resized to --width x --height) instead of empty noise: img2img
    #[arg(long)]
    init_image: Option<PathBuf>,
    /// With --init-image: how much of the schedule runs, as ComfyUI's KSampler denoise
    #[arg(long, default_value_t = 1.0)]
    denoise: f64,
    /// A training-free style reference picture (PNG), see docs/STEERING.md. Anima: read through shared self-attention
    /// and/or --style-adain. Krea 2: residual AdaIN only, at --style-adain (the node's 0.6; --style-steps 2-8 is its restyle)
    #[arg(long)]
    style_image: Option<PathBuf>,
    /// Weight on the reference's attention logits (1 = as the image's own tokens)
    #[arg(long, default_value_t = 1.0)]
    style_strength: f32,
    /// The reference pass's prompt (default: the node's for the model family)
    #[arg(long)]
    style_caption: Option<String>,
    /// Steps that read the reference, "a-b" with b exclusive
    #[arg(long, default_value = "0-8")]
    style_steps: String,
    /// Blocks that read the reference, "a-b" with b exclusive (default every block)
    #[arg(long)]
    style_blocks: Option<String>,
    /// The reference's RoPE frame: 0 overlays it on the target's positions, higher sets it apart in time
    #[arg(long, default_value_t = 0.0)]
    style_frame: f32,
    /// Don't read the reference's keys and values in self-attention (with --style-adain: statistics only)
    #[arg(long)]
    style_no_attention: bool,
    /// Residual AdaIN towards the reference's per-channel statistics, 0 to 1 (0 = off)
    #[arg(long, default_value_t = 0.0)]
    style_adain: f32,
    /// Blocks AdaIN runs after, "a-b" with b exclusive (default every block)
    #[arg(long)]
    style_adain_blocks: Option<String>,
    /// Shuffle the reference in square tiles of this many pixels (a multiple of 16; 0 = off): texture stays, objects don't
    #[arg(long, default_value_t = 0)]
    style_shuffle: usize,
    /// The reference is shrunk (never enlarged) to this many megapixels before encoding
    #[arg(long, default_value_t = 1.0)]
    style_megapixels: f64,
    /// Anima: concept steering in cross-attention, towards this prompt and away from --concept-null
    #[arg(long)]
    concept: Option<String>,
    #[arg(long, default_value = "")]
    concept_null: String,
    /// Concept steering's strength
    #[arg(long, default_value_t = 1.0, allow_hyphen_values = true)]
    concept_alpha: f32,
    /// Concept steering's steps, "a-b" with b exclusive
    #[arg(long, default_value = "0-8")]
    concept_steps: String,
    /// Concept steering's blocks, "a-b" with b exclusive (default every block)
    #[arg(long)]
    concept_blocks: Option<String>,
    /// Anima: keep every --steer-token-stride-th image token of --steer-token-blocks at --steer-token-steps whole, to
    /// this safetensors file (for tools/steer_fit.py)
    #[arg(long)]
    steer_tokens: Option<PathBuf>,
    /// Blocks whose tokens are kept, comma separated
    #[arg(long, default_value = "8,13,18")]
    steer_token_blocks: String,
    /// Steps whose tokens are kept, "a-b" with b exclusive
    #[arg(long, default_value = "0-4")]
    steer_token_steps: String,
    #[arg(long, default_value_t = 33)]
    steer_token_stride: usize,
    /// Run MOSS Image instead of Krea 2 (--dit, --te and --vae then default to the MOSS files, --shift to 5)
    #[arg(long, group = "mode")]
    moss: bool,
    /// Run Ming-Image 0.2 Design instead of Krea 2 (--dit, --te and --vae then default to its files, --steps to 12 and
    /// --shift to 3.16). Saves RGBA
    #[arg(long, group = "mode")]
    ming: bool,
    /// Run Ideogram 4.6 instead of Krea 2 (--dit, --te and --vae then default to its files, --steps to 12 and --scheduler
    /// to ideogram46). --image: pictures to edit, the first the one being edited
    #[arg(long, group = "mode")]
    ideogram: bool,
    /// Run an SD 1.x checkpoint (--dit defaults to SD 1.5; its text encoder and VAE come from the same file unless
    /// --vae is given). --steps defaults to 20 and --cfg to 7
    #[arg(long, group = "mode")]
    sd: bool,
    /// Run an SDXL checkpoint, as --sd does (--dit defaults to SDXL base 1.0)
    #[arg(long, group = "mode")]
    sdxl: bool,
    /// SD 1.x and SDXL: CLIPSetLastLayer's stop_at_clip_layer, -1 for the last layer, -2 for "clip skip 2"
    #[arg(long, allow_hyphen_values = true)]
    clip_layer: Option<i32>,
    /// Run a bf16 Anima or MOSS Image checkpoint in bf16. By default its blocks are quantized to int8 ConvRot as it loads, for
    /// speed (in RAM; the file is only read)
    #[arg(long)]
    no_quant: bool,
    /// Anima only, a test: quantize a bf16 checkpoint's projections over the image's tokens to NVFP4 as it loads (w4a4 on
    /// RTX 50-series FP4 tensor cores, with ConvRot's rotation), the rest to int8 ConvRot. LoRAs and SnapRef are refused
    #[arg(long)]
    fp4_weights: bool,
    /// Faster paths whose images aren't byte-identical to the default: Anima's int8 cross-attention skips the prompt's
    /// zero padding (exact in the math), MOSS Image's int8 blocks use a fast SiTU activation, WeGen2's attention and
    /// shared experts are quantized to int8, and the vision tower that reads prompt pictures (Krea 2, Qwen Image 2.1,
    /// MiniMax H3) runs its attention in bf16 flash attention instead of f32
    #[arg(long)]
    lossy: bool,
    /// Use scaled fp16 for large bf16 products and fuse pi-H3 corrections.
    /// On by default on Turing (sm_75). Rounding can change generated images.
    #[arg(long, visible_alias = "fp16-shortcut", conflicts_with = "no_fp16_shortcuts")]
    fp16_shortcuts: bool,
    /// Disable fp16 shortcuts, including on Turing.
    #[arg(long)]
    no_fp16_shortcuts: bool,
    /// MiniMax H3: drop a reference video's tokens that change by less than this many standard deviations of its latent
    /// from their last kept copy, so still parts are read once (the first latent frame stays whole). Not byte-identical
    /// to the default; 0, the default, keeps every token
    #[arg(long, value_name = "TAU")]
    prune_refs: Option<f32>,
    /// MiniMax H3: RIFLEx, for clips longer than the model's own. RoPE time frequency K (8 is the one H3's 345 frames
    /// span) is slowed so that one period covers the clip; below about 339 frames nothing changes
    #[arg(long, value_name = "K", num_args = 0..=1, default_missing_value = "8")]
    riflex: Option<usize>,
    /// MiniMax H3: compute the keyframes' and references' keys and values every N evaluations of each prompt side and
    /// reuse them in between, leaving those rows out of the blocks; the cache sits in page-locked RAM. Not
    /// byte-identical to the default; 0 or 1, the default, computes them every time. Not with sparse attention
    #[arg(long, value_name = "N")]
    ref_kv_refresh: Option<usize>,
    /// Run MiniMax H3 (text to video with audio); --dit and --te then default to its files
    #[arg(long, group = "mode")]
    h3: bool,
    /// Run MiniMax-H3-Image (text to image); --dit, --te and --vae then default to its files, --steps to its 6
    #[arg(long, group = "mode")]
    h3_image: bool,
    /// Run Nemotron-Labs-Image (autoregressive text to image); --dit then defaults to its converted file. Takes --prompt,
    /// --prompt-file, --seed, --width, --height (multiples of 16), --count, --batch (up to 8) and --temperature
    #[arg(long, group = "mode")]
    nemotron: bool,
    /// Run Beers-CPT (text to image in pixels; with --image, an edit of the pictures); --dit then defaults to its folder.
    /// Takes --prompt, --prompt-file, --negative, --seed, --width, --height (multiples of 32), --steps (75), --cfg (4, or 6
    /// for an edit), --shift (3, or 6 for an edit), --image-cfg, --kappa, --count, --batch and --image
    #[arg(long, group = "mode")]
    beers: bool,
    /// Run WeGen2 (text to image in pixels; with --image, an edit or a composition of the pictures, in order); --dit then
    /// defaults to its converted file. Takes --prompt, --prompt-file, --seed, --width, --height (multiples of 32), --steps
    /// (50 schedule points), --cfg (text guidance, 4), --image-cfg (an edit's image guidance, 1), --count and --image
    #[arg(long, group = "mode")]
    wegen2: bool,
    /// Beers: an edit's guidance by its pictures (default 1.25; 1 skips the unconditional branch). WeGen2: its image
    /// guidance (default 1, off)
    #[arg(long)]
    image_cfg: Option<f32>,
    /// Beers: the two-end-dense schedule's kappa (default 0.35)
    #[arg(long)]
    kappa: Option<f64>,
    /// Beers: compare every stage of the first step, and the image, with a dump of tools/beers_ref.py, whose settings and
    /// noise it takes (--image gives an edit's picture)
    #[arg(long)]
    beers_ref: Option<PathBuf>,
    /// Softmax temperature of Nemotron-Labs-Image's image tokens (default 0.9, the model card's) or of --generate-text's
    /// (default 0.7); 0 takes the likeliest token
    #[arg(long)]
    temperature: Option<f32>,
    /// Write text instead of an image: --prompt (or each line of --prompt-file) rewritten as a detailed prompt, or answered
    /// under --system. --te picks the model, a Qwen3-VL 4B (the default) or 8B text encoder, or a Qwen3.5
    /// 9B one. --seed and --count apply
    #[arg(long, group = "mode")]
    generate_text: bool,
    /// Expand --prompt (or each line of --prompt-file) with TIPO v2.1: --te is its model.safetensors, with tokenizer.json
    /// beside it. --width and --height give the aspect ratio; --seed, --count, --max-tokens [512] and the sampling flags
    /// apply, with KGen's defaults (temperature 0.5, top-k 80, top-p 0.95, min-p 0.05, repetition penalty 1.17). With
    /// --dump, writes the prompt's ids and the scores after each instead
    #[arg(long, group = "mode")]
    tipo: bool,
    /// --tipo: write a caption after the tags
    #[arg(long)]
    tipo_caption: bool,
    /// --tipo: very_short, short, long or very_long
    #[arg(long, default_value = "long")]
    tipo_length: String,
    /// --generate-text: the system turn, in place of the one that asks for a detailed image prompt; empty for none
    #[arg(long)]
    system: Option<String>,
    /// --generate-text: the most tokens written, thinking included [default: 512, or 6144 with --thinking]
    #[arg(long)]
    max_tokens: Option<usize>,
    /// --generate-text on Qwen3-VL: tokens drafted after each one, 0 to 3; 0 writes one token a pass
    #[arg(long, default_value_t = diffusion::textgen::DRAFTS)]
    drafts: usize,
    /// --generate-text with Qwen3.5: think before replying. The thinking isn't printed
    #[arg(long)]
    thinking: bool,
    /// --generate-text: draw from this many of the likeliest tokens, 0 for all [default: 64]
    #[arg(long)]
    top_k: Option<usize>,
    /// --generate-text: draw from the likeliest tokens that reach this probability together [default: 0.95]
    #[arg(long)]
    top_p: Option<f32>,
    /// --generate-text: draw from tokens at least this many times as likely as the likeliest [default: 0.05]
    #[arg(long)]
    min_p: Option<f32>,
    /// --generate-text: divides the scores of tokens already written, 1 for none [default: 1.05]
    #[arg(long)]
    repetition_penalty: Option<f32>,
    /// --generate-text: taken off the scores of tokens already written [default: 0]
    #[arg(long)]
    presence_penalty: Option<f32>,
    /// MiniMax H3: block-sparse attention, "sol" (Sol-Attn's adaptive threshold) or "sla" (top-k), as ComfyUI's
    /// BlockSparseAttention node, "sol3" (Sol³, as MagoNodes' Sol³ Sparse Attention node) or "spark" (Spark-H3, as its
    /// MiniMax H3 Spark Attention node on the fidelity preset)
    #[arg(long)]
    sparse: Option<String>,
    /// Sol-Attn's threshold: higher is sparser [default: 1.3]
    #[arg(long)]
    sparse_tau: Option<f32>,
    /// Top-k and Spark: percent of key blocks each query block keeps [default: 10, or 20 with spark]
    #[arg(long)]
    sparse_keep: Option<f64>,
    /// Sol-Attn and top-k start this far into the schedule [default: 0.2]
    #[arg(long)]
    sparse_start: Option<f64>,
    /// Sequences shorter than this stay dense [default: 12288, or 4096 with sol3]
    #[arg(long)]
    sparse_min_tokens: Option<usize>,
    /// Sol-Attn and top-k: extra top-scoring tokens each query block attends, 0 to 256 in steps of 64 [default: 256]
    #[arg(long)]
    sparse_extra_tokens: Option<usize>,
    /// Sol³: the first steps of the schedule that stay dense [default: 1]
    #[arg(long)]
    sol3_dense_steps: Option<usize>,
    /// Sol³: the leading blocks that stay dense on every step [default: 1]
    #[arg(long)]
    sol3_dense_blocks: Option<usize>,
    /// Spark: percent of the schedule's steps, rounded up, that stay dense first [default: 20]
    #[arg(long)]
    spark_warmup: Option<f64>,
    /// Spark: keep the video's own row order instead of reordering each head's rows by its landmark tree
    #[arg(long)]
    spark_no_reblock: bool,
    /// Spark: summarise the blocks a query doesn't route by their plain means instead of around the mean video query
    #[arg(long)]
    spark_no_reweight: bool,
    /// MiniMax H3: sample in context windows of LENGTH,OVERLAP frames (pyramid blend, FreeNoise),
    /// as SwarmUI's Video Context Window, e.g. 124,39
    #[arg(long)]
    context_windows: Option<String>,
    /// MiniMax H3: frames at 24 fps, snapped up to the model's 17k + 5 grid
    #[arg(long, default_value_t = 5)]
    frames: usize,
    /// Negative prompt (used when --cfg isn't 1, and by the cfg_pp samplers)
    #[arg(long, default_value = "")]
    negative: String,
    /// CFG scale (default 1; 7 on SD 1.x and SDXL)
    #[arg(long)]
    cfg: Option<f64>,
    /// Any ComfyUI sampler, default er_sde for Anima, euler otherwise
    #[arg(long)]
    sampler: Option<String>,
    /// Any ComfyUI scheduler (default simple; ideogram46 on Ideogram 4.6)
    #[arg(long)]
    scheduler: Option<String>,
    /// LoRA file, `path`, `path:strength` or `path:strength:clip_strength`, in order (repeatable)
    #[arg(long)]
    lora: Vec<String>,
    /// Krea 2: PNG for the text encoder, at its own size; SwarmUI scales these to about 384x384. Anima with
    /// --snapref: a picture of the character. MiniMax-H3-Image: a picture to edit or refer to, <Picture n> in the
    /// prompt. MiniMax H3: a reference picture, <Picture n>, scaled to the clip's area (repeatable)
    #[arg(long)]
    image: Vec<PathBuf>,
    /// Anima: a SnapRef weight file, the reference adapter that takes --image as pictures of the character. MOSS Image:
    /// a SnapRef Moss weight file, which takes one to four --image pictures: of a character, and with v4 of a
    /// character, an art style or both
    #[arg(long)]
    snapref: Option<PathBuf>,
    /// SnapRef Moss: each --image's weight, in order, such as "1,0.25" (1 for pictures past its end): against the other
    /// pictures, and the largest one scales the read, as node 4.1 does
    #[arg(long)]
    snapref_weights: Option<String>,
    /// SnapRef Moss: which part of a picture is read: "auto" (its transparency when it has some, else isnetis),
    /// "remove" (the same, but refused when no mask can be made) or "keep" (the whole picture)
    #[arg(long, default_value = "auto")]
    snapref_background: String,
    /// MOSS Image: read artist engrams from this standalone MOSS-TARD safetensors file
    #[arg(long, requires = "moss")]
    moss_tard_table: Option<PathBuf>,
    /// MOSS-TARD: strength of artist engrams, from 0 (off) to 2.5
    #[arg(long, requires = "moss")]
    moss_tard_strength: Option<f32>,
    /// MOSS-TARD: blend multiple artists into four tokens
    #[arg(long, requires = "moss")]
    moss_tard_blend: bool,
    /// MOSS Image: skip-layer guidance, ComfyUI's SkipLayerGuidanceDiTSimple: blocks the negative prompt's evaluations
    /// leave out, such as "22", the setting SnapRef Moss was evaluated with
    #[arg(long)]
    skip_layers: Option<String>,
    /// The steps skip-layer guidance acts on, as the node's start_percent and end_percent
    #[arg(long, num_args = 2, value_names = ["START", "END"], default_values_t = [0.0, 1.0])]
    skip_layers_percent: Vec<f64>,
    /// SnapRef: "cs" (character and style), "char" (character only), "style" (art style only; needs an adapter with a
    /// style branch, such as v2s) or "mix" (each picture in its own mode, --snapref-roles; style pictures need such an
    /// adapter too)
    #[arg(long, default_value = "cs")]
    snapref_mode: String,
    /// SnapRef Mix: each --image's mode, in order, such as "char,style" (cs, char or style). Without it, or for pictures
    /// past its end, the first picture is the character and the others the style, as the node's mix_roles
    #[arg(long)]
    snapref_roles: Option<String>,
    /// SnapRef: every character picture is a different character, two at most, read with the adapter's 2-character
    /// branches (v3 on). In cs, char and mix; style pictures are read as before
    #[arg(long)]
    snapref_two_characters: bool,
    /// SnapRef: how much the pictures count, 1 as trained. In Mix, the pictures other than style ones
    #[arg(long, default_value_t = 1.0)]
    snapref_strength: f32,
    /// SnapRef Mix: how much the style pictures count, 1 as trained. SnapRef Moss v4 in cs and mix: how much the style
    /// read counts, on top of --snapref-strength
    #[arg(long, default_value_t = 1.0)]
    snapref_style_strength: f32,
    /// SnapRef Moss v4 in cs and mix: how much the character read counts, on top of --snapref-strength (0 to 2)
    #[arg(long, default_value_t = 1.0, requires = "moss")]
    snapref_character_strength: f32,
    /// SnapRef: below 1 the negative prompt reads the pictures too, weaker, so the prompt is followed more freely
    #[arg(long, default_value_t = 1.0)]
    snapref_fidelity: f32,
    /// SnapRef: the pictures are shrunk (never enlarged) to this many megapixels
    #[arg(long, default_value_t = 1.0)]
    snapref_megapixels: f64,
    /// Refrain (an Anima file whose name --dit gives): how often its repeating blocks run, 1 to 3 (default 2). More is
    /// slower. It takes --image as pictures of characters or art styles, up to eight
    #[arg(long, requires = "anima")]
    refrain_passes: Option<usize>,
    /// Refrain: what the pictures give: "cs" (character and style), "char" (character only), "style" (art style only) or
    /// "mix" (each picture its own, --refrain-roles)
    #[arg(long, requires = "anima", default_value = "cs")]
    refrain_mode: String,
    /// Refrain Mix: each --image's cs, char or style, in order, such as "char,style". Without it, or for pictures past
    /// its end, the first is the character and the others the style
    #[arg(long, requires = "anima")]
    refrain_roles: Option<String>,
    /// Refrain: how much each --image counts, in order, such as "1,0.6": above 0, up to 2 (default 1)
    #[arg(long, requires = "anima")]
    refrain_strengths: Option<String>,
    /// Refrain: below 1 the negative prompt reads the pictures too, weaker, so the prompt is followed more freely
    #[arg(long, requires = "anima", default_value_t = 1.0)]
    refrain_fidelity: f32,
    /// Refrain: the two character pictures are two different people
    #[arg(long, requires = "anima")]
    refrain_two_characters: bool,
    /// Refrain, two characters: which side the first picture's is on, "left" or "right", or "free"
    #[arg(long, requires = "anima")]
    refrain_layout: Option<String>,
    /// Refrain, --refrain-layout: where the sides meet, from the left edge: 0.25 to 0.75
    #[arg(long, requires = "anima", default_value_t = 0.5)]
    refrain_divider: f64,
    /// Refrain, --refrain-layout: keep the sides apart in every block, not only the middle ones
    #[arg(long, requires = "anima")]
    refrain_all_blocks: bool,
    /// Krea 2: PNG for a reference latent, for edit LoRAs (repeatable)
    #[arg(long)]
    ref_image: Vec<PathBuf>,
    /// Ideogram 4.6: PNG for the text encoder's vision tower, in front of the prompt, as SwarmUI's prompt images reach
    /// ComfyUI (repeatable; --image gives the pictures to edit)
    #[arg(long)]
    prompt_image: Vec<PathBuf>,
    /// MiniMax H3: PNG anchored as the clip's first frame, stretched to its size
    #[arg(long)]
    first_frame: Option<PathBuf>,
    /// MiniMax H3: PNG anchored as the clip's last frame, stretched to its size
    #[arg(long)]
    last_frame: Option<PathBuf>,
    /// MiniMax H3: a reference video (anything ffmpeg reads, taken at 24 fps), `<Video k>` in the prompt (repeatable)
    #[arg(long)]
    ref_video: Vec<PathBuf>,
    /// MiniMax H3: pass each --ref-video's soundtrack with it, `<Audio j>` in the prompt
    #[arg(long, requires = "ref_video")]
    ref_video_sound: bool,
    /// MiniMax H3: reference audio (anything ffmpeg reads), `<Audio j>` in the prompt, numbered after any soundtracks
    /// (repeatable)
    #[arg(long)]
    ref_audio: Vec<PathBuf>,
    /// Krea 2: how reference latents are used, "index" or "index_timestep_zero"
    #[arg(long, default_value = "index")]
    ref_method: String,
    /// Pixal3D: an RGBA PNG whose alpha masks the object, turned into a vertex-coloured mesh written to --output (GLB)
    #[arg(long, group = "mode")]
    pixal3d: Option<PathBuf>,
    /// Pixal3D: horizontal field of view of the photo, in degrees
    #[arg(long, default_value_t = 49.13)]
    fov: f64,
    /// Pixal3D: voxel resolution of the refined shape, 1024 to 2048 in steps of 128
    #[arg(long, default_value_t = 1536)]
    resolution: usize,
    /// Pixal3D: skip the texture stage (grey mesh)
    #[arg(long)]
    no_texture: bool,
    /// Pixal3D: simplify the mesh to at most this many triangles, 0 to keep the full one
    #[arg(long, default_value_t = 700_000)]
    max_faces: usize,
    /// Pixal3D: the DINOv3 + NAF file (--vae is the shape VAE)
    #[arg(long)]
    clip_vision: Option<PathBuf>,
    /// Pixal3D: the texture VAE
    #[arg(long)]
    texture_vae: Option<PathBuf>,
    /// Pixal3D: compare every stage with a dump of tools/pixal3d_ref.py instead of generating
    #[arg(long)]
    pixal3d_check: Option<PathBuf>,
    /// Pixal3D: seeds of the structure, shape, refine and texture samplers, comma separated (default: --seed for
    /// the first three, --seed + 1 for the texture)
    #[arg(long)]
    pixal3d_seeds: Option<String>,
    /// TripoSplat / Idol: an RGBA PNG whose alpha masks the object, turned into a gaussian splat written to --output
    /// (PLY). --dit, --clip-vision and --vae pick the flow model, DINOv3 ViT-H and Flux 2 VAE
    #[arg(long, group = "mode")]
    triposplat: Option<PathBuf>,
    /// TripoSplat: the octree gaussian decoder
    #[arg(long)]
    splat_decoder: Option<PathBuf>,
    /// TripoSplat: sampler steps
    #[arg(long, default_value_t = 20)]
    splat_steps: usize,
    /// TripoSplat: CFG
    #[arg(long, default_value_t = 3.0)]
    splat_cfg: f64,
    /// TripoSplat: gaussians to decode, a multiple of 32 from 32768 to 1048576
    #[arg(long, default_value_t = 262_144)]
    gaussians: usize,
    /// TripoSplat: seed of the octree's point sampler (default: --seed)
    #[arg(long)]
    decode_seed: Option<u64>,
    /// TripoSplat: compare every stage with a dump of tools/triposplat_ref.py instead of generating
    #[arg(long)]
    triposplat_check: Option<PathBuf>,
    /// Background removal: write the PNG with its background made transparent to --output (needs the BiRefNet file)
    #[arg(long, group = "mode")]
    remove_background: Option<PathBuf>,
    /// BiRefNet checkpoint for --remove-background, and for --pixal3d on an image without transparency
    #[arg(long)]
    birefnet: Option<PathBuf>,
    /// BiRefNet: compare every stage with a dump of tools/birefnet_ref.py instead of running
    #[arg(long, group = "mode")]
    birefnet_check: Option<PathBuf>,
    /// isnetis, SnapRef Moss's background matte: compare with a dump of tools/isnetis_ref.py instead of running
    #[arg(long, group = "mode")]
    isnetis_check: Option<PathBuf>,
    /// RTX Video Super Resolution: write the image upscaled by --vsr-scale to --output (needs --vsr)
    #[arg(long, group = "mode")]
    super_res: Option<PathBuf>,
    /// NVIDIA's nvngx_vsr.dll, with the VFX runtime beside it (see docs/USAGE.md)
    #[arg(long)]
    vsr: Option<PathBuf>,
    /// RTX Video Super Resolution: scale factor, 1 to 4, rounded to a multiple of 8 pixels as ComfyUI's node does
    #[arg(long, default_value_t = 2.0)]
    vsr_scale: f64,
    /// RTX Video Super Resolution: low | medium | high | ultra, or any nvvfx QualityLevel (deblur-high, denoise-low,
    /// highbitrate-ultra, ...). Denoise and deblur keep the size and ignore --vsr-scale
    #[arg(long, default_value = "ultra")]
    vsr_mode: String,
    /// Run Qwen Image 2.1 (--dit, --te and --vae then default to its files, --shift to its 0.69 at 1024x1024)
    #[arg(long, group = "mode")]
    qwen21: bool,
    /// Qwen Image 2.1: compare the VAE with a dump of tools/qwen21_ref.py --vae-only instead of generating
    #[arg(long, group = "mode")]
    qwen21_vae_check: Option<PathBuf>,
    /// Ming-Image: compare the VAE with a dump of tools/ming_ref.py --vae-only instead of generating
    #[arg(long, group = "mode")]
    ming_vae_check: Option<PathBuf>,
    /// MOSS Image: compare the Flux 2 VAE's encoder with a dump of tools/flux2_vae_ref.py instead of generating
    #[arg(long, group = "mode")]
    flux2_vae_check: Option<PathBuf>,
    /// SeedVR2: compare each stage with a dump of tools/seedvr_ref.py (with --dit and --vae) instead of generating
    #[arg(long, group = "mode")]
    seedvr_check: Option<PathBuf>,
    /// RelayVSR: compare the keyframe model and the Flash decoder with a dump of tools/relayvsr_ref.py (with --dit and
    /// --vae) instead of generating
    #[arg(long, group = "mode")]
    relayvsr_check: Option<PathBuf>,
    /// Compare with a dump of tools/steppe_ref.py (Steppe's model in --dit, or AyVAE alone without it, and ayvae_2d in
    /// --vae) instead of generating
    #[arg(long, group = "mode")]
    steppe_check: Option<PathBuf>,
}

/// RGB f32 [height, width, 3], 0 to 1.
fn read_png(path: &Path) -> Result<diffusion::vision::PromptImage> {
    let mut decoder = png::Decoder::new(std::fs::File::open(path).with_context(|| format!("reading {}", path.display()))?);
    decoder.set_transformations(png::Transformations::normalize_to_color8() | png::Transformations::ALPHA);
    let mut reader = decoder.read_info()?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf)?;
    let channels = info.color_type.samples();
    let rgb = buf[..info.buffer_size()].chunks_exact(channels).flat_map(|px| {
        let (c, a) = (if channels >= 3 { [px[0], px[1], px[2]] } else { [px[0]; 3] }, px[channels - 1] as f32 / 255.0);
        // composite on white only where a pixel isn't opaque: `* 1.0 + 1.0 - 1.0` rounds values a hair below their 8-bit
        // level, and the lanczos resize (as ComfyUI's) truncates them back to the level below
        if channels % 2 == 0 && a < 1.0 { c.map(|v| v as f32 / 255.0 * a + 1.0 - a) } else { c.map(|v| v as f32 / 255.0) }
    }).collect();
    Ok(diffusion::vision::PromptImage { width: info.width as usize, height: info.height as usize, rgb })
}

/// `path`, `path:strength` or `path:strength:clip_strength`, as in `--lora`: the LoRAs for the
/// diffusion model and for the text encoder.
fn parse_loras(args: &Args) -> Result<(Vec<diffusion::lora::Lora>, Vec<diffusion::lora::Lora>)> {
    let (mut model, mut clip) = (Vec::new(), Vec::new());
    for l in &args.lora {
        let (mut path, mut values) = (l.as_str(), Vec::new());
        while values.len() < 2 {
            match path.rsplit_once(':').map(|(p, v)| (p, v.parse::<f32>())) {
                Some((p, Ok(v))) => {
                    values.insert(0, v);
                    path = p;
                }
                _ => break,
            }
        }
        if !std::path::Path::new(path).exists() {
            bail!("no LoRA at {path}");
        }
        let strength = values.first().copied().unwrap_or(1.0);
        model.push(diffusion::lora::Lora { path: PathBuf::from(path), strength });
        clip.push(diffusion::lora::Lora { path: PathBuf::from(path), strength: values.get(1).copied().unwrap_or(strength) });
    }
    Ok((model, clip))
}

fn apply_loras(gen: &mut pipeline::Generator, args: &Args) -> Result<()> {
    let (model, clip) = parse_loras(args)?;
    gen.set_loras(&model)?;
    gen.set_text_encoder_loras(&clip)
}


impl Args {
    fn fp16_shortcuts(&self) -> Option<bool> {
        (self.fp16_shortcuts || self.no_fp16_shortcuts).then_some(self.fp16_shortcuts)
    }

    // Standalone CUDA tools start without Generator::new.
    fn standalone(&self, run: impl FnOnce() -> Result<()>) -> Result<()> {
        diffusion::cuda::configure_fp16_shortcuts(self.fp16_shortcuts())?;
        run()
    }

    /// `--attention`: INT8 unless flash is asked for. FP4 is Anima's alone, and set apart (`fp4_attention`).
    fn int8_attention(&self) -> Result<bool> {
        match self.attention.as_deref().unwrap_or("int8") {
            "flash" => Ok(false),
            "int8" | "sage" => Ok(true),
            "fp4" if self.anima => Ok(true),
            "fp4" => bail!("--attention fp4 is only for Anima (--anima)"),
            a => bail!("unknown --attention {a} (flash | int8 | fp4)"),
        }
    }

    /// `--fp4-weights`, Anima's test of NVFP4 block weights.
    fn fp4_weights(&self) -> Result<bool> {
        if self.fp4_weights && !self.anima {
            bail!("--fp4-weights is only for Anima (--anima)");
        }
        if self.fp4_weights && self.no_quant {
            bail!("--fp4-weights and --no-quant contradict each other");
        }
        Ok(self.fp4_weights)
    }

    /// `--attention fp4`, Anima's test of FP4 attention.
    fn fp4_attention(&self) -> bool {
        self.attention.as_deref() == Some("fp4")
    }

    /// The family the model flags pick, Krea 2 when none does.
    fn family(&self) -> &'static Defaults {
        if self.anima {
            &families::ANIMA
        } else if self.moss {
            &families::MOSS
        } else if self.qwen21 {
            &families::QWEN21
        } else if self.ming {
            &families::MING
        } else if self.ideogram {
            &families::IDEOGRAM
        } else if self.sd {
            &families::SD1
        } else if self.sdxl {
            &families::SDXL
        } else if self.h3_image {
            &families::H3_IMAGE
        } else if self.h3 {
            &families::H3
        } else {
            &families::KREA2
        }
    }

    /// `--scheduler`, else the family's default.
    fn scheduler(&self) -> &str {
        self.scheduler.as_deref().unwrap_or(if self.ideogram { "ideogram46" } else { "simple" })
    }

    /// `--steps`, else the family's default. MiniMax-H3-Image takes its own from the checkpoint's grid instead.
    fn steps(&self) -> usize {
        self.steps.or(self.family().steps).expect("a family whose steps come from its checkpoint")
    }

    /// `--cfg`, else the family's default.
    fn cfg(&self) -> f64 {
        self.cfg.unwrap_or(self.family().cfg)
    }

    /// Refuse `--shift` where `fam` fixes its sigmas.
    fn check_shift(&self, fam: &Defaults) -> Result<()> {
        if self.shift.is_some() && !fam.takes_shift {
            bail!("--shift doesn't apply to {}, which fixes its own sigmas", fam.name);
        }
        Ok(())
    }

    /// `fam`'s model sampling, with `--shift` in place of its own.
    fn model_sampling(&self, fam: &Defaults) -> Result<ModelSampling> {
        self.check_shift(fam)?;
        fam.sampling_with(self.shift).with_context(|| format!("{} samples on its checkpoint's sigma grid", fam.name))
    }

    /// `--te`, else `fam`'s text encoder in the models folder.
    fn te_of(&self, fam: &Defaults) -> PathBuf {
        self.model(&self.te, fam.te.expect("a family with its own text encoder file"))
    }

    /// `--vae`, else `fam`'s VAE in the models folder.
    fn vae_of(&self, fam: &Defaults) -> PathBuf {
        self.model(&self.vae, fam.vae.expect("a family with its own VAE file"))
    }

    fn sampling(&self, default: &str, ms: ModelSampling, seed: u64, latent: (usize, usize)) -> Result<pipeline::Sampling> {
        pipeline::Sampling::new(self.sampler.as_deref().unwrap_or(default), self.scheduler(), ms, self.steps(), self.cfg(), seed, latent)
    }

    /// The sampling of images `first..first + k` of a prompt, sampled together.
    fn batch_sampling(&self, default: &str, ms: ModelSampling, (first, k): (usize, usize), latent: (usize, usize)) -> Result<pipeline::Sampling> {
        let mut s = self.sampling(default, ms, self.seed + first as u64, latent)?;
        (s.batch_size, s.images) = (k, k);
        Ok(s)
    }

    /// A prompt's images in the groups `--batch` samples together: (first, count).
    fn batches(&self) -> Vec<(usize, usize)> {
        let b = self.batch.max(1);
        (0..self.count).step_by(b).map(|i| (i, b.min(self.count - i))).collect()
    }

    /// The noise of images `first..first + k`, `n` values each: each its seed's, or the reference dump's.
    fn noise(&self, (first, k): (usize, usize), n: usize) -> Result<Vec<f32>> {
        match &self.ref_noise {
            Some(p) if k == 1 => st::SafeTensors::open(p)?.f32_vec("noise", false),
            Some(_) => bail!("--ref-noise takes --batch 1"),
            None => Ok((first..first + k).flat_map(|i| diffusion::sampling::torch_randn(self.seed + i as u64, n)).collect()),
        }
    }

    /// `path`, or `default` inside the models folder.
    fn model(&self, path: &Option<PathBuf>, default: &str) -> PathBuf {
        path.clone().unwrap_or_else(|| {
            let root = self.models.clone().or_else(|| std::env::var_os("MODELS_ROOT").map(PathBuf::from));
            root.unwrap_or_else(|| PathBuf::from("models")).join(default)
        })
    }
}

/// Refrain's settings from its flags, None without one: the `RefrainImages` and `RefrainPlacement` nodes' inputs.
fn refrain_request(args: &Args, gen: &mut pipeline::Generator) -> Result<Option<pipeline::RefrainRequest>> {
    let pictures = !args.image.is_empty() && args.snapref.is_none();
    if !pictures && (args.refrain_two_characters || args.refrain_layout.is_some() || args.refrain_roles.is_some() || args.refrain_strengths.is_some()
        || args.refrain_mode != "cs" || args.refrain_fidelity != 1.0)
    {
        bail!("Refrain's picture flags need at least one --image, and don't go with --snapref");
    }
    if args.refrain_layout.is_none() && (args.refrain_divider != 0.5 || args.refrain_all_blocks) {
        bail!("--refrain-divider and --refrain-all-blocks need --refrain-layout");
    }
    if args.refrain_passes.is_none() && !pictures {
        return Ok(None);
    }
    let pictures = if pictures {
        let mut references = Vec::new();
        for p in &args.image {
            let img = read_png(p)?;
            let (rgb, w, h) = diffusion::snapref::shrink(&img.rgb, img.width, img.height, diffusion::refrain::MEGAPIXELS);
            references.push(gen.encode_image(&rgb, w, h, None)?);
        }
        let list = |s: &Option<String>| -> Vec<String> { s.as_deref().map_or(Vec::new(), |s| s.split(',').map(|x| x.trim().to_string()).collect()) };
        let (given, strengths) = (list(&args.refrain_roles), list(&args.refrain_strengths));
        if given.len() > references.len() || strengths.len() > references.len() {
            bail!("--refrain-roles and --refrain-strengths take one entry per --image");
        }
        let mode = args.refrain_mode.as_str();
        if mode != "mix" && !given.is_empty() {
            bail!("--refrain-roles needs --refrain-mode mix");
        }
        let roles: Vec<&str> = (0..references.len()).map(|i| match (mode, given.get(i)) {
            ("mix", Some(r)) => r.as_str(),
            ("mix", None) => if i == 0 { "char" } else { "style" },
            _ => mode,
        }).collect();
        let strengths = (0..references.len()).map(|i| strengths.get(i).map_or(Ok(1.0), |s| s.parse::<f32>())).collect::<Result<Vec<_>, _>>()?;
        let p = pipeline::RefrainPictures::new(references, &roles, &strengths, mode, args.refrain_two_characters, args.refrain_fidelity)?;
        Some(match args.refrain_layout.as_deref() {
            None | Some("free") => p,
            Some(side @ ("left" | "right")) => p.with_placement(diffusion::refrain::Placement {
                first_right: side == "right",
                divider: args.refrain_divider,
                all_blocks: args.refrain_all_blocks,
            })?,
            Some(x) => bail!("--refrain-layout {x} (left, right or free)"),
        })
    } else {
        None
    };
    Ok(Some(pipeline::RefrainRequest { passes: args.refrain_passes.unwrap_or(diffusion::refrain::DEFAULT_PASSES), pictures }))
}

fn run_anima(args: &Args, load: pipeline::LoadOptions) -> Result<()> {
    let fam = &families::ANIMA;
    let (dit, te) = (args.model(&args.dit, fam.dit), args.te_of(fam));
    let ms = args.model_sampling(fam)?;
    let mut gen = pipeline::Generator::new(&load)?;
    gen.ensure_vae(&args.vae_of(fam))?;
    gen.set_anima_fp4_weights(args.fp4_weights()?);
    gen.ensure_anima(&dit)?;
    gen.set_anima_fp4_attention(args.fp4_attention())?;
    gen.ensure_qwen3(&te)?;
    apply_loras(&mut gen, args)?;
    let snapref = match &args.snapref {
        Some(adapter) => {
            if args.image.is_empty() {
                bail!("--snapref needs at least one --image");
            }
            let mut references = Vec::new();
            for p in &args.image {
                let img = read_png(p)?;
                let (rgb, w, h) = diffusion::snapref::shrink(&img.rgb, img.width, img.height, args.snapref_megapixels);
                references.push(gen.encode_image(&rgb, w, h, None)?);
            }
            if args.snapref_character_strength != 1.0 {
                bail!("--snapref-character-strength is SnapRef Moss v4's (its two reads); Anima's Mix takes --snapref-strength for the character pictures");
            }
            let (strength, style_strength) = (args.snapref_strength, args.snapref_style_strength);
            if strength <= 0.0 || style_strength <= 0.0 {
                bail!("--snapref-strength and --snapref-style-strength must be above 0");
            }
            let mix = args.snapref_mode == "mix";
            let modes: Vec<String> = if mix {
                let given: Vec<&str> = args.snapref_roles.as_deref().map_or(Vec::new(), |r| r.split(',').map(str::trim).collect());
                if given.len() > references.len() {
                    bail!("--snapref-roles has {} entries for {} pictures", given.len(), references.len());
                }
                if references.len() > diffusion::snapref::MIX_PICTURES {
                    bail!("SnapRef Mix takes at most {} pictures", diffusion::snapref::MIX_PICTURES);
                }
                (0..references.len()).map(|i| match given.get(i) {
                    Some(m) if diffusion::snapref::MODES[..3].contains(m) => Ok(m.to_string()),
                    Some(m) => bail!("--snapref-roles: unknown mode {m} (cs, char or style)"),
                    None => Ok(if i == 0 { "char" } else { "style" }.to_string()),
                }).collect::<Result<_>>()?
            } else {
                if args.snapref_roles.is_some() || style_strength != 1.0 {
                    bail!("--snapref-roles and --snapref-style-strength need --snapref-mode mix");
                }
                vec![args.snapref_mode.clone(); references.len()]
            };
            let modes: Vec<String> = if args.snapref_two_characters {
                let characters = modes.iter().filter(|m| *m != "style").count();
                diffusion::snapref::check_duo(characters, &args.snapref_mode)?;
                modes.iter().map(|m| diffusion::snapref::duo_mode(m).to_string()).collect()
            } else {
                modes
            };
            let biases = modes.iter().map(|m| if mix && m == "style" { style_strength.ln() } else { strength.ln() }).collect();
            let fidelity = args.snapref_fidelity;
            Some(pipeline::SnapRefRequest {
                adapter: adapter.clone(),
                biases,
                references,
                modes,
                mix,
                caption: Prompt::new(diffusion::tokenizer::token_weights("", 1.0)),
                in_uncond: false,
                uncond_bias: (fidelity < 1.0).then(|| (1.0 - fidelity).max(1e-6).ln()),
            })
        }
        None => None,
    };
    let refrain = refrain_request(args, &mut gen)?;
    if args.steer_record.is_some() {
        gen.record_anima(args.steps())?;
    }
    if args.steer_tokens.is_some() {
        let blocks = args.steer_token_blocks.split(',').map(|b| b.trim().parse::<usize>()).collect::<Result<Vec<_>, _>>()?;
        gen.sample_anima_tokens(blocks, diffusion::steer::parse_range(&args.steer_token_steps)?, args.steer_token_stride)?;
    }
    if let Some(p) = &args.style_image {
        let img = read_png(p)?;
        let (rgb, w, h) = diffusion::snapref::shrink(&img.rgb, img.width, img.height, args.style_megapixels);
        let reference = gen.encode_image(&rgb, w, h, None)?;
        if args.style_strength <= 0.0 {
            bail!("--style-strength must be above 0");
        }
        let steps = diffusion::steer::parse_range(&args.style_steps)?;
        let blocks = args.style_blocks.as_deref().map(diffusion::steer::parse_range).transpose()?.unwrap_or((0, usize::MAX));
        eprintln!("style reference {} at {}x{}, strength {}, steps {steps:?}, blocks {blocks:?}, frame {}", p.display(), w, h,
            args.style_strength, args.style_frame);
        gen.style_anima(Some(pipeline::StyleRequest {
            reference,
            caption: Prompt::new(diffusion::tokenizer::token_weights(
                args.style_caption.as_deref().unwrap_or(pipeline::StyleRequest::NODE_CAPTION), 1.0)),
            bias: args.style_strength.ln(),
            steps,
            blocks,
            frame: args.style_frame,
            seed: args.seed ^ 0x5eed,
            attention: !args.style_no_attention,
            adain: args.style_adain,
            shuffle: args.style_shuffle / 8,
            adain_blocks: args.style_adain_blocks.as_deref().map(diffusion::steer::parse_range).transpose()?.unwrap_or((0, usize::MAX)),
        }))?;
    }
    if let Some(c) = &args.concept {
        let p = |t: &str| Prompt::new(diffusion::tokenizer::token_weights(t, 1.0));
        let steps = diffusion::steer::parse_range(&args.concept_steps)?;
        let blocks = args.concept_blocks.as_deref().map(diffusion::steer::parse_range).transpose()?;
        gen.concept_anima(&p(c), &p(&args.concept_null), args.concept_alpha, steps, blocks)?;
        eprintln!("concept steering towards {c:?} at alpha {} over steps {steps:?}, blocks {blocks:?}", args.concept_alpha);
    }
    for spec in &args.steer {
        // FILE[:ALPHA[:STEPS[:BLOCKS]]]; a drive letter's colon stays in the file
        let (file, rest) = match spec.find(".safetensors") {
            Some(i) => spec.split_at(i + ".safetensors".len()),
            None => (spec.as_str(), ""),
        };
        let parts: Vec<&str> = rest.split(':').skip(1).collect();
        let alpha = match parts.first() {
            Some(a) => a.parse::<f32>()?,
            None => args.steer_alpha,
        };
        let steps = diffusion::steer::parse_range(parts.get(1).copied().unwrap_or(&args.steer_steps))?;
        let blocks = parts.get(2).copied().or(args.steer_blocks.as_deref()).map(diffusion::steer::parse_range).transpose()?;
        gen.steer_anima(Path::new(file), alpha, blocks, steps, !args.steer_no_preserve)?;
        eprintln!("steering with {file} at alpha {alpha} over blocks {blocks:?}, steps {steps:?}");
    }
    let n = 16 * (args.height / 8) * (args.width / 8);
    let init = match &args.init_image {
        Some(p) => {
            let img = read_png(p)?;
            let rgb = diffusion::pixal3d::lanczos_f32(&img.rgb, img.width, img.height, 3, args.width, args.height);
            Some(gen.encode_image(&rgb, args.width, args.height, None)?.latent)
        }
        None => None,
    };
    let prompts = args.prompts()?;
    let total = prompts.len() * args.count;
    for (pi, prompt) in prompts.iter().enumerate() {
    for group in args.batches() {
        let r = pipeline::AnimaRequest {
            positive: vec![pipeline::Cond::plain(Prompt::new(diffusion::tokenizer::token_weights(prompt, 1.0)))],
            negative: vec![pipeline::Cond::plain(Prompt::new(diffusion::tokenizer::token_weights(&args.negative, 1.0)))],
            width: args.width,
            height: args.height,
            sampling: {
                let mut s = args.batch_sampling(fam.sampler, ms, group, (args.width / 8, args.height / 8))?;
                if let Some(l) = &init {
                    let (sampler, sched, lat) = (s.sampler.clone(), args.scheduler().to_string(), (args.width / 8, args.height / 8));
                    let schedule = |k| diffusion::samplers::sigmas(ms, &sampler, &sched, k, lat, None);
                    s.sigmas = diffusion::samplers::ksampler_sigmas(args.steps(), args.denoise, 0, args.steps(), false, schedule)?
                        .context("--denoise leaves no step")?;
                    s.latent = Some(l.repeat(group.1));
                }
                s
            },
            noise: args.noise(group, n)?,
            snapref: snapref.clone(),
            style: None,
            refrain: refrain.clone(),
        };
        let mut dump = pipeline::Dump::new();
        let t0 = Instant::now();
        let (latents, _) = gen.sample_anima(&r, |_| true, args.dump.as_ref().map(|_| &mut dump))?;
        for (j, latent) in latents.chunks_exact(n).enumerate() {
            let i = group.0 + j;
            let rgb = gen.decode_latent(latent, args.width, args.height, None)?;
            let path = out_path(&args.out, pi * args.count + i, total);
            std::fs::write(&path, pipeline::encode_png(args.width, args.height, &rgb)?)
                .with_context(|| format!("writing {}", path.display()))?;
            eprintln!("[{}] saved {} (seed {})", pi * args.count + i, path.display(), args.seed + i as u64);
        }
        eprintln!("{} image(s) done in {:.2}s", group.1, t0.elapsed().as_secs_f64());
        if let Some(d) = &args.dump {
            write_safetensors(d, &dump)?;
        }
    }
    }
    if let Some(p) = &args.steer_record {
        gen.save_anima_record(p)?;
        eprintln!("steering statistics written to {}", p.display());
    }
    if let Some(p) = &args.steer_tokens {
        gen.save_anima_tokens(p)?;
        eprintln!("tokens written to {}", p.display());
    }
    Ok(())
}

/// A PNG as 8-bit RGB on white, and its alpha channel when it has transparency (`open_picture` of the SnapRef Moss node).
fn read_png_alpha(path: &Path) -> Result<(Vec<u8>, Option<Vec<u8>>, usize, usize)> {
    let mut decoder = png::Decoder::new(std::fs::File::open(path).with_context(|| format!("reading {}", path.display()))?);
    decoder.set_transformations(png::Transformations::normalize_to_color8() | png::Transformations::ALPHA);
    let mut reader = decoder.read_info()?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf)?;
    let channels = info.color_type.samples();
    let (mut rgb, mut alpha) = (Vec::new(), Vec::new());
    for px in buf[..info.buffer_size()].chunks_exact(channels) {
        let c = if channels >= 3 { [px[0], px[1], px[2]] } else { [px[0]; 3] };
        let a = if channels % 2 == 0 { px[channels - 1] } else { 255 };
        alpha.push(a);
        // over white; Pillow's alpha_composite rounds partly transparent pixels slightly differently
        rgb.extend(c.map(|v| if a == 255 { v } else { ((v as f32 * a as f32 + 255.0 * (255 - a) as f32) / 255.0).round() as u8 }));
    }
    let transparent = alpha.iter().any(|a| *a < diffusion::snapref_moss::OPAQUE_FROM);
    Ok((rgb, transparent.then_some(alpha), info.width as usize, info.height as usize))
}

/// SnapRef Moss's request from --snapref and its --image pictures, as the node's `_apply` settles them.
fn moss_snapref(gen: &mut pipeline::Generator, args: &Args, adapter: &Path) -> Result<Option<pipeline::SnapRefMossRequest>> {
    use diffusion::snapref_moss as srm;
    if args.image.is_empty() || args.image.len() > srm::MAX_REFERENCES {
        bail!("SnapRef Moss takes 1 to {} --image pictures", srm::MAX_REFERENCES);
    }
    if args.snapref_megapixels != 1.0 {
        bail!("SnapRef Moss reads every picture at up to 0.5 megapixels: --snapref-megapixels is Anima's");
    }
    if !(0.0..=2.0).contains(&args.snapref_strength) || !(0.0..=1.0).contains(&args.snapref_fidelity) {
        bail!("--snapref-strength is 0 to 2 and --snapref-fidelity 0 to 1");
    }
    let mode = match args.snapref_mode.as_str() {
        "cs" => "Character & Style",
        "char" => "Character",
        "style" => "Style",
        "mix" => "Mix",
        m => bail!("--snapref-mode: {m} (cs, char, style or mix)"),
    };
    if args.snapref_roles.is_some() && args.snapref_mode != "mix" {
        bail!("--snapref-roles needs --snapref-mode mix");
    }
    // the node's roles: cs, char or style for each picture; a picture past the end (or all, without roles) by the node's default
    let roles = match &args.snapref_roles {
        Some(r) => r.split(',').map(|v| v.trim().to_string()).collect::<Vec<_>>(),
        None => Vec::new(),
    };
    if roles.iter().any(|r| !["cs", "char", "style"].contains(&r.as_str())) || roles.len() > args.image.len() {
        bail!("--snapref-roles: cs, char or style per --image at most");
    }
    let mix_roles = if args.snapref_mode == "mix" { Some(roles.iter().map(String::as_str).collect::<Vec<_>>().join(",")) } else { None };
    let given: Vec<f32> = match &args.snapref_weights {
        Some(w) => w.split(',').map(|v| v.trim().parse::<f32>().with_context(|| format!("--snapref-weights: {v:?}"))).collect::<Result<_>>()?,
        None => Vec::new(),
    };
    if given.len() > args.image.len() || given.iter().any(|w| !(0.0..=2.0).contains(w)) {
        bail!("--snapref-weights: one weight from 0 to 2 per --image at most");
    }
    let weights: Vec<f64> = (0..args.image.len()).map(|i| given.get(i).copied().unwrap_or(1.0) as f64).collect();
    // the node's mix_roles, sent as the Advanced node sends it (its default outside Mix): the largest weight then scales
    let roles_given = Some(mix_roles.as_deref().unwrap_or(srm::DEFAULT_ROLES));
    let what = srm::contents(adapter)?;
    let (character, style, branch) = srm::readings(mode, None, roles_given, args.snapref_two_characters, Some(args.snapref_character_strength as f64),
        Some(args.snapref_style_strength as f64), args.snapref_strength as f64, &(1..=args.image.len()).zip(&weights).map(|(i, w)| (i, *w)).collect::<Vec<_>>(), what.style, what.multi)?;
    if character.is_none() && style.is_none() {
        // no picture, or a read of strength 0: the model alone, as the node passes it through
        return Ok(None);
    }
    let background = srm::Background::parse(&args.snapref_background)?;
    let (mut references, mut keep) = (Vec::new(), Vec::new());
    let mut matte = diffusion::isnetis::Matte::new(Some(args.model(&None, families::ISNETIS)));
    for (i, p) in args.image.iter().enumerate() {
        let weight = weights[i] as f32;
        if weight == 0.0 {
            continue;
        }
        let as_character = character.as_ref().is_some_and(|c| c.pictures.iter().any(|(s, _)| *s == i + 1));
        let (rgb, alpha, w, h) = read_png_alpha(p)?;
        // only a picture the character read takes has its background seen to; a style read takes the whole picture
        let background = if as_character { background } else { srm::Background::Keep };
        let (latent, pic) = gen.snapref_moss_picture(&rgb, w, h, alpha.as_deref(), background, &mut matte)?;
        let total = (pic.width / 16) * (pic.height / 16);
        eprintln!("SnapRef Moss: {} {}x{}, keys {}/{total} ({}), weight {weight}", p.display(), pic.width, pic.height,
            pic.keep.as_ref().map_or(total, |k| k.len()), pic.source);
        references.push(latent);
        keep.push((i, pic.keep));
    }
    // the character read takes the foreground it found, the style read every key
    let found = |r: &srm::Reading| r.pictures.iter().map(|&(s, w)| (keep.iter().position(|(i, _)| *i + 1 == s).unwrap(), keep.iter().find(|(i, _)| *i + 1 == s).unwrap().1.clone(), w)).collect();
    let whole = |r: &srm::Reading| r.pictures.iter().map(|&(s, w)| (keep.iter().position(|(i, _)| *i + 1 == s).unwrap(), None, w)).collect();
    let mut reads = Vec::new();
    if let Some(c) = character {
        reads.push(pipeline::RefRead { branch, pictures: found(&c), strength: c.strength });
    }
    if let Some(st) = style {
        reads.push(pipeline::RefRead { branch: srm::Branch::Whole, pictures: whole(&st), strength: st.strength });
    }
    Ok(Some(pipeline::SnapRefMossRequest { adapter: adapter.to_path_buf(), references, reads, uncond_share: 1.0 - args.snapref_fidelity }))
}

fn run_moss(args: &Args, load: pipeline::LoadOptions) -> Result<()> {
    let fam = &families::MOSS;
    let (dit, te, vae) = (args.model(&args.dit, fam.dit), args.te_of(fam), args.vae_of(fam));
    let ms = args.model_sampling(fam)?;
    let mut gen = pipeline::Generator::new(&load)?;
    gen.ensure_moss(&dit)?;
    let tard = diffusion::moss_tard::Options {
        table: args.moss_tard_table.clone(),
        strength: args.moss_tard_strength.unwrap_or(1.0),
        blend: args.moss_tard_blend,
        ..Default::default()
    };
    if (args.moss_tard_blend || args.moss_tard_strength.is_some()) && tard.table.is_none() && !gen.moss_has_engrams() {
        bail!("MOSS-TARD settings need a checkpoint with embedded engrams or --moss-tard-table");
    }
    gen.ensure_qwen35(&te)?;
    gen.ensure_flux2_vae(&vae)?;
    apply_loras(&mut gen, args)?;
    let snapref = match &args.snapref {
        Some(adapter) => {
            moss_snapref(&mut gen, args, adapter)?
        }
        None if args.snapref_weights.is_some() || args.snapref_background != "auto" => bail!("--snapref-weights and --snapref-background need --snapref"),
        None => None,
    };
    let skip_layers = match &args.skip_layers {
        Some(list) => {
            let blocks = list.split(',').map(|v| v.trim().parse::<usize>().with_context(|| format!("--skip-layers: {v:?}"))).collect::<Result<Vec<_>>>()?;
            let (start, end) = (args.skip_layers_percent[0], args.skip_layers_percent[1]);
            Some(pipeline::SkipLayers { blocks, sigma_start: ms.percent_to_sigma(start), sigma_end: ms.percent_to_sigma(end) })
        }
        None => None,
    };
    let n = 128 * (args.height / 16) * (args.width / 16);
    let prompts = args.prompts()?;
    for (p, prompt) in prompts.iter().enumerate() {
        for group in args.batches() {
            let r = pipeline::MossRequest {
                positive: vec![pipeline::Cond::plain(Prompt::text(prompt.trim()))],
                negative: vec![pipeline::Cond::plain(Prompt::text(args.negative.trim()))],
                width: args.width,
                height: args.height,
                sampling: args.batch_sampling(fam.sampler, ms, group, (args.width / 16, args.height / 16))?,
                noise: args.noise(group, n)?,
                snapref: snapref.clone(),
                skip_layers: skip_layers.clone(),
                tard: tard.clone(),
            };
            let mut dump = pipeline::Dump::new();
            let t0 = Instant::now();
            let (latents, _) = gen.sample_moss(&r, |_| true, args.dump.as_ref().map(|_| &mut dump))?;
            for (j, latent) in latents.chunks_exact(n).enumerate() {
                let i = p * args.count + group.0 + j;
                let t1 = Instant::now();
                let rgb = gen.decode_moss(latent, args.width, args.height, None)?;
                eprintln!("VAE decode {:.0} ms", t1.elapsed().as_secs_f64() * 1e3);
                let path = out_path(&args.out, i, prompts.len() * args.count);
                std::fs::write(&path, pipeline::encode_png(args.width, args.height, &rgb)?)
                    .with_context(|| format!("writing {}", path.display()))?;
                eprintln!("[{i}] saved {} (seed {})", path.display(), args.seed + (group.0 + j) as u64);
            }
            eprintln!("{} image(s) done in {:.2}s", group.1, t0.elapsed().as_secs_f64());
            if let Some(d) = &args.dump {
                write_safetensors(d, &dump)?;
            }
        }
    }
    Ok(())
}

fn run_sd(args: &Args, load: pipeline::LoadOptions) -> Result<()> {
    let fam = args.family();
    let dit = args.model(&args.dit, fam.dit);
    let ms = args.model_sampling(fam)?;
    let mut gen = pipeline::Generator::new(&load)?;
    gen.ensure_sd(&dit)?;
    if let Some(vae) = &args.vae {
        gen.ensure_sd_vae(vae)?;
    }
    if gen.sd_is_xl() != args.sdxl {
        bail!("{} is {}", dit.display(), if gen.sd_is_xl() { "SDXL: use --sdxl" } else { "not SDXL: use --sd" });
    }
    apply_loras(&mut gen, args)?;
    let (lw, lh) = (args.width / 8, args.height / 8);
    let n = 4 * lh * lw;
    let prompts = args.prompts()?;
    for (p, prompt) in prompts.iter().enumerate() {
        for group in args.batches() {
            let size = pipeline::SizeCond::of(args.width, args.height);
            let r = pipeline::SdRequest {
                positive: vec![pipeline::Cond::plain(Prompt::new(diffusion::tokenizer::token_weights(prompt.trim(), 1.0)))],
                negative: vec![pipeline::Cond::plain(Prompt::new(diffusion::tokenizer::token_weights(args.negative.trim(), 1.0)))],
                width: args.width,
                height: args.height,
                positive_size: vec![size],
                negative_size: vec![size],
                clip_layer: args.clip_layer,
                v_pred: None,
                sampling: args.batch_sampling(fam.sampler, ms, group, (lw, lh))?,
                noise: args.noise(group, n)?,
            };
            let mut dump = pipeline::Dump::new();
            let t0 = Instant::now();
            let (latents, _) = gen.sample_sd(&r, |_| true, args.dump.as_ref().map(|_| &mut dump))?;
            for (j, latent) in latents.chunks_exact(n).enumerate() {
                let i = p * args.count + group.0 + j;
                let t1 = Instant::now();
                let rgb = gen.decode_sd(latent, args.width, args.height, None)?;
                eprintln!("VAE decode {:.0} ms", t1.elapsed().as_secs_f64() * 1e3);
                let path = out_path(&args.out, i, prompts.len() * args.count);
                std::fs::write(&path, pipeline::encode_png(args.width, args.height, &rgb)?)
                    .with_context(|| format!("writing {}", path.display()))?;
                eprintln!("[{i}] saved {} (seed {})", path.display(), args.seed + (group.0 + j) as u64);
            }
            eprintln!("{} image(s) done in {:.2}s", group.1, t0.elapsed().as_secs_f64());
            if let Some(d) = &args.dump {
                write_safetensors(d, &dump)?;
            }
        }
    }
    Ok(())
}

fn run_qwen21(args: &Args, load: pipeline::LoadOptions) -> Result<()> {
    let fam = &families::QWEN21;
    let (dit, te, vae) = (args.model(&args.dit, fam.dit), args.te_of(fam), args.vae_of(fam));
    // ComfyUI's value for 1024x1024, whatever the size
    let ms = args.model_sampling(fam)?;
    let mut gen = pipeline::Generator::new(&load)?;
    gen.ensure_qwen21(&dit)?;
    gen.ensure_te(&te)?;
    gen.ensure_vae21(&vae)?;
    apply_loras(&mut gen, args)?;
    // each image is shown to the text encoder over white, and goes into the sequence as a reference latent
    let mut images = Vec::new();
    let mut references = Vec::new();
    for p in args.image.iter().chain(&args.ref_image) {
        let (rgba, w, h) = read_rgba(p)?;
        let f: Vec<f32> = rgba.iter().map(|v| *v as f32 / 255.0).collect();
        images.push(diffusion::vision::PromptImage {
            width: w,
            height: h,
            rgb: f.chunks_exact(4).flat_map(|px| [px[0], px[1], px[2]].map(|c| c * px[3] + 1.0 - px[3])).collect(),
        });
        references.push(gen.encode_image21(&f, w, h, None)?);
    }
    let n = 64 * (args.height / 16) * (args.width / 16);
    for group in args.batches() {
        let r = pipeline::Qwen21Request {
            positive: vec![pipeline::Cond::plain(Prompt::text(args.prompt.trim()))],
            negative: vec![pipeline::Cond::plain(Prompt::text(args.negative.trim()))],
            width: args.width,
            height: args.height,
            sampling: args.batch_sampling(fam.sampler, ms, group, (args.width / 16, args.height / 16))?,
            noise: args.noise(group, n)?,
            images: [vec![images.clone()], vec![images.clone()]],
            references: [vec![references.clone()], vec![references.clone()]],
            attn_token_weights: None,
        };
        let mut dump = pipeline::Dump::new();
        let t0 = Instant::now();
        let (latents, _) = gen.sample_qwen21(&r, |_| true, args.dump.as_ref().map(|_| &mut dump))?;
        for (j, latent) in latents.chunks_exact(n).enumerate() {
            let i = group.0 + j;
            let t1 = Instant::now();
            let rgba = gen.decode_qwen21(latent, args.width, args.height, None)?;
            eprintln!("VAE decode {:.0} ms", t1.elapsed().as_secs_f64() * 1e3);
            let path = out_path(&args.out, i, args.count);
            write_rgba_png(&path, &rgba, args.width, args.height)?;
            eprintln!("[{i}] saved {} (seed {})", path.display(), args.seed + i as u64);
        }
        eprintln!("{} image(s) done in {:.2}s", group.1, t0.elapsed().as_secs_f64());
        if let Some(d) = &args.dump {
            write_safetensors(d, &dump)?;
        }
    }
    Ok(())
}

fn run_ming(args: &Args, load: pipeline::LoadOptions) -> Result<()> {
    let fam = &families::MING;
    let (dit, te, vae) = (args.model(&args.dit, fam.dit), args.te_of(fam), args.vae_of(fam));
    let ms = args.model_sampling(fam)?;
    let mut gen = pipeline::Generator::new(&load)?;
    gen.ensure_ming(&dit)?;
    gen.ensure_ming_te(&te)?;
    gen.ensure_ming_vae(&vae)?;
    apply_loras(&mut gen, args)?;
    let (lw, lh) = (args.width / 8, args.height / 8);
    let n = diffusion::ming::CH * lh * lw;
    let prompts = args.prompts()?;
    for (p, prompt) in prompts.iter().enumerate() {
        for group in args.batches() {
            let r = pipeline::MingRequest {
                positive: vec![pipeline::Cond::plain(Prompt::text(prompt.trim()))],
                negative: vec![pipeline::Cond::plain(Prompt::text(args.negative.trim()))],
                width: args.width,
                height: args.height,
                sampling: args.batch_sampling(fam.sampler, ms, group, (lw, lh))?,
                noise: args.noise(group, n)?,
            };
            let mut dump = pipeline::Dump::new();
            let t0 = Instant::now();
            let (latents, _) = gen.sample_ming(&r, |_| true, args.dump.as_ref().map(|_| &mut dump))?;
            for (j, latent) in latents.chunks_exact(n).enumerate() {
                let i = p * args.count + group.0 + j;
                let t1 = Instant::now();
                let rgba = gen.decode_ming(latent, args.width, args.height, None)?;
                eprintln!("VAE decode {:.0} ms", t1.elapsed().as_secs_f64() * 1e3);
                let path = out_path(&args.out, i, prompts.len() * args.count);
                write_rgba_png(&path, &rgba, args.width, args.height)?;
                eprintln!("[{i}] saved {} (seed {})", path.display(), args.seed + (group.0 + j) as u64);
            }
            eprintln!("{} image(s) done in {:.2}s", group.1, t0.elapsed().as_secs_f64());
            if let Some(d) = &args.dump {
                write_safetensors(d, &dump)?;
            }
        }
    }
    Ok(())
}

fn run_ideogram(args: &Args, load: pipeline::LoadOptions) -> Result<()> {
    let fam = &families::IDEOGRAM;
    let unused = [
        (!args.lora.is_empty(), "--lora"),
        (!args.ref_image.is_empty() || args.init_image.is_some(), "--ref-image / --init-image (give pictures to edit with --image)"),
        (args.style_image.is_some() || args.snapref.is_some(), "--style-image / --snapref"),
    ];
    if let Some((_, flag)) = unused.iter().find(|(set, _)| *set) {
        bail!("Ideogram 4.6 doesn't take {flag}");
    }
    let (dit, te, vae) = (args.model(&args.dit, fam.dit), args.te_of(fam), args.vae_of(fam));
    let ms = args.model_sampling(fam)?;
    let mut gen = pipeline::Generator::new(&load)?;
    gen.ensure_ideogram(&dit)?;
    gen.ensure_te(&te)?;
    gen.ensure_flux2_vae(&vae)?;
    // the pictures to edit, VAE-encoded at their own size (to a multiple of 16) as ReferenceLatent takes them
    let mut references = Vec::new();
    for p in &args.image {
        let img = read_png(p)?;
        references.push(gen.encode_ideogram(&img.rgb, img.width, img.height)?);
    }
    let pictures = args.prompt_image.iter().map(|p| read_png(p)).collect::<Result<Vec<_>>>()?;
    let (lw, lh) = (args.width / 16, args.height / 16);
    let n = diffusion::ideogram::CH * lh * lw;
    let prompts = args.prompts()?;
    for (p, prompt) in prompts.iter().enumerate() {
        for group in args.batches() {
            let r = pipeline::IdeogramRequest {
                positive: vec![pipeline::Cond::plain(Prompt::text(prompt.trim()))],
                negative: vec![pipeline::Cond::plain(Prompt::text(args.negative.trim()))],
                width: args.width,
                height: args.height,
                sampling: args.batch_sampling(fam.sampler, ms, group, (lw, lh))?,
                noise: args.noise(group, n)?,
                references: [vec![references.clone()], vec![references.clone()]],
                pictures: [vec![pictures.clone()], vec![pictures.clone()]],
            };
            let mut dump = pipeline::Dump::new();
            let t0 = Instant::now();
            let (latents, _) = gen.sample_ideogram(&r, |_| true, args.dump.as_ref().map(|_| &mut dump))?;
            for (j, latent) in latents.chunks_exact(n).enumerate() {
                let i = p * args.count + group.0 + j;
                let t1 = Instant::now();
                let rgb = gen.decode_ideogram(latent, args.width, args.height, None)?;
                eprintln!("VAE decode {:.0} ms", t1.elapsed().as_secs_f64() * 1e3);
                let path = out_path(&args.out, i, prompts.len() * args.count);
                std::fs::write(&path, pipeline::encode_png(args.width, args.height, &rgb)?)
                    .with_context(|| format!("writing {}", path.display()))?;
                eprintln!("[{i}] saved {} (seed {})", path.display(), args.seed + (group.0 + j) as u64);
            }
            eprintln!("{} image(s) done in {:.2}s", group.1, t0.elapsed().as_secs_f64());
            if let Some(d) = &args.dump {
                write_safetensors(d, &dump)?;
            }
        }
    }
    Ok(())
}

/// MiniMax-H3-Image: one image from H3's transformer without its audio, on the sigma grid its heads were distilled on.
fn run_h3_image(args: &Args, load: pipeline::LoadOptions, dit: PathBuf, te: PathBuf) -> Result<()> {
    use diffusion::h3;
    let t_all = Instant::now();
    if args.width % 32 != 0 || args.height % 32 != 0 {
        bail!("MiniMax-H3-Image needs a width and height in multiples of 32");
    }
    let grid: Vec<f32> = h3::image_sigmas(&st::SafeTensors::open(&dit)?)?.iter().map(|g| *g as f32).collect();
    let ms = ModelSampling::Grid(diffusion::samplers::SigmaGrid::new(&grid)?);
    let shape = h3::Shape::image(args.width, args.height);
    let mut gen = pipeline::Generator::new(&load)?;
    let t0 = Instant::now();
    gen.ensure_h3(&dit)?;
    gen.ensure_h3_te(&te)?;
    eprintln!("MiniMax-H3-Image ready in {:.1}s", t0.elapsed().as_secs_f64());
    let (model, _) = parse_loras(args)?;
    gen.set_loras(&model)?;
    let noise = match &args.ref_noise {
        Some(p) => st::SafeTensors::open(p)?.f32_vec("noise", false)?,
        None => diffusion::sampling::torch_randn(args.seed, shape.video_len()),
    };
    // the heads are distilled for their grid's steps: --steps left at its default takes them
    let steps = args.steps.unwrap_or(grid.len() - 1);
    let sampling = pipeline::Sampling::new(args.sampler.as_deref().unwrap_or(families::H3_IMAGE.sampler), args.scheduler(), ms, steps, args.cfg(), args.seed, (args.width / 16, args.height / 16))?;
    // MiniMaxH3ImageConditioning's edit pictures, through the image VAE
    let images = args.image.iter().map(|p| read_png(p)).collect::<Result<Vec<_>>>()?;
    if !args.ref_video.is_empty() || !args.ref_audio.is_empty() {
        bail!("--ref-video and --ref-audio on MiniMax-H3-Image");
    }
    let conds = pipeline::H3Conds {
        label: "Picture {}: ".into(),
        pictures: pipeline::image_pictures(&images, true),
        vae: Some(args.vae_of(&families::H3_IMAGE)),
        ..pipeline::H3Conds::default()
    };
    let prompts = args.prompts()?;
    for (i, prompt) in prompts.iter().enumerate() {
        let r = pipeline::H3Request {
            positive: vec![pipeline::Cond::plain(Prompt::text(prompt))],
            negative: vec![pipeline::Cond::plain(Prompt::text(&args.negative))],
            shape,
            sampling: sampling.clone(),
            shifts: (h3::SHIFT_VIDEO, h3::SHIFT_AUDIO),
            noise: noise.clone(),
            sparse: None,
            windows: None,
            riflex: None,
            conds: vec![conds.clone()],
            seed: args.seed,
        };
        let mut dump = pipeline::Dump::new();
        let t0 = Instant::now();
        let (latent, _) = gen.sample_h3(&r, |_| true, &mut |_, _, _| {}, args.dump.as_ref().map(|_| &mut dump))?;
        eprintln!("sampled in {:.2}s", t0.elapsed().as_secs_f64());
        dump.insert("samples".into(), ("F32".into(), vec![latent.len()], st::f32_bytes(&latent).to_vec()));
        let t1 = Instant::now();
        let img = gen.decode_h3(&args.vae_of(&families::H3_IMAGE), &latent, shape, 1, &mut |_, _| {})?;
        eprintln!("decoded in {:.2}s", t1.elapsed().as_secs_f64());
        let (h, w) = (img.h, img.w);
        let mut rgb = vec![0u8; h * w * 3];
        let mut hwc = vec![0f32; h * w * 3];
        for c in 0..3 {
            for i in 0..h * w {
                let v = img.data[c * h * w + i];
                hwc[i * 3 + c] = v;
                rgb[i * 3 + c] = (v * 255.0).round() as u8;
            }
        }
        dump.insert("image".into(), ("F32".into(), vec![1, h, w, 3], st::f32_bytes(&hwc).to_vec()));
        if let Some(d) = &args.dump {
            write_safetensors(&out_path(d, i, prompts.len()), &dump)?;
        }
        let out = out_path(&args.out, i, prompts.len());
        std::fs::write(&out, pipeline::encode_png(w, h, &rgb)?)?;
        eprintln!("saved {} (seed {}), {:.1}s in all", out.display(), args.seed, t_all.elapsed().as_secs_f64());
    }
    Ok(())
}

fn run_nemotron(args: &Args, load: pipeline::LoadOptions) -> Result<()> {
    // what this model has no use for is refused rather than dropped
    let unused = [
        (!args.lora.is_empty(), "--lora"),
        (!args.image.is_empty() || !args.ref_image.is_empty(), "--image / --ref-image"),
        (args.init_image.is_some(), "--init-image"),
        (args.style_image.is_some() || args.snapref.is_some(), "--style-image / --snapref"),
        (args.te.is_some() || args.vae.is_some(), "--te / --vae (the file holds its tokenizer and decoder)"),
        (args.steps.is_some() || args.cfg.is_some() || args.shift.is_some(), "--steps / --cfg / --shift"),
        (args.ref_noise.is_some() || args.dump.is_some(), "--ref-noise / --dump"),
        (!args.steer.is_empty() || args.concept.is_some(), "--steer / --concept"),
    ];
    if let Some((_, flag)) = unused.iter().find(|(set, _)| *set) {
        bail!("Nemotron-Labs-Image doesn't take {flag}");
    }
    if args.batch > diffusion::nemotron::MAX_BATCH {
        bail!("Nemotron-Labs-Image samples up to {} images together (--batch)", diffusion::nemotron::MAX_BATCH);
    }
    let t_start = Instant::now();
    let mut gen = pipeline::Generator::new(&load)?;
    gen.ensure_nemotron(&args.model(&args.dit, families::NEMOTRON))?;
    let prompts = args.prompts()?;
    let n_jobs = prompts.len() * args.count;
    for (p, prompt) in prompts.iter().enumerate() {
        for (first, k) in args.batches() {
            let req = pipeline::NemotronRequest {
                prompt: prompt.clone(),
                width: args.width,
                height: args.height,
                seed: args.seed + first as u64,
                images: k,
                temperature: args.temperature.unwrap_or(0.9),
            };
            let t0 = Instant::now();
            let mut last = Instant::now();
            let images = gen.generate_nemotron(&req, |done, of| {
                if last.elapsed().as_secs_f64() >= 5.0 || done == of {
                    eprintln!("  {done} / {of} tokens");
                    last = Instant::now();
                }
                true
            })?;
            for (j, rgb) in images.iter().enumerate() {
                let img_i = p * args.count + first + j;
                let path = out_path(&args.out, img_i, n_jobs);
                std::fs::write(&path, pipeline::encode_png(args.width, args.height, rgb)?).with_context(|| format!("writing {}", path.display()))?;
                eprintln!("[{img_i}] saved {} (seed {}) after {:.1}s", path.display(), req.seed + j as u64, t0.elapsed().as_secs_f64());
            }
        }
    }
    eprintln!("total {:.1}s", t_start.elapsed().as_secs_f64());
    Ok(())
}

fn run_beers(args: &Args, load: pipeline::LoadOptions) -> Result<()> {
    use diffusion::beers;
    // what this model has no use for is refused rather than dropped
    let unused = [
        (!args.lora.is_empty(), "--lora"),
        (!args.ref_image.is_empty() || args.init_image.is_some(), "--ref-image / --init-image"),
        (args.style_image.is_some() || args.snapref.is_some(), "--style-image / --snapref"),
        (args.te.is_some() || args.vae.is_some(), "--te / --vae (the model holds its own)"),
        (args.ref_noise.is_some() || args.dump.is_some(), "--ref-noise / --dump (see --beers-ref)"),
        (!args.steer.is_empty() || args.concept.is_some(), "--steer / --concept"),
    ];
    if let Some((_, flag)) = unused.iter().find(|(set, _)| *set) {
        bail!("Beers doesn't take {flag}");
    }
    let pictures = args.image.iter().map(|p| {
        let img = read_png(p)?;
        beers::Picture::new(&img.rgb, img.width, img.height)
    }).collect::<Result<Vec<_>>>()?;
    let defaults = if pictures.is_empty() { beers::GENERATE } else { beers::EDIT };
    let reference = args.beers_ref.as_ref().map(|p| diffusion::st::SafeTensors::open(p)).transpose()?;
    // the dump's grid, steps, shift, cfg, kappa and image cfg
    let settings = match &reference {
        Some(r) => r.f32_vec("settings", false)?,
        None => Vec::new(),
    };
    let (width, height) = match &reference {
        Some(_) => (settings[1] as usize * beers::PATCH, settings[0] as usize * beers::PATCH),
        None => (args.width, args.height),
    };
    let mut gen = pipeline::Generator::new(&load)?;
    gen.ensure_beers(&args.model(&args.dit, families::BEERS))?;
    let prompts = args.prompts()?;
    let n_jobs = prompts.len() * args.count;
    let t_start = Instant::now();
    for (p, prompt) in prompts.iter().enumerate() {
        for (first, k) in args.batches() {
            let mut req = pipeline::BeersRequest {
                prompt: prompt.clone(),
                negative: args.negative.clone(),
                width,
                height,
                seed: args.seed + first as u64,
                images: k,
                steps: args.steps.unwrap_or(beers::STEPS),
                shift: args.shift.unwrap_or(defaults.shift),
                cfg: args.cfg.map_or(defaults.cfg, |c| c as f32),
                image_cfg: args.image_cfg.unwrap_or(beers::IMAGE_CFG),
                kappa: args.kappa.unwrap_or(beers::KAPPA),
                pictures: pictures.clone(),
                noise: None,
            };
            if let Some(r) = &reference {
                req.steps = settings[2] as usize;
                req.shift = settings[3] as f64;
                req.cfg = settings[4];
                req.kappa = settings[5] as f64;
                req.image_cfg = settings[6];
                req.noise = Some(r.f32_vec("noise", false)?);
            }
            let stream = diffusion::cuda::Stream::new()?;
            let mut probe = |name: &str, buf: &diffusion::cuda::DevBuf, n: usize, bf: bool| {
                let Some(r) = &reference else { return };
                let Ok(want) = r.f32_vec(name, false) else {
                    eprintln!("  {name:>12}: not in the dump");
                    return;
                };
                let mut raw = vec![0u8; n * if bf { 2 } else { 4 }];
                if diffusion::cuda::device_sync().and_then(|_| buf.download(0, &mut raw, &stream)).and_then(|_| stream.sync()).is_err() {
                    eprintln!("  {name:>12}: download failed");
                    return;
                }
                let got: Vec<f32> = if bf {
                    raw.chunks_exact(2).map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect()
                } else {
                    raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
                };
                if want.len() < n {
                    eprintln!("  {name:>12}: {} values in the dump, {n} here", want.len());
                }
                let (mut num, mut den, mut max) = (0f64, 0f64, 0f64);
                for (a, b) in got.iter().zip(&want) {
                    num += ((a - b) as f64).powi(2);
                    den += (*b as f64).powi(2);
                    max = max.max((a - b).abs() as f64);
                }
                eprintln!("  {name:>12}: relative error {:.3e}, largest difference {max:.3e}", (num / den.max(1e-30)).sqrt());
            };
            let t0 = Instant::now();
            let mut last = Instant::now();
            let images = gen.generate_beers(&req, |done, of| {
                if last.elapsed().as_secs_f64() >= 5.0 || done == of {
                    eprintln!("  step {done} / {of}, {:.1}s", t0.elapsed().as_secs_f64());
                    last = Instant::now();
                }
                true
            }, reference.as_ref().map(|_| &mut probe as pipeline::BeersProbe))?;
            if let Some(r) = &reference {
                // the dump's picture as save_image writes it
                let want = r.f32_vec("image", false)?;
                let (w, h) = (width, height);
                let mut se = 0f64;
                for y in 0..h {
                    for x in 0..w {
                        for c in 0..3 {
                            let a = images[0][(y * w + x) * 3 + c] as f64;
                            let b = (want[(c * h + y) * w + x] as f64 * 255.0 + 0.5).floor().clamp(0.0, 255.0);
                            se += ((a - b) / 255.0).powi(2);
                        }
                    }
                }
                eprintln!("image: {:.2} dB PSNR against the model's own code", 10.0 * (1.0 / (se / (w * h * 3) as f64)).log10());
            }
            for (j, rgb) in images.iter().enumerate() {
                let img_i = p * args.count + first + j;
                let path = out_path(&args.out, img_i, n_jobs);
                std::fs::write(&path, pipeline::encode_png(width, height, rgb)?).with_context(|| format!("writing {}", path.display()))?;
                eprintln!("[{img_i}] saved {} (seed {}) after {:.1}s", path.display(), req.seed + j as u64, t0.elapsed().as_secs_f64());
            }
        }
    }
    eprintln!("total {:.1}s", t_start.elapsed().as_secs_f64());
    Ok(())
}

fn run_wegen2(args: &Args, load: pipeline::LoadOptions) -> Result<()> {
    use diffusion::wegen2;
    // what this model has no use for is refused rather than dropped
    let unused = [
        (!args.lora.is_empty(), "--lora"),
        (!args.negative.is_empty(), "--negative (the unconditional branch is the prompt's pictures without its text)"),
        (!args.ref_image.is_empty() || args.init_image.is_some(), "--ref-image / --init-image (give pictures with --image)"),
        (args.style_image.is_some() || args.snapref.is_some(), "--style-image / --snapref"),
        (args.te.is_some() || args.vae.is_some(), "--te / --vae (the model holds its own)"),
        (args.shift.is_some() || args.kappa.is_some(), "--shift / --kappa (the model's schedule shifts by the picture's size)"),
        (args.ref_noise.is_some() || args.dump.is_some() || args.beers_ref.is_some(), "--ref-noise / --dump / --beers-ref (see WEGEN2_DUMP)"),
        (!args.steer.is_empty() || args.concept.is_some(), "--steer / --concept"),
    ];
    if let Some((_, flag)) = unused.iter().find(|(set, _)| *set) {
        bail!("WeGen2 doesn't take {flag}");
    }
    let pictures = args.image.iter().map(|p| {
        let img = read_png(p)?;
        let rgb: Vec<u8> = img.rgb.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect();
        wegen2::Picture::reference(&rgb, img.width, img.height, wegen2::REFERENCE_PIXELS)
    }).collect::<Result<Vec<_>>>()?;
    let mut gen = pipeline::Generator::new(&load)?;
    gen.ensure_wegen2(&args.model(&args.dit, families::WEGEN2))?;
    let prompts = args.prompts()?;
    let n_jobs = prompts.len() * args.count;
    let t_start = Instant::now();
    for (p, prompt) in prompts.iter().enumerate() {
        for (first, k) in args.batches() {
            let req = pipeline::WegenRequest {
                prompt: prompt.clone(),
                width: args.width,
                height: args.height,
                seed: args.seed + first as u64,
                images: k,
                steps: args.steps.unwrap_or(wegen2::STEPS),
                text_guidance: args.cfg.map_or(wegen2::TEXT_GUIDANCE, |c| c as f32),
                image_guidance: args.image_cfg.unwrap_or(wegen2::IMAGE_GUIDANCE),
                rescale: None,
                pictures: pictures.clone(),
                // flash unless int8 is asked for by name
                int8_attention: args.attention.is_some() && args.int8_attention()?,
            };
            let t0 = Instant::now();
            let mut last = Instant::now();
            let images = gen.generate_wegen2(&req, |done, of| {
                if last.elapsed().as_secs_f64() >= 5.0 || done == of {
                    eprintln!("  step {done} / {of}, {:.1}s", t0.elapsed().as_secs_f64());
                    last = Instant::now();
                }
                true
            })?;
            for (j, rgb) in images.iter().enumerate() {
                let img_i = p * args.count + first + j;
                let path = out_path(&args.out, img_i, n_jobs);
                std::fs::write(&path, pipeline::encode_png(args.width, args.height, rgb)?).with_context(|| format!("writing {}", path.display()))?;
                eprintln!("[{img_i}] saved {} (seed {}) after {:.1}s", path.display(), req.seed + j as u64, t0.elapsed().as_secs_f64());
            }
        }
    }
    eprintln!("total {:.1}s", t_start.elapsed().as_secs_f64());
    Ok(())
}

fn run_generate_text(args: &Args, load: pipeline::LoadOptions) -> Result<()> {
    use diffusion::textgen::{Role, Sampling, EXPAND};
    // what writing text has no use for is refused rather than dropped
    let unused = [
        (!args.image.is_empty() || !args.ref_image.is_empty(), "--image / --ref-image"),
        (args.init_image.is_some() || args.style_image.is_some() || args.snapref.is_some(), "--init-image / --style-image / --snapref"),
        (args.dit.is_some() || args.vae.is_some(), "--dit / --vae"),
        (args.steps.is_some() || args.cfg.is_some() || args.shift.is_some(), "--steps / --cfg / --shift"),
        (args.ref_noise.is_some(), "--ref-noise"),
        (args.batch > 1, "--batch"),
    ];
    if let Some((_, flag)) = unused.iter().find(|(set, _)| *set) {
        bail!("--generate-text doesn't take {flag}");
    }
    let d = Sampling::default();
    let sampling = Sampling {
        temperature: args.temperature.unwrap_or(d.temperature),
        top_k: args.top_k.unwrap_or(d.top_k),
        top_p: args.top_p.unwrap_or(d.top_p),
        min_p: args.min_p.unwrap_or(d.min_p),
        repetition_penalty: args.repetition_penalty.unwrap_or(d.repetition_penalty),
        presence_penalty: args.presence_penalty.unwrap_or(d.presence_penalty),
        seed: args.seed,
    };
    if args.drafts > diffusion::textgen::DRAFTS {
        bail!("--drafts is 0 to {}", diffusion::textgen::DRAFTS);
    }
    let system = args.system.as_deref().unwrap_or(EXPAND);
    // a LoRA's clip strength, on the encoder that writes
    let loras = parse_loras(args)?.1;
    let mut gen = pipeline::Generator::new(&load)?;
    for prompt in args.prompts()? {
        for i in 0..args.count {
            let mut turns = Vec::new();
            if !system.is_empty() {
                turns.push((Role::System, system.to_string()));
            }
            turns.push((Role::User, prompt.clone()));
            let req = pipeline::TextRequest {
                text_encoder: load.te.clone(),
                turns,
                max_tokens: args.max_tokens.unwrap_or(if args.thinking { 6144 } else { 512 }),
                thinking: args.thinking,
                sampling: Sampling { seed: args.seed.wrapping_add(i as u64), ..sampling },
                loras: loras.clone(),
                images: Vec::new(),
                drafts: args.drafts,
            };
            let mut dump = pipeline::Dump::new();
            let r = gen.generate_text(&req, args.dump.as_ref().map(|_| &mut dump), |_, _| true)?;
            println!("{}", r.text.trim());
            if !r.ended {
                eprintln!("cut short{} at {} tokens (--max-tokens)", if args.thinking && r.text.is_empty() { " while thinking" } else { "" }, r.tokens);
            }
            if let Some(p) = &args.dump {
                write_safetensors(p, &dump)?;
                eprintln!("dump written to {}", p.display());
            }
        }
    }
    Ok(())
}

fn run_tipo(args: &Args, load: pipeline::LoadOptions) -> Result<()> {
    use diffusion::tipo;
    let unused = [
        (!args.image.is_empty() || !args.ref_image.is_empty(), "--image / --ref-image"),
        (args.init_image.is_some() || args.style_image.is_some() || args.snapref.is_some(), "--init-image / --style-image / --snapref"),
        (args.dit.is_some() || args.vae.is_some(), "--dit / --vae"),
        (args.steps.is_some() || args.cfg.is_some() || args.shift.is_some(), "--steps / --cfg / --shift"),
        (args.system.is_some() || args.thinking, "--system / --thinking"),
        (!args.lora.is_empty(), "--lora"),
        (args.batch > 1, "--batch"),
    ];
    if let Some((_, flag)) = unused.iter().find(|(set, _)| *set) {
        bail!("--tipo doesn't take {flag}");
    }
    let length = tipo::Length::parse(&args.tipo_length).with_context(|| format!("--tipo-length is one of {}", tipo::Length::NAMES.join(", ")))?;
    let d = tipo::sampling(args.seed);
    let sampling = diffusion::textgen::Sampling {
        temperature: args.temperature.unwrap_or(d.temperature),
        top_k: args.top_k.unwrap_or(d.top_k),
        top_p: args.top_p.unwrap_or(d.top_p),
        min_p: args.min_p.unwrap_or(d.min_p),
        repetition_penalty: args.repetition_penalty.unwrap_or(d.repetition_penalty),
        presence_penalty: args.presence_penalty.unwrap_or(d.presence_penalty),
        seed: args.seed,
    };
    let mut gen = pipeline::Generator::new(&load)?;
    for prompt in args.prompts()? {
        for i in 0..args.count {
            let req = tipo::Request {
                prompt: prompt.clone(),
                caption: args.tipo_caption,
                length,
                aspect_ratio: Some(args.width as f64 / args.height as f64),
                sampling: diffusion::textgen::Sampling { seed: args.seed.wrapping_add(i as u64), ..sampling },
                max_tokens: args.max_tokens.unwrap_or(tipo::MAX_TOKENS),
            };
            if let Some(p) = &args.dump {
                let (text, ids, scores) = gen.tipo_scores(&load.te, &req)?;
                let mut dump = pipeline::Dump::new();
                dump.insert("prompt".into(), ("U8".into(), vec![text.len()], text.into_bytes()));
                dump.insert("ids".into(), ("I32".into(), vec![ids.len()], ids.iter().flat_map(|t| (*t as i32).to_le_bytes()).collect()));
                let flat: Vec<u8> = scores.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
                dump.insert("logits".into(), ("F32".into(), vec![scores.len(), scores[0].len()], flat));
                write_safetensors(p, &dump)?;
                eprintln!("{} prompt tokens' scores written to {}", ids.len(), p.display());
                return Ok(());
            }
            let r = gen.tipo(&load.te, &req, |_| true)?;
            eprintln!("--- written:{}", r.raw);
            println!("{}", r.text);
            if !r.ended {
                eprintln!("cut short at {} tokens (--max-tokens)", r.tokens);
            }
        }
    }
    Ok(())
}

fn run_h3(args: &Args, load: pipeline::LoadOptions) -> Result<()> {
    use diffusion::h3;
    let t_all = Instant::now();
    let fam = &families::H3;
    let (dit, te) = (args.model(&args.dit, fam.dit), args.te_of(fam));
    args.check_shift(fam)?;
    if args.h3_image || h3::is_h3_image(|k| st::SafeTensors::open(&dit).is_ok_and(|f| f.has(k))) {
        let dit = if args.h3_image { args.model(&args.dit, families::H3_IMAGE.dit) } else { dit };
        return run_h3_image(args, load, dit, te);
    }
    if args.batch > 1 {
        bail!("--batch on MiniMax H3: use --count for several clips, one after another");
    }
    if args.count > 1 && args.ref_noise.is_some() {
        bail!("--ref-noise takes --count 1");
    }
    let frames = h3::align_frames(args.frames);
    if args.width % 32 != 0 || args.height % 32 != 0 {
        bail!("MiniMax H3 needs a width and height in multiples of 32");
    }
    let shape = h3::Shape::new(args.width, args.height, frames);
    let mut gen = pipeline::Generator::new(&load)?;
    let t0 = Instant::now();
    gen.ensure_h3(&dit)?;
    gen.ensure_h3_te(&te)?;
    eprintln!("MiniMax H3 ready in {:.1}s", t0.elapsed().as_secs_f64());
    let (model, _) = parse_loras(args)?;
    gen.set_loras(&model)?;
    let windows = match args.context_windows.as_deref() {
        None => None,
        Some(s) => {
            let (l, o) = s.split_once(',').context("--context-windows takes LENGTH,OVERLAP in frames")?;
            Some(diffusion::h3window::ContextWindows::from_frames(l.trim().parse()?, o.trim().parse()?, diffusion::h3window::Fuse::Pyramid, true)?)
        }
    };
    // HyperFlow H3 Flash was distilled with euler; res_multistep also runs on it
    let default = if h3::hyperflow_config(&dit).is_some() { "euler" } else { fam.sampler };
    let ms = args.model_sampling(fam)?;
    let method = match args.sparse.as_deref() {
        None => None,
        Some("sol") => Some(h3::SparseMethod::Sol { tau: args.sparse_tau.unwrap_or(1.3) }),
        Some("sla") => Some(h3::SparseMethod::TopK { ratio: args.sparse_keep.unwrap_or(10.0) / 100.0 }),
        Some("sol3") => {
            let sol_only = [("--sparse-tau", args.sparse_tau.is_some()), ("--sparse-keep", args.sparse_keep.is_some()),
                ("--sparse-start", args.sparse_start.is_some()), ("--sparse-extra-tokens", args.sparse_extra_tokens.is_some())];
            if let Some((flag, _)) = sol_only.iter().find(|(_, set)| *set) {
                bail!("{flag} doesn't apply to --sparse sol3; its window is --sol3-dense-steps");
            }
            Some(h3::SparseMethod::Sol3 { dense_steps: args.sol3_dense_steps.unwrap_or(1), dense_first_blocks: args.sol3_dense_blocks.unwrap_or(1) })
        }
        Some("spark") => {
            let sol_only = [("--sparse-tau", args.sparse_tau.is_some()), ("--sparse-start", args.sparse_start.is_some()),
                ("--sparse-extra-tokens", args.sparse_extra_tokens.is_some())];
            if let Some((flag, _)) = sol_only.iter().find(|(_, set)| *set) {
                bail!("{flag} doesn't apply to --sparse spark; its window is --spark-warmup");
            }
            let keep = args.sparse_keep.unwrap_or(20.0);
            let warmup = args.spark_warmup.unwrap_or(20.0);
            if !(keep > 0.0 && keep <= 100.0) || !(0.0..=100.0).contains(&warmup) {
                bail!("--sparse-keep takes a percent above 0 up to 100, and --spark-warmup one from 0 to 100");
            }
            Some(h3::SparseMethod::Spark { keep: keep / 100.0, warmup: warmup / 100.0, reblock: !args.spark_no_reblock, reweight: !args.spark_no_reweight })
        }
        Some(m) => bail!("--sparse takes sol, sla, sol3 or spark, not {m}"),
    };
    if !matches!(method, Some(h3::SparseMethod::Sol3 { .. })) && (args.sol3_dense_steps.is_some() || args.sol3_dense_blocks.is_some()) {
        bail!("--sol3-dense-steps and --sol3-dense-blocks need --sparse sol3");
    }
    if !matches!(method, Some(h3::SparseMethod::Spark { .. })) && (args.spark_warmup.is_some() || args.spark_no_reblock || args.spark_no_reweight) {
        bail!("--spark-warmup, --spark-no-reblock and --spark-no-reweight need --sparse spark");
    }
    let sol3 = matches!(method, Some(h3::SparseMethod::Sol3 { .. }));
    let own_prefix = matches!(method, Some(h3::SparseMethod::Sol3 { .. } | h3::SparseMethod::Spark { .. }));
    let sparse = method.map(|method| h3::SparseAttn {
        method,
        sigma_start: ms.percent_to_sigma(args.sparse_start.unwrap_or(0.2)),
        sigma_end: ms.percent_to_sigma(1.0),
        min_tokens: args.sparse_min_tokens.unwrap_or(if sol3 { 4096 } else { 12288 }),
        dense_blocks: Vec::new(),
        sinks: h3::SparseSinks::ExactKvAndRows,
        extra_tokens: if own_prefix { 0 } else { args.sparse_extra_tokens.unwrap_or(256) },
        verbose: true,
    });
    // reference pictures as MiniMaxH3ReferenceToVideo's "match" sizes them, and keyframes as SwarmUI's node stretches
    // them, all through the video VAE
    let vae = args.vae_of(fam);
    let images = args.image.iter().map(|p| read_png(p)).collect::<Result<Vec<_>>>()?;
    let mut keyframes = Vec::new();
    for (path, index) in [(&args.first_frame, 0), (&args.last_frame, frames - 1)] {
        if let Some(p) = path {
            let img = pipeline::h3_resize(&read_png(p)?, args.width, args.height);
            keyframes.push((index, gen.encode_h3(&vae, &img)?));
        }
    }
    let mut videos = Vec::new();
    for p in &args.ref_video {
        let mut v = pipeline::ref2va_video(&read_video(p)?, frames, true)?;
        if args.ref_video_sound {
            v.soundtrack = Some(Arc::new(read_audio(p)?));
        }
        videos.push(v);
    }
    let audios = args.ref_audio.iter().map(|p| Ok(Arc::new(read_audio(p)?))).collect::<Result<Vec<_>>>()?;
    let conds = pipeline::H3Conds {
        label: "<Picture {}>: ".into(),
        pictures: pipeline::ref2va_pictures(&images, (args.width, args.height), false, true),
        videos,
        audios,
        vae: Some(vae),
        audio_vae: Some(args.model(&None, families::H3_AUDIO_VAE)),
        keyframes,
    };
    // clips one after another, each prompt with seed, seed + 1, ..., with the models loaded once
    let prompts = args.prompts()?;
    let total = prompts.len() * args.count;
    for (pi, prompt) in prompts.iter().enumerate() {
        for i in 0..args.count {
            let seed = args.seed + i as u64;
            let out = out_path(&args.out, pi * args.count + i, total);
            let mut noise = match &args.ref_noise {
                Some(p) => {
                    let st = st::SafeTensors::open(p)?;
                    let mut v = st.f32_vec("noise0", false)?;
                    v.extend(st.f32_vec("noise1", false)?);
                    v
                }
                None => diffusion::sampling::torch_randn_streams(seed, &[shape.video_len(), shape.audio_len()]).concat(),
            };
            if let Some(w) = &windows {
                w.freenoise(&mut noise, &shape, seed);
            }
            let sampling = args.sampling(default, ms, seed, (args.width / 16, args.height / 16))?;
            let r = pipeline::H3Request {
                positive: vec![pipeline::Cond::plain(Prompt::text(prompt))],
                negative: vec![pipeline::Cond::plain(Prompt::text(&args.negative))],
                shape,
                sampling,
                shifts: (h3::SHIFT_VIDEO, h3::SHIFT_AUDIO),
                noise,
                sparse: sparse.clone(),
                windows: windows.clone(),
                riflex: args.riflex,
                conds: vec![conds.clone()],
                seed,
            };
            let mut dump = pipeline::Dump::new();
            let t0 = Instant::now();
            let (latent, _) = gen.sample_h3(&r, |_| true, &mut |_, _, _| {}, args.dump.as_ref().map(|_| &mut dump))?;
            eprintln!("sampled in {:.2}s", t0.elapsed().as_secs_f64());
            dump.insert("samples".into(), ("F32".into(), vec![latent.len()], st::f32_bytes(&latent).to_vec()));
            if let Some(d) = &args.dump {
                write_safetensors(d, &dump)?;
            }
            let t1 = Instant::now();
            // a DWD adapter's pixel head already decoded the frames, in place of the VAE
            let clip = match gen.take_h3_dwd_pixels() {
                Some(c) => {
                    eprintln!("video from the DWD adapter's pixel head (no VAE decode)");
                    c
                }
                None => {
                    let c = gen.decode_h3(&args.vae_of(fam), &latent, shape, frames, &mut |_, _| {})?;
                    eprintln!("video decoded in {:.2}s", t1.elapsed().as_secs_f64());
                    c
                }
            };
            let t1 = Instant::now();
            let wave = gen.decode_h3_audio(&args.model(&None, families::H3_AUDIO_VAE), &latent[shape.video_len()..], shape.audio_t)?;
            eprintln!("audio decoded in {:.2}s", t1.elapsed().as_secs_f64());
            let (h, w) = (clip.h, clip.w);
            let mut frames_hwc = vec![0f32; frames * h * w * 3];
            let mut rgb = vec![0u8; frames * h * w * 3];
            for c in 0..3 {
                for f in 0..frames {
                    for i in 0..h * w {
                        let v = clip.data[((c * frames + f) * h) * w + i];
                        frames_hwc[(f * h * w + i) * 3 + c] = v;
                        rgb[(f * h * w + i) * 3 + c] = (v * 255.0).round() as u8;
                    }
                }
            }
            let samples = wave.len() / 2;
            let stereo: Vec<f32> = (0..samples).flat_map(|i| [wave[i], wave[samples + i]]).collect();
            dump.insert("frames".into(), ("F32".into(), vec![1, frames, h, w, 3], st::f32_bytes(&frames_hwc).to_vec()));
            dump.insert("wave".into(), ("F32".into(), vec![1, samples, 2], st::f32_bytes(&stereo).to_vec()));
            if let Some(d) = &args.dump {
                write_safetensors(d, &dump)?;
            }
            write_video(&out, &rgb, w, h, &stereo)?;
            eprintln!("saved {} ({frames} frames at 24 fps, seed {seed}), {:.1}s in all", out.display(), t_all.elapsed().as_secs_f64());
        }
    }
    Ok(())
}

/// The frames of a video at 24 fps through ffmpeg, RGB 0 to 1.
fn read_video(path: &Path) -> Result<Vec<diffusion::vision::PromptImage>> {
    let probe = std::process::Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0"])
        .arg(path)
        .output()
        .context("running ffprobe")?;
    let dims = String::from_utf8_lossy(&probe.stdout);
    let (w, h) = dims.trim().split_once(',').with_context(|| format!("{}: no video stream", path.display()))?;
    let (w, h): (usize, usize) = (w.trim().parse()?, h.trim().parse()?);
    let out = std::process::Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-r", "24", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        .output()
        .context("running ffmpeg")?;
    if !out.status.success() {
        bail!("ffmpeg failed on {}", path.display());
    }
    let frames: Vec<_> = out.stdout.chunks_exact(w * h * 3).map(|f| diffusion::vision::PromptImage { width: w, height: h, rgb: f.iter().map(|&v| v as f32 / 255.0).collect() }).collect();
    eprintln!("{}: {} frames of {w}x{h}", path.display(), frames.len());
    Ok(frames)
}

/// The sound of a file through ffmpeg, as it decodes it, for `--ref-audio`.
fn read_audio(path: &Path) -> Result<pipeline::H3Audio> {
    let probe = std::process::Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate,channels", "-of", "csv=p=0"])
        .arg(path)
        .output()
        .context("running ffprobe")?;
    let found = String::from_utf8_lossy(&probe.stdout);
    let (rate, channels) = found.trim().split_once(',').with_context(|| format!("{}: no sound", path.display()))?;
    let (rate, channels): (u32, usize) = (rate.trim().parse()?, channels.trim().parse()?);
    let out = std::process::Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-map", "0:a:0", "-f", "f32le", "-"])
        .output()
        .context("running ffmpeg")?;
    if !out.status.success() {
        bail!("ffmpeg failed on {}", path.display());
    }
    let all: Vec<f32> = out.stdout.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let split: Vec<Vec<f32>> = (0..channels).map(|c| all.iter().skip(c).step_by(channels).copied().collect()).collect();
    eprintln!("{}: {} samples at {rate} Hz, {channels} channels", path.display(), all.len() / channels.max(1));
    pipeline::H3Audio::new(&split.iter().map(Vec::as_slice).collect::<Vec<_>>(), rate).with_context(|| path.display().to_string())
}

/// Encode with ffmpeg, which reads the frames from a pipe and the audio from a WAV next to the output.
fn write_video(out: &Path, rgb: &[u8], w: usize, h: usize, stereo: &[f32]) -> Result<()> {
    use std::io::Write;
    let wav = out.with_extension("wav");
    let data = (stereo.len() * 2) as u32;
    let mut b = Vec::with_capacity(44 + data as usize);
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + data).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&2u16.to_le_bytes());
    b.extend_from_slice(&32000u32.to_le_bytes());
    b.extend_from_slice(&(32000u32 * 4).to_le_bytes());
    b.extend_from_slice(&4u16.to_le_bytes());
    b.extend_from_slice(&16u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&data.to_le_bytes());
    for v in stereo {
        b.extend_from_slice(&((v * 32767.0).round() as i16).to_le_bytes());
    }
    std::fs::write(&wav, b)?;
    let mut child = std::process::Command::new("ffmpeg")
        .args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{w}x{h}"), "-r", "24", "-i", "-", "-i"])
        .arg(&wav)
        .args(["-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest"])
        .arg(out)
        .stdin(std::process::Stdio::piped())
        .spawn()
        .context("running ffmpeg")?;
    child.stdin.take().unwrap().write_all(rgb)?;
    if !child.wait()?.success() {
        bail!("ffmpeg failed");
    }
    std::fs::remove_file(wav)?;
    Ok(())
}

/// Minimal safetensors writer for debug dumps.
fn write_safetensors(path: &Path, tensors: &BTreeMap<String, (String, Vec<usize>, Vec<u8>)>) -> Result<()> {
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for (k, (dt, shape, data)) in tensors {
        header.insert(k.clone(), serde_json::json!({"dtype": dt, "shape": shape, "data_offsets": [offset, offset + data.len()]}));
        offset += data.len();
    }
    let mut h = serde_json::to_vec(&serde_json::Value::Object(header))?;
    while h.len() % 8 != 0 {
        h.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + h.len() + offset);
    out.extend_from_slice(&(h.len() as u64).to_le_bytes());
    out.extend_from_slice(&h);
    for (_, _, d) in tensors.values() {
        out.extend_from_slice(d);
    }
    std::fs::write(path, out)?;
    Ok(())
}

impl Args {
    /// The prompts to run: `--prompt-file`'s lines, else `--prompt`.
    fn prompts(&self) -> Result<Vec<String>> {
        Ok(match &self.prompt_file {
            Some(p) => std::fs::read_to_string(p)
                .with_context(|| format!("reading {}", p.display()))?
                .lines()
                .map(|l| l.trim().to_string())
                .filter(|l| !l.is_empty())
                .collect(),
            None => vec![self.prompt.clone()],
        })
    }
}

fn out_path(base: &Path, i: usize, count: usize) -> PathBuf {
    if count == 1 {
        return base.to_path_buf();
    }
    let stem = base.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    let ext = base.extension().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "png".into());
    base.with_file_name(format!("{stem}_{i}.{ext}"))
}

fn read_rgba(path: &Path) -> Result<(Vec<u8>, usize, usize)> {
    let mut decoder = png::Decoder::new(std::fs::File::open(path).with_context(|| format!("reading {}", path.display()))?);
    decoder.set_transformations(png::Transformations::normalize_to_color8() | png::Transformations::ALPHA);
    let mut reader = decoder.read_info()?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf)?;
    let channels = info.color_type.samples();
    let rgba = buf[..info.buffer_size()]
        .chunks_exact(channels)
        .flat_map(|px| match channels {
            4 => [px[0], px[1], px[2], px[3]],
            3 => [px[0], px[1], px[2], 255],
            2 => [px[0], px[0], px[0], px[1]],
            _ => [px[0], px[0], px[0], 255],
        })
        .collect();
    Ok((rgba, info.width as usize, info.height as usize))
}

/// An RGBA image whose alpha is BiRefNet's foreground mask.
fn cut_out(model: &Path, rgba: &[u8], w: usize, h: usize) -> Result<Vec<u8>> {
    let (rgb, _) = diffusion::pixal3d::split_rgba(rgba);
    let mask = diffusion::birefnet::remove_background(model, &rgb, w, h)?;
    Ok(rgba.chunks_exact(4).zip(&mask).flat_map(|(px, m)| [px[0], px[1], px[2], (m * 255.0).round() as u8]).collect())
}

fn write_rgba_png(path: &Path, rgba: &[u8], w: usize, h: usize) -> Result<()> {
    let mut enc = png::Encoder::new(std::io::BufWriter::new(std::fs::File::create(path)?), w as u32, h as u32);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header()?.write_image_data(rgba)?;
    Ok(())
}

fn run_remove_background(args: &Args, image: &Path) -> Result<()> {
    diffusion::cuda::init(0)?;
    let model = args.model(&args.birefnet, families::BIREFNET);
    if let Some(r) = &args.birefnet_check {
        return diffusion::birefnet::check(&model, r);
    }
    let (rgba, w, h) = read_rgba(image)?;
    let out = if args.out.extension().is_some_and(|e| e == "png") { args.out.clone() } else { args.out.with_extension("png") };
    write_rgba_png(&out, &cut_out(&model, &rgba, w, h)?, w, h)?;
    eprintln!("saved {}", out.display());
    Ok(())
}

fn run_super_res(args: &Args, image: &Path) -> Result<()> {
    use diffusion::nvvfx::{self, Frame, Mode};
    let model = args.model(&args.vsr, families::NVIDIA_VSR);
    let mode = Mode::from_name(&args.vsr_mode).with_context(|| format!("unknown --vsr-mode {}", args.vsr_mode))?;
    if !mode.same_size() && !(1.0..=4.0).contains(&args.vsr_scale) {
        bail!("--vsr-scale is 1 to 4, got {}", args.vsr_scale);
    }
    let (rgba, w, h) = read_rgba(image)?;
    let rgb: Vec<u8> = rgba.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
    let out_size = if mode.same_size() { (w, h) } else { nvvfx::node_output_size(w, h, args.vsr_scale) };
    let t = Instant::now();
    let mut sr = nvvfx::SuperRes::new(&model, mode, (w, h), out_size)?;
    eprintln!("[vsr] loaded {} {} in {:.0} ms", model.display(), mode.name(), t.elapsed().as_secs_f64() * 1e3);
    let t = Instant::now();
    let out = sr.run(Frame::U8(&rgb))?;
    eprintln!("[vsr] {w}x{h} to {}x{} in {:.1} ms", out_size.0, out_size.1, t.elapsed().as_secs_f64() * 1e3);
    let rgba: Vec<u8> = out.chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], 255]).collect();
    let path = if args.out.extension().is_some_and(|e| e == "png") { args.out.clone() } else { args.out.with_extension("png") };
    write_rgba_png(&path, &rgba, out_size.0, out_size.1)?;
    eprintln!("saved {}", path.display());
    Ok(())
}

fn run_pixal3d(args: &Args, image: &Path) -> Result<()> {
    diffusion::cuda::init(0)?;
    let paths = diffusion::pixal3d::Paths {
        dit: args.model(&args.dit, families::PIXAL3D_DIT),
        dino: args.model(&args.clip_vision, families::PIXAL3D_DINO),
        shape_vae: args.model(&args.vae, families::PIXAL3D_SHAPE_VAE),
        texture_vae: args.model(&args.texture_vae, families::PIXAL3D_TEXTURE_VAE),
    };
    let (rgba, w, h) = read_rgba(image)?;
    if let Some(r) = &args.pixal3d_check {
        return diffusion::pixal3d::check(&paths, &rgba, w, h, r, args.threads, args.int8_attention()?);
    }
    let mut p = diffusion::pixal3d::Params::example(args.seed);
    p.fov = args.fov;
    p.resolution = args.resolution;
    p.texture_enabled = !args.no_texture;
    p.max_faces = args.max_faces;
    p.int8_attn = args.int8_attention()?;
    if let Some(seeds) = &args.pixal3d_seeds {
        let v = seeds.split(',').map(|s| s.trim().parse::<u64>()).collect::<Result<Vec<_>, _>>()?;
        let [a, b, c, d] = v[..] else { bail!("--pixal3d-seeds takes four seeds") };
        (p.structure.seed, p.shape.seed, p.refine.seed, p.texture.seed) = (a, b, c, d);
    }
    let mut last = String::new();
    let mut progress = |stage: &str, i: usize, n: usize| -> Result<()> {
        if stage != last {
            eprintln!("[pixal3d] {stage}");
            last = stage.to_string();
        }
        let _ = (i, n);
        Ok(())
    };
    let mut rgba = rgba;
    if rgba.chunks_exact(4).all(|px| px[3] == 255) {
        // nothing to mask with: cut the object out first, as the example workflow's RemoveBackground does
        let model = args.model(&args.birefnet, families::BIREFNET);
        if !model.exists() {
            bail!("{} has no transparency: give --pixal3d an RGBA PNG, or --birefnet the background removal model ({} not found)", image.display(), model.display());
        }
        eprintln!("[pixal3d] removing the background with {}", model.display());
        rgba = cut_out(&model, &rgba, w, h)?;
    }
    let (rgb, mask) = diffusion::pixal3d::split_rgba(&rgba);
    let mesh = diffusion::pixal3d::run(&paths, &rgb, &mask, w, h, &p, args.threads, &mut progress)?;
    let out = if args.out.extension().is_some_and(|e| e == "glb") { args.out.clone() } else { args.out.with_extension("glb") };
    std::fs::write(&out, diffusion::pixal3d::glb(&mesh))?;
    eprintln!("saved {}", out.display());
    Ok(())
}

fn run_triposplat(args: &Args, image: &Path) -> Result<()> {
    diffusion::cuda::init(0)?;
    let paths = diffusion::triposplat::Paths {
        dit: args.model(&args.dit, families::IDOL_DIT),
        dino: args.model(&args.clip_vision, families::IDOL_DINO),
        flux_vae: args.model(&args.vae, families::FLUX2_VAE),
        decoder: args.model(&args.splat_decoder, families::IDOL_DECODER),
    };
    let (mut rgba, w, h) = read_rgba(image)?;
    let mut p = diffusion::triposplat::Params::example(args.seed);
    (p.steps, p.cfg, p.num_gaussians) = (args.splat_steps, args.splat_cfg, args.gaussians);
    p.decode_seed = args.decode_seed.unwrap_or(args.seed);
    if let Some(r) = &args.triposplat_check {
        return diffusion::triposplat::check(&paths, &rgba, w, h, r, &p, args.threads);
    }
    let mut last = String::new();
    let mut progress = |stage: &str, _i: usize, _n: usize| -> Result<()> {
        if stage != last {
            eprintln!("[triposplat] {stage}");
            last = stage.to_string();
        }
        Ok(())
    };
    if rgba.chunks_exact(4).all(|px| px[3] == 255) {
        let model = args.model(&args.birefnet, families::BIREFNET);
        if !model.exists() {
            bail!("{} has no transparency: give --triposplat an RGBA PNG, or --birefnet the background removal model ({} not found)", image.display(), model.display());
        }
        eprintln!("[triposplat] removing the background with {}", model.display());
        rgba = cut_out(&model, &rgba, w, h)?;
    }
    let (rgb, mask) = diffusion::pixal3d::split_rgba(&rgba);
    let splat = diffusion::triposplat::run(&paths, &rgb, &mask, w, h, &p, args.threads, &mut progress)?;
    let out = if args.out.extension().is_some_and(|e| e == "ply") { args.out.clone() } else { args.out.with_extension("ply") };
    std::fs::write(&out, diffusion::triposplat::ply(&splat))?;
    eprintln!("saved {}", out.display());
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    if let Some(mib) = args.max_pinned_ram {
        diffusion::cuda::set_max_pinned_ram(mib)?;
        let result = run(args);
        let (_, peak) = diffusion::cuda::pinned_usage();
        eprintln!("Peak pinned host RAM: {:.2} MiB of {mib} MiB", peak as f64 / 1048576.);
        return result;
    }
    run(args)
}

impl Args {
    fn check_sampler_flags(&self) -> Result<()> {
        if self.generate_text || self.tipo || self.nemotron || self.beers || self.wegen2 {
            if self.sampler.is_some() {
                bail!("--sampler does not apply to this mode");
            }
            if self.scheduler.is_some() {
                bail!("--scheduler does not apply to this mode");
            }
        }
        Ok(())
    }
}

fn run(args: Args) -> Result<()> {
    args.check_sampler_flags()?;
    if let Some(image) = &args.triposplat {
        return args.standalone(|| run_triposplat(&args, image));
    }
    if let Some(image) = &args.pixal3d {
        return args.standalone(|| run_pixal3d(&args, image));
    }
    if let Some(image) = &args.remove_background {
        return args.standalone(|| run_remove_background(&args, image));
    }
    if let Some(image) = &args.super_res {
        return run_super_res(&args, image);
    }
    if let Some(reference) = &args.qwen21_vae_check {
        return args.standalone(|| diffusion::vae21::check(&args.vae_of(&families::QWEN21), reference));
    }
    if let Some(reference) = &args.ming_vae_check {
        return args.standalone(|| diffusion::vae::check(&args.vae_of(&families::MING), reference));
    }
    if let Some(reference) = &args.seedvr_check {
        return args.standalone(|| diffusion::seedvr::check(&args.model(&args.dit, families::SEEDVR2_DIT), &args.model(&args.vae, families::SEEDVR2_VAE), reference));
    }
    if let Some(reference) = &args.relayvsr_check {
        return args.standalone(|| diffusion::relayvsr::check(&args.model(&args.dit, families::RELAYVSR_DIT), &args.model(&args.vae, families::RELAYVSR_VAE), reference));
    }
    if let Some(reference) = &args.steppe_check {
        return args.standalone(|| diffusion::steppe::check(args.dit.as_deref(), &args.model(&args.vae, families::AYVAE), reference));
    }
    if let Some(reference) = &args.flux2_vae_check {
        return args.standalone(|| diffusion::flux2vae::check(&args.model(&args.vae, families::FLUX2_VAE), reference));
    }
    if let Some(reference) = &args.isnetis_check {
        diffusion::cuda::init(0)?;
        return args.standalone(|| diffusion::isnetis::check(&args.model(&None, families::ISNETIS), reference));
    }
    if args.birefnet_check.is_some() {
        diffusion::cuda::init(0)?;
        return args.standalone(|| diffusion::birefnet::check(&args.model(&args.birefnet, families::BIREFNET), args.birefnet_check.as_ref().unwrap()));
    }
    if args.skip_layers.is_some() && !args.moss {
        bail!("--skip-layers is for MOSS Image (--moss)");
    }
    let int8_attn = args.int8_attention()?;
    match args.prune_refs {
        Some(_) if !args.h3 => bail!("--prune-refs is for MiniMax H3's reference videos (--h3)"),
        Some(t) if !(t >= 0.0 && t.is_finite()) => bail!("--prune-refs takes a threshold of 0 or more, not {t}"),
        _ => {}
    }
    if args.riflex.is_some() && !args.h3 {
        bail!("--riflex is for MiniMax H3 clips (--h3)");
    }
    if args.riflex.is_some_and(|k| k >= 16) {
        bail!("--riflex takes a frequency of H3's RoPE, 0 to 15");
    }
    if args.ref_kv_refresh.is_some() && !args.h3 {
        bail!("--ref-kv-refresh is for MiniMax H3's keyframes and references (--h3)");
    }
    if !args.prompt_image.is_empty() && !args.ideogram {
        bail!("--prompt-image is for Ideogram 4.6 (--ideogram); other models take prompt pictures with --image");
    }
    // refused here for every family but Anima
    args.fp4_weights()?;
    let load = pipeline::LoadOptions {
        dit: args.model(&args.dit, families::KREA2.dit),
        te: args.te_of(&families::KREA2),
        vae: args.vae_of(&families::KREA2),
        max_width: args.width,
        max_height: args.height,
        max_pixels: args.width * args.height,
        reserve_vram_mb: args.reserve_vram.unwrap_or(512),
        // comfy_memory_mode is the default, so only --legacy-offload changes anything
        resident_blocks: args.resident_blocks,
        slots: args.slots,
        threads: args.threads,
        attn_variant: args.attn_variant,
        int8_attn,
        int8_weights: !args.no_quant,
        override_attention: args.override_attention,
        lossy: args.lossy,
        fp16_shortcuts: args.fp16_shortcuts(),
        prune_refs: args.prune_refs.unwrap_or(0.0),
        ref_kv_refresh: args.ref_kv_refresh.unwrap_or(0),
        comfy_memory: (!args.legacy_offload).then(|| args.reserve_vram.unwrap_or(diffusion::comfy_memory::DEFAULT_HEADROOM_MB)),
    };
    if args.h3 || args.h3_image {
        return run_h3(&args, load);
    }
    if args.generate_text {
        return run_generate_text(&args, load);
    }
    if args.tipo {
        return run_tipo(&args, load);
    }
    if args.nemotron {
        return run_nemotron(&args, load);
    }
    if args.beers {
        return run_beers(&args, load);
    }
    if args.wegen2 {
        return run_wegen2(&args, load);
    }
    if args.anima {
        return run_anima(&args, load);
    }
    if args.moss {
        return run_moss(&args, load);
    }
    if args.qwen21 {
        return run_qwen21(&args, load);
    }
    if args.ming {
        return run_ming(&args, load);
    }
    if args.ideogram {
        return run_ideogram(&args, load);
    }
    if args.sd || args.sdxl {
        return run_sd(&args, load);
    }
    run_krea(&args, load)
}

fn run_krea(args: &Args, load: pipeline::LoadOptions) -> Result<()> {
    let t_start = Instant::now();
    let mut gen = pipeline::Generator::load_krea(&load)?;
    apply_loras(&mut gen, args)?;
    let prompts = args.prompts()?;
    let jobs: Vec<(usize, &String, (usize, usize))> = prompts.iter().enumerate().flat_map(|(p, prompt)| args.batches().into_iter().map(move |g| (p, prompt, g))).collect();
    let n_jobs = prompts.len() * args.count;
    let n = 16 * (args.height / 8) * (args.width / 8);
    let timestep_zero = match args.ref_method.as_str() {
        "index" => false,
        "index_timestep_zero" => true,
        m => bail!("unknown --ref-method {m} (index | index_timestep_zero)"),
    };
    let images = args.image.iter().map(|p| read_png(p)).collect::<Result<Vec<_>>>()?;
    let references = args.ref_image.iter().map(|p| {
        let i = read_png(p)?;
        gen.encode_image(&i.rgb, i.width, i.height, None)
    }).collect::<Result<Vec<_>>>()?;
    let style = match &args.style_image {
        Some(p) => {
            if args.style_adain <= 0.0 {
                bail!("--style-image on Krea 2 needs --style-adain above 0 (the node's default is 0.6)");
            }
            let img = read_png(p)?;
            let (rgb, w, h) = diffusion::snapref::shrink(&img.rgb, img.width, img.height, args.style_megapixels);
            let mut s = pipeline::StyleRequest::node(gen.encode_image(&rgb, w, h, None)?, args.style_adain, false, args.steps());
            s.steps = diffusion::steer::parse_range(&args.style_steps)?;
            s.adain_blocks = args.style_adain_blocks.as_deref().map(diffusion::steer::parse_range).transpose()?.unwrap_or((0, usize::MAX));
            s.caption = Prompt::text(args.style_caption.as_deref().unwrap_or(pipeline::StyleRequest::KREA2_NODE_CAPTION));
            eprintln!("style reference {} at {w}x{h}, AdaIN {}, steps {:?}", p.display(), args.style_adain, s.steps);
            Some(s)
        }
        None => None,
    };
    for (p, prompt, group) in jobs {
        let mut positive = pipeline::KreaEntry::new(Prompt::text(prompt), images.clone());
        (positive.references, positive.timestep_zero) = (references.clone(), timestep_zero);
        let req = pipeline::KreaRequest {
            positive: vec![positive],
            negative: vec![pipeline::KreaEntry::new(Prompt::text(&args.negative), images.clone())],
            seed: args.seed + group.0 as u64,
            width: args.width,
            height: args.height,
            sampling: args.batch_sampling(families::KREA2.sampler, args.model_sampling(&families::KREA2)?, group, (args.width / 8, args.height / 8))?,
            noise: Some(args.noise(group, n)?),
            attn_token_weights: None,
            style: style.clone(),
        };
        let mut dump = pipeline::Dump::new();
        if let Some(r) = references.first() {
            dump.insert("ref0".into(), ("F32".into(), vec![16, r.height, r.width], st::f32_bytes(&r.latent).to_vec()));
        }
        let (rgb, _) = gen.generate_krea(&req, |_| true, args.dump.as_ref().map(|_| &mut dump))?;
        for (j, rgb) in rgb.chunks_exact(args.width * args.height * 3).enumerate() {
            let img_i = p * args.count + group.0 + j;
            let path = out_path(&args.out, img_i, n_jobs);
            std::fs::write(&path, pipeline::encode_png(args.width, args.height, rgb)?)
                .with_context(|| format!("writing {}", path.display()))?;
            eprintln!("[{img_i}] saved {} (seed {})", path.display(), args.seed + (group.0 + j) as u64);
        }
        if let Some(d) = &args.dump {
            write_safetensors(d, &dump)?;
            eprintln!("dump written to {}", d.display());
        }
    }
    eprintln!("total {:.1}s", t_start.elapsed().as_secs_f64());
    Ok(())
}

#[test]
fn fp16_shortcut_flags() {
    let parse = |flags: &[&str]| Args::try_parse_from(std::iter::once("test").chain(flags.iter().copied()));
    assert_eq!(parse(&[]).unwrap().fp16_shortcuts(), None);
    assert_eq!(parse(&["--fp16-shortcuts"]).unwrap().fp16_shortcuts(), Some(true));
    assert_eq!(parse(&["--fp16-shortcut"]).unwrap().fp16_shortcuts(), Some(true));
    assert_eq!(parse(&["--no-fp16-shortcuts"]).unwrap().fp16_shortcuts(), Some(false));
    assert_eq!(parse(&["--fp16-shortcuts", "--no-fp16-shortcuts"]).unwrap_err().kind(), clap::error::ErrorKind::ArgumentConflict);
}

#[test]
fn fixed_sampling_modes_reject_both_flags_before_loading() {
    for mode in ["--generate-text", "--tipo", "--nemotron", "--beers", "--wegen2"] {
        for (flag, value) in [("--scheduler", "simple"), ("--sampler", "euler")] {
            let args = Args::try_parse_from(["test", mode, flag, value]).unwrap();
            assert!(args.check_sampler_flags().unwrap_err().to_string().contains(flag));
        }
    }
    Args::try_parse_from(["test", "--anima", "--scheduler", "simple"]).unwrap().check_sampler_flags().unwrap();
}
