//! Argument parsing and model defaults. No CUDA runtime or checkpoint access.
use anyhow::{bail, Context, Result};
use clap::Parser;
use diffusion::families::{self, Defaults};
use diffusion::samplers::ModelSampling;
use std::path::PathBuf;

#[path = "../media_process.rs"]
pub(crate) mod media_process;
mod adapters;
pub(crate) mod audio;
pub(crate) mod dump;
mod jobs;
pub(crate) use jobs::{Batch, Jobs};
mod sparse;
mod validation;
pub(crate) mod video;
#[cfg(test)]
mod tests;

#[derive(Parser, Debug, Clone)]
#[command(version, about = "ComfyUI-compatible generation. Detect the family from --dit, or use Krea 2 by default. A model flag overrides the \
    selection (docs/USAGE.md)")]
// Check these groups after --dit detection, including options explicitly set to their default.
#[command(group(clap::ArgGroup::new("anima_only").multiple(true)))]
#[command(group(clap::ArgGroup::new("moss_only").multiple(true)))]
// The flags in the `mode` group pick the model or tool that runs, so clap refuses any two of them together.
pub(super) struct Args {
    /// Benchmark synthetic CUDA workloads, save a new GPU profile and exit. No models required.
    #[arg(long, exclusive = true, value_name = "FILE")]
    pub(super) benchmark_gpu: Option<PathBuf>,
    /// Use the profile's faster attention mode (can change pixels).
    #[arg(long, requires = "gpu_profile", conflicts_with_all = ["attention", "override_attention", "sparse"])]
    pub(super) auto_attention: bool,
    /// Use measured INT8 tiles from a local diffusion --benchmark-gpu run.
    #[arg(long, value_name = "FILE")]
    pub(super) gpu_profile: Option<PathBuf>,
    /// Select Turing FP16 shortcuts by measured speed (can change pixels).
    #[arg(long, requires = "gpu_profile", conflicts_with_all = ["fp16_shortcuts", "no_fp16_shortcuts"])]
    pub(super) auto_fp16_shortcuts: bool,
    /// Text prompt
    #[arg(short, long, default_value = "a red fox sitting in a snowy forest, golden hour, photograph")]
    pub(super) prompt: String,
    /// Seed (same noise as ComfyUI's KSampler for the same seed)
    #[arg(short, long, default_value_t = 42)]
    pub(super) seed: u64,
    #[arg(long, default_value_t = 1024)]
    pub(super) width: usize,
    #[arg(long, default_value_t = 1024)]
    pub(super) height: usize,
    /// Steps (default 8; 4 on FLUX.2 klein and FLUX.1 schnell; 12 on Ming-Image and Ideogram 4.6; 16 on FLUX.3; 20 on FLUX.1 and FLUX.2 dev; 26 on Chroma; 40 on SD 3.5; 20 on SD 1.x and SDXL; the distilled grid's own on MiniMax-H3-Image)
    #[arg(long)]
    pub(super) steps: Option<usize>,
    /// Sampling shift (default the family's: 1.15 on Krea 2, 3 on Anima, 5 on MOSS Image, 0.69 on Qwen Image 2.1, 3.16 on
    /// Ming-Image, 3 on Z-Image, 1.15 on FLUX.1 and Chroma, 2.02 on FLUX.2, 1.93586 on FLUX.3, 3 on SD 3.5).
    /// Refused where the model fixes its own, as on MiniMax H3
    #[arg(long)]
    pub(super) shift: Option<f64>,
    /// File with one prompt per line (models are loaded once for all of them)
    #[arg(long)]
    pub(super) prompt_file: Option<PathBuf>,
    /// Images per prompt (seed, seed+1, ...)
    #[arg(short = 'n', long, default_value_t = 1)]
    pub(super) count: usize,
    /// Images of a prompt sampled together, through the model at once. Each keeps its seed's noise; the sampler's own
    /// noise is one tensor for the batch, as in ComfyUI
    #[arg(long, default_value_t = 1)]
    pub(super) batch: usize,
    /// Output path; with several images, "_<i>" is inserted before the extension
    #[arg(short, long, help = "Output path [default: output.mp4 for H3 video, output.png for images]")]
    pub(super) out: Option<PathBuf>,
    /// Folder holding Stable-diffusion/, clip/ and VAE/ (default: $MODELS_ROOT, else ./models)
    #[arg(long)]
    pub(super) models: Option<PathBuf>,
    /// Checkpoint path. Detect its family from the header unless a model or tool flag is given
    #[arg(long)]
    pub(super) dit: Option<PathBuf>,
    /// Text encoder, instead of the default file in the models folder
    #[arg(long)]
    pub(super) te: Option<PathBuf>,
    /// FLUX.1's and SD 3's CLIP-L, instead of the default file in the models folder (--te is their T5-XXL; a checkpoint that
    /// holds both can be given to each)
    #[arg(long)]
    pub(super) te2: Option<PathBuf>,
    /// SD 3's CLIP-G, instead of the default file in the models folder
    #[arg(long)]
    pub(super) te3: Option<PathBuf>,
    /// VAE, instead of the default file in the models folder
    #[arg(long)]
    pub(super) vae: Option<PathBuf>,
    /// VRAM (MB) to leave untouched for the desktop / other apps (default 256, as ComfyUI's --reserve-vram; 512 with
    /// --legacy-offload)
    #[arg(long)]
    pub(super) reserve_vram: Option<usize>,
    /// Limit CUDA page-locked host RAM across all models and transfers. 0 disables pinning.
    /// Omit for the usual automatic policy. This does not cap total system RAM.
    #[arg(long, value_name = "MiB")]
    pub(super) max_pinned_ram: Option<usize>,
    /// Force the number of DiT blocks kept resident in VRAM (needs --legacy-offload)
    #[arg(long)]
    pub(super) resident_blocks: Option<usize>,
    /// Cast buffers for streamed blocks (the streaming ring's slots with --legacy-offload)
    #[arg(long, default_value_t = 2)]
    pub(super) slots: usize,
    /// Plan block residency from activation estimates, our older offloading, instead of the default ComfyUI
    /// DynamicVRAM policy (weights fault into VRAM as they run while there is room, activations push them back out)
    #[arg(long)]
    pub(super) legacy_offload: bool,
    /// The default now; kept so existing command lines still work
    #[arg(long, hide = true, conflicts_with = "legacy_offload")]
    pub(super) comfy_memory_mode: bool,
    /// Loader threads
    #[arg(long, default_value_t = 6)]
    pub(super) threads: usize,
    /// FlashAttention tile variant (0: 128x64, 1: 128x32)
    #[arg(long, default_value_t = 0)]
    pub(super) attn_variant: i32,
    /// Attention for the DiT blocks: "int8" (SageAttention-style INT8 attention from comfy-kitchen,
    /// fastest) or "flash" (bf16 FlashAttention-2, matches ComfyUI's default numerics most closely). Anima also takes
    /// "fp4", a test of NVFP4 attention on RTX 50-series FP4 tensor cores.
    /// Default int8 for every model but WeGen2, which takes flash; on Ming-Image, for the blocks its checkpoint marks for
    /// it
    #[arg(long)]
    pub(super) attention: Option<String>,
    /// Int8 attention on every block of a checkpoint that marks which blocks take it (Ming-Image): the blocks it leaves
    /// out use flash otherwise
    #[arg(long, conflicts_with = "attention")]
    pub(super) override_attention: bool,
    /// Use the noise stored in a ComfyUI reference dump (tools/ref_dump.py) instead of the seed
    #[arg(long)]
    pub(super) ref_noise: Option<PathBuf>,
    /// Write intermediate tensors (safetensors) for parity checks
    #[arg(long)]
    pub(super) dump: Option<PathBuf>,
    /// Run Krea 2 even when --dit detection would select another family
    #[arg(long, group = "mode")]
    pub(super) krea2: bool,
    /// Run Anima instead of Krea 2 (--dit and --te then default to the Anima files, --shift to 3)
    #[arg(long, group = "mode")]
    pub(super) anima: bool,
    /// Anima: record each block's mean image token and mean token norm, per step, averaged over every image of the
    /// run, to this safetensors file (activation steering, see docs/STEERING.md)
    #[arg(long)]
    pub(super) steer_record: Option<PathBuf>,
    /// Anima: steer the image tokens with this vector (tools/steer_build.py) or map (tools/steer_fit.py) file.
    /// Repeatable as FILE[:ALPHA[:STEPS[:BLOCKS]]], each part defaulting to --steer-alpha, --steer-steps, --steer-blocks
    #[arg(long)]
    pub(super) steer: Vec<String>,
    /// Steering strength, in multiples of the vector file's `norm` (tools/steer_build.py: the recorded difference)
    #[arg(long, default_value_t = 1.0, allow_hyphen_values = true)]
    pub(super) steer_alpha: f32,
    /// Blocks steered, "a-b" with b exclusive (default every block)
    #[arg(long)]
    pub(super) steer_blocks: Option<String>,
    /// Steps steered, "a-b" with b exclusive, counted from 0
    #[arg(long, default_value = "0-3")]
    pub(super) steer_steps: String,
    /// Don't rescale steered tokens back to their norm
    #[arg(long)]
    pub(super) steer_no_preserve: bool,
    /// Anima: start from this picture (PNG, resized to --width x --height) instead of empty noise: img2img
    #[arg(long)]
    pub(super) init_image: Option<PathBuf>,
    /// With --init-image: how much of the schedule runs, as ComfyUI's KSampler denoise
    #[arg(long, default_value_t = 1.0)]
    pub(super) denoise: f64,
    /// A training-free style reference picture (PNG), see docs/STEERING.md. Anima: read through shared self-attention
    /// and/or --style-adain. Krea 2: residual AdaIN only, at --style-adain (the node's 0.6; --style-steps 2-8 is its restyle)
    #[arg(long)]
    pub(super) style_image: Option<PathBuf>,
    /// Weight on the reference's attention logits (1 = as the image's own tokens)
    #[arg(long, default_value_t = 1.0)]
    pub(super) style_strength: f32,
    /// The reference pass's prompt (default: the node's for the model family)
    #[arg(long)]
    pub(super) style_caption: Option<String>,
    /// Steps that read the reference, "a-b" with b exclusive
    #[arg(long, default_value = "0-8")]
    pub(super) style_steps: String,
    /// Blocks that read the reference, "a-b" with b exclusive (default every block)
    #[arg(long)]
    pub(super) style_blocks: Option<String>,
    /// The reference's RoPE frame: 0 overlays it on the target's positions, higher sets it apart in time
    #[arg(long, default_value_t = 0.0)]
    pub(super) style_frame: f32,
    /// Don't read the reference's keys and values in self-attention (with --style-adain: statistics only)
    #[arg(long)]
    pub(super) style_no_attention: bool,
    /// Residual AdaIN towards the reference's per-channel statistics, 0 to 1 (0 = off)
    #[arg(long, default_value_t = 0.0)]
    pub(super) style_adain: f32,
    /// Blocks AdaIN runs after, "a-b" with b exclusive (default every block)
    #[arg(long)]
    pub(super) style_adain_blocks: Option<String>,
    /// Shuffle the reference in square tiles of this many pixels (a multiple of 16; 0 = off): texture stays, objects don't
    #[arg(long, default_value_t = 0)]
    pub(super) style_shuffle: usize,
    /// The reference is shrunk (never enlarged) to this many megapixels before encoding
    #[arg(long, default_value_t = 1.0)]
    pub(super) style_megapixels: f64,
    /// Anima: concept steering in cross-attention, towards this prompt and away from --concept-null
    #[arg(long)]
    pub(super) concept: Option<String>,
    #[arg(long, default_value = "")]
    pub(super) concept_null: String,
    /// Concept steering's strength
    #[arg(long, default_value_t = 1.0, allow_hyphen_values = true)]
    pub(super) concept_alpha: f32,
    /// Concept steering's steps, "a-b" with b exclusive
    #[arg(long, default_value = "0-8")]
    pub(super) concept_steps: String,
    /// Concept steering's blocks, "a-b" with b exclusive (default every block)
    #[arg(long)]
    pub(super) concept_blocks: Option<String>,
    /// Anima: keep every --steer-token-stride-th image token of --steer-token-blocks at --steer-token-steps whole, to
    /// this safetensors file (for tools/steer_fit.py)
    #[arg(long)]
    pub(super) steer_tokens: Option<PathBuf>,
    /// Blocks whose tokens are kept, comma separated
    #[arg(long, default_value = "8,13,18")]
    pub(super) steer_token_blocks: String,
    /// Steps whose tokens are kept, "a-b" with b exclusive
    #[arg(long, default_value = "0-4")]
    pub(super) steer_token_steps: String,
    #[arg(long, default_value_t = 33)]
    pub(super) steer_token_stride: usize,
    /// Run MOSS Image instead of Krea 2 (--dit, --te and --vae then default to the MOSS files, --shift to 5)
    #[arg(long, group = "mode")]
    pub(super) moss: bool,
    /// Run Ming-Image 0.2 Design instead of Krea 2 (--dit, --te and --vae then default to its files, --steps to 12 and
    /// --shift to 3.16). Saves RGBA
    #[arg(long, group = "mode")]
    pub(super) ming: bool,
    /// Run Ideogram 4.6 instead of Krea 2 (--dit, --te and --vae then default to its files, --steps to 12 and --scheduler
    /// to ideogram46). --image: pictures to edit, the first the one being edited
    #[arg(long, group = "mode")]
    pub(super) ideogram: bool,
    /// Run Z-Image Turbo instead of Krea 2 (--dit, --te and --vae then default to its files, --shift to 3)
    #[arg(long, group = "mode")]
    pub(super) zimage: bool,
    /// Run FLUX.1 dev, Kontext or schnell instead of Krea 2 (--dit, --te, --te2 and --vae then default to Kontext's files,
    /// --steps to 20). --image: pictures to edit
    #[arg(long, group = "mode")]
    pub(super) flux: bool,
    /// Run Stable Diffusion 3.5 Medium or 3 Medium instead of Krea 2 (--dit, --te, --te2, --te3 and --vae then default to 3.5
    /// Medium's files, or to the checkpoint where it holds them, --steps to 40, --cfg to 4.5 and --shift to 3)
    #[arg(long, group = "mode")]
    pub(super) sd3: bool,
    /// Which of SD 3's text encoders to use, separated by commas: clip_l, clip_g and t5. The default is all three, or the ones
    /// its checkpoint holds
    #[arg(long, value_delimiter = ',', value_parser = ["clip_l", "clip_g", "t5"])]
    pub(super) sd3_te: Vec<String>,
    /// Run Chroma instead of Krea 2 (--dit, --te and --vae then default to its files, --steps to 26, --cfg to 4 and --scheduler
    /// to beta)
    #[arg(long, group = "mode")]
    pub(super) chroma: bool,
    /// Run FLUX.2 klein instead of Krea 2 (--dit, --te and --vae then default to its files, --steps to 4 and --scheduler to
    /// flux2), or FLUX.2 dev where --dit is its file (--te then defaults to its Mistral file and --steps to 20). --image:
    /// pictures to edit or refer to
    #[arg(long, group = "mode")]
    pub(super) flux2: bool,
    /// Run Qwen-Image or Qwen-Image-Edit instead of Krea 2 (--dit, --te and --vae then default to Edit 2511's files, --steps
    /// to 40 and --cfg to 4). --image: pictures to edit, prepared as ComfyUI's TextEncodeQwenImageEditPlus does
    #[arg(long, group = "mode")]
    pub(super) qwen_image: bool,
    /// Run FLUX.3 Image instead of Krea 2 (--dit, --te and --vae then default to its files, --steps to 16 and --sampler to
    /// er_sde). --image: pictures to edit or refer to
    #[arg(long, group = "mode")]
    pub(super) flux3: bool,
    /// FLUX.1 dev, Kontext and FLUX.2 dev: the guidance the model was distilled with (default 3.5). Chroma takes one too
    /// (default 0)
    #[arg(long)]
    pub(super) guidance: Option<f32>,
    /// The steps of the model that --dit turned out to be, where a flag runs several (schnell, FLUX.2 dev).
    #[arg(skip)]
    pub(super) model_steps: std::cell::Cell<Option<usize>>,
    /// Run an SD 1.x checkpoint (--dit defaults to SD 1.5; its text encoder and VAE come from the same file unless
    /// --vae is given). --steps defaults to 20 and --cfg to 7
    #[arg(long, group = "mode")]
    pub(super) sd: bool,
    /// Run an SDXL checkpoint, as --sd does (--dit defaults to SDXL base 1.0)
    #[arg(long, group = "mode")]
    pub(super) sdxl: bool,
    /// SD 1.x and SDXL: CLIPSetLastLayer's stop_at_clip_layer, -1 for the last layer, -2 for "clip skip 2"
    #[arg(long, allow_hyphen_values = true)]
    pub(super) clip_layer: Option<i32>,
    /// Run a bf16 Anima or MOSS Image checkpoint in bf16. By default its blocks are quantized to int8 ConvRot as it loads, for
    /// speed (in RAM; the file is only read)
    #[arg(long)]
    pub(super) no_quant: bool,
    /// Anima only, a test: quantize a bf16 checkpoint's projections over the image's tokens to NVFP4 as it loads (w4a4 on
    /// RTX 50-series FP4 tensor cores, with ConvRot's rotation), the rest to int8 ConvRot. LoRAs and SnapRef are refused
    #[arg(long)]
    pub(super) fp4_weights: bool,
    /// Faster paths whose images aren't byte-identical to the default: Anima's int8 cross-attention skips the prompt's
    /// zero padding (exact in the math), MOSS Image's int8 blocks use a fast SiTU activation, WeGen2's attention and
    /// shared experts are quantized to int8, and the vision tower that reads prompt pictures (Krea 2, Qwen Image 2.1,
    /// MiniMax H3) runs its attention in bf16 flash attention instead of f32
    #[arg(long)]
    pub(super) lossy: bool,
    /// Use scaled fp16 for large bf16 products, and int8 for pi-H3's NVFP4 linears.
    /// On by default on Turing (sm_75). Rounding can change generated images.
    #[arg(long, visible_alias = "fp16-shortcut", conflicts_with = "no_fp16_shortcuts")]
    pub(super) fp16_shortcuts: bool,
    /// Disable fp16 shortcuts, including on Turing.
    #[arg(long)]
    pub(super) no_fp16_shortcuts: bool,
    /// MiniMax H3's NVFP4 video checkpoint on a GPU without native FP4: always share buffers and run the MLP in two parts, to
    /// use less VRAM. By default only above 16384 tokens. Refused with sparse or flash attention and on other H3 files
    #[arg(long, conflicts_with = "no_h3_compact")]
    pub(super) h3_compact: bool,
    /// Never share MiniMax H3's buffers, even for a long clip, which then needs more VRAM.
    #[arg(long)]
    pub(super) no_h3_compact: bool,
    /// MiniMax H3: drop a reference video's tokens that change by less than this many standard deviations of its latent
    /// from their last kept copy, so still parts are read once (the first latent frame stays whole). Not byte-identical
    /// to the default; 0, the default, keeps every token
    #[arg(long, value_name = "TAU")]
    pub(super) prune_refs: Option<f32>,
    /// MiniMax H3: RIFLEx, for clips longer than the model's own. RoPE time frequency K (8 is the one H3's 345 frames
    /// span) is slowed so that one period covers the clip; below about 339 frames nothing changes
    #[arg(long, value_name = "K", num_args = 0..=1, default_missing_value = "8")]
    pub(super) riflex: Option<usize>,
    /// MiniMax H3: compute the keyframes' and references' keys and values every N evaluations of each prompt side and
    /// reuse them in between, leaving those rows out of the blocks; the cache sits in page-locked RAM. Not
    /// byte-identical to the default; 0 or 1, the default, computes them every time. Not with sparse attention
    #[arg(long, value_name = "N")]
    pub(super) ref_kv_refresh: Option<usize>,
    /// Run MiniMax H3 (text to video with audio); --dit and --te then default to its files
    #[arg(long, group = "mode")]
    pub(super) h3: bool,
    /// Run MiniMax-H3-Image (text to image); --dit, --te and --vae then default to its files, --steps to its 6
    #[arg(long, group = "mode")]
    pub(super) h3_image: bool,
    /// Run Nemotron-Labs-Image (autoregressive text to image); --dit then defaults to its converted file. Takes --prompt,
    /// --prompt-file, --seed, --width, --height (multiples of 16), --count, --batch (up to 8) and --temperature
    #[arg(long, group = "mode")]
    pub(super) nemotron: bool,
    /// Run Beers-CPT (text to image in pixels; with --image, an edit of the pictures); --dit then defaults to its folder.
    /// Takes --prompt, --prompt-file, --negative, --seed, --width, --height (multiples of 32), --steps (75), --cfg (4, or 6
    /// for an edit), --shift (3, or 6 for an edit), --image-cfg, --kappa, --count, --batch and --image
    #[arg(long, group = "mode")]
    pub(super) beers: bool,
    /// Run WeGen2 (text to image in pixels; with --image, an edit or a composition of the pictures, in order); --dit then
    /// defaults to its converted file. Takes --prompt, --prompt-file, --seed, --width, --height (multiples of 32), --steps
    /// (50 schedule points), --cfg (text guidance, 4), --image-cfg (an edit's image guidance, 1), --count and --image
    #[arg(long, group = "mode")]
    pub(super) wegen2: bool,
    /// Run MAGI-2 cut down to a few of its experts (text to video with sound). Switched off unless the environment has
    /// MAGI2_UNLOCK=1. --dit, --te and --vae then default to its files. Takes --prompt, --prompt-file, --seed, --width,
    /// --height (multiples of 16), --frames, --fps, --steps (16, or 8 with a LoRA), --lora and --count
    #[arg(long, group = "mode")]
    pub(super) magi2: bool,
    /// Run LTX 2.5 distilled (text to video with sound; with --first-frame, from a picture); --dit, --te and --vae then
    /// default to its files. Takes --prompt, --prompt-file, --seed, --width, --height (multiples of 32), --frames, --fps,
    /// --steps (8, on the sigmas it was distilled on), --sampler (euler_ancestral), --scheduler, --cfg (1), --negative
    /// and --count
    #[arg(long, group = "mode")]
    pub(super) ltx: bool,
    /// Run DreamLite2 (text to image; with --image, an edit or a composition of the pictures, in order); --dit then
    /// defaults to its Mobile file, --te and --vae to its text encoder and autoencoder. Takes --prompt, --prompt-file,
    /// --negative, --seed, --width, --height (multiples of 32), --steps, --cfg, --image-cfg, --count, --batch and --image.
    /// Mobile defaults to 4 steps without guidance, Base to 20 with --cfg 7.5, or 4 for an edit
    #[arg(long, group = "mode")]
    pub(super) dreamlite2: bool,
    /// DreamLite2: compare the text encoder, the first step, the latent and the image with a dump of
    /// tools/dreamlite2_ref.py, whose prompt and settings it takes (--image gives an edit's pictures)
    #[arg(long)]
    pub(super) dreamlite2_ref: Option<PathBuf>,
    /// Beers: an edit's guidance by its pictures (default 1.25; 1 skips the unconditional branch). WeGen2: its image
    /// guidance (default 1, off). DreamLite2 Base: an edit's guidance by its pictures (default 1.5)
    #[arg(long)]
    pub(super) image_cfg: Option<f32>,
    /// Beers: the two-end-dense schedule's kappa (default 0.35)
    #[arg(long)]
    pub(super) kappa: Option<f64>,
    /// Beers: compare every stage of the first step, and the image, with a dump of tools/beers_ref.py, whose settings and
    /// noise it takes (--image gives an edit's picture)
    #[arg(long)]
    pub(super) beers_ref: Option<PathBuf>,
    /// Softmax temperature of Nemotron-Labs-Image's image tokens (default 0.9, the model card's) or of --generate-text's
    /// (default 0.7); 0 takes the likeliest token
    #[arg(long)]
    pub(super) temperature: Option<f32>,
    /// Write text instead of an image: --prompt (or each line of --prompt-file) rewritten as a detailed prompt, or answered
    /// under --system. --te picks the model, a Qwen3-VL 4B (the default) or 8B text encoder, or a Qwen3.5
    /// 9B one. --seed and --count apply
    #[arg(long, group = "mode")]
    pub(super) generate_text: bool,
    /// Expand --prompt (or each line of --prompt-file) with TIPO v2.1: --te is its model.safetensors, with tokenizer.json
    /// beside it. --width and --height give the aspect ratio; --seed, --count, --max-tokens [512] and the sampling flags
    /// apply, with KGen's defaults (temperature 0.5, top-k 80, top-p 0.95, min-p 0.05, repetition penalty 1.17). With
    /// --dump, writes the prompt's ids and the scores after each instead
    #[arg(long, group = "mode")]
    pub(super) tipo: bool,
    /// --tipo: write a caption after the tags
    #[arg(long)]
    pub(super) tipo_caption: bool,
    /// --tipo: very_short, short, long or very_long
    #[arg(long, default_value = "long")]
    pub(super) tipo_length: String,
    /// --generate-text: the system turn, in place of the one that asks for a detailed image prompt; empty for none
    #[arg(long)]
    pub(super) system: Option<String>,
    /// --generate-text: the most tokens written, thinking included [default: 512, or 6144 with --thinking]
    #[arg(long)]
    pub(super) max_tokens: Option<usize>,
    /// --generate-text on Qwen3-VL: tokens drafted after each one, 0 to 3; 0 writes one token a pass
    #[arg(long, default_value_t = families::TEXT_DRAFTS)]
    pub(super) drafts: usize,
    /// --generate-text with Qwen3.5: think before replying. The thinking isn't printed
    #[arg(long)]
    pub(super) thinking: bool,
    /// --generate-text: draw from this many of the likeliest tokens, 0 for all [default: 64]
    #[arg(long)]
    pub(super) top_k: Option<usize>,
    /// --generate-text: draw from the likeliest tokens that reach this probability together [default: 0.95]
    #[arg(long)]
    pub(super) top_p: Option<f32>,
    /// --generate-text: draw from tokens at least this many times as likely as the likeliest [default: 0.05]
    #[arg(long)]
    pub(super) min_p: Option<f32>,
    /// --generate-text: divides the scores of tokens already written, 1 for none [default: 1.05]
    #[arg(long)]
    pub(super) repetition_penalty: Option<f32>,
    /// --generate-text: taken off the scores of tokens already written [default: 0]
    #[arg(long)]
    pub(super) presence_penalty: Option<f32>,
    /// MiniMax H3: block-sparse attention, "sol" (Sol-Attn's adaptive threshold) or "sla" (top-k), as ComfyUI's
    /// BlockSparseAttention node, "sol3" (Sol³, as MagoNodes' Sol³ Sparse Attention node) or "spark" (Spark-H3, as its
    /// MiniMax H3 Spark Attention node on the fidelity preset)
    #[arg(long, value_parser = ["sol", "sla", "sol3", "spark"])]
    pub(super) sparse: Option<String>,
    /// Sol-Attn's threshold: higher is sparser [default: 1.3]
    #[arg(long)]
    pub(super) sparse_tau: Option<f32>,
    /// Top-k and Spark: percent of key blocks each query block keeps [default: 10, or 20 with spark]
    #[arg(long)]
    pub(super) sparse_keep: Option<f64>,
    /// Sol-Attn and top-k start this far into the schedule [default: 0.2]
    #[arg(long)]
    pub(super) sparse_start: Option<f64>,
    /// Sequences shorter than this stay dense [default: 12288, or 4096 with sol3]
    #[arg(long)]
    pub(super) sparse_min_tokens: Option<usize>,
    /// Sol-Attn and top-k: extra top-scoring tokens each query block attends, 0 to 256 in steps of 64 [default: 256]
    #[arg(long)]
    pub(super) sparse_extra_tokens: Option<usize>,
    /// Sol³: the first steps of the schedule that stay dense [default: 1]
    #[arg(long)]
    pub(super) sol3_dense_steps: Option<usize>,
    /// Sol³: the leading blocks that stay dense on every step [default: 1]
    #[arg(long)]
    pub(super) sol3_dense_blocks: Option<usize>,
    /// Spark: percent of the schedule's steps, rounded up, that stay dense first [default: 20]
    #[arg(long)]
    pub(super) spark_warmup: Option<f64>,
    /// Spark: keep the video's own row order instead of reordering each head's rows by its landmark tree
    #[arg(long)]
    pub(super) spark_no_reblock: bool,
    /// Spark: summarise the blocks a query doesn't route by their plain means instead of around the mean video query
    #[arg(long)]
    pub(super) spark_no_reweight: bool,
    /// MiniMax H3: sample in context windows of LENGTH,OVERLAP frames (pyramid blend, FreeNoise),
    /// as SwarmUI's Video Context Window, e.g. 124,39
    #[arg(long, value_parser = video::parse_windows, value_name = "LENGTH,OVERLAP")]
    pub(super) context_windows: Option<diffusion::h3window::ContextWindows>,
    /// MiniMax H3: frames at 24 fps, snapped up to the model's 17k + 5 grid. MAGI-2: at --fps, snapped up to 4k + 1, or
    /// 4k + 2 at 25 fps. LTX 2.5: at --fps, snapped up to 8n + 1, 97 by default [default: 5]
    #[arg(long)]
    pub(super) frames: Option<usize>,
    /// MAGI-2: frames a second, 12.5 or 25 [default: 12.5]. LTX 2.5: any [default: 24]
    #[arg(long)]
    pub(super) fps: Option<f64>,
    /// Negative prompt (used when --cfg isn't 1, and by the cfg_pp samplers)
    #[arg(long, default_value = "")]
    pub(super) negative: String,
    /// CFG scale (default 1; 7 on SD 1.x and SDXL)
    #[arg(long)]
    pub(super) cfg: Option<f64>,
    /// Any ComfyUI sampler, default er_sde for Anima, euler otherwise
    #[arg(long)]
    pub(super) sampler: Option<String>,
    /// Any ComfyUI scheduler (default simple; ideogram46 on Ideogram 4.6)
    #[arg(long)]
    pub(super) scheduler: Option<String>,
    /// LoRA file, `path`, `path:strength` or `path:strength:clip_strength`, in order (repeatable)
    #[arg(long)]
    pub(super) lora: Vec<adapters::Adapter>,
    /// Krea 2: PNG for the text encoder, at its own size; SwarmUI scales these to about 384x384. Anima with
    /// --snapref: a picture of the character. MiniMax-H3-Image: a picture to edit or refer to, <Picture n> in the
    /// prompt. MiniMax H3: a reference picture, <Picture n>, scaled to the clip's area (repeatable)
    #[arg(long)]
    pub(super) image: Vec<PathBuf>,
    /// Anima: a SnapRef weight file, the reference adapter that takes --image as pictures of the character. MOSS Image:
    /// a SnapRef Moss weight file, which takes one to four --image pictures: of a character, and with v4 of a
    /// character, an art style or both
    #[arg(long)]
    pub(super) snapref: Option<PathBuf>,
    /// SnapRef Moss: each --image's weight, in order, such as "1,0.25" (1 for pictures past its end): against the other
    /// pictures, and the largest one scales the read, as node 4.1 does
    #[arg(long)]
    pub(super) snapref_weights: Option<String>,
    /// SnapRef Moss: which part of a picture is read: "auto" (its transparency when it has some, else isnetis),
    /// "remove" (the same, but refused when no mask can be made) or "keep" (the whole picture)
    #[arg(long, default_value = "auto")]
    pub(super) snapref_background: String,
    /// MOSS Image: read artist engrams from this standalone MOSS-TARD safetensors file
    #[arg(long, group = "moss_only")]
    pub(super) moss_tard_table: Option<PathBuf>,
    /// MOSS-TARD: strength of artist engrams, from 0 (off) to 2.5
    #[arg(long, group = "moss_only")]
    pub(super) moss_tard_strength: Option<f32>,
    /// MOSS-TARD: blend multiple artists into four tokens
    #[arg(long, group = "moss_only")]
    pub(super) moss_tard_blend: bool,
    /// MOSS Image: skip-layer guidance, ComfyUI's SkipLayerGuidanceDiTSimple: blocks the negative prompt's evaluations
    /// leave out, such as "22", the setting SnapRef Moss was evaluated with
    #[arg(long)]
    pub(super) skip_layers: Option<String>,
    /// The steps skip-layer guidance acts on, as the node's start_percent and end_percent
    #[arg(long, num_args = 2, value_names = ["START", "END"], default_values_t = [0.0, 1.0])]
    pub(super) skip_layers_percent: Vec<f64>,
    /// SnapRef: "cs" (character and style), "char" (character only), "style" (art style only; needs an adapter with a
    /// style branch, such as v2s) or "mix" (each picture in its own mode, --snapref-roles; style pictures need such an
    /// adapter too)
    #[arg(long, default_value = "cs")]
    pub(super) snapref_mode: String,
    /// SnapRef Mix: each --image's mode, in order, such as "char,style" (cs, char or style). Without it, or for pictures
    /// past its end, the first picture is the character and the others the style, as the node's mix_roles
    #[arg(long)]
    pub(super) snapref_roles: Option<String>,
    /// SnapRef: every character picture is a different character, two at most, read with the adapter's 2-character
    /// branches (v3 on). In cs, char and mix; style pictures are read as before
    #[arg(long)]
    pub(super) snapref_two_characters: bool,
    /// SnapRef: how much the pictures count, 1 as trained. In Mix, the pictures other than style ones
    #[arg(long, default_value_t = 1.0)]
    pub(super) snapref_strength: f32,
    /// SnapRef Mix: how much the style pictures count, 1 as trained. SnapRef Moss v4 in cs and mix: how much the style
    /// read counts, on top of --snapref-strength
    #[arg(long, default_value_t = 1.0)]
    pub(super) snapref_style_strength: f32,
    /// SnapRef Moss v4 in cs and mix: how much the character read counts, on top of --snapref-strength (0 to 2)
    #[arg(long, default_value_t = 1.0, group = "moss_only")]
    pub(super) snapref_character_strength: f32,
    /// SnapRef: below 1 the negative prompt reads the pictures too, weaker, so the prompt is followed more freely
    #[arg(long, default_value_t = 1.0)]
    pub(super) snapref_fidelity: f32,
    /// SnapRef: the pictures are shrunk (never enlarged) to this many megapixels
    #[arg(long, default_value_t = 1.0)]
    pub(super) snapref_megapixels: f64,
    /// Refrain (an Anima file whose name --dit gives): how often its repeating blocks run, 1 to 3 (default 2). More is
    /// slower. It takes --image as pictures of characters or art styles, up to eight
    #[arg(long, group = "anima_only")]
    pub(super) refrain_passes: Option<usize>,
    /// Refrain: what the pictures give: "cs" (character and style), "char" (character only), "style" (art style only) or
    /// "mix" (each picture its own, --refrain-roles)
    #[arg(long, group = "anima_only", default_value = "cs")]
    pub(super) refrain_mode: String,
    /// Refrain Mix: each --image's cs, char or style, in order, such as "char,style". Without it, or for pictures past
    /// its end, the first is the character and the others the style
    #[arg(long, group = "anima_only")]
    pub(super) refrain_roles: Option<String>,
    /// Refrain: how much each --image counts, in order, such as "1,0.6": above 0, up to 2 (default 1)
    #[arg(long, group = "anima_only")]
    pub(super) refrain_strengths: Option<String>,
    /// Refrain: below 1 the negative prompt reads the pictures too, weaker, so the prompt is followed more freely
    #[arg(long, group = "anima_only", default_value_t = 1.0)]
    pub(super) refrain_fidelity: f32,
    /// Refrain: the two character pictures are two different people
    #[arg(long, group = "anima_only")]
    pub(super) refrain_two_characters: bool,
    /// Refrain, two characters: which side the first picture's is on, "left" or "right", or "free"
    #[arg(long, group = "anima_only")]
    pub(super) refrain_layout: Option<String>,
    /// Refrain, --refrain-layout: where the sides meet, from the left edge: 0.25 to 0.75
    #[arg(long, group = "anima_only", default_value_t = 0.5)]
    pub(super) refrain_divider: f64,
    /// Refrain, --refrain-layout: keep the sides apart in every block, not only the middle ones
    #[arg(long, group = "anima_only")]
    pub(super) refrain_all_blocks: bool,
    /// Krea 2: PNG for a reference latent, for edit LoRAs (repeatable)
    #[arg(long)]
    pub(super) ref_image: Vec<PathBuf>,
    /// Ideogram 4.6 and FLUX.3: PNG for the text encoder's vision tower, in front of the prompt, as SwarmUI's prompt images reach
    /// ComfyUI (repeatable; --image gives the pictures to edit)
    #[arg(long)]
    pub(super) prompt_image: Vec<PathBuf>,
    /// MiniMax H3: PNG anchored as the clip's first frame, stretched to its size. LTX 2.5: the same, cropped to its shape
    #[arg(long)]
    pub(super) first_frame: Option<PathBuf>,
    /// MiniMax H3: PNG anchored as the clip's last frame, stretched to its size
    #[arg(long)]
    pub(super) last_frame: Option<PathBuf>,
    /// MiniMax H3: a reference video (anything ffmpeg reads, taken at 24 fps), `<Video k>` in the prompt (repeatable)
    #[arg(long)]
    pub(super) ref_video: Vec<PathBuf>,
    /// MiniMax H3: pass each --ref-video's soundtrack with it, `<Audio j>` in the prompt
    #[arg(long, requires = "ref_video")]
    pub(super) ref_video_sound: bool,
    /// MiniMax H3: reference audio (anything ffmpeg reads), `<Audio j>` in the prompt, numbered after any soundtracks
    /// (repeatable)
    #[arg(long)]
    pub(super) ref_audio: Vec<PathBuf>,
    /// Krea 2: how reference latents are used, "index" or "index_timestep_zero"
    #[arg(long, default_value = "index")]
    pub(super) ref_method: String,
    /// Pixal3D: an RGBA PNG whose alpha masks the object, turned into a vertex-coloured mesh written to --output (GLB)
    #[arg(long, group = "mode")]
    pub(super) pixal3d: Option<PathBuf>,
    /// Pixal3D: horizontal field of view of the photo, in degrees
    #[arg(long, default_value_t = 49.13)]
    pub(super) fov: f64,
    /// Pixal3D: voxel resolution of the refined shape, 1024 to 2048 in steps of 128
    #[arg(long, default_value_t = 1536)]
    pub(super) resolution: usize,
    /// Pixal3D: skip the texture stage (grey mesh)
    #[arg(long)]
    pub(super) no_texture: bool,
    /// Pixal3D: simplify the mesh to at most this many triangles, 0 to keep the full one
    #[arg(long, default_value_t = 700_000)]
    pub(super) max_faces: usize,
    /// Pixal3D: the DINOv3 + NAF file (--vae is the shape VAE)
    #[arg(long)]
    pub(super) clip_vision: Option<PathBuf>,
    /// Pixal3D: the texture VAE
    #[arg(long)]
    pub(super) texture_vae: Option<PathBuf>,
    /// Pixal3D: compare every stage with a dump of tools/pixal3d_ref.py instead of generating
    #[arg(long)]
    pub(super) pixal3d_check: Option<PathBuf>,
    /// Pixal3D: seeds of the structure, shape, refine and texture samplers, comma separated (default: --seed for
    /// the first three, --seed + 1 for the texture)
    #[arg(long)]
    pub(super) pixal3d_seeds: Option<String>,
    /// TripoSplat / Idol: an RGBA PNG whose alpha masks the object, turned into a gaussian splat written to --output
    /// (PLY). --dit, --clip-vision and --vae pick the flow model, DINOv3 ViT-H and Flux 2 VAE
    #[arg(long, group = "mode")]
    pub(super) triposplat: Option<PathBuf>,
    /// TripoSplat: the octree gaussian decoder
    #[arg(long)]
    pub(super) splat_decoder: Option<PathBuf>,
    /// TripoSplat: sampler steps
    #[arg(long, default_value_t = 20)]
    pub(super) splat_steps: usize,
    /// TripoSplat: CFG
    #[arg(long, default_value_t = 3.0)]
    pub(super) splat_cfg: f64,
    /// TripoSplat: gaussians to decode, a multiple of 32 from 32768 to 1048576
    #[arg(long, default_value_t = 262_144)]
    pub(super) gaussians: usize,
    /// TripoSplat: seed of the octree's point sampler (default: --seed)
    #[arg(long)]
    pub(super) decode_seed: Option<u64>,
    /// TripoSplat: compare every stage with a dump of tools/triposplat_ref.py instead of generating
    #[arg(long)]
    pub(super) triposplat_check: Option<PathBuf>,
    /// Background removal: write the PNG with its background made transparent to --output (needs the BiRefNet file)
    #[arg(long, group = "mode")]
    pub(super) remove_background: Option<PathBuf>,
    /// BiRefNet checkpoint for --remove-background, and for --pixal3d on an image without transparency
    #[arg(long)]
    pub(super) birefnet: Option<PathBuf>,
    /// BiRefNet: compare every stage with a dump of tools/birefnet_ref.py instead of running
    #[arg(long, group = "mode")]
    pub(super) birefnet_check: Option<PathBuf>,
    /// isnetis, SnapRef Moss's background matte: compare with a dump of tools/isnetis_ref.py instead of running
    #[arg(long, group = "mode")]
    pub(super) isnetis_check: Option<PathBuf>,
    /// RTX Video Super Resolution: write the image upscaled by --vsr-scale to --output (needs --vsr)
    #[arg(long, group = "mode")]
    pub(super) super_res: Option<PathBuf>,
    /// NVIDIA's nvngx_vsr.dll, with the VFX runtime beside it (see docs/USAGE.md)
    #[arg(long)]
    pub(super) vsr: Option<PathBuf>,
    /// RTX Video Super Resolution: scale factor, 1 to 4, rounded to a multiple of 8 pixels as ComfyUI's node does
    #[arg(long, default_value_t = 2.0)]
    pub(super) vsr_scale: f64,
    /// RTX Video Super Resolution: low | medium | high | ultra, or any nvvfx QualityLevel (deblur-high, denoise-low,
    /// highbitrate-ultra, ...). Denoise and deblur keep the size and ignore --vsr-scale
    #[arg(long, default_value = "ultra")]
    pub(super) vsr_mode: String,
    /// Run Qwen Image 2.1 (--dit, --te and --vae then default to its files, --shift to its 0.69 at 1024x1024)
    #[arg(long, group = "mode")]
    pub(super) qwen21: bool,
    /// Qwen Image 2.1: compare the VAE with a dump of tools/qwen21_ref.py --vae-only instead of generating
    #[arg(long, group = "mode")]
    pub(super) qwen21_vae_check: Option<PathBuf>,
    /// Ming-Image: compare the VAE with a dump of tools/ming_ref.py --vae-only instead of generating
    #[arg(long, group = "mode")]
    pub(super) ming_vae_check: Option<PathBuf>,
    /// MOSS Image: compare the Flux 2 VAE's encoder with a dump of tools/flux2_vae_ref.py instead of generating
    #[arg(long, group = "mode")]
    pub(super) flux2_vae_check: Option<PathBuf>,
    /// SeedVR2: compare each stage with a dump of tools/seedvr_ref.py (with --dit and --vae) instead of generating
    #[arg(long, group = "mode")]
    pub(super) seedvr_check: Option<PathBuf>,
    /// RelayVSR: compare the keyframe model and the Flash decoder with a dump of tools/relayvsr_ref.py (with --dit and
    /// --vae) instead of generating
    #[arg(long, group = "mode")]
    pub(super) relayvsr_check: Option<PathBuf>,
    /// Compare with a dump of tools/steppe_ref.py (Steppe's model in --dit, or AyVAE alone without it, and ayvae_2d in
    /// --vae) instead of generating
    #[arg(long, group = "mode")]
    pub(super) steppe_check: Option<PathBuf>,
}

impl Args {
    pub(super) fn fp16_shortcuts(&self) -> Option<bool> {
        (self.fp16_shortcuts || self.no_fp16_shortcuts).then_some(self.fp16_shortcuts)
    }

    /// None leaves it to the clip's length.
    pub(super) fn h3_compact(&self) -> Option<bool> {
        (self.h3_compact || self.no_h3_compact).then_some(self.h3_compact)
    }

    /// `--attention`: INT8 unless flash is asked for. FP4 is Anima's alone, and set apart (`fp4_attention`).
    pub(super) fn int8_attention(&self) -> Result<bool> {
        match self.attention.as_deref().unwrap_or("int8") {
            "flash" => Ok(false),
            "int8" | "sage" => Ok(true),
            "fp4" if self.anima => Ok(true),
            "fp4" => bail!("--attention fp4 is only for Anima (--anima)"),
            a => bail!("unknown --attention {a} (flash | int8 | fp4)"),
        }
    }

    /// `--fp4-weights`, Anima's test of NVFP4 block weights.
    pub(super) fn fp4_weights(&self) -> Result<bool> {
        if self.fp4_weights && !self.anima {
            bail!("--fp4-weights is only for Anima (--anima)");
        }
        if self.fp4_weights && self.no_quant {
            bail!("--fp4-weights and --no-quant contradict each other");
        }
        Ok(self.fp4_weights)
    }

    /// `--attention fp4`, Anima's test of FP4 attention.
    pub(super) fn fp4_attention(&self) -> bool {
        self.attention.as_deref() == Some("fp4")
    }

    /// The family the model flags pick, Krea 2 when none does.
    pub(super) fn family(&self) -> &'static Defaults {
        if self.anima {
            &families::ANIMA
        } else if self.moss {
            &families::MOSS
        } else if self.qwen21 {
            &families::QWEN21
        } else if self.qwen_image {
            &families::QWEN_IMAGE
        } else if self.ming {
            &families::MING
        } else if self.ideogram {
            &families::IDEOGRAM
        } else if self.zimage {
            &families::ZIMAGE
        } else if self.flux {
            &families::FLUX1
        } else if self.chroma {
            &families::CHROMA
        } else if self.sd3 {
            &families::SD3
        } else if self.flux2 {
            &families::FLUX2
        } else if self.flux3 {
            &families::FLUX3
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

    /// The models that [`FluxArch`](diffusion::pipeline::FluxArch) tells apart.
    pub(super) fn flux_family(&self) -> bool {
        self.zimage || self.flux || self.chroma || self.sd3 || self.flux2 || self.flux3
    }

    /// `--scheduler`, else the family's default.
    pub(super) fn scheduler(&self) -> &str {
        self.scheduler.as_deref().unwrap_or(if self.ideogram {
            "ideogram46"
        } else if self.flux2 {
            "flux2"
        } else if self.chroma {
            "beta"
        } else {
            "simple"
        })
    }

    /// `--steps`, else the family's default. MiniMax-H3-Image takes its own from the checkpoint's grid instead.
    pub(super) fn steps(&self) -> usize {
        self.steps.or(self.model_steps.get()).or(self.family().steps).expect("a family whose steps come from its checkpoint")
    }

    /// `--cfg`, else the family's default.
    pub(super) fn cfg(&self) -> f64 {
        self.cfg.unwrap_or(self.family().cfg)
    }

    /// Refuse `--shift` where `fam` fixes its sigmas.
    pub(super) fn check_shift(&self, fam: &Defaults) -> Result<()> {
        if self.shift.is_some() && !fam.takes_shift {
            bail!("--shift doesn't apply to {}, which fixes its own sigmas", fam.name);
        }
        Ok(())
    }

    /// `fam`'s model sampling, with `--shift` in place of its own.
    pub(super) fn model_sampling(&self, fam: &Defaults) -> Result<ModelSampling> {
        self.check_shift(fam)?;
        fam.sampling_with(self.shift).with_context(|| format!("{} samples on its checkpoint's sigma grid", fam.name))
    }

    /// `--te`, else `fam`'s text encoder in the models folder.
    pub(super) fn te_of(&self, fam: &Defaults) -> PathBuf {
        self.model(&self.te, fam.te.expect("a family with its own text encoder file"))
    }

    /// `--vae`, else `fam`'s VAE in the models folder.
    pub(super) fn vae_of(&self, fam: &Defaults) -> PathBuf {
        self.model(&self.vae, fam.vae.expect("a family with its own VAE file"))
    }

    /// `path`, or `default` inside the models folder.
    pub(super) fn model(&self, path: &Option<PathBuf>, default: &str) -> PathBuf {
        path.clone().unwrap_or_else(|| {
            let root = self.models.clone().or_else(|| std::env::var_os("MODELS_ROOT").map(PathBuf::from));
            let root = root.unwrap_or_else(|| PathBuf::from("models"));
            let file = root.join(default);
            if let Some(name) = default.strip_prefix("Stable-diffusion/") {
                let swarm = root.join("Stable-Diffusion").join(name);
                if !file.exists() && swarm.exists() {
                    return swarm;
                }
            }
            file
        })
    }

    /// The prompts to run: `--prompt-file`'s lines, else `--prompt`.
    pub(super) fn prompts(&self) -> Result<Vec<String>> {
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
