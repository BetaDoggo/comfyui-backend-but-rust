# Supported models by GPU

What runs on which NVIDIA generation. [Status](STATUS.md) lists the features, and [Models](MODELS.md) holds the
measurements and each family's limits. This page only compares GPUs.

> [!WARNING]
> Testing hasn't been as thorough as it could be. The cards used are an RTX 5070 (12 GB, Windows) and an RTX 2060 (6 GB,
> Linux). The 30 and 40-series column is what the kernels support, not something run on such a card.

**Yes** means it runs. A large model may still need more memory than a card or PC has. **Blocked** means its kernels
don't exist for that GPU, so it returns an error.

## At a glance

| | RTX 20-series | RTX 30 and 40-series | RTX 50-series |
|---|---|---|---|
| Architecture | sm_75 | sm_86, sm_89 | sm_120 |
| Image families | All but WeGen2 | All | All |
| Video (MiniMax H3) | Yes, dense attention only | Yes | Yes |
| Video (LTX 2.5) | Yes | Yes | Yes |
| RelayVSR | Blocked | Yes | Yes |
| Anima FP4 options | Blocked | Blocked | Yes |

## Model families

| Family | Makes | RTX 20-series | RTX 30-series and newer | Notes on the 20-series |
|---|---|---|---|---|
| Anima | Images | Yes | Yes | All blocks fit in VRAM |
| Anima-Gem-2.9B | Images | Yes | Yes | |
| Refrain | Images, also from pictures of characters and styles | Yes | Yes | All blocks fit in VRAM |
| Krea 2 Turbo | Images, also from reference images | Yes | Yes | Mostly streamed from RAM |
| MOSS Image | Images | Yes | Yes | |
| Qwen Image 2.1 | Images with alpha, and edits | Yes | Yes | 2048x2048 fits with the VAE in tiles |
| SDXL | Images | Yes | Yes | 2048x2048 fits with the VAE in tiles |
| SD 1.x | Images | Yes | Yes | |
| SenseNova U1.6 | Images, and edits | Yes | Yes | Needs about 16 GB of page-locked RAM |
| Ideogram 4.6 | Images, and edits | Yes | Yes | Needs about 16 GB of page-locked RAM |
| Z-Image Turbo and base | Images | Yes | Yes | |
| FLUX.1 dev, Kontext and schnell | Images, and edits | Yes | Yes | Mostly streamed from RAM. Needs about 12 GB of RAM |
| Chroma | Images | Yes | Yes | Mostly streamed from RAM. Needs about 9 GB of RAM |
| FLUX.2 klein | Images, and edits | Yes | Yes | |
| FLUX.2 dev | Images, and edits | Yes, very slow | Yes | Converted as it is read where RAM is short |
| FLUX.3 Image klein | Images, and edits | Yes | Yes | |
| Qwen-Image, Qwen-Image-Edit | Images, and edits | Yes | Yes | Mostly streamed from the file |
| Stable Diffusion 3.5 Medium | Images | Yes | Yes | All blocks fit in VRAM |
| SeedVR2 3B | Restored pictures and clips | Yes | Yes | The VAE runs in tiles |
| Ming-Image 0.2 Design | Images with alpha | Yes | Yes | |
| MiniMax-H3-Image | Images, and edits | Yes | Yes | NVFP4 with [`--fp16-shortcuts`](MODELS.md#fp16-shortcuts-on-an-rtx-20-series) |
| MiniMax H3, `w6a8` or int8 ConvRot | Video with audio | Yes | Yes | Dense attention only |
| MiniMax H3, tela's NVFP4 file | Video with audio | Yes | Yes | Fastest with a [pi-H3 adapter](MODELS.md#pi-h3-on-the-rtx-2060) |
| pi-H3 adapters | Video with audio, in 2 or 4 steps | Yes | Yes | Up to [832x1216 at 124 frames](MODELS.md#pi-h3-on-the-rtx-2060) |
| HyperFlow H3 Flash (`ref2va`) | Video with audio, in 6 steps | Yes | Yes | |
| [LTX 2.5](MODELS.md#ltx-25), distilled | Video with sound | Yes | Yes | Mostly streamed from the file |
| Pixal3D, with BiRefNet | A 3D mesh from an image | Yes | Yes | |
| Idol (TripoSplat) | A 3D gaussian splat from an image | Yes | Yes | |
| RelayVSR | Video upscaled x2 or x4 | Blocked | Yes |  |
| Steppe, with AyVAE | Pictures upscaled 2x, 4x or 8x, and latents translated between VAEs | Yes | Yes | Its video upscalers are refused on every GPU |
| [ESRGAN](MODELS.md#esrgan) | RGB upscaling | Yes | Yes | RRDBNet safetensors |
| RTX Video Super Resolution | Pictures and video upscaled up to x4 | Yes | Yes | Windows only |

### Experimental

These models run, but they aren't a support focus: problems with them may not get fixed, and new
features may skip them.

| Family | Makes | RTX 20-series | RTX 30-series and newer | Notes on the 20-series |
|---|---|---|---|---|
| Nemotron-Labs-Image | Images | Yes | Yes | Even 12 GB holds only some of its experts |
| Beers-CPT | Images, and edits | Yes | Yes | Not worth using on any GPU |
| DreamLite2 | Images, edits and compositions | Yes | Yes | Runs in fp16; every other GPU runs f32 |
| WeGen2 | Images, edits and compositions | Blocked | Yes |  |
| MAGI-2, cut to one set of experts | Video with sound | Yes | Yes | [Switched off](MODELS.md#magi-2), as it isn't worth using on any GPU. Streamed from the file |

## Features

The native sampler refuses a separate Negative Model on every GPU.

| Feature | RTX 20-series | RTX 30 and 40-series | RTX 50-series |
|---|---|---|---|
| [New and existing SwarmUI installs and automatic launcher discovery](../swarm%20backend/README.md#new-installation-and-updates) | Yes | Yes | Yes |
| [Headless setup and optional FFmpeg installation](../swarm%20backend/README.md#unattended-installation-and-updates) | Yes | Yes | Yes |
| [Model loader reuse](../swarm%20backend/README.md#freeing-memory) | Yes | Yes | Yes |
| [SwarmUI backend updates and executable rollback](../swarm%20backend/README.md#updating-from-swarmui) | Yes | Yes | Yes |
| [SwarmUI progress, time estimates and cancellation](../swarm%20backend/README.md#progress-and-cancellation) | Yes | Yes | Yes |
| [Automatic VRAM reserve and idle release](../swarm%20backend/README.md#launcher-settings) | Yes | Yes | Yes |
| [SwarmUI workflow checks](../swarm%20backend/README.md#compatibility-checks) | Yes | Yes | Yes |
| [CLI checkpoint detection](USAGE.md#model-family) | Yes | Yes | Yes |
| [Every ComfyUI weight format](MODELS.md#file-formats) | Yes | Yes | Yes |
| [GPU calibration from SwarmUI or CLI](../swarm%20backend/README.md#gpu-calibration) | Yes | Yes | Yes |
| `--auto-fp16-shortcuts` | Yes | Blocked | Blocked |
| Int8 attention (the default for most families) | Yes | Yes | Yes |
| `--attention flash` | Yes, slower than int8 | Yes, FlashAttention-2 | Yes, FlashAttention-2 |
| `--attention fp4`, `--fp4-weights`, `--fp4-yolo` (Anima) | Blocked | Blocked | Yes, test options with worse pictures |
| `--fp16-shortcuts` | **Default** | Off, explicit enable refused | Off, explicit enable refused |
| `--no-fp16-shortcuts` | Restores the previous precision setting | Already off | Already off |
| `--h3-compact`, `--no-h3-compact` (MiniMax H3 NVFP4 video) | Yes | Yes | `--h3-compact` refused, already off |
| `--no-quant` (bf16 weights) | Yes; slow without `--fp16-shortcuts` | Yes | Yes |
| MiniMax H3 sparse attention (`--sparse`, `--sol3`, `--spark`) | Blocked | Yes | Yes |
| [LoRAs patched on the GPU](USAGE.md#loras) when RAM is short | Yes | Yes | Yes |
| Streaming blocks from RAM, and `--max-pinned-ram` | Yes | Yes | Yes |
| VAE tiling, and tiles by itself when VRAM runs out | Yes | Yes | Yes |
| SnapRef Moss | Yes | Yes | Yes |
| Text generation (Expand Prompt, Text Chat) and TIPO | Yes | Yes | Yes |

Samplers and ComfyUI's simple nodes don't depend on the GPU.

## Speed

At 1024x1024 unless noted. These are separate sessions on different systems, so read them as a rough guide, not a
benchmark of the two cards.

| Family | RTX 2060 | RTX 5070 |
|---|---:|---:|
| Anima turbo, int8 | 0.46 s/step | 0.115 s/step |
| Anima turbo, `--attention flash` | 0.76 s/step | 0.16 s/step |
| Anima-Gem-2.9B, per evaluation | 0.64 to 0.65 s | 0.33 s |
| Refrain at 1, 2 and 3 passes, CFG 4.5 | 1.03, 1.49 and 1.95 s/step | - |
| Krea 2 Turbo | 2.3 s/step | 0.58 to 0.61 s/step |
| MOSS Image | 2.3 s/step | 0.55 to 0.57 s/step at CFG 4 |
| Qwen Image 2.1 | 1.44 s/step | 0.36 s/step |
| SDXL, CFG 7 | 0.55 s/step | 0.19 s/step |
| SD 1.5, 512x512 | 0.11 s/step | 0.045 s/step |
| SenseNova U1.6, 8-step LoRA | 0.43 s/step | 0.14 s/step |
| Ideogram 4.6 | 2.8 s/step | - |
| Z-Image Turbo | 1.2 s/step | - |
| Z-Image base, CFG 4 | 2.6 s/step | - |
| FLUX.1 dev | 1.6 s/step | - |
| FLUX.1 Kontext, one 1024x1024 picture | 3.6 s/step | - |
| Chroma, CFG 4 | 3.5 s/step | - |
| FLUX.2 klein 4B | 1.0 s/step | - |
| FLUX.3 Image klein | 1.0 s/step | - |
| FLUX.2 dev, 768x768, 24 GB of RAM | 62 s/step | - |
| Qwen-Image-Edit 2511, 4-step LoRA | 13.9 s/step | - |
| Stable Diffusion 3.5 Medium, CFG 4.5 | 0.7 s/step | - |

On the 2060, Krea 2, MOSS Image, Qwen Image 2.1, Ideogram 4.6, Z-Image, FLUX, Chroma, Qwen-Image and MiniMax-H3-Image stream blocks from RAM. How many fit in VRAM
depends on image size and available memory.

## Building for another GPU

GPUs older than the 20-series aren't supported.

A build only holds kernels for the GPU it was built on. Set `CUDA_ARCH=75,120` to build for both generations.

## Keeping this true

* Mark a feature **Blocked** where its kernels are missing, and **Yes** elsewhere.
* Put measurements in [Models](MODELS.md) first, with the card's name, and copy only the headline here.
* A new kernel that needs sm_80 or sm_120 gets a row here, and an `Unsupported` check before its model loads
  (`needs_sm80` in [`src/pipeline/mod.rs`](../src/pipeline/mod.rs)).
