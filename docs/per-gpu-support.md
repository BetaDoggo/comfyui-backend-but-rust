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
| Architecture | sm_75 (Turing) | sm_86, sm_89 | sm_120 |
| Image families | All but WeGen2 | All | All |
| Video (MiniMax H3) | Yes, dense attention only | Yes | Yes |
| RelayVSR | Blocked | Yes | Yes |
| Anima FP4 options | Blocked | Blocked | Yes |

## Model families

| Family | Makes | RTX 20-series | RTX 30-series and newer | Notes on the 20-series |
|---|---|---|---|---|
| Anima | Images | Yes | Yes | All blocks fit in VRAM |
| Anima-Gem-2.9B | Images | Yes | Yes | |
| Refrain | Images, also from pictures of characters and styles | Yes | Yes | The BF16 file is quantized to int8 at load. All blocks fit in VRAM; the pictures' keys go to RAM past a quarter of the VRAM |
| Krea 2 Turbo | Images, also from reference images | Yes | Yes | Mostly streamed from RAM |
| MOSS Image | Images | Yes | Yes | |
| Qwen Image 2.1 | Images with alpha, and edits | Yes | Yes | 2048x2048 fits with the VAE in tiles |
| SDXL | Images | Yes | Yes | 2048x2048 fits with the VAE in tiles |
| SD 1.x | Images | Yes | Yes | |
| SenseNova U1.6 | Images, and edits | Yes | Yes | Needs about 16 GB of page-locked RAM |
| Ideogram 4.6 | Images, and edits | Yes | Yes | Needs about 16 GB of page-locked RAM |
| SeedVR2 3B | Restored pictures and clips | Yes | Yes | The VAE runs in tiles |
| Ming-Image 0.2 Design | Images with alpha | Yes | Yes | |
| MiniMax-H3-Image | Images, and edits | Yes | Yes | NVFP4 with [`--fp16-shortcuts`](MODELS.md#fp16-shortcuts-on-an-rtx-20-series) |
| MiniMax H3, `w6a8` or int8 ConvRot | Video with audio | Yes | Yes | Dense attention only |
| MiniMax H3, tela's NVFP4 file | Video with audio | Yes | Yes | Int8 products with a pi-H3 DWD adapter and `--fp16-shortcuts`, otherwise tiled fp16 with f32 accumulation |
| pi-H3 adapters | Video with audio, in 2 or 4 steps | Yes | Yes | Up to [832x1216 at 124 frames](MODELS.md#pi-h3-in-int8-on-the-rtx-2060) |
| HyperFlow H3 Flash (`ref2va`) | Video with audio, in 6 steps | Yes | Yes | |
| Pixal3D, with BiRefNet | A 3D mesh from an image | Yes | Yes | |
| Idol (TripoSplat) | A 3D gaussian splat from an image | Yes | Yes | |
| RelayVSR | Video upscaled x2 or x4 | Blocked | Yes | Its kernels need sm_80; refused before its files are read |
| Steppe, with AyVAE | Pictures upscaled 2x, 4x or 8x, and latents translated between VAEs | Yes | Yes | Its video upscalers are refused on every GPU |
| RTX Video Super Resolution | Pictures and video upscaled up to x4 | Yes | Yes | Refused on Linux: NVIDIA's SDK is loaded from Windows DLLs. That is the system, not the GPU |

### Experimental

These models run, but they aren't a support focus: problems with them may not get fixed, and new
features may skip them.

| Family | Makes | RTX 20-series | RTX 30-series and newer | Notes on the 20-series |
|---|---|---|---|---|
| Nemotron-Labs-Image | Images | Yes | Yes | Even 12 GB holds only some of its experts |
| Beers-CPT | Images, and edits | Yes | Yes | Not worth using on any GPU |
| DreamLite2 | Images, edits and compositions | Yes | Yes | Turing multiplies in fp16 on its tensor cores (`--no-fp16-shortcuts` for f32); every other GPU runs f32 |
| WeGen2 | Images, edits and compositions | Blocked | Yes | Its kernels need sm_80; refused before the 39.6 GB file is read |

## Features

The native sampler refuses a separate Negative Model on every GPU.

| Feature | RTX 20-series | RTX 30 and 40-series | RTX 50-series |
|---|---|---|---|
| [GPU calibration](USAGE.md#gpu-calibration) | Yes | Yes | Yes |
| `--auto-fp16-shortcuts` | Yes | Blocked | Blocked |
| Int8 attention (the default for most families) | Yes | Yes | Yes |
| `--attention flash` | Yes, as tiled fp16 attention; slower than int8 | Yes, FlashAttention-2 | Yes, FlashAttention-2 |
| `--attention fp4`, `--fp4-weights`, `--fp4-yolo` (Anima) | Blocked | Blocked | Yes, test options with worse pictures |
| `--fp16-shortcuts` | **Default** | Off, explicit enable refused | Off, explicit enable refused |
| `--no-fp16-shortcuts` | Restores the previous precision setting | Already off | Already off |
| `--h3-compact`, `--no-h3-compact` (MiniMax H3 NVFP4 video) | Yes | Yes | `--h3-compact` refused, already off |
| `--no-quant` (bf16 weights) | Yes; slow without `--fp16-shortcuts` | Yes | Yes |
| MiniMax H3 sparse attention (`--sparse`, `--sol3`, `--spark`) | Blocked | Yes | Yes |
| Streaming blocks from RAM, and `--max-pinned-ram` | Yes | Yes | Yes |
| VAE tiling, and tiles by itself when VRAM runs out | Yes | Yes | Yes |
| SnapRef Moss | Yes | Yes | Yes |
| Text generation (Expand Prompt, Text Chat) and TIPO | Yes, one layer at a time on Qwen3.5 | Yes | Yes |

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

On the 2060, Krea 2, MOSS Image, Qwen Image 2.1, Ideogram 4.6 and MiniMax-H3-Image stream blocks from RAM. How many fit in VRAM
depends on image size and available memory.

## Why they differ

| Operation | Below sm_80 (20-series) | sm_80 and newer | sm_120 only |
|---|---|---|---|
| Int8 matrix multiply | Fused CUTLASS for selected sm_75 projections, otherwise cuBLASLt to int32 then dequantization | CUTLASS, in one kernel | |
| bf16 matrix multiply | Large products use scaled fp16 by default. `--no-fp16-shortcuts` keeps them in bf16 off the tensor cores | On the tensor cores | |
| Convolutions (VAEs, SD's UNet) | fp16, on CUTLASS's sm_75 kernel, with an extra copy of the input | bf16 VAEs, fp16 UNet | |
| Exact attention | Tiled fp16 | FlashAttention-2 | |
| Native FP4 matrix multiply and attention | None | None | Yes |
| MiniMax H3 video NVFP4 | Decode packed operands in tiles to fp16. With `--fp16-shortcuts` and a pi-H3 DWD adapter, rotated int8 through the fused sm_75 kernel, with both low-rank pairs added into the weight. Above 16,384 tokens, shared buffers and the MLP in two parts | Tiled fp16 with separate corrections where native FP4 is unavailable | Native FP4 |
| Shared memory a block | 64 KB, so some kernels use smaller tiles | More | |

Kernels that need sm_80 sit behind `HAS_SM80` ([`csrc/common.cuh`](../csrc/common.cuh)) and return -402 without it. The
[technical overview](TECHNICAL_OVERVIEW.md) has the details.

GPUs older than the 20-series aren't supported, though exact attention has an fp32 fallback there.

A build only holds kernels for the GPU it was built on. Set `CUDA_ARCH=75,120` to build for both generations.

## What could be added

RelayVSR and WeGen2 could run below sm_80 with fp16 tensor-core versions of their kernels, as `gpu_tiled` in
[`csrc/attn.cu`](../csrc/attn.cu) did for attention. WeGen2 is a poor fit for 6 GB. FP4 can't come to older GPUs: their
tensor cores have no such format.

## Keeping this true

* Mark a feature **Blocked** where its kernels are missing, and **Yes** elsewhere.
* Put measurements in [Models](MODELS.md) first, with the card's name, and copy only the headline here.
* A new kernel that needs sm_80 or sm_120 gets a row here, and an `Unsupported` check before its model loads
  (`needs_sm80` in [`src/pipeline/mod.rs`](../src/pipeline/mod.rs)).
