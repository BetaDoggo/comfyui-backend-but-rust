# Supported models by GPU

What runs on which NVIDIA generation, and what is left to do on the older ones. [Status](STATUS.md) says how each feature
was tested, and [Models](MODELS.md) holds the measurements and each family's limits. This page only compares GPUs.

Two cards have been used: an RTX 5070 (12 GB, Windows, 64 GB of RAM) and an RTX 2060 (6 GB, Linux). A cell speaks for
that card, not for every card of its generation. Many older notes don't name a card; they are counted as the 5070's,
which was the only one in use until 2026-12-22.

| Mark | Meaning |
|---|---|
| **SwarmUI** | Real output in SwarmUI itself, tested directly or confirmed by the maintainer |
| **Server** or **CLI** | Real output through `comfy-server` over HTTP, or the command line; not recorded in SwarmUI on that GPU |
| **Untried** | No known blocker in the kernels, but nothing has been recorded running there. It may not fit or may fail |
| **Blocked** | Its kernels don't exist for that GPU, so it returns an error |

## At a glance

| | RTX 20-series | RTX 30 and 40-series | RTX 50-series |
|---|---|---|---|
| Architecture | sm_75 (Turing) | sm_86, sm_89 | sm_120 |
| Tested on | RTX 2060 6 GB, Linux | Nothing | RTX 5070 12 GB, Windows |
| Image families | Most, see below | Untried | All |
| Video (MiniMax H3) | **SwarmUI** with pi-H3 on NVFP4, dense attention only | Untried | Yes |
| Anima FP4 options | Blocked | Blocked | Yes |

The 50-series column was mostly recorded before 2026-12-22, when `build.rs` and the kernel guards were reworked for
Linux and Turing. That change was not compiled or tested for sm_120 or on Windows when it was made, and no check since
is recorded. See [What to do next](#what-to-do-next).

## Model families

| Family | Makes | RTX 2060 (6 GB) | RTX 5070 (12 GB) | Notes on the 20-series |
|---|---|---|---|---|
| Anima | Images | **SwarmUI** | **SwarmUI** | LoRAs run. All blocks fit in VRAM |
| Anima-Gem-2.9B | Images | **Server** | **SwarmUI** | The int8 file, with and without its Turbo LoRA. That file and LoRA are untried on the 5070. 28-block Anima LoRAs are moved to the matching blocks, checked on the 2060 through the CLI with a renumbered LoRA, and works in SwarmUI |
| Refrain | Images, also from pictures of characters and styles | **CLI**, **Server** | Untried | The BF16 file, quantized to int8 at load. All blocks fit in VRAM; the pictures' keys go to RAM past a quarter of the VRAM. The FP8 file is untried on any card; of LoRAs, only a renumbered copy of Anima-Gem-2.9B's Turbo LoRA ran, on the 2060 through the CLI |
| Krea 2 Turbo | Images, also from reference images | **SwarmUI** | **SwarmUI** | In SwarmUI with Moody-Krea-Mix v8; the Turbo file through the server. Mostly streamed from RAM. LoRAs and reference images aren't recorded |
| MOSS Image | Images | **Server** | **SwarmUI** | The int8 base checkpoint. LoRAs, bf16 files and MOSS-TARD aren't recorded |
| Qwen Image 2.1 | Images with alpha, and edits | **SwarmUI** | **SwarmUI** | Text to image and an edit; 2048x2048 fits with the VAE in tiles. LoRAs aren't recorded |
| SDXL | Images | **SwarmUI** | **SwarmUI** | 2048x2048 fits with the VAE in tiles |
| SD 1.x | Images | **Server** | **SwarmUI** | SD 1.5 at 512x512 |
| SenseNova U1.6 | Images, and edits | **SwarmUI** | **SwarmUI** | With its 8-step LoRA. Needs about 16 GB of page-locked RAM. An edit ran through the server |
| Ideogram 4.6 | Images, and edits | **Server** | **CLI**, **Server** | Text to image and an edit. Needs about 16 GB of page-locked RAM |
| SeedVR2 3B | Restored pictures and clips | **SwarmUI** | **SwarmUI** | Up to 3072x3072, and a 9-frame clip, with the VAE in tiles |
| Ming-Image 0.2 Design | Images with alpha | Untried | **SwarmUI** | |
| MiniMax-H3-Image | Images, and edits | **CLI** (NVFP4 text to image and one edit) | **SwarmUI** (int8) | Text to image at 512x512 with shortcuts disabled and at 512x512 and 1024x1024 with `--fp16-shortcuts`. The 1024x1024 edit used `--fp16-shortcuts`. Int8 and edits with shortcuts disabled untried on the 2060. NVFP4 untried on the 30, 40 and 50-series |
| MiniMax H3, `w6a8` or int8 ConvRot | Video with audio | Untried | **SwarmUI** | Dense attention only |
| MiniMax H3, tela's NVFP4 file | Video with audio | **SwarmUI** with pi-H3 | **SwarmUI** | Int8 products with a pi-H3 DWD adapter and `--fp16-shortcuts`, otherwise tiled fp16 with f32 accumulation. Without an adapter **Untried** |
| pi-H3 adapters | Video with audio, in 2 or 4 steps | **SwarmUI** | **SwarmUI** | 1.5 two-step DWD on NVFP4 from 256x192 at 5 frames through [768x448 at 73 frames](MODELS.md#minimax-h3) with stereo audio, in SwarmUI with the earlier tiled fp16 products. The maintainer confirmed the [int8 ones](MODELS.md#pi-h3-in-int8-on-the-rtx-2060) in SwarmUI too, also with the low-rank pairs merged into the int8 weight. [832x1216 at 124 frames](MODELS.md#pi-h3-in-int8-on-the-rtx-2060) fits through the CLI only so far. Other adapters and the w6a8 base **Untried** on the 2060 |
| HyperFlow H3 Flash (`ref2va`) | Video with audio, in 6 steps | Untried | **SwarmUI** | |
| Pixal3D, with BiRefNet | A 3D mesh from an image | Untried | **CLI**, **Server** | |
| Idol (TripoSplat) | A 3D gaussian splat from an image | Untried | **CLI**, **Server** | |
| Nemotron-Labs-Image | Images | Untried | **SwarmUI** | Even 12 GB holds only some of its experts |
| Beers-CPT | Images, and edits | Untried | **SwarmUI** | Not worth using on any GPU |
| DreamLite2 | Images, edits and compositions | **SwarmUI** | Untried | Base and Mobile. Turing multiplies in fp16 on its tensor cores (`--no-fp16-shortcuts` for f32); every other GPU runs f32 |
| WeGen2 | Images, edits and compositions | Blocked | **CLI** | Its kernels need sm_80; refused before the 39.6 GB file is read |
| RelayVSR | Video upscaled x2 or x4 | Blocked | **SwarmUI** | Its kernels need sm_80; refused before its files are read |
| Steppe, with AyVAE | Pictures upscaled 2x, 4x or 8x, and latents translated between VAEs | **SwarmUI** | Untried | The 20M and 500M AyVAE upscalers and the Wan 2.1 and SD 1.5 translators. Its other released files are untried on any card; its video upscalers are refused on every GPU |
| RTX Video Super Resolution | Pictures and video upscaled up to x4 | Untried | **SwarmUI** | Refused on Linux: NVIDIA's SDK is loaded from Windows DLLs. That is the system, not the GPU |

Ideogram 4.6 has no SwarmUI run recorded on either card.

## Features

Recent changes to host buffer initialization, transfer synchronization, H3 cache and decoder transfers, Nemotron expert
uploads, text generation weight uploads, offload recovery, legacy block placement, VRAM budget arithmetic,
CUDA transfer and wait diagnostics, CLI prompt batching, H3 sparse option checks and H3 image seeds, CUDA workspace allocation errors, LoRA recovery, Anima
prompt and reference caching, SnapRef switching and the CUDA build and object cache are **Untried** on every GPU.
Earlier output records below apply to the configurations originally tested. The native sampler refuses a separate
Negative Model on every GPU.

| Feature | RTX 20-series | RTX 30 and 40-series | RTX 50-series |
|---|---|---|---|
| [GPU calibration](USAGE.md#gpu-calibration) | **CLI** benchmark and **SwarmUI** generation with the INT8 tile profile on the RTX 2060, confirmed by the maintainer. `--auto-attention` generation **Untried** | Untried | Untried |
| `--auto-fp16-shortcuts` | Synthetic comparison only, generation **Untried** | Blocked | Blocked |
| `ab3` sampler | **CLI** on Anima Turbo | Untried | Untried |
| Int8 attention (the default for most families) | Yes | Untried | Yes |
| `--attention flash` | Yes, as tiled fp16 attention; slower than int8 | Untried, FlashAttention-2 | Yes, FlashAttention-2 |
| `--attention fp4`, `--fp4-weights`, `--fp4-yolo` (Anima) | Blocked | Blocked | Yes, test options with worse pictures |
| `--fp16-shortcuts` | **Default** on sm_75. Tested on Anima, Steppe, MiniMax-H3-Image NVFP4 and pi-H3 NVFP4 | Off, explicit enable refused | Off, explicit enable refused |
| `--no-fp16-shortcuts` | Restores the previous precision setting | Already off | Already off |
| `--h3-compact`, `--no-h3-compact` (MiniMax H3 NVFP4 video) | **CLI** with pi-H3 | Untried | `--h3-compact` refused, already off |
| `--no-quant` (bf16 weights) | Yes, on Anima; slow without `--fp16-shortcuts` | Untried | Yes |
| MiniMax H3 sparse attention (`--sparse`, `--sol3`, `--spark`) | Blocked | Untried | Yes |
| Streaming blocks from RAM | Yes | Untried | Yes |
| `--max-pinned-ram` | **CLI** on Anima (0 MiB) and MiniMax-H3-Image NVFP4 (4096 MiB), **SwarmUI** on pi-H3 NVFP4 (4096 MiB) | Untried | Untried |
| VAE tiling, and tiles by itself when VRAM runs out | Yes | Untried | Yes |
| SnapRef Moss | Probably: it ran on a 6 GB card the notes don't name | Untried | v4 untried; the earlier adapter runs |
| Text generation (Expand Prompt, Text Chat) | Written to work, one layer at a time on Qwen3.5; Krea 2's fp8 4B encoder writes text through the server, but the card isn't named | Untried | Yes |
| TIPO | Untried | Untried | Yes, CLI and server |
| ComfyUI's simple nodes (values, text, image and mask maths) in a workflow | Yes, from the node editor. They run on the CPU | Untried | Untried |

The server's [frame batch limit](../swarm%20backend/README.md) applies to CPU operations on every GPU
generation. The new checks have been tested on the mock server. They are **Untried** in live GPU workflows.

## Speed

At 1024x1024 unless noted. These are separate sessions on different systems, so read them as a rough guide, not a
benchmark of the two cards.

| Family | RTX 2060 | RTX 5070 |
|---|---:|---:|
| Anima turbo, int8 | 0.46 s/step | 0.115 s/step |
| Anima turbo, `--attention flash` | 0.76 s/step | 0.16 s/step |
| Anima-Gem-2.9B, per evaluation | 0.64 to 0.65 s | 0.33 s |
| Refrain at 1, 2 and 3 passes, CFG 4.5 | 1.03, 1.49 and 1.95 s/step | not measured |
| Krea 2 Turbo | 2.3 s/step | 0.58 to 0.61 s/step |
| MOSS Image | 2.3 s/step (CFG not recorded) | 0.55 to 0.57 s/step at CFG 4 |
| Qwen Image 2.1 | 1.44 s/step | 0.36 s/step |
| SDXL, CFG 7 | 0.55 s/step | 0.19 s/step |
| SD 1.5, 512x512 | 0.11 s/step | 0.045 s/step |
| SenseNova U1.6, 8-step LoRA | 0.43 s/step | 0.14 s/step |
| Ideogram 4.6 | 2.8 s/step | not measured |

On the 2060, Krea 2, MOSS Image, Qwen Image 2.1, Ideogram 4.6 and MiniMax-H3-Image stream blocks from RAM. How many fit in VRAM
depends on image size and available memory.

The smaller [Anima prompt cache](MODELS.md#anima) and [MOSS Image denoiser buffers](MODELS.md#moss-image)
were checked with the revised int8 GEMM on the 2060 through the CLI. Both fixed-seed PNGs matched the previous
build. These memory changes are **Untried** on the 30, 40 and 50-series.

On the 2060, the CLI also reproduced the Anima PNG after Qwen3 started sharing its attention and MLP
buffers. Qwen3.5's Turing-only tiled weight expansion matched full f32 projections in GPU tests.
The MOSS Image CLI check also reproduced its PNG. Both encoders' buffer changes are **Untried**
on the 30, 40 and 50-series.

The Turing flash attention and wide int8 GEMM changes reproduced the [Ideogram 4.6](MODELS.md#ideogram-46)
CLI output on the 2060. Ideogram's smaller scratch allocations and H3's new staging policy are **Untried**
on other cards.

The [fused sm_75 int8 projections](MODELS.md#fused-int8-on-the-rtx-2060) reproduced the Anima, MOSS Image and
Ideogram 4.6 CLI images byte for byte on the RTX 2060. The maintainer confirmed the build works in
SwarmUI on that card. Other Turing cards are **Untried** with this kernel.
Newer GPUs keep their existing kernels. The [standard benchmark](TESTING.md#benchmarking-the-rust-cli)
ran end to end for Anima and MOSS Image on the 2060 under Linux. Other cards are **Untried** with the runner.

The later expansion of fused int8 to more shapes and the aligned bf16-to-fp16 packing path reproduced
[Anima and Qwen Image 2.1 CLI output](MODELS.md#fused-int8-on-the-rtx-2060) byte for byte on the 2060.
The new H3 and Krea 2 shapes have kernel checks only. Other Turing cards and SwarmUI are **Untried**
with these changes. Qwen Image 2.1's encoder staging under a pin limit applies across GPU generations.
Its staging and cache restoration have synthetic tests on the 2060. Real output with the staging change
is **Untried** on every card.

[MOSS Image int8 under a pin limit](MODELS.md#moss-int8-with-a-pinned-ram-limit) reproduced the CLI
images byte for byte on the 2060 at 384×384, 512×512 and 1024×1024. The two larger sizes used
the final SiTU kernel. The fixed-width
quantizers select sm_75 only. Encoder staging applies across generations with DynamicVRAM and a shared
pin limit. Other cards and SwarmUI are **Untried** with the MOSS changes.

## Why they differ

| Operation | Below sm_80 (20-series) | sm_80 and newer | sm_120 only |
|---|---|---|---|
| Int8 matrix multiply | Fused CUTLASS for selected sm_75 projections, otherwise cuBLASLt to int32 then dequantization | CUTLASS, in one kernel | |
| bf16 matrix multiply | Large products use scaled fp16 by default. `--no-fp16-shortcuts` keeps them in bf16 off the tensor cores | On the tensor cores | |
| Convolutions (VAEs, SD's UNet) | fp16, on CUTLASS's sm_75 kernel, with an extra copy of the input | bf16 VAEs, fp16 UNet | |
| Exact attention | Tiled fp16 | FlashAttention-2 | |
| Native FP4 matrix multiply and attention | None | None | Yes |
| MiniMax H3 video NVFP4 | Decode packed operands in tiles to fp16. With `--fp16-shortcuts` and a pi-H3 DWD adapter, rotated int8 through the fused sm_75 kernel, with both low-rank pairs added into the weight. Above 16,384 tokens, shared buffers and the MLP in two parts | Tiled fp16 with separate corrections where native FP4 is unavailable, **Untried** on 30 and 40-series | Native FP4 |
| Shared memory a block | 64 KB, so some kernels use smaller tiles | More | |

Kernels that need sm_80 sit behind `HAS_SM80` ([`csrc/common.cuh`](../csrc/common.cuh)) and return -402 without it. The
[technical overview](TECHNICAL_OVERVIEW.md) has the details.

GPUs older than the 20-series are untested. Exact attention has an fp32 fallback there, and nothing else is known.

A build only holds kernels for the GPU it was built on. Set `CUDA_ARCH=75,120` to build for both generations.

## What to do next

Suggested order. Update the tables above as each is settled.

1. **Rebuild and check on the 5070.** Confirm that sm_120 on Windows still builds and gives the same pictures since the
   Linux and Turing work.
2. **Try Ming-Image and MiniMax-H3-Image int8 on the 2060.**
3. **Try MiniMax H3 w6a8 on the 2060** at a small size and few frames, with dense attention.
   Ask before running it because the largest models can lock up a machine.
4. **Fill in the 20-series gaps in families that run:** LoRAs on Krea 2, MOSS Image and Qwen Image 2.1, Krea 2 reference
   images, and MOSS Image and Ideogram 4.6 in SwarmUI.
5. **Try Pixal3D, Idol, TIPO and text generation on the 2060,** and record the card.
6. **Port RelayVSR's kernels below sm_80,** if wanted: fp16 tensor-core versions, as `gpu_tiled` in
   [`csrc/attn.cu`](../csrc/attn.cu) did for attention. WeGen2 needs the same and is a poor fit for 6 GB.
7. **Run Steppe on the 5070.** Its kernels were only built and run on the 2060.
8. **Find someone with a 30 or 40-series card.** Its kernels should be the ones the 5070 uses, apart from FP4, but
   nothing has run there.

FP4 can't come to older GPUs: their tensor cores have no such format.

## Keeping this true

* Move a cell off **Untried** only after real output on that GPU, and say whether it was the CLI, the server or SwarmUI.
* Put measurements in [Models](MODELS.md) first, with the card's name, and copy only the headline here.
* A new kernel that needs sm_80 or sm_120 gets a row here, and an `Unsupported` check before its model loads
  (`needs_sm80` in [`src/pipeline/mod.rs`](../src/pipeline/mod.rs)).
