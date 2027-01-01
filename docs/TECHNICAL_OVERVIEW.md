# Technical overview

A map for contributors: how the pieces fit, what they're built on and where to find them. How each model and kernel works
is explained in the comments of its own source file.

SwarmUI thinks it is talking to ComfyUI, but the requests are served by a Rust server, and the model math runs in Rust and
CUDA with no Python or PyTorch. ComfyUI is the reference for behaviour, not a runtime dependency. Windows x64 and Linux
x64 with NVIDIA GPUs are supported.

## How the pieces fit

```
SwarmUI (comfy-rust Self-Starting or ComfyUI API By URL)
   |  HTTP and websocket, ComfyUI's protocol
   v
comfy-server            axum + tokio: routes, node graph validation, execution, queue
   |  swarm_engine_api::Engine trait
   +--> mock engine     placeholder outputs for model families with no real engine yet
   +--> native-engine    picks the model family, refuses what it cannot honour
           |  Rust library calls
           v
diffusion library         loader, offloading, tokenizers, models, samplers (Rust)
           |  C ABI (src/ffi.rs)
           v
gpu_kernels.lib           kernels built by nvcc from csrc/
           |
           v
CUDA runtime, cuBLASLt, GPU
```

The real engine sits behind a Cargo feature (`--features native`). A default build of the server needs no CUDA toolkit and
serves only the mock engine.

Each model is written directly against its checkpoint, with no general layer abstraction. That is what allows operations
to be fused into single kernels and work to be cached.

## Why it is faster than ComfyUI

* **Fused operations.** Several tensor operations become one kernel.
* **Less repeated work.** Anything that depends only on the prompt or only on the step is computed once.
* **LoRAs are baked once**, before sampling.
* **Weights are packed** in the layout the kernels read, and stream from page-locked RAM while the GPU computes.
* **No interpreter** between kernels.

Where GPU time is already almost all matrix multiplies and attention, the gain is small.

## ComfyUI memory management

VRAM is managed as ComfyUI's DynamicVRAM does ([`src/comfy_memory.rs`](../src/comfy_memory.rs)). A model's blocks move
into VRAM as they're first used, while there is room, and stay there between prompts. When something else needs the room,
blocks of the model used longest ago go first. Blocks that don't fit are copied from RAM each time they run.

`--legacy-offload` plans which blocks stay in VRAM from estimates instead
([`src/offload.rs`](../src/offload.rs)). It is slower when memory is tight.

## Where things are

| Path | What it is |
|---|---|
| `install-swarm.bat`, `install-swarm.sh`, `swarm backend/tools/install/` | [SwarmUI setup](../swarm%20backend/README.md#let-swarmui-start-it) with the .NET SDK |
| `swarm backend/swarm-extension/BackendUpdate.cs` | [Backend updates from SwarmUI](../swarm%20backend/README.md#updating-from-swarmui) |
| `src/cli/`, `src/detect.rs`, `src/runners/`, `src/main.rs` | Command line flags, checkpoint detection, validation and one runner per family |
| `src/families.rs` | Each family's default files, sampler, steps and CFG |
| `src/pipeline/` | The loaded models and every cache they keep, one file per family |
| `src/pipeline/feedback.rs` | [Generation progress and cancellation](../swarm%20backend/README.md#progress-and-cancellation) on the server worker |
| `src/offload.rs`, `src/comfy_memory.rs` | Which weights are in VRAM |
| `src/samplers.rs`, `src/sampling.rs` | Samplers, schedulers and ComfyUI's noise |
| `src/lora.rs`, `src/lora_adapters.rs` | LoRA baking |
| `src/formats.rs`, `src/quantize.rs` | Reading ComfyUI's weight formats, and quantizing weights as they load |
| The rest of `src/` | One file per model, text encoder or VAE, named after it |
| `csrc/` | The CUDA kernels. `common.cuh` has the shared helpers, `gemm.cu` and `attn*.cu` the matrix multiplies and attention, `kernels.cu` the shared fused kernels, and the others belong to one model each |
| `csrc/vendor/` | Code copied from comfy-kitchen |
| `build.rs`, `build_support/` | The nvcc build and its object cache |
| `swarm backend/crates/comfy-server/src/nodes/` | What each ComfyUI node does |
| `swarm backend/crates/comfy-server/src/preflight.rs` | [Model and workflow checks](../swarm%20backend/README.md#compatibility-checks) and recovery suggestions |
| `swarm backend/crates/native-engine/src/` | `detect.rs` tells what a file is, and `families/` and `tools/` turn requests into the library's |

## What it is built on

### Rust

| Crate | Used for |
|---|---|
| `axum`, `tokio`, `futures-util` | The HTTP and websocket server |
| `serde`, `serde_json` | Graphs, API payloads, safetensors headers, tokenizer configs |
| `memmap2` | Reading `.safetensors` files in place |
| `half` | bf16 and fp16 on the CPU |
| `fancy-regex`, `unicode-normalization` | The Qwen tokenizer |
| `tokenizers` | Anima's and FLUX.1's T5 tokenizer |
| `image`, `png`, `base64` | Image encoding and decoding |
| `clap`, `anyhow` | Command line, errors |
| `cc` (build only) | Finds MSVC |

### GPU libraries

| Library | How it arrives | Used for |
|---|---|---|
| CUDA 13 toolkit | Installed, or downloaded into `ref/cuda` by the build scripts | `nvcc`, the CUDA runtime, cuBLASLt |
| [CUTLASS](https://github.com/NVIDIA/cutlass) | Build-time checkout, BSD-3-Clause | Int8 matrix multiplies and convolutions |
| [FlashAttention-2](https://github.com/Dao-AILab/flash-attention) | Build-time checkout, BSD-3-Clause | bf16 attention |
| [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen) | Copied into `csrc/vendor/`, Apache-2.0 | Int8 matrix multiplies, int8 attention (from [SageAttention](https://github.com/thu-ml/SageAttention)) and Sol-Attn |
| [sol3_attn](https://github.com/FofGofx/sol3) | Ported in `csrc/sol3_attn.cu`, Apache-2.0 | Sol³ sparse attention |
| [Spark-H3](https://github.com/zechengtang/Spark-H3) | Its patch in `csrc/vendor/sage/`, the rest ported in `csrc/spark_attn.cu`, Apache-2.0 | Spark sparse attention |
| NVML, DXCore | NVML linked, DXCore loaded at run time | How much VRAM is free |
| NVIDIA Video Effects SDK | The user's own copy, loaded at run time, never linked or shipped | RTX Video Super Resolution |

The build finds CUTLASS and FlashAttention-2 in `ref/comfy-kitchen/third_party/` or through `CUTLASS_DIR` and
`FLASH_ATTN_DIR`.
