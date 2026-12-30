# Technical overview

This project is a native image and video generation backend for SwarmUI. SwarmUI thinks it is talking to ComfyUI, but the
requests are served by a Rust server, and the model math runs in Rust and CUDA with no Python or PyTorch.

ComfyUI is the reference for behaviour, not a runtime dependency: its API, model definitions and numerics are what this
project reproduces. The int8 GEMM and attention kernels come from comfy-kitchen, the library ComfyUI uses for them.

Windows x64 and Linux x64 with NVIDIA GPUs are supported. Kernels compile for the GPU nvcc's device query reports
in the computer by default, and `CUDA_ARCH` changes that. Kernels written for sm_80 and newer (FlashAttention-2, the
RelayVSR, WeGen2, Sol3 and Spark units) sit behind `HAS_SM80` (`csrc/common.cuh`): a device pass has them for its own
architecture, and a build with no such pass leaves them out, their launchers returning -402. WeGen2,
RelayVSR and H3's sparse attention are refused before that, by `needs_sm80` (`src/pipeline/mod.rs`). On sm_75, selected bias-free int8 projections with bf16
output use a two-stage CUTLASS main loop in `csrc/gemm.cu`. This covers selected Anima, MOSS Image,
Ideogram 4.6, Qwen Image 2.1, Krea 2 and H3 products from 256 through 65536 rows. In pi-H3 this
includes the int8 MLP input replacements. Longer reductions (K above 6144) stay on cuBLASLt.
Warps of 64×64 compute tiles of 128 rows by 128 columns, or by 256 for projections at least 12,288 wide from 512
rows up and for pi-H3's NVFP4 linears, where the wider tile reads less. Narrower projections were slower with it.
Each lane applies the scales and optional gated residual to its own accumulators, preserving the intermediate bf16
rounding. Tiles covering 512 adjacent columns run together for L2 reuse.
The [RTX 2060 measurements](MODELS.md#fused-int8-on-the-rtx-2060) cover the CLI.

The fallback below sm_80 multiplies to int32 through cuBLASLt with up to 32 MiB of accumulators and applies its
epilogue in a separate kernel. Full chunks use multiples of 128 rows where possible. On Turing,
wide QKV and gate/up products can split by output column so each chunk reads just its part of the weight. Aligned rows use four-column
loads and stores for the scales, residual and output. Other layouts use scalar accesses (`tests/turing_int8.rs`).
Convolutions in the VAEs and SD UNet run in fp16 on CUTLASS's two-stage sm_75 kernel. On sm_75 the CLI and native server enable
`--fp16-shortcuts` by default. The runtime checks the selected GPU at startup. For large bf16 products,
`gpu_gemm` scales each row of both matrices by a power of two, multiplies in fp16 with f32 accumulation
and scales the result back. On sm_75, a thread reads aligned bf16 inputs eight values at a time and
keeps them through the row maximum reduction, avoiding a second input read. The aligned path needs
a multiple of eight columns, at most 16384, and a row stride divisible by eight. The scalar path
also handles the H3 edit encoder's f32 input and AWQ scale. The two bf16 packing paths give identical
f32 outputs in `tests/fp16_shortcuts.rs`. With `--no-fp16-shortcuts` these products stay in bf16.

On sm_75 `gpu_flash_attn_d` runs `gpu_tiled`
(`csrc/attn.cu`): FlashAttention's online softmax in f32 on fp16 tensor-core tiles, q, k, v and P rounded to fp16, and
below sm_75 exact attention in f32. Both write FlashAttention's LSE. Turing's 128- and 256-wide heads read
128 query rows straight into registers, leaving shared memory for the keys and transposed values. A kernel's scratch comes through
`gpu_set_scratch_allocator` from Rust's [`DevBuf`], so under the VRAM policy it frees model weights to make room, as
the engine's own allocations do; the delta rule (`csrc/kernels.cu`) keeps its state in registers below sm_80, where
64 KB of shared memory doesn't hold it at head width 128. Kernels with larger tiles ask `device_smem_max()`: the
text encoders' tiled attention takes 32 query rows instead of 64 at head width 128, and int8 attention 64 keys instead
of 128 at head width 256. `tests/device_limits.rs` checks these.

For H3-Image edits on Turing, `--fp16-shortcuts` also accelerates the Qwen3-VL 32B encoder when more than
128 new rows run. The AWQ input scale multiplies the activation before its row is scaled into fp16. The
kernel decodes the packed weights into fp16 tiles using the encoder's f32 tensor scale and bf16 rounding.
Sums, residuals and the prefix cache stay in f32. Switching precision drops the cached prefix. Short text
suffixes still use the fused f32 kernel. See [the projection check](../tests/h3_edit_gemm.rs).

Weights quantized as they load live in anonymous memory, not a file's mapping. `SafeTensors::evict` leaves them alone
on Linux, where giving their pages back would zero them.

## How the pieces fit

```
SwarmUI (unchanged, "ComfyUI API By URL" backend)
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
serves only the mock engine. In `native-engine`, `options.rs` checks the dimensions and attention settings
before `lifecycle.rs` creates the generator. The latter also handles checkpoint loading and recovery
after a panic. The public engine options remain available at the crate root.

### Command line

The CLI parses flags and selects family defaults in [`src/cli`](../src/cli/mod.rs). Its [validation checks](../src/cli/validation.rs)
run before generation opens model files. Checks that need checkpoint contents stay with the model handlers in
[`src/runners`](../src/runners/mod.rs). [The CLI entry point](../src/main.rs) selects a runner and prepares shared options.
File handling lives in [`src/cli_io.rs`](../src/cli_io.rs) and
[`src/cli/video.rs`](../src/cli/video.rs). The CPU tests compile the same parser, family defaults and validation code.

### Request lifetime

The server keeps the submitted JSON for history. It resolves recognized inputs against the current schemas for
validation, then repeats that check when the job reaches the worker. Scheduling and execution both use the resolved
edges. An iterative depth-first walk checks for cycles, records execution order and counts consumers of each result.
The executor handles linked inputs and list expansion in `executor/inputs.rs`. The text and logic nodes use
separate formatting, expression and regular expression modules under `python/`. Flat arithmetic chains
evaluate iteratively, and nested expressions have a depth limit.

The worker resolves switches on demand and checks for interruption between list items. After the last counted use,
it drops the result values and keeps a completion marker. When a switch skips a whole branch, the worker also
releases that branch's input links. Independently scheduled outputs still keep their inputs until they run.

Validation lists only the model folders requested by those schemas, once per folder key. Before executing a graph,
chat completion or TIPO request, the worker takes a fresh catalog and checks paths, sizes and modification times
across model folders. The worker lists LoRAs, CLIP Vision, ControlNet and model patches on demand.
It rechecks names used by previous jobs, including failed lookups and changes in search path precedence.
Adding an unrelated file in these folders leaves resident weights alone. Other folders retain full checks
to cover implicit dependencies such as shards. Chat and TIPO also recheck the selected file's path and
metadata before generation so a replacement while queued requires a retry.

The executor caches up to 256 loader results keyed by node class and literal inputs. On overflow it
evicts the least recently used entry. Model invalidation still clears the entire loader cache.
If dependency tracking exceeds 1,024 distinct lookups or a name exceeds 64 KiB, the worker refreshes
resident models at the next job boundary to avoid reusing a model with unchecked dependencies.

The catalog and the native header cache also check device, inode and file status change time
on Unix, and creation time on Windows. A change clears cached loader outputs and requests a model unload.
An explicit unload clears parsed headers even if all the file metadata stayed the same.

The native detector keeps recently used headers up to 32 files and 32 MiB of source JSON. Parsed values can
occupy more memory. Larger headers are read without caching. Both detection and loading reject duplicate
top-level header keys. Loading a sharded checkpoint also rejects repeated tensor names across shards.

The text encoder catalog shares the same invalidation rules. A single validated mapping supplies the chat,
thinking and TIPO checks. The cache keeps only those three answers per file, along with the path and metadata.
It releases the mapping after detection. Model unload clears both caches, including when a read is in progress.

The server parses chat and TIPO requests and checks the selected encoder on a blocking thread.
Disconnecting removes queued calls immediately and signals cancellation for a running call.
The queue, worker and history share the original prompt by reference. The HTTP handlers snapshot those references
under the queue lock, then encode the response on a blocking thread. A history entry can be evicted while a client
reads it. WebSocket delivery writes the event ID, format code and encoded media into a single frame buffer.
The `/view` handler streams files in bounded chunks. Once the entire upload form arrives, one blocking task
opens the destination, writes the file and handles cleanup if the write fails. A client disconnect cannot
interrupt these steps. New uploads atomically link a completed staging file to an unused name. Replacements finish writing to a
sibling temporary file before renaming it into place.

The server separates image and audio conversion from video handling and FFmpeg process management.
Image and mask nodes share a resize plan across a batch. For nearest-exact, area, bilinear and bicubic,
the server and the latent resizer calculate interpolation weights in `src/resize_taps.rs`.
`ImageBatch` and `BatchImagesNode` allocate one result for the whole group. Matching byte batches
stay in byte storage. Mixed shapes and alpha layouts are converted one frame at a time.

The server checks expanded frame counts and buffer sizes before allocating them. The
[`--max-frame-batch-mib` option](../swarm%20backend/README.md) controls the per-batch limit.
Repeat, boomerang and nearest frame-rate conversion copy directly from the source batch in its
original storage format. Linear interpolation writes floating-point output and reads byte inputs
directly. These operations check cancellation between frames. Mask resizing shares the same
reference-counted data between the mask and image representations.

H3 reference videos are resized one frame at a time. The CLI reads an RGB frame stream from FFmpeg
and limits decoding to the requested clip length. The native server converts frames lazily from the
graph's image batch. Both paths retain the resized VAE input and the sampled vision frames.
The server feeds FFmpeg one frame at a time. WebP receives RGBA when the input has alpha.
Other FFmpeg exports receive RGB24. Matching byte frames are borrowed directly. When a video carries
audio, the server interleaves PCM samples into a buffered WAV file, trimming or padding to the requested
duration as it writes. The CLI and server both stop the child process on a failed pipe operation.

The CLI reads reference audio in chunks and retains the first two channels. H3 and `AudioConcat`
share the windowed-sinc filter in `src/audio_resample.rs`. It calculates a single phase at a time,
reusing that phase for all matching sample positions. This avoids a dense filter table when the
input and output rates share few factors. H3 writes both channels into a single planar buffer at
32 kHz, duplicating mono after resampling.

The router owns the worker shutdown guard. Dropping the last router interrupts the current prompt, cancels queued
work and wakes the worker. A separate thread joins it so waiting for GPU work does not block Tokio.

## What it is built on

### Rust

| Crate | Used for |
|---|---|
| `axum`, `tokio`, `futures-util` | The ComfyUI-compatible HTTP and websocket server |
| `serde`, `serde_json` | ComfyUI graphs and API payloads, safetensors headers, tokenizer configs |
| `memmap2` | Reading `.safetensors` files in place, read-only |
| `half` | bf16 and fp16 values on the CPU side |
| `fancy-regex`, `unicode-normalization` | The hand-written Qwen BPE tokenizer |
| `tokenizers` | The T5 tokenizer Anima uses |
| `image`, `png`, `base64` | Image encoding and decoding |
| `clap`, `anyhow` | Command line, errors |
| `cc` (build only) | Finds MSVC for the nvcc build and the static library |

There is no Rust binding to a tensor library. CUDA, NVML and the kernels are called through `extern "C"` declarations in
[`src/cuda.rs`](../src/cuda.rs) and [`src/ffi.rs`](../src/ffi.rs).

### GPU libraries

| Library | How it arrives | Used for |
|---|---|---|
| CUDA 13 toolkit | Installed, `CUDA_PATH` | `nvcc`, the static CUDA runtime, streams, events, pinned memory |
| cuBLASLt | Linked from the toolkit | bf16 and fp32 GEMMs, such as text encoders and non-quantized layers |
| [CUTLASS](https://github.com/NVIDIA/cutlass) | Build-time checkout, BSD-3-Clause | Int8 GEMMs with fused dequantization, VAE 2D convolutions, and the SD UNet's fp16 convolutions |
| [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen) | Copied into `csrc/vendor/`, Apache-2.0 | The int8 GEMM kernel, INT8 attention, and H3's Sol-Attn block-sparse attention |
| [sol3_attn](https://github.com/FofGofx/sol3) | Ported from Triton to CUDA in `csrc/sol3_attn.cu`, Apache-2.0 | H3's Sol³ sparse attention |
| [Spark-H3](https://github.com/zechengtang/Spark-H3) | Its comfy-kitchen kernel patch applied in `csrc/vendor/sage/`, its reblock ported from PyTorch to CUDA in `csrc/spark_attn.cu`, Apache-2.0 | H3's Spark sparse attention |
| [SageAttention](https://github.com/thu-ml/SageAttention) | Reaches us through comfy-kitchen, Apache-2.0 | Origin of the INT8 attention, the default for the diffusion models (Ming-Image's on the blocks its checkpoint marks) |
| [FlashAttention-2](https://github.com/Dao-AILab/flash-attention) | Build-time checkout, BSD-3-Clause | bf16 attention, selected with `--attention flash` |
| NVML, DXCore | NVML linked, DXCore loaded at run time | How much VRAM is really free under Windows |
| NVIDIA Video Effects SDK | The user's `nvngx_vsr.dll` and its runtime, from the `nvidia-vfx` wheel, loaded at run time from an `upscale_models` folder; NVIDIA's license, never linked or shipped | RTX Video Super Resolution, through the SDK's C API in `src/nvvfx.rs` |

`csrc/compat/` holds small stand-ins for the PyTorch headers that FlashAttention-2 includes, so it builds without
libtorch. CUTLASS and FlashAttention-2 are not in this repository. The build finds them in
`ref/comfy-kitchen/third_party/` (gitignored) or through `CUTLASS_DIR` and `FLASH_ATTN_DIR`.

### Our own kernels

`csrc/kernels.cu` is the code ComfyUI would express as many separate tensor operations. One kernel does several of those
steps in a single pass: normalization, modulation, the ConvRot Hadamard rotation and int8 quantization. It also covers RoPE, activations,
the delta-rule recursion for Qwen3.5, GroupNorm, the VAE helpers, and the exact f32 attention of the text encoders, vision
towers and DINOv3: one block per query row for short prompts, and 64-row tiles with an online softmax from 64 queries up. `csrc/gemm.cu` and `csrc/attn*.cu` wrap the libraries above
behind a C ABI, and instantiate only the variants the pipelines need.

Anima specializes the int8 ConvRot kernel for 2,048-column LayerNorm and attention outputs and
8,192-column GELU inputs. Its MLP reuses the QKV buffer after attention, and the projection input
shares storage with attention scratch. For dense int8 cross-attention with fused query normalization,
images sharing a prompt can submit their queries together when each image fills whole 128-row tiles.
This preserves quantization groups and lets the batch quantize the shared keys and values once per
call. Partial tiles and sink attention keep the per-image calls.

`csrc/attn_fp4.cu` is Anima's FP4 attention test, written here in the manner of SageAttention3. Its quantizers write q,
k and v as NVFP4 in the exact fragment order of the block-scaled `mma ... kind::mxf4nvf4` instruction, so the attention
kernel loads whole tiles and the softmax's probabilities go from the S accumulators straight into an A fragment. The
quantizers also apply Anima's q/k RMSNorm and RoPE, and k takes one scale per head after its mean is taken off, so the
softmax folds its shift, the row and block scales into one multiply-add before each `ex2`. The row sums come from one more
MMA against a fragment of ones, so they sum the rounded probabilities that PV multiplies.

`csrc/gemm_fp4.cu` is the GEMM of Anima's FP4 weights test: NVFP4 activations times NVFP4 weights, both rotated as
ConvRot rotates them. Both are plain row-major e2m1, because `ldmatrix`'s b16 layout already is the FP4 MMA's fragment
layout. Their e4m3 block scales are stored by tiles of 128 of k, so a stage's scales are one contiguous copy. 128x128
tiles of eight warps, four `cp.async` stages, fragments double-buffered in registers. The epilogue applies the row and
column scales, and for output projections adds into x as the int8 residual GEMM does, with the residuals read before
the main loop. `gpu_quant_rows_fp4` in `kernels.cu` writes the activations through the same prologues as the int8
quantizer, rounding to e2m1 in plain code, and the weights at load.

The block-scaled MMA only exists for the arch-specific target, so `build.rs` compiles these two units for `sm_120a` (or
`sm_121a`) and the others for plain `sm_120`. Built for any other CUDA_ARCH, they compile without their kernels and
both options are refused; below sm_80 they are left out of the build altogether (`HAS_SM80`).

LoRAs ([`src/lora.rs`](../src/lora.rs)) follow ComfyUI's own path for quantized weights: dequantize, patch in bf16, then
requantize with stochastic rounding. Three kernels at the end of `kernels.cu` do this with comfy-kitchen's arithmetic, so
the baked weights match ComfyUI's bit for bit. Sampling then runs the normal int8 kernels.

## Models

| Family | Diffusion model | Text encoder | VAE |
|---|---|---|---|
| Krea 2 Turbo | `src/dit.rs`, int8 W8A8 | Qwen3-VL-4B, `src/te.rs` | Qwen-Image (Wan 2.1), `src/vae.rs` |
| Anima | `src/anima.rs`, int8 ConvRot or bf16 (`src/quantize.rs`) | Qwen3 0.6B, `src/qwen3.rs` | Qwen-Image (Wan 2.1), `src/vae.rs` |
| Refrain | `src/refrain.rs` over `src/anima.rs`: Anima's blocks, some run again with their own modulation, gates and LoRAs | as Anima | as Anima |
| MOSS Image | `src/moss.rs`, int8 ConvRot | Qwen3.5 9B, `src/qwen35.rs` | Flux 2, `src/flux2vae.rs` |
| Qwen Image 2.1 | `src/qwen21.rs`, int8 ConvRot | Qwen3-VL 8B, `src/te.rs` and `src/vision.rs` | RGBA Wan 2.2 layout, `src/vae21.rs` |
| Ming-Image | `src/ming.rs`, int8 ConvRot | Ling-mini 2.0, a mixture of experts, and a Qwen2 connector, `src/mingte.rs` | RGBA Wan 2.1 layout, `src/vae.rs` |
| SenseNova U1.6 | `src/sensenova.rs`, the generation tower, W8A8 int8 | the text tower in the same file, int8 ConvRot dequantized to f32, `src/sensenova.rs`; its keys and values are the generation tower's context | none: it samples pixels |
| MiniMax-H3-Image | `src/h3.rs`, int8 ConvRot or ComfyUI NVFP4 | Qwen3-VL 32B, `src/h3te.rs` | Image VAE, `src/h3vae.rs` |
| MiniMax H3 | `src/h3.rs`, w6a8, int8 ConvRot or tela NVFP4 | Qwen3-VL 32B, `src/h3te.rs` | Video and audio, `src/h3vae.rs` |
| Pixal3D | `src/trellis.rs`, int8 ConvRot | DINOv3 ViT-L and NAF, `src/dino3.rs` | Sparse convolution shape and texture decoders, `src/trellis_vae.rs` |
| SeedVR2 3B | `src/seedvr.rs`, int8 ConvRot | none: a fixed prompt stored in the checkpoint | Causal video VAE, a frame at a time, `src/seedvr_vae.rs` |
| RelayVSR | `src/relayvsr.rs`, int8 ConvRot Wan 2.2 TI2V 5B over keyframes | none: a fixed prompt stored in the checkpoint | The Flash decoder, fp16, which also reads the low-quality frames, `src/relayvsr.rs` |
| Steppe | `src/steppe.rs`, latent upscalers and translators | none | AyVAE, which its AyVAE models work in, `src/ayvae.rs` |
| TripoSplat / Idol | `src/triposplat.rs`, fp16 | DINOv3 ViT-H, `src/dino3.rs`, and the Flux 2 VAE's encoder | Octree gaussian decoder, `src/triposplat.rs` |
| Nemotron-Labs-Image | `src/nemotron.rs`, a Nemotron-H language model (Mamba-2, attention, MoE) writing visual tokens: bf16 dense weights, nvfp4 experts | its own tokenizer, in the same file | the L24-SQ ViT token decoder, f32, in the same file |
| Beers-CPT | `src/beers.rs`, Qwen3-VL 4B with three diffusion heads, int8 ConvRot from the bf16 release at load | the same language model, with the same tokenizer as Krea 2's | none: it draws 16x16 pixel patches; its vision tower reads them back each step |
| DreamLite2 | `src/dreamlite2.rs`, a 0.39B transformer between ConvNeXt stages, f32, or fp16 products on Turing | Qwen3.5 0.8B, bf16 weights and f32 activations, `src/dreamlite2_te.rs` | TAEF2, the same, `src/dreamlite2_vae.rs` |
| WeGen2 | `src/wegen2.rs`, a 48-layer MoE transformer with understanding and generation weights (A-MoT): nvfp4 routed experts, the rest int8 ConvRot from bf16 at load | the same transformer's understanding side, with its own tokenizer in the same file | none: it draws 32x32 pixel tokens through two convolutions and an MLP |
| SD 1.x and SDXL | `src/unet.rs`, fp16, transformer linears int8 by default | CLIP-L, and OpenCLIP bigG on SDXL, `src/clip.rs` | The 4-channel KL VAE, `src/sdvae.rs` |

Each model is written directly against its checkpoint, with no general layer or graph abstraction. That is what allows
operations to be fused and work to be cached. For example, Anima's cross-attention k and v are computed once per prompt,
and block modulation is cached per sigma. With int8 projections, Anima caches only the prompt rows. It restores the
zero padding after the queries in the same buffer before cross-attention, except when `--lossy` accounts for it in
the softmax denominator. MOSS Image uses one buffer in turn for QKV, the separate output projection when needed,
and the MLP's up and gate projections. Attention borrows the projection input buffer as scratch between projections.
All those operations run in order on the same compute stream.

The loaded Anima model owns its SnapRef adapter, prompt contexts and [reference cache](../src/pipeline/anima/cache.rs).
Switching the model drops all three. A text encoder change clears conditioning and concept prompts. Diffusion LoRA
updates report baked and restored tensors. Changes to the LLM adapter or cross-attention keys and values clear
prompts. Time embedding and modulation changes clear the sigma cache. Block edits invalidate pictures, while
a change confined to the output head leaves all three caches intact. Unrecognized tensor layouts clear all three.
Idle releases the picture keys while retaining prompts.
SnapRef and Refrain reuse pictures only for the same target size, attention settings, roles and latent contents.
SnapRef also checks the adapter and caption. Refrain checks its route and pass count. Strength, placement and
fidelity affect the later read. The old allocation is released before replanning VRAM, and a new entry becomes
visible only after the encoder has synchronized its stream.

On sm_75, MOSS's int8 ConvRot quantizer specializes contiguous 3072-column bf16 projection inputs
and 8192-column SiTU activations. SiTU reads up and gate from the two halves of a 16384-column row.
The exact activation runs two groups of 256 columns per warp to lower register pressure. The
`--lossy` activation and the normalization kernels keep four groups per warp. Only a maximum crosses
groups in SiTU. Padded rows use the general kernel. The [GPU test](../tests/turing_int8.rs) compares
every output code and scale. With `PROFILE=1`, MOSS reports time waiting for blocks under `acquire`,
separately from attention, quantization and the projections.

Qwen3 and Qwen3.5 also share storage between attention and the MLP. Qwen3 writes the attention result
directly to the output projection's input. Qwen3.5 reuses the convolution input after saving any history
needed for text generation. On Turing, Qwen3.5 expands int8 weights to f32 in groups of output columns
for prompt encoding. Each group uses the full inner dimension and the cuBLASLt algorithm chosen for the
whole matrix. Selecting a fresh algorithm for a smaller matrix can change rounding. If cuBLASLt rejects
that algorithm for the group, the encoder expands the full weight. Single-token decoding still uses GEMV.

Each family's defaults are in [`src/families.rs`](../src/families.rs): the files the CLI loads from a models folder, its
model sampling (the shift when SwarmUI sends none), and the CLI's default sampler, steps and CFG. The CLI and the
server's native engine both read them.

The generator ([`src/pipeline/`](../src/pipeline/mod.rs)) holds one family at a time. Each family has a file with a state
struct for its diffusion model, the encoders and decoders only it uses, and every prompt cache it keeps. The same file
drops those caches when a LoRA or a text encoder changes. Loading any part of another family drops the current one. Two
parts outlive a switch: the Qwen3-VL text encoder, shared by Krea 2 and Qwen Image 2.1, and the Wan 2.1 VAE, shared by
Krea 2 and Anima. SeedVR2 isn't a family: it restores any family's picture in the same job, so it is held beside the
loaded one ([`src/pipeline/seedvr.rs`](../src/pipeline/seedvr.rs)), and the memory management moves weights between them.
RelayVSR's keyframe model and Flash decoder are held beside it the same way
([`src/pipeline/relayvsr.rs`](../src/pipeline/relayvsr.rs)). So are Steppe's models and AyVAE
([`src/pipeline/steppe.rs`](../src/pipeline/steppe.rs)).

The server's native engine turns SwarmUI's requests into the generator's.
[`detect.rs`](../swarm%20backend/crates/native-engine/src/detect.rs) tells what a file is from its header, shared files read
the prompts, the model's patches and the sampling, and each family has a file in
[`families/`](../swarm%20backend/crates/native-engine/src/families/mod.rs) that refuses what its pipeline can't honour. RTX
Video Super Resolution, 3D, Nemotron-Labs-Image, Beers-CPT, DreamLite2, WeGen2 and background removal are in
[`tools/`](../swarm%20backend/crates/native-engine/src/tools/mod.rs).

### CLI generation

[The CLI batch iterator](../src/cli/jobs.rs) reads prompts once and yields each batch on demand. Image numbering
continues across prompts, while each prompt starts at the requested seed. The CLI writes one diagnostic dump
per batch. [The dump writer](../src/cli/dump.rs) streams the header and each existing tensor buffer in order.
For H3, [the video writer](../src/cli/video.rs) borrows the decoder's planar output and converts one frame
at a time to RGB24 for FFmpeg. The interleaved floating-point copy is only built for a diagnostic dump.

## Why it is faster than ComfyUI

The gains come from running the same kernels with less around them, not from better kernels:

* **Fused operations.** Several tensor operations become one kernel, which avoids intermediate tensors and memory traffic.
* **Less repeated work.** Anything that depends only on the prompt or only on sigma is computed once.
* **LoRAs are baked once.** Weights are rewritten in bulk before sampling, and nothing is added per step.
* **Packed blocks.** [`src/offload.rs`](../src/offload.rs) packs each block once in the layout the kernels read. As many
  as fit stay in VRAM, and the rest stream from page-locked RAM on a separate copy stream, overlapping with compute.
* **No interpreter.** There is no Python or tensor object overhead between kernels.

This also sets the limit. Where GPU time is already almost all GEMM and attention, as with MOSS Image, the gain is small.

### Optional GPU calibration

`src/calibration/bench.rs` times warmed kernels with CUDA events, rotating candidates and comparing medians.
For INT8, each alternative must reproduce the default BF16 bytes. A tile must cut elapsed time by more than 5%
in the sweep and again head-to-head. The profile stores measurements. `src/calibration/policy.rs` validates the
device and shape list and derives the selection. Bump the profile version when changing the candidate set,
measurement protocol or kernel semantics.

At startup `--gpu-profile` installs an immutable lookup for `gpu_int8_gemm` in `csrc/gemm.cu`. Only aligned,
bias-free BF16 outputs qualify. Turing uses its fused 128/256-column kernels, newer GPUs the existing CUTLASS
configuration table. Projections match exact dimensions, except the Turing sample with 4120 rows covers
4097 through 4224 rows, which use the same number of row tiles. A declined tile falls back to standard dispatch.
Separate opt-ins control [precision and attention](USAGE.md#gpu-calibration).

## How parity is checked

The scripts in [`tools/`](../tools) run the real ComfyUI pipeline and compare tokens, hidden states, single model
evaluations, baked LoRA weights and final images with this engine. They need Python and a ComfyUI checkout, but only for that testing.

Samplers and schedulers ([`src/samplers.rs`](../src/samplers.rs)) are checked against ComfyUI's own code on a mock model by
`tools/sampler_ref.py` and `tests/samplers_match_comfy.rs`, which needs no checkpoint.

Krea 2's image paths are checked against ComfyUI by `tools/krea_image_ref.py`, run with SwarmUI's own Python, and
`tools/krea_image_cmp.py`. Unlike the older tools it uses SwarmUI's ComfyUI copy and its text node, since the vision tower
isn't in `ref/ComfyUI`'s version and the node decides the tokens.

Noise is reimplemented in [`src/sampling.rs`](../src/sampling.rs): `mt19937` for torch's CPU generator and Philox for its
CUDA generator, so seeds give the same noise as ComfyUI. Images are close but not identical, because rounding differs
at some steps. [Models](MODELS.md) gives the measured PSNR for each one.

## System-memory offloading

Copies from borrowed host slices synchronize before the caller can reuse the slice. Explicit host buffers start zeroed and keep
a CUDA event for pending transfers, including when the pinned memory budget makes them pageable. The H3 reference
and text caches check the byte span of each pitched copy through the last row's payload. H3 advances its refresh
counter after the output download succeeds. Nemotron records an expert's new slot after queuing its upload. A failed LoRA
update unloads the generator so the next job starts with fresh weights.

[`src/offload.rs`](../src/offload.rs) packs every block once into a contiguous image in the exact device layout the
kernels read, and keeps a copy in page-locked RAM. Which blocks stay in VRAM is decided by ComfyUI's own policy by
default ([ComfyUI memory management](#comfyui-memory-management)), or by the older planner with `--legacy-offload`.

### Legacy offload

`--legacy-offload` (CLI and `comfy-server`) plans residency from estimates, statically:

1. From free VRAM minus the activation peak (largest of DiT step / VAE decode) and `--reserve-vram` (512 MB by default),
   the planner keeps blocks `0..R` resident and leaves the rest in **page-locked RAM**.
   When replanning a lazy set, the engine spreads streamed blocks through the model if the chosen resident
   blocks fit in the same byte count. Otherwise it keeps the original prefix.
2. Streamed blocks go through a ring of VRAM slots on a dedicated copy stream. A slot is refilled
   as soon as the compute stream releases it (CUDA events), so the PCIe copy of a block overlaps the
   compute of earlier ones; the compute stream only waits if a copy is genuinely late.

For Krea 2 on this machine, 16 of 28 blocks stay resident at 1024² and 12
stream (5.2 GB/step at ~26 GB/s).
Streaming *all* 28 blocks still costs only ~5% per step, because a block's copy (~17 ms) is shorter
than its compute (~24 ms). The text encoder and text-fusion adapter stream the same way. Planning
stays conservative on purpose: oversubscribing VRAM makes Windows fall back to shared system memory,
which doubles step time. That caution is what costs it under tight memory: when the estimates leave no room for two
slots, it streams every block through one, and Krea 2 slows from about 630 to 994 ms/evaluation.

### ComfyUI memory management

The default on the CLI and `comfy-server`, because models do better under it as memory gets tight. SwarmUI's ComfyUI
runs DynamicVRAM: `ModelPatcherDynamic` over comfy-aimdo 0.6.0.
[`src/comfy_memory.rs`](../src/comfy_memory.rs) follows aimdo's `model-vbar.c`, its budget and its allocator hooks, with
one of our streamed units (a block) in place of aimdo's 32 MB page:

* Nothing is planned from estimates. Each streamed model registers its units in run order. A unit is faulted into VRAM
  on first use while the budget allows, and otherwise copied into one of two shared cast buffers before each use
  (ComfyUI's two offload streams). The first generator sets the process-wide buffer count with `--slots`.
  Further generators must use the same count so that live buffers and registered models stay intact.
* A model is prioritized when it starts running for a node, as `load_models_gpu` does: it moves to the top of the
  priority list and its watermark returns to the top. Units at or above the watermark stream, and the watermark only
  falls until the model is prioritized again, so a run settles instead of thrashing.
* Every device allocation (`DevBuf`) frees the budget deficit first, and a failed one frees its size and retries.
  Freeing lowers watermarks from the top, the lowest-priority model first and the running model last, so activations
  push weights out, and a text encoder that ran earlier goes before the diffusion model.
* The budget is aimdo's: live device buffers plus the request plus the headroom (256 MB, or `--reserve-vram`) against
  capacity, and, polled every two seconds, the DXCore process budget less 512 MB and NVML's free memory less 512 MB.
  When NVML is unavailable the engine uses CUDA free memory less 96 MB. Each poll sets a limit on the engine's
  live bytes so allocations and releases between polls immediately affect the next budget check.
* Weights stay in VRAM between prompts, and the cast buffers are released after each sampler run, as ComfyUI does
  after each node. A latent batch is never split.

What differs from ComfyUI: residency moves by block, not by 32 MB page, so a block is either in VRAM or streamed;
the watermark runs over the blocks in bit-reversed order, so the streamed ones lie between resident ones and each copy
overlaps compute (Krea 2 at 512x512: 190 to 150 ms per evaluation, the same images); the
small weights outside the blocks, the image VAEs and encoded prompts are plain allocations, where ComfyUI streams those
models too; one copy stream carries both cast buffers; most models pack and pin host copies at load by default,
without ComfyUI's RAM-pressure pin eviction; and CFG's two halves still run one after the other, where ComfyUI batches
them when they fit.

The optional `--max-pinned-ram` budget applies to the whole process. The CLI and native server set it
before the first host allocation. Each loader reserves space rounded up to 4 KiB before calling CUDA
and returns it on failure or when the buffer is freed. Capped runs skip direct file registration,
whose 64 MiB pieces can outlive individual weights. With the default VRAM policy, a weight set too
large for the remaining budget keeps a view of the same mappings and packs blocks on demand. The
reader can reuse pinned staging buffers, and the OS can reclaim clean checkpoint pages and reread them
later. Optional caches can be skipped. Rewritten weights, required buffers and eager copies under
`--legacy-offload` may use pageable RAM. The cap covers engine allocations only. It cannot prevent
swapping or limit total RAM, driver overhead or VRAM.

Text encoders, and H3's token refiner, run once per prompt, and are treated apart
([`WeightSet::once_per_prompt`](../src/offload.rs)):

* Unless every loaded model's weights fit in three quarters of the card together, such a model is only streamed through
  the cast buffers and takes no VRAM. Faulted in, it pushed the diffusion model's blocks out and was pushed out itself
  before the next prompt. On MOSS Image at 1024x1024 a prompt change went from 0.36 to 0.65 s of text encoding and 3.9
  to 10 s of sampling to 0.25 s and 2.2 s, and on Krea 2 from 200 to 166 ms of text encoding, with the same images byte
  for byte.
* Without a pin limit, a model read on use (H3's) keeps its streamed units in RAM from their first read, while that leaves 8 GB available.
  The units aren't copied: the file's mapping is page-locked for the device in 64 MB pieces
  (`cudaHostRegister`, read-only) and copies go from it at the speed of pinned memory, 28 GB/s here. Only what the file
  doesn't hold as the unit reads it, such as norm weights, is packed into a small pinned buffer. A unit that is mostly
  such data, or one a LoRA rewrote, keeps a pinned copy as before. With a second copy in RAM, Windows dropped the file
  from its cache and every new process read it from the disk again.
* H3-Image checks whether the 32B encoder and denoiser blocks fit together in available system RAM with
  8 GiB left. When they don't, the encoder reads one pass through staging buffers and stops read-ahead at
  the last layer. For a denoiser block that turns out to be streamed, the engine can retain the pinned
  staging buffer itself while RAM permits. The next evaluation can then copy it without reading the file
  again or registering its mapping. A block held in VRAM returns its staging buffer as usual.
* Under DynamicVRAM with a pinned RAM limit, Qwen Image 2.1 and MOSS Image int8 give the denoiser
  priority when both it and the text encoder read weights on demand. The encoder stages the prompt chunks, then releases
  idle transfer buffers and restores its usual caching policy. Already cached weights stay valid.
  A new prompt may need to read encoder weights again.
* The threads that read weights from disk ask for very low I/O priority, and a model read on use has one reader. Read at
  normal priority from the drive that also held the pagefile, a model froze the desktop until it was in. How much
  slower a load is with one low-priority reader wasn't measured.

Measured on the RTX 5070 (12 GB), Krea 2 at 1024x1024, 8 steps, warm second image, pictures pixel-identical in both
modes:

| `--reserve-vram` | legacy offload | ComfyUI memory management |
|---|---|---|
| default (512 / 256) | 16 blocks resident, 622 ms/evaluation | 18 resident, 614 ms |
| 6000 | 3 resident, 637 ms | 10 resident, 620 ms |
| 9000 | one-slot fallback, 994 ms | 2 resident and two cast buffers, 631 ms |

Anima at 1024x1024: 125 ms/evaluation against 120, all blocks resident in both, pixel-identical. MOSS Image, Qwen Image
2.1, MiniMax H3 (the lazy sets and decoders), Pixal3D and LoRAs haven't been measured in this mode; the maintainer
reports it working well through SwarmUI.

## Batches

A batch is sampled together. `run_batches` in [`src/pipeline/mod.rs`](../src/pipeline/mod.rs) gives the sampler the
images' latents one after another, and each model's step takes a batch: the int8 GEMMs and the norms run over every
image's rows at once, and attention runs with a batch dimension. RoPE runs once per image, because the table is one
image's. The cuBLAS GEMMs of the embedders and the last layer also run once per image, because cuBLAS picks its
algorithm by the row count, and a batched image would otherwise round differently from the same image alone. The
sampler's noise is drawn for the whole batch, as ComfyUI draws it, so sampling a batch in parts gives the same images.
Before sampling, `Env::batch_fit` works out how many images fit next to the fewest streamed blocks, and the batch runs in
parts of that size.

## Family notes

### Krea 2

How each stage maps to ComfyUI:

* **Text encoder** (`src/te.rs`, shared with Qwen Image 2.1): Qwen3-VL-4B language model, Krea2 template, hidden states
  entering layers 2, 5, …, 35 (layer 35 itself never runs), system prefix stripped exactly like
  `Krea2TEModel.encode_token_weights`. ComfyUI builds text encoders with `full_precision_mm`, so the
  int8 weights are used weight-only with fp32 activations; this does the same, computing
  `x·((q·s)H)ᵀ` as `(xH)·(q·s)ᵀ` (Hadamard-rotate the activation instead of the weight). The int8
  embedding rows are rounded to bf16 like ComfyUI's quantized embedding.
* **DiT** (`src/dit.rs`): 28 single-stream blocks with W8A8 int8 ConvRot linears. Activations are
  Hadamard-rotated (256-wide groups) and quantized per row in one fused kernel that also applies the
  RMSNorm + AdaLN modulation / sigmoid gate / SwiGLU prologue, rounding to bf16 at the same points
  where ComfyUI materializes bf16 tensors. GEMMs use comfy-kitchen's CUTLASS int8 kernel with the
  dequant (and gated residual) fused in the epilogue. q|k|v|gate and gate|up are fused into single
  GEMMs. Attention is comfy-kitchen's INT8 attention by default, or FlashAttention-2 (bf16) with `--attention flash`,
  reading q/k/v in place from the fused projection.
  The text-fusion adapter is timestep-independent, so it runs once per prompt instead of every step.
* **VAE** (`src/vae.rs`, shared with Anima): for one frame every causal 3D conv equals a 2D conv with the kernel's last
  temporal slice, so the decoder runs as NHWC CUTLASS implicit-GEMM 2D convolutions.

### SD 1.x and SDXL

One UNet ([`src/unet.rs`](../src/unet.rs)) serves both: its blocks, widths, heads and transformer depths are read from
the checkpoint's keys. It runs NHWC in fp16 with float32 accumulation, as ComfyUI does with these checkpoints, with the
GroupNorm and LayerNorm epsilons of ComfyUI's `openaimodel`. Convolutions are CUTLASS implicit-GEMM fp16 kernels, with
64x64 tiles where 128x128 ones would leave SMs idle (the 8x8 and 16x16 levels). The transformer linears are quantized to
int8 per row as the checkpoint loads (W8A8, ConvRot-rotated in Hadamard groups of 256, or of 64 for SD 1.5's 320 and
640-wide inputs, which took its int8 picture from 21 to 27 dB of ComfyUI's), unless `--no-quant` keeps them in fp16.
Attention is int8 by default, with SD 1.5's 40, 80 and 160-wide heads zero-padded to 64, 128 and 256; `--attention flash`
runs exact fp16 attention as a GEMM and a softmax instead. The cross-attention keys and values depend only on the prompt,
so they are computed once per prompt and every image of a batch reads them, its queries folded into one sequence.

The text encoders ([`src/clip.rs`](../src/clip.rs)) compute in float32 from fp16-rounded weights, as ComfyUI's
`manual_cast` does, with the tokenizer, chunking, weighting against an empty prompt and layer choice of `sd1_clip`. SDXL's
pooled output and size conditioning build the UNet's `adm` input. The VAE ([`src/sdvae.rs`](../src/sdvae.rs)) runs in
bf16, as ComfyUI picks on this card. Sampling uses ComfyUI's `ModelSamplingDiscrete` with EPS or v-prediction
([`src/samplers.rs`](../src/samplers.rs)); every sampler takes its EPS branches there.

The weights aren't streamed: all of them stay in VRAM while they fit. When the next step's estimate doesn't fit, the text
encoders move to page-locked RAM first (`cuda::Weights`), then the UNet if the VAE needs its room, and each comes back
before it runs. The copy in RAM is kept, so only the first move costs a download. Below sm_80 the bf16 VAEs' convolutions
run in fp16 with their input divided by 64 and the float32 sums multiplied by it, because SDXL's VAE goes past fp16's
65504 and decoded to black.

### Tiled VAEs

[`src/tiled.rs`](../src/tiled.rs) is ComfyUI's `tiled_scale` for pictures: overlapping tiles blended with linear ramps, once
for the video VAEs (Qwen Image's and Ming-Image's) and as the mean of three passes with square, tall and wide tiles for
the image VAEs. SwarmUI's VAE Tile Size and Overlap choose the tiles. Without them a picture goes through whole, and only
when that runs out of VRAM is it tried again in tiles, 64 latent pixels wide on the image VAEs and 1024 pixels on the
video VAEs, then halved down to 256 pixels. SeedVR2's VAE tiles as its own model code does,
and halves its tiles the same way when one runs out of VRAM.

### Pixal3D

[`src/pixal3d.rs`](../src/pixal3d.rs) runs the example workflow's stages one after another and keeps only one in VRAM at
a time: DINOv3, then each of the four flow sub-models (about 1.4 GB each), the NAF map a stage needs, and the decoders.
The flow models are transformers over the occupied voxels, so the sparse part is only the token set and the 3D RoPE.
The decoders' submanifold convolutions gather each voxel's 27 neighbours, found through a GPU hash of the coordinates,
into rows for one f16 GEMM against the kernel, in chunks. The dense structure decoder is the same convolution over a full
grid. Mesh extraction, painting and simplification run on the CPU.

[`src/birefnet.rs`](../src/birefnet.rs) cuts the object out of an opaque image first. It is written for ComfyUI's BiRefNet
checkpoint: a Swin-L backbone whose window attention is one kernel per (window, head), run at 1024 and at 512, and a
decoder whose deformable convolutions gather bilinear samples into columns for one GEMM. Convolutions are im2col plus
a float32 GEMM in chunks, with BatchNorm folded into the weights when they load.

### TripoSplat and Idol

[`src/triposplat.rs`](../src/triposplat.rs) follows Comfy-Org's Idol workflow: `TripoSplatPreprocessImage` (Pillow's
premultiplied RGBA Lanczos, as `comfy.utils.lanczos` gets it), DINOv3 ViT-H in f32 with its bf16 weights rounded to f16
as ComfyUI holds them, the Flux 2 VAE's encoder, a `KSampler` over the nested latent (8192 shape tokens and a camera
token, sampled as one vector), and the octree gaussian decoder. The flow model and the decoder run in fp16 like ComfyUI,
with int8 attention in fp16 (`gpu_int8_attn_f16`), so neither needs another dtype's kernels; the fp16 element-wise ops
are in `csrc/triposplat.cu`. RePo's rotary angles come from the hidden states at every block, so the rotation and the
q/k RMS norms that follow it are one kernel. The context refiner doesn't depend on the timestep, so it runs once per cond
and uncond rather than every evaluation. The token anchors are torch's scrambled Sobol sequence, reproduced bit for bit,
and the octree's point sampling uses torch's CPU generator the same way. Assembling the gaussians from the decoder's
features, and the PLY, run on the CPU.

### Nemotron-Labs-Image

[`src/nemotron.rs`](../src/nemotron.rs) is the only model here that isn't diffusion. A 52-layer Nemotron-H language model
(23 Mamba-2, 6 attention and 23 MoE layers, 30B parameters with 3B active) writes a size header, then the image as rows of
visual tokens, one token per 16x16 patch. The L24-SQ ViT decoder turns them into pixels. Every token reads every dense
weight once, so decoding is memory-bound. The kernels in [`csrc/nemotron.cu`](../csrc/nemotron.cu) are GEMVs over up to
eight rows: bf16 for the dense layers, and nvfp4 for the routed experts, each job one expert and one row. Mamba-2 runs
as its recurrence, one token at a time, in a block per head that keeps its 64 x 128 state in registers. The attention
layers have no positional encoding, and their keys and values are cached.

The routed experts are 16.5 GB, more than the GPU holds. They sit in pinned RAM, and the VRAM left after the dense
weights (about 4.8 GB) and the decoder (1.2 GB) holds a cache of whole experts, the least recently used given up first.
Routing has to reach the host to fill that cache, so each MoE layer waits for its router's choice. The images of one
prompt run together: the prompt is read once and its state copied to each, and then every step reads the weights once
for all of them.

### Beers-CPT

[`src/beers.rs`](../src/beers.rs) follows ernie-research's `modeling_cheers_v2.py`. The model draws in pixels: its state
is one 768-value row per 16x16 patch. Each step the Qwen3-VL vision tower reads the noisy picture, its merged tokens take
the place of the picture's image tokens in the language model, and three heads turn the language model's states back
into patches. The low head (4 blocks of width 2560) works on the merged 2x2 tokens; its output is split back to patches
and mixed with the vision tower's patch embedding by the HiGate, then the high head (6 blocks of width 1024) and a post
head (3 blocks of width 768) predict the clean picture. The heads prepend a time token, turn half of each head's
dimensions by a 2D RoPE, and norm q and k. The sampler is the model's own Euler on that prediction, over its
two-end-dense schedule.

The language model is causal, except that the rows of each picture see each other. Everything before the generated
picture (the chat turn, and an edit's pictures with the time token at t = 0) doesn't change between steps, so its keys
and values are computed once per prompt and cached, as the model's own `_gen_step_forward` does, and each step runs only
the generated picture's time row and image tokens. The text rows of that prefix go through the small f32-accumulating
attention kernel, and each picture's run through flash attention. The heads' head dims of 80 and 48 are padded to 128
and 64 for the int8 attention kernel. [`csrc/beers.cu`](../csrc/beers.cu) holds the heads' q/k/v split with norm and
RoPE, the 2x2 unmerge, and the HiGate's mix, rounding as the model's bf16 code does.

Every matrix of the vision tower, language model and heads is quantized to int8 ConvRot as the bf16 shards load, one
weight set of all their blocks in execution order, so the memory manager streams them as it does any family.

### DreamLite2

[`src/dreamlite2.rs`](../src/dreamlite2.rs) follows ByteDance's `dreamlite2` package. A latent of 32 channels at an eighth
of the picture's size goes down through two levels of three ConvNeXt blocks each, to a quarter of that size. There it is
tokens for twenty transformer blocks: two with softmax attention, sixteen with linear attention, two with softmax again,
each followed by cross-attention to the prompt. Two more levels bring it back up, each block fused with the output of its
twin on the way down. The noise level reaches the ConvNeXt blocks as a scale and shift, and the transformer blocks as
AdaLN.

The linear attention's features are `elu(x) + 1`, and its rotation applies to the numerator alone. Its sums are made in
fixed parts and added in order, not with atomics, so a run repeats to the byte. [`csrc/dreamlite2.cu`](../csrc/dreamlite2.cu)
holds that, the depthwise convolution, the group norm, per-head norms and rotation at the model's head sizes, and the
autoencoder's small kernels; matrix products are the shared GEMM.

On Turing, `--fp16-shortcuts` (the default there) keeps the weights that multiply the picture's rows as fp16, each row
scaled by a power of two, packed once at load. The activations are packed the same way for each product, whose sums and
result are f32. The softmax attention has its own fp16 kernel for heads of 32, on the multiply it shares with `attn.cu`
([`csrc/mma.cuh`](../csrc/mma.cuh)), and the autoencoder's convolutions go through the U-Nets' fp16 one in strips.

An edit's pictures go down the same way as the noise and their tokens join the output's, each at its own place on the
rotation's picture axis. The model wants as many tokens from a picture as the output has, so the first is resized to the
output's size, and the others to the trained size nearest their shape with that many (Pillow's Lanczos, as the model's
code does it).

Guidance runs up to three branches a step: the prompt and pictures, the pictures alone, and neither (blank latents in the
pictures' place). They share a noise level and a noisy latent, so the way down runs once for the latent and once for each
picture, and only the transformer and the way up run for each branch.

The text encoder is the 9B Qwen3.5 of MOSS Image at 0.8B's widths, with bf16 weights expanded to f32 as each is used. Its
tokenizer splits words as the release's `tokenizer.json` does, which keeps combining marks with their word; the other
Qwen3.5 tokenizer here follows ComfyUI's.

### WeGen2

[`src/wegen2.rs`](../src/wegen2.rs) follows WeChatCV's `wegen2` package (`model.py`, `layers.py`, `pipeline.py`). Each of
the 48 layers has two sets of weights: understanding weights for the prompt's text and reference pictures, and
generation weights for the picture being made. Both sets have an attention (32 heads, 4 key-value heads, q/k norms,
interleaved MRoPE) and a MoE of 128 experts with an always-on shared expert; understanding routes a token to 8 experts,
generation to 24. The two sides attend jointly. The residual stream is AttnRes: at each group's first layer (every six)
the stream so far becomes a block, and each attention and MoE reads a softmax mix of the blocks and of its own group's
running sum, weighted by a learned projection of each one's RMS norm. The generation side also mixes in two low-rank
residuals of each layer, one from the noisy picture's patch features and one from the timestep embedding.
[`csrc/wegen2.cu`](../csrc/wegen2.cu) holds that mix, the router, the fused nvfp4 MoE GEMMs, the experts' sum and the pixel
patches.

A picture is tokens of 32x32 pixels: a 16-pixel convolution, GELU and a 2x2 convolution put pixels in (the reference
pictures through one pair, the noisy picture through another that also gives the residual codes), and a two-layer MLP
predicts each token's clean pixels. The sampler is the model's own: flow matching with Euler steps on `(x - clean) / t`,
its schedule shifted by the picture's token count, and text guidance (plus optional guidance by the pictures) with the
result rescaled to the conditional velocity's norm. The model's own pipeline first rewrites the prompt with a separate
Qwen3-VL-30B-A3B; the engine doesn't.

The prompt runs once through the understanding side and keeps every layer's keys and values; text is causal, a reference
picture's tokens see their whole block. Each step then runs only the picture's tokens and its two boundary markers, which
take the understanding weights, over those keys. Each guidance branch has its own prompt (the conditional one; its
pictures without the text; for image guidance, the text alone), and the branches' rows run in one pass, so a step reads
each layer's experts once.

The routed experts are 33 GB of nvfp4 in the file that `tools/wegen2_convert.py` writes; the attention and shared experts
are bf16 there and run in bf16 (`--lossy` quantizes them to int8 ConvRot as they load: the edits' branch with both
text and picture amplifies that rounding, and int8 attention's, so WeGen2's attention is flash unless int8 is asked
for). A MoE layer's routed experts run in three launches with no
wait on the host: a one-block kernel groups the router's picks by expert, then two grouped GEMMs (gate_up with SwiGLU in
its epilogue, then down) take every expert at once. They decode the nvfp4 straight into tensor-core fragments, each
weight rounded to bf16 as the model's bf16 weights would be, so no decoded copy is written. A tile's height (16 to
128 rows) follows the rows an expert gets, so the markers' single rows don't pay for 128. A last kernel adds each
token's experts in ascending expert order and the residual. The file's
expert tensors are page-locked where they are mapped. The generation experts of the first layers stay in VRAM, as many
as fit after a step's work; the rest are copied to two layer-sized slots on their own stream, the next layer's copy
overlapping this one's work. The prompt takes the understanding experts a whole layer at a time through the same slots,
and the markers, a few rows a step, take single understanding experts from a small LRU cache. Their router runs before
the picture's MoE in each layer, and the experts it picks are copied on the cache's own stream during that MoE; two
events order the copies after the last GEMMs to read the slots and before the markers' own.

### MiniMax H3

Offloading is the lazy kind in [`src/offload.rs`](../src/offload.rs): nothing is read at load, and reader threads fill
up to four pinned staging buffers ahead of compute, taken only when a unit needs one and returned when the set parks.
Pages read once leave the process right after, which took a H3 run's peak working set from 52 GB to 32 GB. A unit that
turns out to be streamed is kept in pinned RAM after its next read, while 8 GB of RAM stays available, so it goes
straight to VRAM afterwards.

Weights stay in packed 6-bit form in VRAM and decode to int8 before each GEMM, which leaves room for 30 of the 50 blocks
at 512x512. Streamed blocks are spread evenly among the resident ones, so each copy overlaps compute instead of queueing
behind the last; at 5 frames that took a step from 0.33 s to 0.24 s, and copies no longer hold it up. Splitting weights
to keep them in L2 gained 2 to 3%, so it isn't used: the int8 GEMM already runs close to what this GPU can do.

LoRA-baked blocks keep a pinned host copy, about 15 GB, and go straight to VRAM: this machine copies 18 GB/s in RAM but
28 GB/s from pinned memory to VRAM, so a pass through staging cost about 200 ms a step. If pinning fails they fall back
to pageable memory and staging. The blocks leave VRAM before the video decode and come back for the next clip,
re-planned for its size. The text encoder and refiner only hold VRAM while they run. The video decoder holds 2.4 GB of
pinned RAM between clips, and takes no VRAM while sampling.

A bake packs each block's pinned copy from the file on several threads, since a copy out of the mapping is paced by its
page faults, and reads the weights it patches from that copy rather than from the mapping; that took the pi-H3 adapter's
bake from 9.4 s to 5.2 s with the file cached.

On tela's NVFP4 base the engine reserves host cache space for the denoiser by staging the text encoder
when both sets would exceed the RAM budget. On GPUs without native FP4, the denoiser can retain pinned
staging buffers for streamed blocks, including after the adapter changes the block layouts.

Without native FP4, `gpu_h3_fp4_f16` in `csrc/h3.cu` reads low-nibble-first E2M1 and the tiled E4M3 scales
for each group of 16. Their products fit exactly in fp16. cuBLASLt accumulates in f32 before the row
and column scales and bf16 rounding. The default tiles have at most 2048 rows and 2048 columns, with
separate GEMMs for the low-rank corrections. These tiles reuse the w6a8 decode buffer, so the int8
replacement copies run on the compute stream to avoid overwriting a live tile.

On sm_75 with `--fp16-shortcuts`, pi-H3's NVFP4 linears run in int8 (`gpu_h3_fp4_int8`), since Turing's tensor
cores multiply int8 at twice fp16's rate and the product reads half the bytes. One kernel makes the int8 weight, 16
rows by 256 columns to a block. It multiplies the rank-32 base pair and, where the adapter has one, its rank-64 pair
(pi-H3 has none on QKV) on fp16 tensor cores with f32 sums, adds the decoded FP4 values, applies ConvRot's 256-wide
rotation and rounds to int8. The pairs then cost nothing per token. Each row of a pair gets a separate power-of-two
scale for each rank. `gpu_h3_quant` rounds the smoothed activations behind the same rotation, which cancels in the
product. The weight then goes through the fused sm_75 int8 kernel. It lives in the same 147 MiB buffer, in two parts
for the MLP projections. An FP4 row's block scales are gone after this, so the values differ slightly from the
file's, but int8 activations lose less than FP4 ones.

A row's int8 scale is its largest rotated value, which needs the whole row. A first pass finds it, and the engine keeps
the scales (about 12 MB of VRAM) until the adapter or its strength changes. LoRA branches of other ranks, such as
pi-H3 with another LoRA, add in separate passes.

With native FP4, pi-H3's int8 replacement weights normally stay in pinned RAM. A copy stream stages two weights
at a time. The MLP input projection uses the 147 MiB buffer normally used to decode w6a8. The other
projections share a second buffer sized to the largest of them (73.5 MiB for pi-H3 1.5's 2-step adapter).
Events make the GEMM wait for its weight and the next copy wait for that GEMM. If the second buffer
doesn't fit the memory budget, the compute stream copies each weight into the first buffer just before use.
With `PROFILE=1` the CLI reports which path each evaluation took.

The NVFP4 block layouts omit the base weights, scales and low-rank pairs for replaced linears. Changing
which linears are replaced rebuilds the lazy layouts and invalidates the blocks' baked patches. The refiner
keeps its patches. Repeated requests with the same LoRA paths and strengths reuse the device branches
and pinned replacements.

For pi-H3 with a DWD head, AdaLN and SwiGLU each write both the bf16 activation for the low-rank
projections and the smoothed FP4 input for the main GEMM. The native FP4 GEMM groups eight row tiles per weight
tile and reuses shared memory for the rank-32 SVDQuant correction and optional rank-64 adapter correction.
It rounds to bf16 after the base product and each addition. The two down projections stay separate to
preserve their cuBLAS reduction shapes. Other ranks use separate correction GEMMs.

For NVFP4 with DWD, one launch applies normalization and RoPE to both Q and K, using each head's
original reduction order. The residual kernel selects the gate per row and rounds the product to
bf16 before adding it. The H3 attention workspace shares storage with the quantized activations.
The attention output and the low-rank SwiGLU input also share a buffer. Each pair is used at
different points on the same compute stream.

Without native FP4, an evaluation of NVFP4 H3 above 16,384 tokens (`COMPACT_ROWS`) keeps less at once, with int8 attention
and no sparse attention. `--h3-compact` and `--no-h3-compact` override the length. The attention writes its output over the spent Q, K and V, which its workspace holds in int8 by then. The
low-rank pairs' bf16 rows lie in that workspace behind the quantized ones, in place of the separate attention buffer. The MLP
runs in two parts, so its 28,672-wide rows take less than Q, K and V do. With pi-H3's
int8 products the output is byte-identical; tiled fp16 goes through cuBLAS, which rounds differently for another row count. The cost is
making the int8 MLP weights once per part. A run that dumps its intermediate values keeps the separate buffers.

The DWD pixel head frees the DiT's features once they're expanded. When its buffers wouldn't fit in free VRAM with 512 MiB to
spare, it runs its rows in quarter-size chunks and its windows in half-size batches, with the same output.

The text encoder decodes its nvfp4 weights to float32 for cuBLAS only for prompts longer than 128 tokens. Shorter ones go
through `gpu_nvfp4_gemm`, which decodes the weights in shared memory as it multiplies them, to the same values, with q, k
and v, and gate and up, each one launch: writing and reading back 100 GB of float32 weights per prompt cost more than
the products. Its time then hides under the copies of the weights to the card.

A block's out and down projections add into the residual stream through each segment's own gate (text, audio, video),
so they ran one GEMM per segment. They now run one GEMM over every row, and `gpu_add_gated_rows_bf16` applies each row's
gate, rounded as the residual epilogue rounds, so the results are the same bits. The audio decoder's wide convolutions
are tiled through shared memory in the same summation order, and its weights stay in pinned RAM between clips. A DWD
head streams through the cast buffers like a text encoder, so it doesn't push the blocks out of VRAM, runs its norms
and GEMMs over all rows at once, and writes its frames on the GPU, in fp16. Its global rows attend in one call per run
of same-sized blocks, its geometry is built on the host while the feature expansion runs, and the frames come back
through two pinned buffers, each chunk converted to f32 on every thread while the next copies, with writes that bypass
the CPU's cache. Its windows aren't gathered: the int8 attention's quantizers read q, k and v through each window's row
index (`gpu_int8_attn64_indexed`) and apply the queries' norm and rope on the way in, and the output projection's
quantizer reads the windows' outputs back in row order (`gpu_quant_rows_indexed`). Only the keys are rotated in memory,
because the global rows' exact attention reads them there.

w6 decoding is bound by memory traffic on an RTX 5070: a kernel that moves the same bytes without decoding them takes as
long, and decoding slices of a weight that stay in L2 until their GEMM has read them gained nothing overall.

### Text generation

[`src/textgen.rs`](../src/textgen.rs) runs the Qwen3-VL text encoders as language models. The prompt goes through the
encoder's own layers and GEMMs ([`src/te.rs`](../src/te.rs)), which keep each layer's keys and values. The rest of the model (the
4B's last layer, the final norm and the output head) is read by the first reply and held in pinned RAM, and takes VRAM
only during one. Each token after that is one row through every layer: the ConvRot rotation, then a multiply in
[`csrc/textgen.cu`](../csrc/textgen.cu) that decodes the int8 weights as it reads them, so a token costs about one read of
the weights, where dequantizing them first would cost several. The scores come back to the host, where the next token is
drawn.

A layer is about a dozen such steps, most of them too short to fill the GPU, and as separate kernels they cost more in
launches and drains than in work. So with the weights all in VRAM a token is one cooperative kernel, a block on every SM,
whose phases meet at grid barriers; each block rotates its own copy of the row in shared memory. Without them all in VRAM,
the layers run one by one through the separate kernels, which give the same text. Before each barrier, every block sends
the first 512 KB of its share of the next projection's weights to L2, so they arrive while the grid waits and the inputs
rotate.

Qwen3-VL replies also draft: after each token, the reply and prompt are searched for the last three tokens (then two, then
one), and up to three tokens that followed them there go through the model with it, in `tg_rows_kernel`, which reads the
weights once for up to four rows. Each row is worked in the one-row kernel's order, so its scores are the same bits, and
the host checks the drafts in turn by rejection sampling: a draft is kept with its probability, and the first one that
isn't is replaced by a token drawn from what remains. The reply then follows the same distribution as without drafts, from
other random numbers, and greedy replies are the same text. In attention, a block takes one head's rows together and
reads each key and value once for all of them, while their scores fit in shared memory (up to 4096 positions).

Qwen3.5 ([`src/qwen35gen.rs`](../src/qwen35gen.rs)) does the same through [`src/qwen35.rs`](../src/qwen35.rs)'s layers, with a
token kernel of its own. Three layers of four are linear attention, which keep a state per head and the convolution's last
three inputs instead of keys and values. So these layers cost the same at any length, and only every fourth one grows with the
conversation.

TIPO ([`src/tipo.rs`](../src/tipo.rs)) is its own small model, not an encoder: 16 layers 768 wide, a dense MLP in the first
and 8 of 64 experts plus a shared one in the others. Its fp16 weights go to VRAM for a request, and a token is about six
launches a layer in [`csrc/tipo.cu`](../csrc/tipo.cu), each a warp per output row reading fp16 and working in f32: q, k and v
from the normed row; QK-norm, RoPE and attention over the cache, a block per head; the output projection; the router, whose
choice stays on the GPU; the chosen experts' gate and up rows; their weighted down rows. A token took about 1.7 ms; how much
of that is launches wasn't measured.

An encoder normally runs once per prompt and is streamed, because giving it VRAM would push out a model that runs every
step. Writing text turns that round: for the run, the set is prioritized as the diffusion model would be, its units fault
into VRAM over the diffusion model's, and they go when the next image needs the room. Under `--legacy-offload` the
diffusion blocks are demoted to make room and the encoder returns to streaming after.

## Source layout

The build runs at most four nvcc jobs at a time and respects a lower Cargo job limit. The shared object cache
key includes compiler versions, external include trees, command flags, source and local includes. Changing an
external header can rebuild every kernel. Changing a local header rebuilds the units that include it.
[`build_support/cache.rs`](../build_support/cache.rs) reads local headers once per source unit and shares those
bytes across its compilation parts. It also removes unused objects and temporary files after a week.

```
build.rs            nvcc build of csrc/ (works around vcvars by passing a clean MSVC env), cached in target/cuda-objs;
                    cutlass_gemm_int8.cu and sage_attn_launcher.cu compile as several objects, in parallel
csrc/common.cuh     shared device helpers
csrc/kernels.cu     fused prologue+ConvRot+int8-quantize, QK-norm+RoPE, small attention, VAE ops
csrc/gemm.cu        cuBLASLt bf16/fp32 GEMM, CUTLASS conv2d, int8 GEMM wrappers
csrc/attn.cu        FlashAttention-2 forward wrapper (only the needed variants instantiated), for --attention flash
csrc/attn_int8.cu   INT8 attention wrapper, the default
csrc/refrain.cu     Refrain's reader: how far each token and head reads its pictures
csrc/attn_fp4.cu    NVFP4 attention on sm_120a's FP4 tensor cores, Anima's --attention fp4 test
csrc/gemm_fp4.cu    NVFP4 w4a4 GEMM on sm_120a's FP4 tensor cores, Anima's --fp4-weights test
csrc/h3.cu          MiniMax H3 kernels
csrc/qwen21.cu      Qwen Image 2.1: VAE shortcuts, prefix attention for text and reference tokens
csrc/ming.cu        Ming-Image: the text encoder's grouped router and int8 experts, the DiT's patches and sandwich norms
csrc/textgen.cu     text generation: one token (or up to four, drafted) through int8 ConvRot weights
csrc/tipo.cu        TIPO: one token through fp16 weights, routed experts chosen on the GPU
csrc/sensenova.cu   SenseNova U1.6: q/k norm and rope, patch embedding (GELU, 2D rope, space to depth), pixel shuffle, the denoised pixels
csrc/seedvr.cu      SeedVR2: patch embedding input, window attention reordering, VAE pixel shuffle and temporal taps
csrc/relayvsr.cu    RelayVSR: tensor-core sliding-window attention over several planes, int8 key cache, LQ projection, Flash output
csrc/steppe.cu      Steppe and AyVAE: normalization, modulation and activation kernels
csrc/trellis.cu     Pixal3D: per-head QK norm, voxel hashing and sparse-conv gathers, NAF attention, feature sampling
csrc/triposplat.cu  TripoSplat: fp16 gated adds, RePo rotary + q/k RMS norm, SiLU gating
csrc/birefnet.cu    BiRefNet: im2col, deformable-conv columns, Swin window gather and attention, bilinear resize
csrc/sd.cu          SD 1.x and SDXL: fp16 CUTLASS convolutions, GroupNorm, GEGLU, CLIP pieces, int8 row quantizer
csrc/wddm.cu        VRAM queries under Windows
csrc/sparse_attn.cu block-sparse attention over the vendored Sol-Attn kernels, and the SLA top-k threshold
csrc/sol3_attn.cu   Sol³ sparse attention: block and token routing, k-v covariance, the joint attention kernel
csrc/spark_attn.cu  Spark sparse attention: the reblock's metric, remainder and landmark tree, and the call into the kernels
csrc/vendor/        comfy-kitchen CUTLASS int8 GEMM, Sage INT8 attention and Sol-Attn with Spark-H3's patch (Apache-2.0)
src/                Rust: loader, offloading, tokenizers, each family's models, samplers, LoRA baking, CLI
tools/              ComfyUI reference dump / comparison / benchmark scripts
```

The CUTLASS and flash-attention checkouts default to `ref/comfy-kitchen/third_party/*` (override with
`CUTLASS_DIR` / `FLASH_ATTN_DIR`). Object files are cached by content hash.

## Further reading

* [Models](MODELS.md): timings and parity results for each model
* [Usage](USAGE.md): the command line, LoRAs and samplers
* [Swarm backend README](../swarm%20backend/README.md): running the server and what SwarmUI can use today
* [Input mapping](../swarm%20backend/docs/INPUT_MAPPING.md): what SwarmUI sends and what the engine receives
* [Adding models](../swarm%20backend/docs/ADDING_MODELS.md): how to add a model family
