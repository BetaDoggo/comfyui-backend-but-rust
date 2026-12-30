# swarm backend (Rust)

A ComfyUI-API-compatible server that SwarmUI can use as a normal **"ComfyUI API By URL"** backend,
fronting a native Rust generation engine. It ships with two engines: **native**, which really generates with the
model families listed in the [support matrix](../docs/per-gpu-support.md) through the Rust + CUDA pipelines in the parent repository,
and the **mock engine**, which returns placeholder images/video/audio of the correct shapes for every other model family.

```
crates/
  engine-api/     the contract: Engine trait + typed request structs (no web deps)
  comfy-server/   HTTP + websocket server that speaks ComfyUI's protocol, validates and runs graphs
  native-engine/    the real engine (optional, `--features native`)
swarm-extension/    comfy-rust backend: SwarmUI extension that starts the server
pixal3d-extension/  the Pixal3D tab: SwarmUI extension and its ComfyUI node
relayvsr-extension/ the RelayVSR stage: SwarmUI extension that upscales video with RelayVSR's stock nodes
steppe-extension/   the Steppe stage: SwarmUI extension that upscales pictures with ComfyUI-Steppe's nodes, which this server has built in
nemotron-extension/ Nemotron-Labs-Image: SwarmUI extension that sends comfy-rust's own node for that model
beers-extension/    Beers-CPT: SwarmUI extension that sends comfy-rust's own node for that model
dreamlite2-extension/ DreamLite2: SwarmUI extension that sends comfy-rust's own node for that model
refrain-extension/  Refrain: SwarmUI extension that recognises the model and sends its passes, pictures and placement
wegen2-extension/   WeGen2: SwarmUI extension that sends comfy-rust's own node for that model
longvideo-extension/ the Long Video tab: SwarmUI extension that makes a video in sections with MiniMax H3
promptexpand-extension/ Expand Prompt and the Text Chat tab: SwarmUI extension that uses this server's text generation
yabbe-extension/       Yet Another Bounding Box Extension: SwarmUI extension that draws SwarmUI's bounding box tags over the Generate tab's image
docs/
  INPUT_MAPPING.md   what SwarmUI sends for each native family, and what the engine receives
  COMPATIBILITY.md   every Swarm parameter probed live, and the node classes served through the generic custom_node route
  ADDING_MODELS.md   how to add a model family
tools/              scripts that (re)generate the node catalog, third-party schemas and COMPATIBILITY.md from live SwarmUI / ComfyUI
start-backend.bat   build and start the server by hand
selfstart.bat       the start script the comfy-rust backend extension runs
selfstart.sh        the same for Linux
reference/          (gitignored, local) SwarmUI + ComfyUI clones used as the protocol reference
```

## Run

This folder's crates are part of the repository's one Cargo workspace, so these commands work from any folder in it, and
build into the root's `target/`. Without the CUDA toolkit, the mock-only server is its own binary:

```bash
cargo run --release -p comfy-server --bin comfy-server-mock -- --models-root "C:/path/to/SwarmUI/Models"
```

Flags: `--engine mock --listen 127.0.0.1 --port 8188 --models-root <dir> (repeatable) --output-dir --input-dir --temp-dir --ffmpeg ffmpeg --mock-step-ms 40 --mock-native-only --advertise-todo-nodes --max-history 1000`. `--max-history` sets the maximum number of finished
prompts `/history` keeps. The server shares the submitted prompt between the queue and history, including any embedded
media. A client already reading a response can finish even if the entry leaves history.
Set `RUST_LOG=debug` for per-node logs. The mock engine logs every typed request it receives at `info`.

Use relative model names from the catalog in prompts, chat and TIPO requests. Absolute paths and parent
directory components are refused. Point `--models-root` at the **same** folder SwarmUI uses, so model names match. The server searches
both ComfyUI and SwarmUI folder names (`diffusion_models`/`unet`/`Stable-Diffusion`, `text_encoders`/`clip`,
`vae`/`VAE`, `loras`/`Lora`/`LyCORIS`, `embeddings`/`Embeddings`, …).

ffmpeg (on PATH, or `--ffmpeg`) is needed for animated WebP, high-quality GIF, MP4, WebM, MOV,
compressed audio and video inputs. PNG, JPEG, standard GIF and PCM WAV are handled natively.
Video export converts one frame at a time. Audio export rejects inconsistent channel lengths and sizes that cannot
fit a WAV header. The `/view` route streams saved files, including video, as the client reads them.

Use `RUST_LOG=debug` to see per-node time, loader cache hits and misses during planning, capacity
evictions and catalog invalidations. `PROFILE=1` enables [native diagnostics](../docs/USAGE.md#local-diagnostics).

An existing `prompt_id` returns HTTP 409 while the job is queued, running or retained in history.
FFmpeg stops on prompt interruption. Each process has a timeout of 1800 seconds by default, adjustable
with `COMFY_FFMPEG_TIMEOUT_SECS`. The server accepts up to 4 GiB of raw RGB output per decode.
`AudioConcat` resamples the lower-rate clip with a windowed-sinc filter and expands mono to stereo.
The channel counts must then match. Each join, `SwarmEnsureAudio` padding operation and H3 reference
audio conversion has a 4 GiB limit on the resulting float samples.

Use `--max-frame-batch-mib` to bound an expanded CPU image or mask batch. The default is 4096 MiB.
Set a positive whole number in ExtraArgs. For example, `--max-frame-batch-mib 1024` allows a
1 GiB result. The server checks frame-rate conversion, repeated and boomerang frames, batching,
`EmptyImage`, `SolidMask`, image scaling, padding, stitching, grids, bounding-box crops, and image/mask
conversion nodes. Tile splitting checks the combined output size. Merging checks the canvas size.
Missing or undersized tiles fail the job. If a smaller overlap needs fewer tiles, the merger uses
the first tiles that fit and logs a warning, following the recorded ComfyUI output.
Byte frames use one byte per channel. Floating-point frames use four. Exceeding the limit fails
the node and records the error in history. The limit applies per checked allocation. Other live
buffers, model memory, FFmpeg decoding and VRAM have separate costs.

Send one `image` field per `/upload/image` request. The server waits for the complete form before saving.
If the client disconnects during the save, the write can still finish. A failed overwrite leaves the previous
file intact. Without `overwrite`, concurrent uploads of the same name get distinct filenames.
New uploads publish a completed staging file by hard link, which requires a filesystem supporting hard links.

## Run the native engine

The native engine needs the parent repository's build requirements (CUDA 13, MSVC Build Tools on Windows or
GCC and binutils on Linux, CUTLASS and flash-attention checkouts). The first build takes several minutes, so it's behind the `native` feature. The
`comfy-server` binary needs that feature, so a test or a plain build never replaces the native
`target/release/comfy-server.exe` with a mock-only one.

```bash
cargo run --release -p comfy-server --features native --bin comfy-server -- --engine native --models-root "C:/path/to/SwarmUI/Models"
```

On Windows, [`start-backend.bat`](start-backend.bat) does this for the folder in `MODELS_ROOT`, and prints what to enter
in SwarmUI. Extra arguments go to the server, so `--models-root` can add a second folder.

The square of `--max-side` sets the pixel budget. The side must be positive and its square must fit in a machine word.
The VRAM reserve must fit a signed byte count. The server checks both limits before starting CUDA.

Extra flags: `--reserve-vram MB` (left for the desktop and other apps), `--max-side 2048`, `--live-previews` (off by default), `--no-quant` (runs bf16 Anima and MOSS Image checkpoints in bf16 instead of quantizing them to int8 as they load, and keeps SD 1.x and SDXL's transformer linears in fp16), `--lossy` (faster Anima cross-attention and MOSS Image activation, WeGen2's attention and shared experts in int8, and the
prompt pictures' vision tower in bf16 flash attention,
with images that aren't byte-identical; see [MODELS.md](../docs/MODELS.md#anima)), `--fp16-shortcuts` (alias `--fp16-shortcut`, on by default for Turing sm_75 only,
runs large bf16 products in scaled fp16, speeds up MiniMax-H3-Image edits and runs pi-H3's NVFP4 linears in int8),
`--no-fp16-shortcuts` (restores the previous precision on Turing. Rounding can change pixels. In SwarmUI,
replace any enable flag in ExtraArgs with this flag and restart the backend), `--fp4-yolo` (Anima's FP4 test,
untested in SwarmUI: bf16 Anima checkpoints load with NVFP4 projections, and attention is FP4 unless a generation picks a
backend; int8 Anima checkpoints, LoRAs and SnapRef on Anima are refused while it is on; see
[FP4 weights](../docs/MODELS.md#fp4-weights-test)), `--override-attention` (int8 attention on every block of
Ming-Image and Ideogram 4.6, not only those their checkpoints mark; see [Ming-Image](../docs/MODELS.md#ming-image)), `--sol3` (Sol³ sparse attention on
every MiniMax H3 generation, with `--sol3-dense-steps 1`, `--sol3-dense-blocks 1` and `--sol3-min-tokens 4096`; a workflow
with Use Sparse Attention is refused while it is on, and its exact tokens use int8 unless Model Attention Backend is
`flash`; see [Sol³](../docs/MODELS.md#sol³)), `--spark` (Spark-H3 sparse attention on every MiniMax H3 generation, with
`--spark-keep 20`, `--spark-warmup 20` and `--spark-min-tokens 12288`, and `--spark-no-reblock` and `--spark-no-reweight`
as its ablations; a workflow with Use Sparse Attention is refused while it is on; works in SwarmUI per the maintainer, see
[Spark](../docs/MODELS.md#spark)), `--prune-refs TAU` (MiniMax H3 leaves out a reference video's tokens that
barely change; untested on real clips, see [MiniMax H3](../docs/MODELS.md#minimax-h3)), `--h3-compact` and `--no-h3-compact` (MiniMax H3's
NVFP4 checkpoint on a GPU without native FP4: always or never share buffers to use less VRAM, where the default does so
above 16,384 tokens; `--h3-compact` is refused with `--sol3` or `--spark`, and for H3 videos that can't take it; see
[MODELS.md](../docs/MODELS.md#pi-h3-in-int8-on-the-rtx-2060)), `--ref-kv-refresh N` (MiniMax H3
computes the keyframes' and references' rows every N evaluations and reuses their keys and values in between; refused
with `--sol3` and `--spark`; untested on real clips)
and `--extra-model-paths-config <file>` (a ComfyUI `extra_model_paths` YAML, repeatable, searched before `--models-root`).
VRAM is managed as ComfyUI's DynamicVRAM does (see
[ComfyUI memory management](../docs/TECHNICAL_OVERVIEW.md#comfyui-memory-management)), and `--reserve-vram` defaults to
256, as in ComfyUI. `--legacy-offload` plans residency from estimates instead, the older offloading, with
`--reserve-vram` at 512. With SwarmUI starting the server, put flags in the backend's extra arguments.

To limit the host RAM the native backend can lock for CUDA, put `--max-pinned-ram 4096` in ExtraArgs
and restart the backend. This example allows 4 GiB across the entire server process. Use `0` to disable
pinning or omit the flag for the normal policy. Smaller limits can mean more disk reads and slower
transfers. The OS may still swap ordinary RAM. Each backend process has its own limit.

For [pi-H3 1.5](../docs/MODELS.md#pi-h3) on the RTX 2060, put `minimax-h3-fl2va-nvfp4.safetensors`
(from [sfumato-ai/MiniMax-H3-NVFP4](https://huggingface.co/sfumato-ai/MiniMax-H3-NVFP4)) in
`diffusion_models/` and `pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors` in `Lora/`. Use the
MiniMax H3 text encoder and VAEs. If SwarmUI filters the adapter out of the LoRA list, set its architecture
to `minimax-h3/lora`. Choose the adapter at strength 1, Euler, `piflow_1_5`, 2 steps and CFG 1. Start with
256x192 and 5 Text2Video Frames at 24 fps. The tested backend used `--fp16-shortcuts --max-pinned-ram 4096`.

The checkpoint's keys pick the family, and one family is loaded at a time. Switching took 4 s to Anima, 9 s to Krea 2 and
about 3 s to MOSS Image with the files cached.

| | Krea 2 | Anima | MOSS Image | MiniMax H3 |
|---|---|---|---|---|
| Select | The W8A8 checkpoint | An int8 ConvRot checkpoint | A fused int8 ConvRot checkpoint | The `w6a8` checkpoint and the `_comfyui` turbo LoRA. The loader also accepts int8 ConvRot video checkpoints such as Singularity ref2va v3 (confirmed in SwarmUI). |
| Turbo settings | CFG 1, Steps 8 | CFG 1, Steps 8 | Steps 8, CFG 1 with a DMD LoRA; otherwise Steps 20, CFG 4 | CFG 1, Steps 4 with the LoRA |
| Seed, Sigma Shift, cancelling, Free VRAM | Yes | Yes | Yes | Yes |
| Batch Size | Yes | Yes | Yes | Not tested |
| Variation Seed | Yes | Yes | Not tested | Yes |
| Model Attention Backend | `int8`, `flash` | `int8`, `flash`; `fp4` (a test) not tried in SwarmUI | `int8`, `flash` | Not tested |
| `<weight>` | Refused | Yes | Yes | Yes |
| `(word:1.2)` | Plain text | Yes | Plain text | Plain text |
| `<break>` | Yes, not with Prompt Images | Refused | Yes | Refused |
| Rescale CFG, Renorm CFG, CFG Zero Star, TCFG | Yes | Yes | Yes | Refused |
| Prompt Images | Yes, with `index` and `index_timestep_zero` reference latents | Not supported | Refused | Refused |

The table covers the most-used families. [Models](../docs/MODELS.md#support-matrix) has the full support matrix, and a
section for each family. SD 1.x and SDXL checkpoints run from SwarmUI's Stable-Diffusion folder with their own CLIP and
VAE, through `CheckpointLoaderSimple`; they work in SwarmUI itself
([SD 1.x and SDXL](../docs/MODELS.md#sd-1x-and-sdxl)).

These work on every family: all samplers and schedulers except `ltxv-image`, any CFG with a negative prompt, Sampler Sigma
Min, Sigma Max and Rho, LoRAs, live previews with `--live-previews`, Conditioning Multiplier, Negative Conditioning Multiplier and Zero Negative. See [Usage](../docs/USAGE.md) and [Models](../docs/MODELS.md).

Anything else is refused with an error in SwarmUI rather than silently ignored, including `<alternate>`,
`<fromto>`, LoRA hooks, ControlNet, regions and Seamless Tileable. H3 only accepts VAE tile sizes of 256 / 64,
and refuses init videos and refiners. Init images, refiners and inpainting work on the image models, tested through
SwarmUI.

**LoRAs** come from the LoRA parameter or `<lora:name:weight>`, stacked, at any strength. The first image after a change
bakes them into the weights (about 3 s on Krea 2, 1 s on Anima and MOSS Image, 11 s on H3, with the files cached), and sampling
stays as fast as without. Tested through SwarmUI on the image models: repeats, strength changes, stacks, removal (the base
image comes back pixel-identical), and baked blocks moving to RAM and back.

**Alongside ComfyUI.** Add this server next to SwarmUI's normal ComfyUI backend. In a live test with both running,
SwarmUI sent every Krea 2 job here and Anima to ComfyUI, keeping each model on the backend that had it loaded.
Nothing guarantees where the first job goes when both are idle. Set **Exact Backend ID** in a preset to pin a model to
this backend. The two share the GPU: the native engine re-plans DiT residency from live free VRAM for each request.

## GPU calibration

Create a profile with the [CLI benchmark](../docs/USAGE.md#gpu-calibration). For the native server, put
`--gpu-profile "/absolute/path/to/gpu-profile.json"` in the self-starting backend's ExtraArgs or the server
command and restart it. The server reads the file once. Removing the options and restarting restores the defaults.
An incompatible profile stops startup with an error. The mock engine refuses profiles.

Add `--auto-attention` to opt into the measured dense attention default. Workflow attention patches take priority.
Ming-Image keeps its checkpoint policy, sparse requests keep their own settings and WeGen2 keeps flash.
This option conflicts with `--fp4-yolo` and `--override-attention`. On sm_75 you can separately opt into
`--auto-fp16-shortcuts` instead of either manual shortcut flag. Both auto settings can change pixels.

## Let SwarmUI start it

The comfy-rust backend extension in [`swarm-extension/`](swarm-extension) adds a **comfy-rust Self-Starting** backend type,
started, stopped and restarted by SwarmUI like its own ComfyUI self-start. It passes the `comfy-auto-model.yaml` that
SwarmUI writes for ComfyUI, so
every model root and folder setting in SwarmUI applies, and changing them reloads the backend. The stock ComfyUI
Self-Starting type can't be used, because it always runs ComfyUI's Python and pip setup.

1. Build the server with [`build.bat`](../build.bat), or [`build.sh`](../build.sh) on Linux. SwarmUI doesn't build it, so
   run it again after pulling changes.
2. Stop SwarmUI, then link the extension into it. Run this in `cmd`, from the SwarmUI folder:

   ```bat
   mklink /J src\Extensions\ComfyRustBackend "C:\path\to\repo\swarm backend\swarm-extension"
   ```

3. Start SwarmUI, which builds the extension. It rebuilds it when this repository's commit changes.
4. Server → Backends → **comfy-rust Self-Starting** → set Start Script to the full path of [`selfstart.bat`](selfstart.bat).

On Linux, link it with `ln -s "<repo>/swarm backend/swarm-extension" src/Extensions/ComfyRustBackend` and give Start
Script the full path of [`selfstart.sh`](selfstart.sh), which must stay executable. The server needs CUDA 13's
libraries at run time: the script looks in `$CUDA_HOME/lib64`, then `$CUDA_PATH/lib64`, then `/usr/local/cuda/lib64`.

ExtraArgs takes server flags such as `--ffmpeg <path>` or `--sol3`, Enable Previews is off by default, No Quant keeps bf16 checkpoints in bf16, and Lossy passes `--lossy`. SwarmUI picks the port.
Running the server by hand with `start-backend.bat` still works, through ComfyUI API By URL.

The extension also gives Ming-Image 0.2 models their own text encoder. SwarmUI asks for the 0.1 one for every Ming-Image
model, and would download it (19.5 GB). It picks by the model's name, which must contain `0.2`.

For Ideogram 4.6, SwarmUI's own graph does the edits (reference latents, and Snapback under Model Specific Enhancements).
It also shows the pictures to the text encoder, which stops many edits from taking and which Ideogram's own pipeline never
does, so the extension takes them off the text encodes unless Text Encoded Image is Small or Large. It adds the
**Ideogram Magic Prompt** parameter, which writes Ideogram's JSON
caption with the magic prompt LoRA through the `Ideogram46MagicPrompt` node, which this server and ComfyUI both have. See
[Ideogram 4.6](../docs/MODELS.md#ideogram-46).

## Connect SwarmUI

Server → Backends → **ComfyUI API By URL** → Address `http://127.0.0.1:8188`.
SwarmUI reads `/object_info`, sees the Swarm core nodes (`SwarmKSampler`, `SwarmSaveImageWS`, …), and from then
on generates exactly as it would against ComfyUI with Swarm's custom nodes installed.

Nodes the native engine doesn't run (other model families' stock nodes, third-party packs such as IP-Adapter,
SAM2 and RIFE) are served through the engine's generic `custom_node` hook, and only for classes the engine
claims. The mock claims all of them, so SwarmUI enables every feature. `--mock-native-only` turns that off.
`--advertise-todo-nodes` lists unclaimed classes in `/object_info` anyway, for inspecting their workflows;
running them fails validation. See [COMPATIBILITY.md](docs/COMPATIBILITY.md).

## Comfy Workflow tab

SwarmUI's Comfy Workflow tab shows the page the server gives at `/`. `--canvas-dir <folder>` makes that the
[comfy-canvas](https://github.com/BetaDoggo/comfy-canvas) node editor, from the `web` folder of a checkout. The start
scripts pass it when there is a checkout in `ref/comfy-canvas`. Without it the tab says that loading failed, and
generating isn't affected.

Import From Generate Tab, Use This Workflow In Generate Tab, Save Workflow, Quick Load and Browse Workflows work through
the parts of ComfyUI's `window.app` that the editor's page provides. SwarmUI's recorded workflows in the server's test
fixtures import and export unchanged, apart from defaults being written out, inputs a node doesn't declare, and nodes
that lead to no output. Tested with SwarmUI's own tab script on the mock engine, not yet in SwarmUI itself.

The editor offers only nodes the engine can run. The rest are in [Nodes that could be added](docs/NODES_TO_ADD.md).

* The `SwarmInput*` nodes, which give a workflow its own Generate tab parameters, run on the mock engine. They aren't
  tried in SwarmUI yet.
* A prompt with `SaveAudioAdvanced`, which SwarmUI only sends to servers without its own audio node, doesn't import.
* MultiGPU's Use All doesn't split a workflow by node color.
* Results from `SwarmSaveImageWS` show in the editor. Videos and audio from the other `SwarmSave*WS` nodes don't.
* With several Comfy backends, SwarmUI takes the tab's page from the first one running.

### ComfyUI's simple nodes

The server has its own versions of ComfyUI's nodes that only need plain code: numbers, text, regular expressions, maths,
switches, lists, resizing, cropping, blending, colours and masks. A test compares their results with ComfyUI's own code on
small inputs. Switches run only the chosen input. `ImageScale` and `ImageBatch` share the CPU resizer used
by the other image nodes. Lanczos uses the Pillow-style 8-bit path. Nearest-exact, area, bilinear and
bicubic use floating-point samples.

Some differences remain.

* A regular expression that is wrong, or that this server can't run, is an error. ComfyUI treats it as no match.
* A regular expression group that took no part gives empty text, where ComfyUI gives None or fails.
* `StringFormat` takes plain names with the usual formats. Others, such as `{a[0]}`, are refused.
* `ComfyMathExpression` works with whole numbers up to 128 bits, and refuses larger ones.
* `PreviewAny` shows the size of an image, mask, latent or sound instead of its values.
* The dataset text nodes, such as `ReplaceText`, give plain text, which ComfyUI wraps in a list. `MergeTextLists` gives a
  real list.
* A picture without alpha gives an empty mask of its own size, not 64x64.

## Plugging in the real engine

[`crates/native-engine`](crates/native-engine/src/lib.rs) is a worked example: `lib.rs` implements the trait, and calls
each family's file in `families/`. Implement [`swarm_engine_api::Engine`](crates/engine-api/src/engine.rs). Its
optional feature operations (audio, latent ops, segmentation, upscaling, CLIP Vision, custom sampling, the generic
`custom_node` hook, warmup, free-memory) default to "unsupported" or a no-op. Then add it to `make_engine` in
[`main.rs`](crates/comfy-server/src/main.rs). Engines receive:

* **Handles** (`ModelHandle`, `TextEncoderHandle`, `VaeHandle`) wrapping your own `Opaque` data, plus the
  `patches` list the graph applied (sigma shift, LoRA, attention token weights).
* **Typed requests** such as `SampleRequest`, `TextEncodeRequest` (with the Swarm prompt syntax already parsed),
  and `EmptyLatentRequest` (with exact latent shapes per model).
* **A `ProgressSink`** for step progress, what comes before the steps (`stage`), live previews, and cancellation.

Two things to handle in `sample` / `vae_decode` (details in the mapping doc):

* Qwen Image 2.1 arrives with a half-size 4-channel placeholder latent. Call `Latent::conform_empty`.
* Alpha-capable VAEs (Qwen Image 2.1, Ming-Image) return 4-channel `ImageBatch`es. The server saves them as RGBA PNGs.
* SenseNova U1.6 samples pixels: `EmptyHiDreamO1LatentImage` gives a `LatentFormat::Pixel` latent, and `VAEDecode` with the
  checkpoint's `pixel_space` VAE maps it to the picture.

Everything ComfyUI does with pure data (patch nodes, conditioning metadata, image resizing/batching,
base64 decoding, output encoding, queue/history/websocket protocol) is already handled by the server.

[docs/ADDING_MODELS.md](docs/ADDING_MODELS.md) walks through adding a new model family: capturing what SwarmUI
sends, the generic route versus native nodes, the engine-side work, and tests.

[docs/COMPATIBILITY.md](docs/COMPATIBILITY.md) shows, for every SwarmUI parameter, whether the server handles it natively or
through `custom_node`. That doesn't mean the native engine can generate it; [STATUS](../docs/STATUS.md) covers that. Each generic-route node class is tagged with what native support would take: server-only
work, a new patch/metadata field, a new `Engine` operation, or a new model architecture.

## Image to 3D

The `Pixal3DImageTo3D` node runs Pixal3D's whole example workflow as one engine call (`Engine::image_to_3d`) and saves a
GLB under `output/3d/`, reported as `{"3d": [...]}` in the history like ComfyUI's `SaveGLB`. `/view` serves it as
`model/gltf-binary`. It isn't a stock ComfyUI node: the [Pixal3D extension](pixal3d-extension/README.md) sends it from
its own SwarmUI tab, and brings a Python version for ComfyUI backends. The mock engine answers it with a tetrahedron.

The `TripoSplatImageToSplat` node does the same for Comfy-Org's Idol workflow (TripoSplat and its fine-tune Idol), as one
call to `Engine::image_to_splat`, and saves the gaussian splat as a 3DGS `.ply` under `output/3d/`, reported the same way.
`/view` serves it as `application/octet-stream`. The mock engine answers it with four gaussians.

An image without transparency is cut out first by ComfyUI's own `LoadBackgroundRemovalModel` and `RemoveBackground` nodes
(`Engine::background_mask`), which read BiRefNet from the `background_removal` model folder and give the foreground mask
to the node's `mask` input. The mock engine's mask is an ellipse.

## RTX Video Super Resolution

NVIDIA's `nvngx_vsr.dll`, with its runtime from the `nvidia-vfx` wheel beside it in an `upscale_models` folder (see
[Models](../docs/MODELS.md#rtx-video-super-resolution)), shows in SwarmUI's upscale model lists, and runs the
`RTXVideoSuperResolution` node that the RTXVSRExtension sends, through `Engine::nvidia_vsr`. Nothing to install in
SwarmUI's Python for this backend: the engine loads NVIDIA's libraries itself. The effect stays loaded while its mode and
sizes repeat, and is freed when the server goes idle or is asked to free memory.

## Queue and media limits

* Upload requests have a 100 MiB limit including multipart headers. Other HTTP request bodies have a 512 MiB limit.
* The shared queue accepts up to 256 waiting requests and an estimated 512 MiB of pending data. A full queue
  returns HTTP 429. After four consecutive chat or TIPO calls, a waiting generation gets a turn.
  A disconnected chat or TIPO client releases its place and pending byte allowance immediately.
* History also has a 256 MiB estimated data budget. A single larger latest result remains available if history
  is enabled. Payload estimates do not include all process memory.
* The server queues the initial status and registers the client before completing the WebSocket handshake.
  Events for a prompt submitted immediately after connection wait behind that status.
* Each WebSocket holds at most one preview of up to 8 MiB in flight. Its send queue holds up to 512 messages with a separate 256 MiB
  media budget. One large final frame can use the entire budget. A client that cannot keep up with final output
  or control messages disconnects. Check `/history/{prompt_id}` for the job status.
* `POST /queue` and `POST /history` accept `clear` (boolean) and `delete` (a list of prompt ID strings).
  `POST /free` accepts the booleans `unload_models` and `free_memory`. Invalid or unknown fields return
  HTTP 400 before any change, even if the same request also asks to clear the queue or history.
* `POST /interrupt` accepts an empty body or `{}` for the current prompt. Send a UUID string in `prompt_id`
  to target a particular prompt. Malformed requests return HTTP 400.
* Animated WebP needs FFmpeg with `libwebp_anim`. The server passes RGBA frames to the WebP encoder
  when the input has alpha. Encoding errors fail the job. GIF and WebP cannot carry
  audio. Use a video container for sound or save a separate audio output.

## Text generation

The server answers the part of OpenAI's API that prompt-expanding clients use: `GET /v1/models` lists the text encoders
that can write text (the Qwen3-VL 4B and 8B and the Qwen3.5 9B), and `POST /v1/chat/completions` replies with one
([Models](../docs/MODELS.md#text-generation) has speeds and limits). If the discovery task fails, `GET /v1/models`
and `GET /tipo` return HTTP 500. A successful search with no matching encoders returns an empty list.

A reply shares the queue described above and stops if the client disconnects.

In SwarmUI, the [Expand Prompt extension](promptexpand-extension/README.md) adds a button that rewrites the prompt, an
**Auto Expand Prompt** switch in the sidebar that has SwarmUI do the same for every image before it is made, and a Text
Chat tab. It finds the server by itself. Other OpenAI clients need this server's address: `http://127.0.0.1:8188` for
`start-backend.bat`, or the port SwarmUI's log gives for a self-starting backend, which may change when it restarts. Pick
the encoder your image model uses, `qwen3vl_4b` for Krea 2 or the 8B for Qwen Image 2.1: switching between those two reads
the other file again. The Qwen3.5 9B, MOSS Image's, is held beside either in RAM.

For chat completions, `max_tokens` and `max_completion_tokens` set the same limit. If both are supplied,
they must agree. What a request leaves out takes the defaults of ComfyUI's Generate Text node (`temperature` 0.7, `top_k` 64, `top_p` 0.95,
`min_p` 0.05, `repetition_penalty` 1.05), a random seed and 1024 tokens. `"chat_template_kwargs": {"enable_thinking": true}`
has the Qwen3.5 9B think first, with 6144 tokens unless the request says; `/v1/models` gives each model's `thinking`, and the
others refuse it. The reply leaves the thinking out, so one cut off inside it is empty with `finish_reason` `length`. Refused, with an error naming it: `stream`,
pictures, `tools`, `stop`, `n` above 1, `frequency_penalty`, JSON `response_format`, and any parameter the server doesn't
know.

## TIPO

`POST /tipo` expands an image prompt's booru tags with [TIPO v2.1](../docs/MODELS.md#tipo), and writes a caption after them
if asked. The model is the `model.safetensors` of its Hugging Face repository, with that repository's `tokenizer.json` beside
it, in a folder of the text encoder folder. `GET /tipo` lists it, as `{"models": [...]}`; it isn't a chat model, so
`GET /v1/models` leaves it out and `/v1/chat/completions` refuses it. The [Expand Prompt
extension](promptexpand-extension/README.md) uses it when TIPO is its model. It runs on the worker between prompts, as a
chat reply does.

It takes `model` and `prompt`, and `caption` (false), `length` (`very_short`, `short`, `long` or `very_long`; `long`),
`aspect_ratio` (width over height), `max_tokens` (512), `seed` (random), `temperature` (0.5), `top_k` (80), `top_p` (0.95),
`min_p` (0.05) and `repetition_penalty` (1.17), KGen's defaults. Anything else is refused. It answers with `text`, the
expanded prompt, `tags`, the new tags alone, `caption`, `finish_reason` (`stop`, or `length` when `max_tokens` cut it) and
`usage`.

## Idle memory

Diffusion blocks stay in VRAM between prompts, as in ComfyUI, until an allocation or another application needs the room.
With `--legacy-offload`, after 5 minutes with no work the engine moves them to RAM instead, so other applications get
the VRAM, and the next generation takes them back. `IDLE_RELEASE_SECS` changes the wait, and 0 turns this off.

`POST /free` with `{"free_memory": true}` and no `unload_models` does this at once, in either memory mode: the weights
leave VRAM for their copies in RAM, and the models, LoRAs and encoded prompts stay loaded. Under the default memory
management that is every streamed model (diffusion model, text encoders, vision towers); under `--legacy-offload` the
diffusion blocks, unless `--resident-blocks` fixes them in VRAM. The VAE, small weights outside the streamed blocks and
encoded prompts stay in VRAM. `{"unload_models": true}` drops the models as before.

Measured on Krea 2 (RTX 5070, 768x768, 8 steps): VRAM in use went from 10.1 GB to 2.1 GB, and the next generation took
3.0 s with nothing read from disk, against 100 s for the first, cold one. Not measured on the other families or under
`--legacy-offload`.

## Test

Without CUDA, on the mock engine:

```bash
cargo test -p comfy-server -p swarm-engine-api
```

With the CUDA build and a GPU, `cargo test --release` runs these, `native-engine`'s own tests and the `diffusion`
crate's, with no checkpoint needed.

`crates/comfy-server/tests/swarm_compat.rs` drives the server the way SwarmUI's `ComfyUIAPIAbstractBackend`
does (websocket handshake, `/prompt`, frame classification, `/history`), using workflows shaped like
SwarmUI's generator output for the native families (`tests/fixtures/`).

### MOSS-TARD in SwarmUI

The [MOSS-TARD extension](moss-tard-extension/README.md) adds artist engrams and mix settings to the Generate tab.
It bundles the upstream MOSS-TARD nodes for Python ComfyUI and also supports the loader in this server.
