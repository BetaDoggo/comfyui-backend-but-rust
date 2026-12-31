# SwarmUI backend

A server that speaks ComfyUI's API, so SwarmUI can use this engine as a normal ComfyUI backend. It has two engines:
**native** generates with the models in the [support matrix](../docs/per-gpu-support.md), and **mock** returns placeholders,
for development without a GPU.

Keep a real ComfyUI backend beside it for everything else. Anything the engine can't do is refused with an error, not
ignored.

## Let SwarmUI start it

The comfy-rust extension in [`swarm-extension/`](swarm-extension) adds a **comfy-rust Self-Starting** backend, which SwarmUI
starts and stops by itself, with SwarmUI's own model folders.

1. Build the server with [`build.bat`](../build.bat), or [`build.sh`](../build.sh) on Linux. SwarmUI doesn't build it, so
   run it again after pulling changes.
2. Stop SwarmUI, then link the extension into it, from the SwarmUI folder. On Windows, in `cmd`:

   ```bat
   mklink /J src\Extensions\ComfyRustBackend "C:\path\to\repo\swarm backend\swarm-extension"
   ```

   On Linux:

   ```bash
   ln -s "/path/to/repo/swarm backend/swarm-extension" src/Extensions/ComfyRustBackend
   ```

3. Start SwarmUI, which builds the extension.
4. In Server, Backends, add **comfy-rust Self-Starting**. Set Start Script to the full path of
   [`selfstart.bat`](selfstart.bat), or [`selfstart.sh`](selfstart.sh) on Linux.

[Server flags](#flags) go in ExtraArgs. Restart the backend after changing them. The backend's settings also have Enable Previews, No Quant and Lossy.

On Linux the script looks for CUDA's libraries in `$CUDA_HOME/lib64`, `$CUDA_PATH/lib64` and `/usr/local/cuda/lib64`.

The extension also adds RIFLEx Frequency for MiniMax H3 and [Ideogram Magic Prompt](../docs/MODELS.md#ideogram-46), and
picks the right text encoder for Ming-Image models with `0.2` in their name.

## Start it by hand

On Windows, set `MODELS_ROOT` to SwarmUI's models folder and run [`start-backend.bat`](start-backend.bat). Anywhere:

```bash
cargo run --release -p comfy-server --features native --bin comfy-server -- --engine native --models-root "C:/path/to/SwarmUI/Models"
```

Then in SwarmUI, go to Server, Backends, add **ComfyUI API By URL** and enter `http://127.0.0.1:8188`.

The mock server needs no CUDA:

```bash
cargo run --release -p comfy-server --bin comfy-server-mock -- --models-root "C:/path/to/SwarmUI/Models"
```

`ffmpeg` is needed for video, animated WebP and compressed audio. Put it on `PATH`, or pass `--ffmpeg <path>`.

## Using it with ComfyUI

SwarmUI keeps each model on the backend that has it loaded, but may send the first job to either. Set **Exact Backend ID**
in a preset to pin a model to this one. Both share the GPU's memory.

## Flags

`--help` lists every flag. The ones for speed and memory work as in the [CLI](../docs/USAGE.md#speed-and-memory):
`--reserve-vram`, `--max-pinned-ram`, `--no-quant`, `--lossy`, `--fp16-shortcuts`, `--no-fp16-shortcuts`,
`--override-attention` and `--legacy-offload`.

| Flag | Meaning |
|---|---|
| `--models-root <dir>` | The models folder. Repeatable. Use the one SwarmUI uses, so names match |
| `--extra-model-paths-config <file>` | A ComfyUI `extra_model_paths` file |
| `--listen`, `--port` | The address, `127.0.0.1` and `8188` by default |
| `--live-previews` | Show previews while sampling |
| `--max-side 2048` | The largest picture allowed, as the side of a square |
| `--max-frame-batch-mib 4096` | The largest batch of pictures or video frames in RAM. A bigger one is an error |
| `--max-history 1000` | How many finished jobs to remember |
| `--sol3`, `--spark` | [Sparse attention](../docs/MODELS.md#sparse-attention) on every MiniMax H3 video. SwarmUI's Use Sparse Attention is refused while one is on |
| `--prune-refs`, `--ref-kv-refresh` | Cheaper [H3 references](../docs/MODELS.md#reference-pictures-and-keyframes) |
| `--h3-compact`, `--no-h3-compact` | Always or never save VRAM on [H3's NVFP4 file](../docs/MODELS.md#pi-h3-on-the-rtx-2060) |
| `--fp4-yolo` | Anima's [FP4 tests](../docs/MODELS.md#fp4-weights-test), with worse pictures |
| `--canvas-dir <folder>` | The [node editor](#comfy-workflow-tab) |

`RUST_LOG=debug` logs every node, and `PROFILE=1` prints stage timings.

## GPU calibration

Make a profile with the [CLI](../docs/USAGE.md#gpu-calibration), then add
`--gpu-profile "/absolute/path/to/gpu-profile.json"`, and `--auto-attention` or `--auto-fp16-shortcuts` if you want them.
Restart the backend. `--auto-attention` can't be combined with `--fp4-yolo` or `--override-attention`.

## Comfy Workflow tab

SwarmUI's Comfy Workflow tab can show the [comfy-canvas](https://github.com/BetaDoggo/comfy-canvas) node editor. Put a
checkout in `ref/comfy-canvas` and the start scripts use it, or pass its `web` folder with `--canvas-dir`. Without it the
tab says that loading failed, and generating isn't affected.

The editor offers only nodes the engine can run. The rest are in [Nodes that could be added](docs/NODES_TO_ADD.md). With
several Comfy backends, SwarmUI shows the page of the first one running. The `SwarmInput*` nodes work. Pictures show in the
editor, but videos and sound from the `SwarmSave*WS` nodes don't.

ComfyUI's simple nodes, for numbers, text, maths, switches, colours and masks, work with a few differences: a wrong regular
expression is an error, `StringFormat` takes plain names only, and `PreviewAny` shows the size of a picture or latent
instead of its values.

## Text generation

The server answers a part of OpenAI's API, for prompt expanders and chat. `GET /v1/models` lists the text encoders that can
write, and `POST /v1/chat/completions` replies. See [Models](../docs/MODELS.md#text-generation) for which encoders and how
fast.

In SwarmUI, the [Expand Prompt extension](promptexpand-extension/README.md) uses it, and finds the server by itself. Other
clients need the server's address. Pick the encoder your image model uses, so it doesn't have to be loaded again.

The defaults are ComfyUI's: `temperature` 0.7, `top_k` 64, `top_p` 0.95, `min_p` 0.05, `repetition_penalty` 1.05, and 1024
tokens. `"chat_template_kwargs": {"enable_thinking": true}` lets the Qwen3.5 9B think first.

Refused: `stream`, pictures, `tools`, `stop`, `n` above 1, `frequency_penalty` and JSON `response_format`.

## TIPO

`POST /tipo` expands booru tags with [TIPO v2.1](../docs/MODELS.md#tipo). `GET /tipo` lists the models.

| Field | Default | |
|---|---|---|
| `model`, `prompt` | - | Required |
| `caption` | `false` | Write a caption after the tags |
| `length` | `long` | `very_short`, `short`, `long` or `very_long` |
| `aspect_ratio` | - | Width over height |
| `max_tokens` | 512 | |
| `seed` | random | |
| `temperature`, `top_k`, `top_p`, `min_p`, `repetition_penalty` | 0.5, 80, 0.95, 0.05, 1.17 | |

It answers with `text`, the whole expanded prompt, `tags`, the new ones alone, `caption`, `finish_reason` and `usage`.

## For other API clients

* Use model names as the server lists them. Absolute paths and `..` are refused.
* Uploads can be up to 100 MiB, and other requests 512 MiB.
* A full queue returns HTTP 429, and a `prompt_id` that is already in use 409.
* `POST /interrupt` stops the running prompt, or the one given in `prompt_id`.

## Freeing memory

Models stay in VRAM until something needs the room. `POST /free` with `{"free_memory": true}` moves them to RAM, so the
next picture starts quickly, and `{"unload_models": true}` drops them. With `--legacy-offload` this also happens after 5 minutes idle; `IDLE_RELEASE_SECS` changes that, and 0 turns it
off.

## For contributors

| Path | What it is |
|---|---|
| `crates/engine-api/` | The `Engine` trait and its requests |
| `crates/comfy-server/` | The server: ComfyUI's protocol, the node graph and the mock engine |
| `crates/native-engine/` | The real engine, behind the `native` feature |
| `*-extension/` | SwarmUI extensions, each with its own README but `swarm-extension/` |
| `tools/` | Scripts that generate the node catalog and COMPATIBILITY.md |

* [Input mapping](docs/INPUT_MAPPING.md): what SwarmUI sends and what the engine receives
* [Adding models](docs/ADDING_MODELS.md): how to add a model family
* [Compatibility](docs/COMPATIBILITY.md): whether the server takes each SwarmUI parameter
* [Testing](../docs/TESTING.md): the tests, and checking against a live SwarmUI
