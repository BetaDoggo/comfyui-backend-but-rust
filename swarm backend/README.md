# SwarmUI backend

A server that speaks ComfyUI's API, so SwarmUI can use this engine as a normal ComfyUI backend. It has two engines:
**native** generates with the models in the [support matrix](../docs/per-gpu-support.md), and **mock** returns placeholders,
for development without a GPU.

Keep a real ComfyUI backend beside it for everything else. Anything the engine can't do is refused with an error, not
ignored.

## New installation and updates

[Install SwarmUI and the backend together](../README.md#install-swarmui-and-the-backend-together) creates
separate `SwarmUI` and `comfy-rust` checkouts. If you run the installer from a backend checkout,
you can choose to link it instead. Keep that checkout in place. Updates then apply to that shared backend.

Setup installs the .NET 10 SDK locally if needed and offers
a desktop shortcut. It configures SwarmUI for local access with the Rust backend. No Python ComfyUI install
is needed. On first launch, give SwarmUI time to build and open the browser.

When sharing an existing models folder, SwarmUI may create missing subfolders. Model metadata is stored
in the new instance's data folder. Changes you make to the model files themselves affect everyone using them.

If setup stops during a download or build, run the same installer again and enter the same installation
folder to retry. Once setup completes, stop SwarmUI before running `Update.bat` or `./Update.sh` in that
folder to pull both projects and rebuild the backend. Start SwarmUI again with the Start script.

## Let SwarmUI start it

The comfy-rust extension in [`swarm-extension/`](swarm-extension) adds a **comfy-rust Self-Starting** backend, which SwarmUI
starts and stops by itself, with SwarmUI's own model folders.

Stop SwarmUI and run the installer from the repository root. It needs the [build tools](../README.md#quick-start)
and SwarmUI's .NET SDK. Give the folder containing `src/SwarmUI.csproj`.

**Windows** (or double-click [install-swarm.bat](../install-swarm.bat))

```bat
install-swarm.bat --swarm-dir "C:\path\to\SwarmUI"
```

**Linux**

```bash
./install-swarm.sh --swarm-dir "/path/to/SwarmUI"
```

Without `--swarm-dir`, setup uses `SWARM_DIR`, looks for a nearby SwarmUI checkout, then asks for the folder if needed.
It builds the programs, checks that the launcher can run the server's help command and links the extension into
`src/Extensions/ComfyRustBackend`. Keep the repository in place.

Start SwarmUI and check **Server → Backends**. On the first start after installation the extension adds the backend if
missing. An existing self-starting backend keeps its settings, including a disabled state. For a custom data folder
or backends file, add the backend manually. See [Using it with ComfyUI](#using-it-with-comfyui) to choose which backend
gets your first job.

| Installer option | Effect |
|---|---|
| `--headless` | Require `--swarm-dir` or `SWARM_DIR` and disable interactive prompts |
| `--download-cuda` | Accept the [CUDA download and license](../README.md#build-only) if the toolkit is missing |
| `--install-ffmpeg` | Check for FFmpeg and install it locally if missing |
| `--dry-run` | Show intended changes without building the server or changing SwarmUI |
| `--skip-build` | Use the existing server under `target/release` |
| `--extension steppe` | Also link Steppe. Repeat for other extensions. `--help` lists their names |
| `--manual-backend` | Skip automatic creation. Add **comfy-rust Self-Starting** under **Server → Backends** yourself |

**Existing copies.** Setup refuses to overwrite another copy or link. With SwarmUI stopped, use `--backup-copy` to
move a standard copy of `ComfyRustBackend` to `SwarmUI/ComfyRustBackend.backup` before linking. An existing backup,
unrecognized files or a link to a different checkout stop migration. Move other conflicting extension folders
outside `src/Extensions` yourself. If SwarmUI still loads an older build, move the corresponding
`src/bin/extensions/SwarmExtensionComfyRustBackend` cache folder aside while SwarmUI is stopped and restart it.

### Unattended installation and updates

With SwarmUI stopped, run from the checkout. On Windows substitute `install-swarm.bat` for `./install-swarm.sh`
and use your Windows path. Setup exits with an error if it needs input. Add `--download-cuda` if you want setup
to fetch missing CUDA tools.

```bash
./install-swarm.sh --headless --swarm-dir "/path/to/SwarmUI" --install-ffmpeg
```

For later updates, stop SwarmUI and use a clean checkout tracking the desired upstream branch.
Use `set GIT_TERMINAL_PROMPT=0` before `git pull` in Windows Command Prompt.

```bash
GIT_TERMINAL_PROMPT=0 git pull --ff-only &&
  ./install-swarm.sh --headless --swarm-dir "/path/to/SwarmUI" --manual-backend
```

Restart SwarmUI after success. This rebuilds in place. Use **Update Backend** for a rollback copy.

### FFmpeg

Video, animated WebP and compressed audio need FFmpeg. Still images work without it. The self-starting backend
can use FFmpeg on `PATH`, SwarmUI's bundled copy or a local install. To choose a specific executable, set
`--ffmpeg "/absolute/path/to/ffmpeg"` in **ExtraArgs**. If no usable copy is found, `--install-ffmpeg`
uses Python and pip to install the `imageio-ffmpeg` wheel into this checkout's `ref/ffmpeg`.

### Updating from SwarmUI

In **Server → Backends**, click **Update Backend** beside **View Logs** on an enabled **comfy-rust Self-Starting**
card. Confirm the shared restart. You need **Manage Extensions** and **Restart Backends** permissions and unlocked
settings. The installer link determines which checkout gets updated. If you use a custom **Start Script**, check that
it launches that checkout. The build runs in SwarmUI's environment, so make the build tools available there even
if your script sets its own CUDA paths.

Setup fetches `origin/master` and requires a clean `master` with no local commits. Finish any jobs first. All enabled
comfy-rust backends using the selected script or the default launcher stop together. If another wrapper runs the
same executable, stop it first. The updater fast-forwards the checkout, rebuilds and requests a restart using each
backend's existing script and settings. The card shows progress. Restart SwarmUI to load changes to the extensions.

The updater saves the previous server executable if available. If the build or launcher check fails, it tries to
restore that executable automatically. Check **Server → Logs** for errors. If a problem appears later, click
**Roll Back** while the backup is available. This restores only the server executable, once. The Git checkout,
extensions, CLI, settings and model files stay as they are. Click **Update Backend** to rebuild the current revision.

For a manual update, stop SwarmUI, pull changes, run [build.bat](../build.bat) or [build.sh](../build.sh) and restart.
Rerun the installer to restore a missing link or request backend creation again.

**Removal.** Remove the backend in **Server → Backends** first, stop SwarmUI, then run the installer with
`--uninstall`. This removes the core and optional extension links pointing to this checkout. It leaves copies,
other backends and model files alone.

### Manual installation

Build with [build.bat](../build.bat) or [build.sh](../build.sh). Stop SwarmUI and run the command for your system
from the SwarmUI folder.

```bat
mklink /J src\Extensions\ComfyRustBackend "C:\path\to\repo\swarm backend\swarm-extension"
```

```bash
ln -s "/path/to/repo/swarm backend/swarm-extension" src/Extensions/ComfyRustBackend
```

Start SwarmUI and add **comfy-rust Self-Starting** under **Server → Backends**.

### Launcher settings

Leave **Start Script** blank to use the linked repository's launcher. A copied extension needs the full path of
[selfstart.bat](selfstart.bat) or [selfstart.sh](selfstart.sh). A path you set takes precedence over discovery.
In **Server → Backends**, edit the comfy-rust card and restart the backend after saving. Existing [server flags](#flags)
in **ExtraArgs** take priority over their matching controls. A custom launcher receives these arguments too.

| Setting | What to choose |
|---|---|
| MemoryPolicy | **Automatic** uses DynamicVRAM and sizes the reserve for the selected GPU. **DynamicVRAM** uses the server's fixed default. **Legacy offload** uses the older block planner. |
| ReserveVRAM | MiB to keep free. Leave at `-1` for the policy default. Raise it if other applications need more VRAM. |
| MaxPinnedRAM | MiB of system RAM the engine can pin. `-1` keeps the launcher default, `0` disables pinning. This doesn't cap total RAM. |
| IdleReleaseSeconds | Release weights to RAM after 300 idle seconds by default. Use `0` to keep them resident or `-1` for the [server policy](#freeing-memory). |
| AdvancedProgress | On by default. Turn off for the standard SwarmUI progress bar without stage labels or time estimates. |
| GPUProfile | Optional absolute path to a [calibration file](#gpu-calibration) for this GPU, without quotes. |
| ProfileAttention | Use the profile's attention recommendation. Leave off to keep the engine defaults. |
| FP16Shortcuts | **GPU default** enables shortcuts on Turing. **From profile** uses a Turing calibration. Explicit enable requires Turing. |

Enable Previews, No Quant and Lossy remain available on the same card.

The launchers look for CUDA 13's cuBLASLt in `CUDA_PATH`, `CUDA_HOME`, standard toolkit locations and `ref/cuda`.
For a custom toolkit, set `CUDA_PATH` in the environment SwarmUI starts from.

The extension also adds RIFLEx Frequency for MiniMax H3 and [Ideogram Magic Prompt](../docs/MODELS.md#ideogram-46), and
picks the right text encoder for Ming-Image models with `0.2` in their name.

## Progress and cancellation

With **AdvancedProgress** enabled, the preview shows the current stage. The current bar can restart as the sampler loads weights,
encodes prompts and then samples. Progress within loading, encoding and decoding depends on the model. These
fractions count work units. The time estimate uses completed jobs on this backend with the same model, dimensions,
steps, batch size and frame count. It adjusts as sampling steps finish. Queue time is excluded. A first run can
show an estimate after several steps. Model changes and extra processing can make it less accurate. Timing
history lives in memory.

Cancel from SwarmUI as usual. Running jobs stop at the next cancellation check. The current GPU operation or
block read can still take time. Legacy streaming can finish an encoder pass before stopping.

## Compatibility checks

On submission the server checks the workflow before it enters the queue. If it refuses a node, a fixed option or
a standard checkpoint or UNet loader, use the reported node ID and input to correct the workflow. Values computed by
other nodes and branches chosen during execution can still fail later. For common failures such as running out of
VRAM or a missing FFmpeg executable, the error includes a suggested next step.

Servers connected by URL also check submissions. For a separate check, call the server directly.

* `GET /compatibility/model?name=...` takes a URL-encoded catalog name including its extension. It returns
  `status` and `message`, plus the family and missing defaults when recognized.
* `POST /prompt/validate` takes the same JSON body as `POST /prompt`. It returns `valid: true` and the output IDs
  on success, or HTTP 400 with `error` and `node_errors`. It creates no job or history entry.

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

For [FFmpeg](#ffmpeg), put it on `PATH` or pass `--ffmpeg <path>` when starting the server by hand.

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
| `--auto-vram` | Reserve 1/32 of GPU capacity, bounded to 256–1024 MiB. Mutually exclusive with `--reserve-vram` and `--legacy-offload` |
| `--idle-release-secs <seconds>` | [Release VRAM](#freeing-memory) after this long without work. Zero disables the timer |
| `--max-frame-batch-mib 4096` | The largest batch of pictures or video frames in RAM. A bigger one is an error |
| `--max-history 1000` | How many finished jobs to remember |
| `--sol3`, `--spark` | [Sparse attention](../docs/MODELS.md#sparse-attention) on every MiniMax H3 video. SwarmUI's Use Sparse Attention is refused while one is on |
| `--prune-refs`, `--ref-kv-refresh` | Cheaper [H3 references](../docs/MODELS.md#reference-pictures-and-keyframes) |
| `--h3-compact`, `--no-h3-compact` | Always or never save VRAM on [H3's NVFP4 file](../docs/MODELS.md#pi-h3-on-the-rtx-2060) |
| `--fp4-yolo` | Anima's [FP4 tests](../docs/MODELS.md#fp4-weights-test), with worse pictures |
| `--canvas-dir <folder>` | The [node editor](#comfy-workflow-tab) |

`RUST_LOG=debug` logs every node, and `PROFILE=1` prints stage timings.

## GPU calibration

In **Server → Backends**, check **GPU_ID** and save your edits. Finish running jobs and close other GPU workloads.
Click **Calibrate GPU** on the enabled backend and confirm. You need the [update permissions](#updating-from-swarmui)
plus **Edit Backends**. SwarmUI stops enabled comfy-rust backends on that GPU, benchmarks the card and restarts them.

The selected backend gets a new **GPUProfile** under SwarmUI's data folder in `comfy-rust/`. Calibration replaces
an explicit `--gpu-profile` in **ExtraArgs** and leaves the old profile file in place. In [launcher settings](#launcher-settings),
turn on **ProfileAttention** to use the attention recommendation. On Turing you can also choose **From profile**
for **FP16Shortcuts**.

For manual setup, make a profile with the [CLI](../docs/USAGE.md#gpu-calibration), then add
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
* `POST /interrupt` stops the running prompt. With `prompt_id`, it cancels only that job, including one still waiting
  in the queue. A cancelled waiting job gets an interrupted history entry without executing its nodes.

## Freeing memory

When switching workflows, the server reuses cached loaders with matching inputs even if their fields arrive in
a different order. Adding an unrelated VAE no longer clears that cache. Replacing a used file can still force a
reload. Switching checkpoints can still evict weights to make room for the next model.

`POST /free` with `{"free_memory": true}` releases weights to RAM. `{"unload_models": true}` drops the models.
The server also requests a VRAM release after a generation fails with a CUDA memory allocation error. It leaves
the failed job in history. Adjust the settings before trying it again.

The [self-starting backend](#launcher-settings) sets an idle release timer for both memory policies. Without
`--idle-release-secs`, the server keeps DynamicVRAM weights available until it needs the room and releases legacy
streaming blocks after five idle minutes. `IDLE_RELEASE_SECS` changes that maintenance interval. Zero disables it.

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
