# Testing against ComfyUI and SwarmUI

How to set up a machine to check this engine against real ComfyUI and SwarmUI, from nothing. The
[README](../README.md#quick-start) covers building and the models folder. This page covers everything else.

The checks, cheapest first:

| Check | Needs | Command |
|---|---|---|
| All CPU checks, including the mock server | Rust | `cargo test-cpu` |
| CLI parsing and validation, prompt tokens, samplers, latent operations, variation noise, Anima cache and LoRA state, file parsing and build-cache checks | Rust | `cargo test --locked -p diffusion-host-tests` |
| Server on the mock engine | Rust | `cargo test -p comfy-server -p swarm-engine-api` |
| CPU checks including synthetic audio, video and animated WebP round trips | Rust, FFprobe and FFmpeg with `-display_rotation`, MPEG-4, libx264, AAC and `libwebp_anim` | `cargo test-cpu -- --include-ignored` |
| Native request mapping and checkpoint detection without a GPU | CUDA build and runtime libraries | `cargo test --release --locked -p native-engine --lib -- --skip tests::a_panic_unloads_and_unpoisons_the_generator` |
| Full engine tests including prompts and sparse attention against ComfyUI's recorded output, and the native engine's request mapping | The CUDA build and a GPU | `cargo test --release` |
| One model against ComfyUI, tensor by tensor | Checkpoints and a ComfyUI to run | A `tools/*_ref.py` script, then `diffusion --dump`, then a `*_cmp.py` script |
| SwarmUI end to end | A SwarmUI install | A separate SwarmUI instance pointed at `comfy-server` |

### Fixed-seed backend regression

After a native release build, `python tools/gpu_regression.py` starts a disposable loopback server on a
free port. The default run uses the mock engine and synthetic catalog entries. It checks job submission,
PNG output, history, interruption and recovery. It never starts SwarmUI or changes its settings.

For an opt-in GPU run, use an Anima checkpoint with its corresponding encoder and VAE. Set `MODELS_ROOT`
or pass `--models-root`, and supply paths relative to their respective catalog folders. For example,

```bash
python tools/gpu_regression.py --native --dit anima/anima-preview.safetensors --te qwen_3_600m.safetensors --vae qwen_image_vae.safetensors
```

This runs a fixed-seed lighthouse prompt cold, warm and after unloading. Optional `--lora NAME` tests an
adapter and its removal. `--alternate NAME` switches to another compatible Anima checkpoint and back.
`--interrupt` cancels a running job and tests recovery. The script checks exact PNG bytes, including for
an optional `--reference FILE`. On a different build or GPU, a mismatch alone does not establish a defect.
Device-wide peak memory readings require `nvidia-smi`. The disposable output directory is removed at exit.

### Host checks

Run `cargo test-cpu` inside the repository so Cargo finds the alias in [the workspace config](../.cargo/config.toml).
The FFmpeg round trips are opt-in. The CLI test probes and decodes a synthetic stereo WAV and checks
each channel. The host audio tests compare resampled values with the previous dense filter and check
a 44,101 Hz source at 32,000 Hz. The WebP tests encode synthetic frames with both lossy and
lossless settings, decode the first frame and check that partially transparent pixels retain their alpha.
On a build machine with the CUDA toolkit and no visible device, set `CUDA_ARCH`
to the target GPU's compute capability before building the native tests. The skipped generator recovery test needs
an actual CUDA device.

The mock-server tests run oversized repeat, scale and frame-rate conversion requests under a 1 MiB
frame limit. They check the error recorded in history and run a valid boomerang job on the same worker.
Unit tests cover empty input, cancellation, byte and floating-point frames, and frame order.

The server tests also check image resizing against `tests/latent_ops_golden.json`. They convert the
recorded channel-first tensors to interleaved image batches and compare nearest-exact, bilinear,
area and bicubic outputs. This check does not cover Lanczos or GPU execution.

The host target includes the engine source modules and the original golden tests directly. It checks transfer bounds,
pixel counts, legacy block placement and DynamicVRAM budgeting between driver polls. It runs the build script's cache
and kernel inventory tests without invoking nvcc. The parser and header cache tests use synthetic files, including
a same-size replacement with preserved modification time on Unix. The CLI tests exercise prompt ordering, seed
rollover, numbered output paths, dump round trips, LoRA argument parsing, H3 sparse settings and the decoded
frame layout. H3 tests compare the CLI and server video and audio dimensions across the node's video range.
They also exercise context window placement, blending and FreeNoise. Native detector tests check reclassification after replacing a synthetic text encoder.
Calls into the driver fail immediately on this target. The server tests bind temporary loopback ports.
The CUDA suite also checks pitched copies between streams with pinned and pageable host buffers.

Every test image must be safe: scenery or objects with no people. See [AGENTS.md](../AGENTS.md#rules).

## What to install

| Piece | Where | Used for |
|---|---|---|
| This repository, built | See the [README](../README.md#quick-start) | Everything |
| `ref/comfy-kitchen` | At the pinned commit, see the [README](../README.md#quick-start) | The CUDA build (CUTLASS and FlashAttention-2) |
| A models folder in SwarmUI's layout | Anywhere, named by `MODELS_ROOT` | The CLI, the server and the reference scripts |
| SwarmUI with its bundled ComfyUI | Its own folder, named by `SWARM_DIR` | Most reference scripts, and the live tests |
| `ref/ComfyUI` with `ref/venv` | Inside this repository | The older reference scripts |

`ref/`, `refout/` and `prof/` are gitignored, so nothing there is committed.

### SwarmUI

Install [SwarmUI](https://github.com/mcmonkeyprojects/SwarmUI) normally, with its ComfyUI backend, and launch it once
so it builds. Its installer puts the pieces this page uses at:

| Path, inside the SwarmUI folder | What it is |
|---|---|
| `dlbackend/comfy/ComfyUI` | SwarmUI's copy of ComfyUI, with SwarmUI's own nodes |
| `dlbackend/comfy/python_embeded/python.exe` | The Python that runs it, with torch, `comfy_kitchen` and `comfy_aimdo` installed |
| `src/bin/live_release/SwarmUI.dll` | The built server, for starting a separate instance |
| `Data/Settings.fds`, `Data/Backends.fds` | The install's own configuration. Don't edit these for tests |

Point its model root at the same folder as `MODELS_ROOT`, so model names match between SwarmUI, ComfyUI and this
engine.

### `ref/ComfyUI`

Some older scripts load a plain ComfyUI checkout from `ref/ComfyUI`, run with a virtual environment in `ref/venv`:

```bash
git clone https://github.com/comfyanonymous/ComfyUI ref/ComfyUI
```

```bash
python -m venv ref/venv
```

Install a CUDA build of PyTorch into `ref/venv`, then `ref/ComfyUI/requirements.txt`. This checkout falls behind: it
lacks the newer models and SwarmUI's nodes, which is why newer scripts use SwarmUI's copy instead.

## Environment variables

| Variable | Meaning |
|---|---|
| `MODELS_ROOT` | The models folder. The CLI, `start-backend.bat` and most reference scripts read it |
| `SWARM_DIR` | The SwarmUI folder. Scripts that use SwarmUI's ComfyUI read it, and stop with a message when it isn't set |
| `COMFY_DIR` | A different ComfyUI, in place of SwarmUI's or `ref/ComfyUI` for every script, such as one with a model only an unmerged ComfyUI branch has (`tools/h3_image_ref.py`, `tools/ideogram_ref.py`). Leave it unset otherwise |
| `CUDA_ARCH` | The GPU architecture to build for, such as `120`. By default it's the one of the GPU found, or `120` when none is |
| `PROFILE=1`, `RUST_LOG=debug` | Stage timings, and per-node server logs |

Set them once for your Windows user, so every new terminal has them:

```bash
setx MODELS_ROOT "<models folder>"
```

```bash
setx SWARM_DIR "<SwarmUI folder>"
```

The scripts read these through [`tools/comfy_env.py`](../tools/comfy_env.py), which also sets up `comfy_aimdo` for the
ones that need ComfyUI's dynamic memory path. `cfg_ref`, `latent_ops_ref`, `partial_ref` and `swarm_prompt_ref` also
take the SwarmUI folder as their first argument, in place of `SWARM_DIR`.

## Checking GPU calibration

Run `cargo test --release -p diffusion --test gpu_profile -- --ignored --nocapture` with a CUDA GPU.
This runs the [synthetic benchmark](USAGE.md#gpu-calibration) and a projection with known output before and
after loading a test profile. The test favours one verified alternative to exercise dispatch even if the default
wins on this GPU. It needs no models. For end-to-end comparisons use the same seed and warm model with and
without the profile. Check tile selection alone for identical output before testing optional precision changes.

## Comparing ComfyUI and the native server

Build the release CLI and native server first. Use Python 3.12–3.14 with venv, pip and Git. From the repository root:

```bash
python3 tools/compare_backends.py setup
python3 tools/compare_backends.py check --cases anima --profile prof/my-gpu.json
python3 tools/compare_backends.py run --cases anima --profile prof/my-gpu.json --both-orders
```

Use `python` on Windows. Replace the profile with your [calibration file](USAGE.md#gpu-calibration) or omit
`--profile` to calibrate locally before starting the servers. Set `CUDA_PATH` or `CUDA_HOME` if the native
binaries need the CUDA libraries on Linux. Stop other GPU workloads first.

`setup` fetches [upstream ComfyUI](https://github.com/Comfy-Org/ComfyUI/commit/b1236404b5548be324833da7504bf4152eface82)
at a pinned revision and installs CUDA PyTorch and upstream requirements in a dedicated venv under
`ref/compare`. An existing directory is never overwritten. To create another install, pass the same new
`--install PATH` to all commands. Python packages can change over time. Inspect `packages.txt` in each result.
No models are downloaded or copied. The model root follows the CLI benchmark's `--models`, `MODELS_ROOT`,
`SWARM_DIR` and `data/bench-models.txt` settings. Each server gets the same three directories through
`--extra-model-paths-config`. Logs and manifests contain local paths and the profile includes a device UUID.

`check` starts the two servers separately on temporary loopback ports, verifies the CK and profile log messages
and checks the workflow inputs against each node schema. It does not generate images. `run` does those checks
and generates PNGs. Both commands default to the following cases. Use `--cases` to select a subset.

| Case | Model |
|---|---|
| anima | Anima Turbo v1.2. ComfyUI runs it in fp16, Rust quantizes it to int8 |
| anima-int8 | The same model, with an [int8 file](https://huggingface.co/Bedovyy/Anima-INT8) for ComfyUI |
| krea | Krea 2 Turbo: `krea2_turbo_int8_convrot`, `qwen3vl_4b`, `qwen_image_vae`, 1024×1024, 8 steps, `euler`, `simple` |
| ideogram | Ideogram 4.6 |
| moss | MOSS Image Base |

[Speed compared with ComfyUI](SPEED.md) has the results, the measured cases' files and settings, and how the times are
taken.

Each backend gets a separate process per case. The default excludes the first two images, then takes the median
of five warm requests. Adjust with `--warmups` and `--runs` (at least one and three respectively, up to twelve
combined). ComfyUI runs first unless `--first rust` is set. Order alternates across cases. For publication,
`--both-orders` repeats each pair in reverse order with fresh processes and pools the warm observations before
taking the median. All timed samples count, including slow runs. Ratios above one favour Rust.

Each output must decode at the right size, have nonconstant pixels and differ from previous images in the same pass.
Inspect the images before publishing.

The script stops on errors or timeouts. On Linux it also stops below 1 GiB available RAM or above 2 GiB of
system-wide swap writes since starting a server. Smaller swap activity is recorded per request.

Under `prof/compare/`, each timestamped run keeps commands, per-request graphs, system info, logs, PNGs,
timings, pixel hashes and GPU samples when nvidia-smi is available. `results.json` and `table.md` summarize
completed pairs. A failed run records `failure.json` and exits unsuccessfully, saying which memory limit was
hit if the guard stopped it. Run the host checks with `python3 tools/test_compare_backends.py`.

## Benchmarking the Rust CLI

[bench.py](../tools/bench.py) runs the release CLI directly with Python 3.9+ and the standard library.
Run from the repository root. On Linux use `python3` if that's the name of Python on your system.
Build the CLI with `cargo build --release` and set `MODELS_ROOT`. Each run gets a new name.

```bash
python tools/bench.py list
python tools/bench.py run before --check
python tools/bench.py run before
# Change the code and rebuild, or point --binary at another release executable.
cargo build --release
python tools/bench.py run after
python tools/bench.py compare before after
```

The default cases are **anima** and **moss**, in that order. Each starts one process, generates a first image
and then repeats the same prompt and seed three times with the model loaded. The prompt cache can hit.
Every case uses a lighthouse scene, seed 42, CFG 1, one loader thread, a single image per batch and int8
attention with the engine's normal per-block exceptions.

| Case | Checkpoint | Square size | Steps | Sampler / scheduler | Pinned RAM cap |
|---|---|---:|---:|---|---:|
| `anima` | Anima turbo v1.2, quantized on load | 1024 | 6 | er_sde / simple | 4096 MiB |
| `moss` | MOSS Image base int8 ConvRot | 768 | 8 | euler / simple | 6144 MiB |
| `ideogram` | Ideogram 4.6 int8 ConvRot | 1024 | 12 | euler / ideogram46 | 6144 MiB |
| `h3` | MiniMax-H3-Image pruned NVFP4 | 1024 | 6 | euler / simple | 4096 MiB |
| `h3-edit` | Same H3 file, with a reference picture | 1024 | 6 | euler / simple | 4096 MiB |

Pick one or more cases by name. The benchmark follows the CLI's GPU default for every case.
Pass `--fp16-shortcuts` or `--no-fp16-shortcuts` to pin the precision across runs. When comparing
Turing builds from before and after the default changed, pass `--fp16-shortcuts` on both builds.
H3 can take several minutes and put pressure on RAM.
For edits use the same reference on both builds, such as the lighthouse saved in the first run.

```bash
python tools/bench.py run short anima --runs 5
python tools/bench.py run capped moss ideogram --max-pinned-ram 4096
python tools/bench.py run generation h3 --runs 1 --profile
python tools/bench.py run edit h3-edit --image prof/bench/before/anima/out_0.png --runs 1
```

`--check` prints the files the runner found without starting inference. Model roots are tried in order of
precedence from `--models PATH`, `MODELS_ROOT`, `SWARM_DIR/Models`, a local path written on one line in
the ignored file `data/bench-models.txt`, then `models/`. The [presets](../tools/bench.py) specify exact filenames.
They read the files in place. `--binary PATH` selects another CLI supporting the same flags and timing logs.
The runner clears an inherited `PROFILE` unless `--profile` is given.

### Reading a comparison

* **First image** measures process launch through the first PNG save, including model loading. The OS file
  cache may already be warm. The runner never clears it.
* **Warm image** is the median time between subsequent PNG saves, including sampling, decoding and writing.
  **First sampling** and **warm sampling** use the CLI's sum of evaluation times for the corresponding images.
* **Steady eval** takes the median evaluation time after the first evaluation of each warm image, then the
  median across those images. This separates sustained denoising from the initial cost of placing weights.
* **Time delta** is the percentage change relative to the first build. Negative means faster.
  Keep other GPU workloads idle. Repeat in reverse order if differences are small or the warm range is wide.
  Timing warnings keep every sample in the report.
* **PNGs** compares SHA-256 across all images in both runs. A changed PNG needs inspection, since even a
  change to PNG compression can affect the bytes. Comparisons require the same cases, order, settings,
  reference hash and model filenames, sizes and modification times. Weight files aren't hashed, to avoid
  warming the file cache. GPU and driver changes trigger a warning when detected.

Each `prof/bench/NAME/` holds a `report.json` with the executable hash, commands, per-image timings and
PNG hashes, plus each case's prompts, PNGs, CLI log and optional `nvidia-smi` samples in `gpu.csv`.
A run interrupted between cases leaves `partial.json` and can't be compared as a complete run.
The report includes block residency, peak backend pin reservations and, where logged, transfer volume,
prompt, reference and decode times. `--profile` includes stream waits where the model reports them.
GPU clocks, temperature and memory use are device-wide samples once a second. Linux swap writes count
all processes, including writes to compressed swap. The pin cap only limits the engine's page-locked RAM.
Run `python tools/test_bench.py` to test the runner without CUDA or checkpoints.

## Which ComfyUI each script uses

Each script's docstring gives its usage. Run the ones on SwarmUI's copy with SwarmUI's `python_embeded/python.exe`, and
the ones on `ref/ComfyUI` with `ref/venv/Scripts/python.exe`.

| ComfyUI | Scripts |
|---|---|
| SwarmUI's, through `SWARM_DIR` | `birefnet_ref`, `flux2_vae_ref`, `h3_ref`, `h3_image_ref`, `krea_image_ref`, `lora_ref`, `ming_ref`, `pih3_ref`, `pixal3d_ref`, `qwen21_ref`, `relayvsr_ref`, `seedvr_ref`, `sensenova_ref`, `snapref_ref`, `snapref_moss_ref`, `isnetis_ref`, `textgen_ref`, `triposplat_ref` |
| SwarmUI's, through `SWARM_DIR` or the first argument | `cfg_ref`, `latent_ops_ref`, `partial_ref`, `swarm_prompt_ref` |
| `ref/ComfyUI` | `anima_ref`, `moss_ref`, `ref_dump` (Krea 2), `sampler_ref`, `sd_ref`, `te_hidden`, `te_l0`, `chk_dtypes`, `chk_te` |
| None: the model's own code from its Hugging Face repository | `nemotron_image_ref` (Nemotron-Labs-Image; run with SwarmUI's Python, which has torch and transformers), `beers_ref` (Beers-CPT; run with a Python that has transformers 4.57, as the model's `requirements.txt` pins: SwarmUI's has a newer one the model's code doesn't load with), `dreamlite2_ref` (DreamLite2: a checkout of github.com/bytedance/DreamLite2, given with `--repo` or `DREAMLITE2_DIR`; run with a Python that has diffusers 0.36 and transformers 5.16.1 or newer), `wegen2_ref` (WeGen2: the `wegen2` package from a checkout of github.com/WeChatCV/WeGen2, given with `--code`, on the weights of the converted file; run with SwarmUI's Python), `tipo_ref` (TIPO v2.1: the `modeling_kohaku.py` that comes with its weights, loaded by transformers from the model's folder; run with SwarmUI's Python) |
| None: NVIDIA's `nvvfx` package | `nvidia_vsr_ref` (RTX Video Super Resolution; run with a Python that has torch and `nvidia-vfx`, such as SwarmUI's after `pip install nvidia-vfx --extra-index-url https://pypi.nvidia.com`) |
| None: the model's own code from its GitHub repository | `steppe_ref` (Steppe and AyVAE; run with a Python that has a CUDA PyTorch, safetensors and Pillow, and point `STEPPE_DIR` at a checkout of github.com/tensorforger/ComfyUI-Steppe; checked against version 2.1.0) |
| None: the node's own code from its Hugging Face repository | `refrain_ref` (Refrain; run with a Python that has a CUDA PyTorch, safetensors and Pillow, on a `--dump` of the engine, and give it the node pack's folder) |
| Any recent one, through `COMFY_DIR` or `SWARM_DIR` | `swarm backend/tools/snapshot_simple_nodes.py`, which records ComfyUI's simple nodes for the server's `simple_nodes` test. Run it with that ComfyUI's Python; it needs no GPU |
| None: they compare, inspect or write files | Every `*_cmp.py` except `qwen21_cmp`, `compare.py`, `psnr.py`, `glb_preview.py`, `st_header.py`, `h3_refiner_check`, `lora_formats` |

`pih3_ref` also needs [ComfyUI-piFlow](https://github.com/Lakonik/ComfyUI-piFlow), cloned to `ref/ComfyUI-piFlow` or
wherever `PIFLOW_DIR` points; it imports the nodes itself, so they needn't be installed in SwarmUI's ComfyUI. Compare its
output with `tools/h3_cmp.py`. `h3_ref --ref-image`, `--ref-video`, `--ref-video-sound` and `--ref-audio` add references through `MiniMaxH3ReferenceToVideo`, and need `ffmpeg` and `ffprobe` on `PATH` for a video. `qwen21_cmp` imports SwarmUI's ComfyUI. `sparse_attn_ref` and `te_q` need `comfy_kitchen`, which SwarmUI's Python has. `sol3_ref` needs a CUDA PyTorch with Triton (`triton-windows` on Windows) and [sol3_attn](https://github.com/FofGofx/sol3) at the commit its docstring names, which SwarmUI's Python doesn't have. `spark_reblock_ref` needs a CUDA PyTorch with Triton and a checkout of [Spark-H3](https://github.com/zechengtang/Spark-H3) in `SPARK_H3`; its docstring gives the steps.
`ideogram_ref` needs a ComfyUI with Ideogram 4.6 (PR 18322), which SwarmUI's copy has had since December 2026; with an
older one, fetch the PR into a worktree of `ref/ComfyUI` (`git fetch origin pull/18322/head:pr-18322`, then
`git worktree add ../ComfyUI-ideogram46 pr-18322`) and point `COMFY_DIR` at it. Compare its output with
`tools/ideogram_cmp.py`, after the engine's `--ideogram --dump`.
`comfy_bench.py` benchmarks a running ComfyUI over HTTP.

## Golden files

The tests under `tests/` compare against JSON files recorded from ComfyUI's own code, on mock models, so they need no
checkpoint. Regenerate one when ComfyUI changes the code it records:

| Golden file | Recorded by |
|---|---|
| `tests/sampler_golden.json` | `tools/sampler_ref.py` |
| `tests/partial_golden.json` | `tools/partial_ref.py` |
| `tests/cfg_golden.json` | `tools/cfg_ref.py` |
| `tests/latent_ops_golden.json` | `tools/latent_ops_ref.py` |
| `tests/sparse_golden.json` | `tools/sparse_attn_ref.py` |
| `tests/sol3_golden.json` | `tools/sol3_ref.py`; `tests/sol3_attn_match.rs` skips until it is recorded |
| `tests/swarm_tokens_golden.json` | `tools/swarm_prompt_ref.py` |

Each script writes a `source` key into its file through `tools/golden_source.py`: the script, and the commit of the
ComfyUI (and SwarmUI) checkout or the version of the package it ran, with `+dirty` for uncommitted changes. Compare it
with the previous file's to see what moved the numbers. Files recorded before that have no `source` key, so what they
came from wasn't recorded. Write the JSON from Git Bash or with the script's own output path: PowerShell 5.1's `>`
writes UTF-16 or a byte-order mark, and the tests can't read either.

## Comparing one model with ComfyUI

For Anima, pass the same `--dit`, `--te` and `--vae` file paths to `tools/anima_ref.py` and the CLI.
Match the prompt, seed, size, steps, sampler, scheduler and CFG. Use a single image at CFG 1 first so
ComfyUI cannot batch the positive and negative branches together in the block dumps.

```bash
python tools/anima_cmp.py refout/anima/ref.safetensors refout/anima/ours.safetensors
```

`final_out` compares the first prediction before unpatching. `samples_model` compares final latents at
sampler scale. For older reference dumps the comparator needs `COMFY_DIR` or `ref/ComfyUI` to convert
the raw samples with `Wan21.process_in`. It skips the last block if the reference lacks the block index.
Only compare matching indices, since Anima-Gem has more blocks than base Anima.

When refreshing sampler results, check the names against `src/samplers.rs` before replacing the golden
file. Check the sampler lists in the server's
`stock_schemas.json` fixture against the same checkout when the upstream list changes.

Each model family has a script that runs ComfyUI's pipeline headless and dumps its tensors, and the CLI's `--dump` writes
the same tensors from this engine. A compare script then reports where they part. For MOSS Image:

```bash
ref/venv/Scripts/python.exe tools/moss_ref.py refout/moss "a stone lighthouse on a sea cliff at dawn, no people" --seed 42 --steps 20 --cfg 4
```

```bash
target/release/diffusion.exe --moss -p "a stone lighthouse on a sea cliff at dawn, no people" --seed 42 --steps 20 --cfg 4 --dump refout/moss/ours.safetensors
```

For a bf16 checkpoint, pass it as `--dit` to both, and add `--no-quant` to the engine's run to compare the bf16 path.

```bash
python tools/moss_cmp.py refout/moss/ref.safetensors refout/moss/ours.safetensors
```

The other families follow the same pattern with their own `*_ref.py` and `*_cmp.py`; check each docstring for the
arguments. SD 1.x and SDXL compare in the reference script itself: run the engine first with `--dump`, then pass its dump
and picture to `tools/sd_ref.py` with `--compare`, using the same prompt, seed, size and sampler:

```bash
target/release/diffusion.exe --sdxl --no-quant --attention flash --seed 1 --scheduler normal -p "no humans, scenery, a lighthouse on a rocky coast at sunset" --negative "blurry, low quality" -o refout/sd/ours.png --dump refout/sd/ours.safetensors
```

```bash
ref/venv/Scripts/python.exe tools/sd_ref.py refout/sd/comfy "$MODELS_ROOT/Stable-diffusion/sd_xl_base_1.0.safetensors" "no humans, scenery, a lighthouse on a rocky coast at sunset" --seed 1 --compare refout/sd/ours.safetensors refout/sd/ours.png
```

[AGENTS.md](../AGENTS.md#comparing-with-comfyui) covers how to judge the result. Compare tokens and hidden
states before PSNR, warm runs against warm runs, and `int8` against `flash` attention first.

## Testing in SwarmUI

Test against a separate SwarmUI instance, so the real install's settings and backends are never touched. Only run live
tests when asked.

1. **Start `comfy-server`** with the native engine and the same models folder as SwarmUI:

   ```bash
   cargo run --release -p comfy-server --features native --bin comfy-server -- --engine native --port 8188 --models-root "<models folder>"
   ```

2. **Write the instance's configuration** to a temporary folder. Write the `.fds` files without a BOM: a BOM makes
   SwarmUI reset them to defaults. In `.fds` values, `\s` stands for a backslash, so `C:\models` is written `C:\smodels`.
   `Settings.fds`:

   ```yaml
   Paths:
   	ModelRoot: <models folder, with \s for each backslash>
   Metadata:
   	ModelMetadataPerFolder: false
   IsInstalled: true
   ```

   `ModelMetadataPerFolder: false` is needed while the main SwarmUI is running, because the second instance can't open
   the shared model metadata database, and models then lose their class. `Backends.fds`, with tabs for indentation:

   ```yaml
   0:
   	type: comfyui_api
   	title: comfy-rust
   	enabled: true
   	settings:
   		Address: http://127.0.0.1:8188
   ```

3. **Start the instance** from the SwarmUI folder, after `comfy-server` is listening (or call `RestartBackends` later):

   ```bash
   dotnet src/bin/live_release/SwarmUI.dll --data_dir <tmp> --settings_file <tmp>/Settings.fds --backends_file <tmp>/Backends.fds --port 7872 --launch_mode none
   ```

4. **Generate** in the browser at `http://127.0.0.1:7872`, or through SwarmUI's API: `POST /API/GetNewSession` returns a
   `session_id`, `POST /API/GenerateText2Image` generates, and `POST /API/ComfyGetGeneratedWorkflow` returns the ComfyUI
   graph SwarmUI would send, without running it. Each takes JSON with the `session_id` and SwarmUI's parameter names.

Things the mock tests can't show, which only a live SwarmUI does:

* SwarmUI sends `CheckpointLoaderSimple`, not `UNETLoader`, for anything in `Stable-diffusion/`, and picks it by folder
  alone.
* Which nodes and inputs each SwarmUI parameter produces. `swarm backend/tools/probe_swarm_params.py` records that for
  [COMPATIBILITY.md](../swarm%20backend/docs/COMPATIBILITY.md#regenerating). It expects SwarmUI on port 7801.
* Keep `AutoUpdate` false on any self-starting ComfyUI backend used for testing, so a test doesn't update the install.

To capture what SwarmUI sends for a new model, see [Adding a new model](../swarm%20backend/docs/ADDING_MODELS.md).
