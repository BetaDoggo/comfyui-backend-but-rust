# Testing against ComfyUI and SwarmUI

How to check this engine, from the quick tests to comparisons with real ComfyUI and SwarmUI. The
[README](../README.md#quick-start) covers building and the models folder. Each script's docstring gives its usage.

Every test image must be safe: scenery or objects with no people. See [AGENTS.md](../AGENTS.md#rules).

| Check | Needs | Command |
|---|---|---|
| Everything on the CPU, with the mock server | Rust | `cargo test-cpu` |
| The same, with audio, video and WebP round trips | FFmpeg with libx264, AAC and `libwebp_anim` | `cargo test-cpu -- --include-ignored` |
| SwarmUI installer in temporary folders | Python and the .NET SDK | `python "swarm backend/tools/test_install.py"` |
| The server on the mock engine | Rust | `cargo test -p comfy-server -p swarm-engine-api` |
| Native request mapping, without a GPU | The CUDA build. Set `CUDA_ARCH` | `cargo test --release --locked -p native-engine --lib -- --skip tests::a_panic_unloads_and_unpoisons_the_generator` |
| Everything, kernels included | The CUDA build and a GPU | `cargo test --release` |
| GPU calibration | A GPU | `cargo test --release -p diffusion --test gpu_profile -- --ignored --nocapture` |
| The server end to end | Nothing, or an Anima checkpoint with `--native` | `python tools/gpu_regression.py` |
| The Long Video tab's Stop | Node.js | `node --test tests/stop.test.cjs`, in its extension's folder |
| The benchmark scripts themselves | Python | `python tools/test_bench.py`, `python tools/test_compare_backends.py` |
| One model against ComfyUI | Checkpoints and a ComfyUI | [Comparing one model](#comparing-one-model-with-comfyui) |
| SwarmUI end to end | A SwarmUI install | [Testing in SwarmUI](#testing-in-swarmui) |

Run `cargo test-cpu` inside the repository, where Cargo finds the alias. It uses recorded outputs and the mock server, and
needs no CUDA toolkit or checkpoints.

`gpu_regression.py` starts a throwaway server and never touches SwarmUI. To run it on the GPU, name an Anima checkpoint and
its files, relative to their model folders:

```bash
python tools/gpu_regression.py --native --dit anima/anima-preview.safetensors --te qwen_3_600m.safetensors --vae qwen_image_vae.safetensors
```

## What to install

| Piece | Where | Used for |
|---|---|---|
| `ref/comfy-kitchen` | At the pinned commit, see the [README](../README.md#build-by-hand) | The CUDA build |
| A models folder in SwarmUI's layout | Anywhere, named by `MODELS_ROOT` | The CLI, the server and the scripts |
| [SwarmUI](https://github.com/mcmonkeyprojects/SwarmUI) with its ComfyUI backend, launched once | Its own folder, named by `SWARM_DIR` | Most reference scripts, and the live tests |
| `ref/ComfyUI` with `ref/venv` | Inside this repository | The older reference scripts |

Point SwarmUI's model root at the same folder as `MODELS_ROOT`, so names match. Its ComfyUI is in
`dlbackend/comfy/ComfyUI`, and the Python that runs it is `dlbackend/comfy/python_embeded/python.exe`.

For the older scripts, clone ComfyUI and make a virtual environment, then install a CUDA build of PyTorch and
`ref/ComfyUI/requirements.txt` into it:

```bash
git clone https://github.com/comfyanonymous/ComfyUI ref/ComfyUI
```

```bash
python -m venv ref/venv
```

## Environment variables

| Variable | Meaning |
|---|---|
| `MODELS_ROOT` | The models folder |
| `SWARM_DIR` | The SwarmUI folder. Scripts that need it stop with a message when it isn't set |
| `COMFY_DIR` | A different ComfyUI for every script. Leave it unset otherwise |
| `CUDA_ARCH` | The GPU architecture to build for, such as `120` |
| `PROFILE=1`, `RUST_LOG=debug` | Stage timings, and per-node server logs |

On Windows, `setx MODELS_ROOT "<models folder>"` sets one for every new terminal. The scripts read them through
[`tools/comfy_env.py`](../tools/comfy_env.py).

## Comparing ComfyUI and the native server

[`compare_backends.py`](../tools/compare_backends.py) times both on the same files and settings, and gives the numbers in
[Speed compared with ComfyUI](SPEED.md). Build the release CLI and native server first, and stop other GPU work. It needs
Python 3.12 to 3.14.

```bash
python3 tools/compare_backends.py setup
python3 tools/compare_backends.py check --cases anima --profile prof/my-gpu.json
python3 tools/compare_backends.py run --cases anima --profile prof/my-gpu.json --both-orders
```

`setup` installs a pinned ComfyUI under `ref/compare`. No models are downloaded. The profile is your
[calibration file](USAGE.md#gpu-calibration); without it the script calibrates first. The cases are `anima`, `anima-int8`,
`krea`, `ideogram` and `moss`.

On Linux the script stops when RAM runs low or the system swaps heavily. Results go under `prof/compare/`. Logs there hold local paths and your GPU's ID. Look at the images before publishing any
numbers.

## Benchmarking the Rust CLI

[`bench.py`](../tools/bench.py) compares two builds of the CLI:

```bash
python tools/bench.py run before
# change the code, then
cargo build --release
python tools/bench.py run after
python tools/bench.py compare before after
```

It runs `anima` and `moss` unless you name other cases; `python tools/bench.py list` shows them. `run before --check`
prints the files it found without generating. It looks in `--models`, `MODELS_ROOT`, `SWARM_DIR/Models`, the path written in
`data/bench-models.txt`, then `models/`. `--runs` sets how many warm images to time, and `--max-pinned-ram` limits locked RAM. `h3-edit` needs a picture, with `--image`. H3 can take several minutes and a
lot of RAM.

In the report, **warm image** is the time per image once loaded, **steady eval** the time per model evaluation, and a
negative **time delta** is faster. Repeat in reverse order when the difference is small. A changed PNG needs looking at, but
isn't always a fault.

## Which ComfyUI each script uses

Run the scripts on SwarmUI's copy with its `python_embeded/python.exe`, and those on `ref/ComfyUI` with `ref/venv`'s Python.

| Uses | Scripts |
|---|---|
| SwarmUI's ComfyUI | `birefnet_ref`, `flux_ref`, `flux2_vae_ref`, `h3_ref`, `h3_image_ref`, `ideogram_ref`, `isnetis_ref`, `krea_image_ref`, `lora_ref`, `ltx_ref`, `ming_ref`, `pih3_ref`, `pixal3d_ref`, `qwen21_cmp`, `qwen21_ref`, `qwenimage_ref`, `relayvsr_ref`, `sd3_ref`, `seedvr_ref`, `sensenova_ref`, `snapref_moss_ref`, `snapref_ref`, `sparse_attn_ref`, `te_q`, `textgen_ref`, `triposplat_ref` |
| SwarmUI's ComfyUI, or the first argument | `cfg_ref`, `latent_ops_ref`, `partial_ref`, `swarm_prompt_ref` |
| `ref/ComfyUI` | `anima_ref`, `chk_dtypes`, `chk_te`, `moss_ref`, `ref_dump` (Krea 2), `sampler_ref`, `sd_ref`, `te_hidden`, `te_l0` |
| Any recent ComfyUI | `swarm backend/tools/snapshot_simple_nodes.py` |
| The model's own code | `beers_ref`, `dreamlite2_ref`, `nemotron_image_ref`, `refrain_ref`, `steppe_ref`, `tipo_ref`, `wegen2_ref` |
| Another package | `nvidia_vsr_ref` (`nvidia-vfx`), `sol3_ref` (`sol3_attn`), `spark_reblock_ref` (Spark-H3) |
| None: they compare or inspect files | Every other `*_cmp.py`, `compare.py`, `psnr.py`, `glb_preview.py`, `st_header.py`, `h3_refiner_check`, `lora_formats` |

`pih3_ref` also needs [ComfyUI-piFlow](https://github.com/Lakonik/ComfyUI-piFlow) in `ref/ComfyUI-piFlow` or `PIFLOW_DIR`.
The docstrings of the scripts in the last rows say which checkout and packages they need.

## Golden files

These tests compare with files recorded from ComfyUI's own code, so they need no checkpoint. Record one
again when ComfyUI changes that code:

| Golden file | Recorded by |
|---|---|
| `tests/sampler_golden.json` | `tools/sampler_ref.py` |
| `tests/partial_golden.json` | `tools/partial_ref.py` |
| `tests/cfg_golden.json` | `tools/cfg_ref.py` |
| `tests/latent_ops_golden.json` | `tools/latent_ops_ref.py` |
| `tests/sparse_golden.json` | `tools/sparse_attn_ref.py` |
| `tests/sol3_golden.json` | `tools/sol3_ref.py` |
| `tests/swarm_tokens_golden.json` | `tools/swarm_prompt_ref.py` |
| `tests/formats_golden.bin` | `tools/formats_ref.py` |

Each file's `source` key says what it was recorded from. Don't write one with PowerShell 5.1's `>`, whose encoding the
tests can't read.

## Comparing one model with ComfyUI

A family's `*_ref.py` script runs ComfyUI's pipeline and saves its tensors, the CLI's `--dump` saves the same ones from this
engine, and a `*_cmp.py` script compares them. Use the same files, prompt, seed and settings for both. For MOSS Image:

```bash
ref/venv/Scripts/python.exe tools/moss_ref.py refout/moss "a stone lighthouse on a sea cliff at dawn, no people" --seed 42 --steps 20 --cfg 4
```

```bash
target/release/diffusion.exe --moss -p "a stone lighthouse on a sea cliff at dawn, no people" --seed 42 --steps 20 --cfg 4 --dump refout/moss/ours.safetensors
```

```bash
python tools/moss_cmp.py refout/moss/ref.safetensors refout/moss/ours.safetensors
```

`tools/sd_ref.py` compares by itself: run the engine first, then pass it the dump and picture with `--compare`. Models with
a `--…-check` or `--…-ref` flag in the CLI's `--help` compare inside the CLI.

[AGENTS.md](../AGENTS.md#comparing-with-comfyui) covers how to judge the result.

## Testing in SwarmUI

Test against a separate SwarmUI instance, so the real install's settings and backends are never touched. Only run live
tests when asked.

1. **Start `comfy-server`** with the same models folder as SwarmUI:

   ```bash
   cargo run --release -p comfy-server --features native --bin comfy-server -- --engine native --port 8188 --models-root "<models folder>"
   ```

2. **Write the instance's configuration** to a temporary folder, without a BOM: a BOM makes SwarmUI reset the files to
   defaults. `\s` stands for a backslash, so `C:\models` is written `C:\smodels`. `Settings.fds`:

   ```yaml
   Paths:
   	ModelRoot: <models folder, with \s for each backslash>
   Metadata:
   	ModelMetadataPerFolder: false
   IsInstalled: true
   ```

   `ModelMetadataPerFolder: false` is needed while the main SwarmUI runs, or models lose their class. `Backends.fds`, with
   tabs for indentation:

   ```yaml
   0:
   	type: comfyui_api
   	title: comfy-rust
   	enabled: true
   	settings:
   		Address: http://127.0.0.1:8188
   ```

3. **Start the instance** from the SwarmUI folder, once `comfy-server` is listening:

   ```bash
   dotnet src/bin/live_release/SwarmUI.dll --data_dir <tmp> --settings_file <tmp>/Settings.fds --backends_file <tmp>/Backends.fds --port 7872 --launch_mode none
   ```

4. **Generate** at `http://127.0.0.1:7872`, or through SwarmUI's API: `POST /API/GetNewSession` gives a `session_id`,
   `POST /API/GenerateText2Image` generates, and `POST /API/ComfyGetGeneratedWorkflow` returns the graph SwarmUI would send.

Keep `AutoUpdate` false on any self-starting ComfyUI backend used for testing. `swarm backend/tools/probe_swarm_params.py`
records which nodes each SwarmUI parameter produces, and expects SwarmUI on port 7801. To capture what SwarmUI sends for a
new model, see [Adding a new model](../swarm%20backend/docs/ADDING_MODELS.md).
