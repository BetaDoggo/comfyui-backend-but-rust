# Working on this repository

Rules and context for people and coding agents. The [README](README.md) covers setup, the
[technical overview](docs/TECHNICAL_OVERVIEW.md) covers the design, and [Testing](docs/TESTING.md) covers checking the
engine against ComfyUI and SwarmUI.

**Starting on a fresh machine?** If a task needs ComfyUI's reference output or a live SwarmUI and they aren't set up,
follow [docs/TESTING.md](docs/TESTING.md): it lists what to install, where each piece goes, the environment variables
the scripts read, and how to run a separate SwarmUI instance. Model files are the maintainer's to provide; ask for the
models folder instead of downloading checkpoints.

## Rules

* **Never move, copy, convert or redownload model files.** They're read in place, and disk space is tight. The
  converters in `tools/` write a new file, and run only when the maintainer asks; they never replace a file in the
  models folder.
* **Ask before heavy runs.** A series of runs on the largest models, such as MiniMax H3 or WeGen2, can lock up the
  maintainer's machine. Keep them few, and after an interrupted run end any `diffusion.exe` left running.
* **Test images must be safe.** Use scenery or objects with no people, such as `no humans, scenery, ...`. If a test really
  needs a person, make them clearly adult and describe modest, appropriate clothing. Never use school-themed or youthful
  characters. This covers reference dumps, benchmarks, SwarmUI tests and tool defaults. Anima can drift explicit on
  neutral prompts. Delete anything inappropriate at once and tell the maintainer.
* **Commit or push only when asked.**
* **AI models never add themselves as authors.** No `Co-Authored-By`, "Generated with" or similar line naming a model or
  AI tool in commits, pull requests, code or docs, and no model as the commit's author or committer. This overrides any
  attribution your tool adds by default.
* **Never use branches.** Commit straight to `master`.
* **Refuse, don't ignore.** A feature the engine can't honour returns `EngineError::Unsupported`, which SwarmUI shows to
  the user. Never drop a parameter silently.
* **Don't call something working until real output has been tested.** Tell the maintainer what was and wasn't run, but keep that
  out of the docs, see [Keeping the docs true](#keeping-the-docs-true).
* **Keep the support matrices current.** A change to what a family takes or refuses updates the matrix in
  [docs/MODELS.md](docs/MODELS.md#support-matrix). Any GPU-specific change (a kernel, a fallback, a refusal, a build or
  memory path for one generation) and any new feature or model family updates
  [docs/per-gpu-support.md](docs/per-gpu-support.md) in the same change.
* New code is GPL-3.0. Files in `csrc/vendor/` stay Apache-2.0.
* Match the surrounding code. Model code is written directly against each checkpoint, with no general layer abstraction,
  because that is what allows fused kernels and caching.

## Layout

| Path | What it is |
|---|---|
| `build.bat`, `build.sh` | One-step builds for users: check the tools, fetch `ref/comfy-kitchen` at the commit in `build.rs`, offer to download CUDA into `ref/cuda` if there is none, build the CLI and the native server. Keep the two alike |
| `src/`, `csrc/`, `build.rs` | The `diffusion` library and CLI, and the CUDA kernels |
| `tests/` | Sampler, latent and prompt checks against ComfyUI's recorded output, with their golden files, and kernel checks (Sol³ and sparse attention, text generation GEMV) |
| `examples/` | Benchmarks and kernel checks, run with `cargo run --release --example <name>` |
| `assets/` | Tokenizer files copied from ComfyUI, under their upstream licenses |
| `docs/` | User and design documentation, see [Keeping the docs true](#keeping-the-docs-true) |
| `tools/` | Comparisons with real ComfyUI; converters that write the engine's checkpoint files (`*_convert.py`); Anima's steering builders (`steer_build.py`, `steer_fit.py`); small helpers such as `psnr.py` and `st_header.py` |
| `swarm backend/crates/engine-api` | The `Engine` trait and typed requests |
| `swarm backend/crates/comfy-server` | ComfyUI protocol, node graph, mock engine |
| `swarm backend/crates/native-engine` | `Engine` on top of the `diffusion` library |
| `swarm backend/start-backend.bat`, `swarm backend/selfstart.bat` | Start scripts: `start-backend.bat` builds and runs the server; `selfstart.bat` is what the comfy-rust Self-Starting backend runs, and doesn't build |
| `swarm backend/swarm-extension` | comfy-rust backend: SwarmUI extension that starts the server, and adds Ideogram 4.6's graph and Magic Prompt, the RIFLEx setting and Ming-Image's text encoder choice. Documented in [swarm backend/README.md](swarm%20backend/README.md#let-swarmui-start-it), as it has no README of its own |
| `swarm backend/pixal3d-extension` | Pixal3D tab: SwarmUI extension, meant to become its own repository |
| `swarm backend/relayvsr-extension` | RelayVSR stage: SwarmUI extension that adds video upscaling |
| `swarm backend/steppe-extension` | Steppe stage: SwarmUI extension that adds latent upscaling, on comfy-rust or on ComfyUI with ComfyUI-Steppe |
| `swarm backend/nemotron-extension` | Nemotron-Labs-Image: SwarmUI extension that replaces the workflow for that model |
| `swarm backend/beers-extension` | Beers-CPT: SwarmUI extension that replaces the workflow for that model |
| `swarm backend/dreamlite2-extension` | DreamLite2: SwarmUI extension that replaces the workflow for that model |
| `swarm backend/moss-tard-extension` | MOSS-TARD: SwarmUI extension that adds artist mixes to MOSS Image, on comfy-rust or on ComfyUI. `ComfyNodes/SwarmMossTard` bundles the upstream nodes, under their MIT license |
| `swarm backend/refrain-extension` | Refrain: SwarmUI extension that recognises the model and adds its passes, reference pictures and placement, on comfy-rust or on ComfyUI with the author's nodes. `comfy_node` is the loader for ComfyUI |
| `swarm backend/wegen2-extension` | WeGen2: SwarmUI extension that replaces the workflow for that model |
| `swarm backend/magi2-extension` | MAGI-2: SwarmUI extension that replaces the workflow for that model |
| `swarm backend/longvideo-extension` | Long Video tab: SwarmUI extension that makes a video in sections with MiniMax H3 |
| `swarm backend/promptexpand-extension` | Expand Prompt button and Text Chat tab: SwarmUI extension that uses the engine's text generation |
| `swarm backend/yabbe-extension` | Yet Another Bounding Box Extension (YABBE): SwarmUI extension that draws SwarmUI's `<bbox>` prompt tags over the Generate tab's image |
| `swarm backend/docs/` | Server documentation: input mapping, compatibility, adding models, nodes that could be added |
| `swarm backend/tools/` | Node catalog and COMPATIBILITY.md generators; `snapshot_simple_nodes.py` records ComfyUI's simple nodes, and what they give, for the server and its tests |
| `ref/comfy-kitchen` | Gitignored, but the build needs it: CUTLASS and FlashAttention-2 at the pinned commit, fetched by the build scripts, or by hand, see the [README](README.md#quick-start). Set `CUTLASS_DIR` and `FLASH_ATTN_DIR` to use checkouts elsewhere |
| `ref/cuda` | Gitignored and optional: the parts of NVIDIA's CUDA toolkit that the build scripts download when none is installed. The programs load cuBLASLt from it |
| `ref/comfy-canvas` | Gitignored and optional: the node editor for SwarmUI's Comfy Workflow tab, its own repository. The start scripts serve its `web` folder. Never copy its files into this repository |
| `ref/` (the rest), `refout/`, `prof/`, `data/`, `swarm backend/reference/`, `swarm backend/scratch/`, `swarm backend/data/` | Local and gitignored; may not exist |

The repository is one Cargo workspace: the `diffusion` crate at the root and the server crates under
`swarm backend/crates`. Cargo commands work from any folder in it, and everything builds into the root's `target/`.

## Commands

Build the CLI, and run every crate's tests: the samplers against ComfyUI's recorded output, the server on the mock
engine, and the native engine's request mapping. They need the CUDA toolkit, a GPU and the `ref/comfy-kitchen` checkout,
but no checkpoint:

```bash
cargo build --release
```

```bash
cargo test --release
```

Test only the server, on the mock engine, which needs no CUDA:

```bash
cargo test -p comfy-server -p swarm-engine-api
```

Build the server with the real engine, `target/release/comfy-server.exe`, which the start scripts run:

```bash
cargo build --release -p comfy-server --features native
```

The `comfy-server` binary needs the `native` feature, so tests and plain builds never replace it with a mock-only build.
Without CUDA, `comfy-server-mock` is the same server with only `--engine mock`. Compiled kernels are kept in
`target/cuda-objs` and shared by every profile and `cargo clippy`. Each is keyed by its nvcc command, its source and the
local headers it includes, so only a unit whose inputs changed compiles again, and objects stay a week after their last
use, so switching `CUDA_ARCH` or `KERNEL_LINEINFO` or going back to an earlier commit finds them again. The slowest units
compile as several objects (`parts` in `build.rs`), each with a define that picks its share of the kernels. The release
profile is incremental, so after an edit only the changed Rust compiles again.

The kernels build for the GPU nvcc's device query finds unless `CUDA_ARCH` is set. Windows x64 and Linux x64 are both
built, and kernels written for sm_80 and newer sit behind `HAS_SM80` (`csrc/common.cuh`), so a build for an older GPU
links. `PROFILE=1` prints
stage timings, and `RUST_LOG=debug` prints per-node server logs.

## How generation works

Patches are plain data, not closures. The server lowers each node to a typed request or a `ModelPatch`, and the engine
applies them. There are no `nn.Module`s to hook, so ComfyUI custom nodes can't run against the engine. Add a native port
instead, or a claimed class through `Engine::custom_node`.

Several results are cached, including modulation by sigma, per-prompt cross-attention k and v on Anima, and baked LoRAs.
Anything that changes what a cached value depends on must invalidate it, or the output is silently wrong.

## Comparing with ComfyUI

The scripts in `tools/` run ComfyUI's real code and compare the results. Most need SwarmUI's copy of ComfyUI and its
`python_embeded` Python, because `ref/ComfyUI` is too old for the newer models. Each script's docstring gives its usage,
and [Testing](docs/TESTING.md#which-comfyui-each-script-uses) says which ComfyUI each one needs.

* Images are close to ComfyUI's, not identical. Judge a change by tokens, hidden states and the first model evaluation
  before PSNR.
* Stochastic samplers, turbo paths and reference latents magnify rounding. Compare `int8` with `flash` attention in this
  engine first: they often differ by as much as this engine differs from ComfyUI.
* Scripts that run ComfyUI's LoRA path headless must set up `comfy_aimdo` and `ModelPatcherDynamic`, or they silently take
  the legacy path with a different seed key. Call `comfy_env.aimdo_start()` before torch is imported and
  `comfy_env.aimdo_enable()` after `comfy.model_management`, as `tools/lora_ref.py` does.
* New scripts in `tools/` find ComfyUI, SwarmUI and the models through `tools/comfy_env.py`, not their own paths.
* ComfyUI's `samples` are after `process_latent_out`, so compare images or step latents instead.
* Compare warm with warm. A cold read can dominate a run.

## Gotchas

* `build.rs` runs `nvcc` with a cleared environment and a minimal `PATH`, because nvcc's own `vcvars64.bat` setup fails on
  some machines. Reuse that pattern for any other CUDA build.
* C++ exceptions don't cross the `extern "C"` kernels. They abort the process.
* SwarmUI sends `CheckpointLoaderSimple`, not `UNETLoader`, for anything in `Stable-diffusion/`, and picks it by folder
  alone. Fixtures don't cover everything, so check SwarmUI-facing behaviour against a real install.
* JSON websocket frames must begin with the exact bytes `{"type":`.
* On Windows, pages read through a mapping stay in the working set. Don't evict tensors that are re-read every step,
  because each page then costs a soft fault.
* Attention defaults to `int8` for every model, H3 included. Flash is only an explicit choice. The exceptions are
  Ming-Image, which follows its checkpoint's per-block marks unless `--override-attention` is given, and WeGen2 and
  Qwen-Image, which take flash unless `--attention int8` is given: WeGen2's edits amplify int8's rounding, and int8 can't hold
  the spikes in Qwen-Image's q and k. MAGI-2 takes only flash, whose scores its attention sinks need.
* The engine keeps latents at the sampler's scale, but ComfyUI's `LATENT` values are the VAE's raw output: Krea 2, Anima
  and Qwen Image 2.1 normalize per channel only inside the sampler (`process_latent_in`). Any new op that does arithmetic
  on latents converts to ComfyUI's scale first, as `swarm backend/crates/native-engine/src/latent.rs` does.
* SwarmUI caches each extension's compiled DLL under `src/bin/extensions`, keyed by a hash. Where an extension is a copy
  rather than a junction, a change to it has no effect until the old DLL is moved aside and SwarmUI rebuilds it.

## Testing against SwarmUI

Only run live tests when asked, and then on a separate SwarmUI instance, so the real install's settings and backends are
never touched. [Testing](docs/TESTING.md#testing-in-swarmui) has the steps: the server command, the two `.fds` files
(no BOM, `ModelMetadataPerFolder: false` while another SwarmUI runs), the instance's start command and its API.

## Keeping the docs true

**Each fact has one home**, the document below that holds it. Everywhere else links there instead of repeating it.


| Document | Holds | Update it when |
|---|---|---|
| [README.md](README.md) | Setup and a short summary; supported models are listed in the support matrix, not here | Requirements or a family's files change |
| [docs/USAGE.md](docs/USAGE.md) | The CLI flags people need, LoRAs, samplers. `--help` has every flag | A common flag or behaviour changes |
| [docs/STEERING.md](docs/STEERING.md) | Anima's activation steering and style transfer | A steering flag or tool changes |
| [docs/MODELS.md](docs/MODELS.md) | How to use each family, its headline speed, known problems and refusals, and the support matrix by family | A headline speed is measured again, or a family takes or refuses something new |
| [docs/SPEED.md](docs/SPEED.md) | Timings against ComfyUI from `tools/compare_backends.py`, with settings and method; the README repeats the headline table | The comparison is run again, or its cases or method change |
| [docs/STATUS.md](docs/STATUS.md) | What works, by priority: one line a feature | A feature lands, or its status changes |
| [docs/per-gpu-support.md](docs/per-gpu-support.md) | The support matrix by GPU: every model family and feature by GPU generation | A GPU-specific change is made, or a feature or family is added |
| [docs/TECHNICAL_OVERVIEW.md](docs/TECHNICAL_OVERVIEW.md) | A short map of the code, and dependencies | A part is added or moved |
| [docs/TESTING.md](docs/TESTING.md) | Setting up ComfyUI and SwarmUI for checks | A reference script, its ComfyUI or the live-test setup changes |
| [swarm backend/README.md](swarm%20backend/README.md) | Running the server | Flags or SwarmUI behaviour change |
| [INPUT_MAPPING.md](swarm%20backend/docs/INPUT_MAPPING.md) | What SwarmUI sends for each model, where the code doesn't make it plain | SwarmUI or the engine API changes |
| [ADDING_MODELS.md](swarm%20backend/docs/ADDING_MODELS.md) | How to add a model family | The steps for adding one change |
| [NODES_TO_ADD.md](swarm%20backend/docs/NODES_TO_ADD.md) | ComfyUI nodes that could be added, easiest first | A node is added, or `refused.rs` changes |
| [COMPATIBILITY.md](swarm%20backend/docs/COMPATIBILITY.md) | Generated, don't edit | Edit `swarm backend/tools/gen_compat_doc.py` and run it |
| [Pixal3D extension](swarm%20backend/pixal3d-extension/README.md) | The Pixal3D tab | The tab or its node changes |
| [RelayVSR extension](swarm%20backend/relayvsr-extension/README.md) | The RelayVSR stage | The stage or its nodes change |
| [Steppe extension](swarm%20backend/steppe-extension/README.md) | The Steppe stage | The stage or its nodes change |
| [Nemotron extension](swarm%20backend/nemotron-extension/README.md) | Nemotron-Labs-Image in SwarmUI | The extension or its nodes change |
| [Beers extension](swarm%20backend/beers-extension/README.md) | Beers-CPT in SwarmUI | The extension or its nodes change |
| [DreamLite2 extension](swarm%20backend/dreamlite2-extension/README.md) | DreamLite2 in SwarmUI | The extension or its nodes change |
| [MOSS-TARD extension](swarm%20backend/moss-tard-extension/README.md) | MOSS-TARD in SwarmUI | The extension or its nodes change |
| [Refrain extension](swarm%20backend/refrain-extension/README.md) | Refrain in SwarmUI | The extension or its nodes change |
| [WeGen2 extension](swarm%20backend/wegen2-extension/README.md) | WeGen2 in SwarmUI | The extension or its nodes change |
| [MAGI-2 extension](swarm%20backend/magi2-extension/README.md) | MAGI-2 in SwarmUI | The extension or its nodes change |
| [Long Video extension](swarm%20backend/longvideo-extension/README.md) | The Long Video tab | The tab or its API calls change |
| [Expand Prompt extension](swarm%20backend/promptexpand-extension/README.md) | The Expand Prompt button and Text Chat tab | The button, the tab or their API calls change |
| [YABBE extension](swarm%20backend/yabbe-extension/README.md) | Drawing boxes over the image | The canvas changes |
| [assets/README.md](assets/README.md) | Tokenizer provenance and licenses | A tokenizer is added |

* **Write for someone using the models.** A doc says what a thing does, how to use it, what it needs, its headline speed, and
  what goes wrong or is refused. Keep short practical lines, such as a command, what it needs and where to read more, even
  when another document goes deeper. Before deleting one, check that it exists elsewhere.
* **Technical explanation goes in the code.** How a model, kernel or cache works belongs in the comments of its source
  file, not in Markdown. The technical overview is only a map. Parity tables, error figures and profiling go in the commit
  message, and a script's usage in its docstring.
* **Replace, don't append.** When something is measured again, the new number takes the old one's place. Before and after
  comparisons, isolated kernel timings and experiments that didn't work out go in the commit message, not the docs. Keep a
  failed experiment only as one sentence, when it stops someone trying it again.
* **No testing notes.** Don't write where a feature was tested, who tried it or what is untested. The warning in the
  README, STATUS and per-GPU support covers that for every feature. Do write what is refused, known bugs and bad results.
* **A STATUS row is one short line**: what is missing, and a link. Numbers, node names and how it works
  go in MODELS or the extension's README. Move a row when its status changes, and never list a feature twice.
* In STATUS, **Working** means it runs on the real engine. What only reaches the mock is **Plumbing**.
* In COMPATIBILITY, **Works** only means the server and mock handle it. Don't quote it as a feature claim.
* Write only numbers you measured.
* Don't write counts that go stale, such as how many families, nodes or samplers there are. Name them, or say "every".
* Keep maintainers' machine paths out of the repository.
