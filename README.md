# ComfyUI backend, but Rust

> [!CAUTION]
> # VIBECODED WIP. Tailored to my hardware specifically (rtx 5070, 64GB ddr4), though it might have some things that you can use.

> [!WARNING]
> Testing hasn't been as thorough as it could be. The docs list a feature as working without saying how far it was
> tested, so expect some combinations of model, setting and GPU to have bugs. The cards used are an RTX 5070 on Windows
> and an RTX 2060 on Linux.

It mimics the comfyui api that SwarmUI uses so that it can be used as a drop-in replacement. It starts in ~4 seconds vs the 1 minute+ that comfy tends to take. Smaller models also initialize faster (larger ones are closer because you can't beat hardware limits). It will never have feature parity, it will only support the things I actually use.

## 1.5 to 1.9 times as fast as ComfyUI

| Model | ComfyUI | This backend | Speedup |
|---|---:|---:|---:|
| **Anima Turbo**, 1024×1024, 6 steps | 4.40 s | 2.90 s | **1.52×** |
| **MOSS Image**, 768×768, 8 steps | 9.77 s | 5.20 s | **1.88×** |
| **Ideogram 4.6**, 1024×1024, 12 steps | 33.39 s | 22.93 s | **1.46×** |

Whole images on an RTX 2060 (6 GB) under Linux, with int8 models on both sides, ComfyUI's `--fast` and Comfy Kitchen
attention on, and the median of ten warm images each. The pictures are close but not identical: some of Anima's differ
in composition, and Ideogram's are bluer and more saturated. **[Speed compared with ComfyUI](docs/SPEED.md)** has the
settings, sampling speeds, picture differences and how to repeat it.

## What it does

It makes images, video with audio, and 3D models, and upscales pictures and video.
**[Supported models](docs/per-gpu-support.md)** lists every model family and which GPUs it runs on, and
[Models](docs/MODELS.md) has each one's speed, closeness to ComfyUI and limits.
To [compare the speed of two builds](docs/TESTING.md#benchmarking-the-rust-cli), run
`python tools/bench.py run before`, rebuild, then run `python tools/bench.py run after` and
`python tools/bench.py compare before after`.

ControlNet and other model families don't work yet. The server accepts far more of SwarmUI's features than the engine
has, but they only reach a mock engine, so run this beside a normal ComfyUI backend. [Status](docs/STATUS.md) lists what
works and what's left, in priority order.

## Quick start

You need Windows x64 or Linux x64, an NVIDIA GPU, git, [Rust](https://rustup.rs) and the
[CUDA 13 toolkit](https://developer.nvidia.com/cuda-downloads); on Windows also MSVC Build Tools 2022, on Linux g++ and
binutils. Then build the command line program and the SwarmUI server with one script, and run it again after pulling
changes:

* **Windows:** double-click [`build.bat`](build.bat).
* **Linux:** run [`build.sh`](build.sh):

  ```bash
  ./build.sh
  ```

The script says what's missing if it can't find a tool, downloads the CUTLASS and FlashAttention-2 sources into `ref/`
the first time, and builds into `target/release`. The first build takes several minutes. It finds CUDA by itself in the
usual places; set `CUDA_PATH` if yours is elsewhere. The kernels are built for the GPU in the computer, as
`nvcc -arch=native` would pick it. `CUDA_ARCH` compiles for others instead: `120`, or several such as `75,120`.

Not every model and option runs on every GPU: [Supported models](docs/per-gpu-support.md) says what does on yours.

On Windows, the toolkit's `bin` folder must be on `PATH` at run time, because the programs load `cublasLt64_13.dll` from
it. On Linux, `comfy-server` needs the toolkit's `lib64` folder in `LD_LIBRARY_PATH`, which
[`selfstart.sh`](swarm%20backend/selfstart.sh) sets from `CUDA_HOME`.

For quick CPU checks, run `cargo test-cpu` from the repository root. No CUDA toolkit or checkpoints are needed.
These tests use recorded outputs and the mock server. See [Testing](docs/TESTING.md) for the GPU checks.

### Build by hand

Set `CUDA_PATH` to the toolkit (or `CUDA_HOME` on Linux). The build takes CUTLASS and FlashAttention-2 from a
comfy-kitchen checkout, at the commit the kernels are tested against. Run these inside this repository:

```bash
git clone https://github.com/Comfy-Org/comfy-kitchen ref/comfy-kitchen
```

```bash
git -C ref/comfy-kitchen checkout f8b7e97a1418d2e529bd5405fbf86312be198ae6
```

```bash
git -C ref/comfy-kitchen submodule update --init --recursive
```

The build warns if CUTLASS or FlashAttention is at another commit. To move to a newer comfy-kitchen, update the commits
at the top of `build.rs`, where the scripts read them, and this step together.

Then build the command line program:

```bash
cargo build --release
```

And the SwarmUI server:

```bash
cargo build --release -p comfy-server --features native
```

### Models

Put your models in one folder, keeping these subfolders, and point `MODELS_ROOT` at it (or pass `--models`, or `--dit`,
`--te` and `--vae` for any other file). Files are read in place, and nothing is copied or converted.

| Model | `Stable-diffusion/` | `clip/` | `VAE/` |
|---|---|---|---|
| Krea 2 Turbo | `kroma-v0.3.1-turbo-opd-W8A8.safetensors` | `qwen3vl_4b.safetensors` | `qwen_image_vae.safetensors` |
| Anima | `animaInt8Mxfp8_turboV11Int8.safetensors` | `qwen_3_600m.safetensors` | `qwen_image_vae.safetensors` |
| Refrain (Anima) | `Refrain-BF16.safetensors` | `qwen_3_600m.safetensors` | `qwen_image_vae.safetensors` |
| MOSS Image | `moss_image_sft_int8_convrot_attn.safetensors` | `qwen3.5_9b_int8_convrot.safetensors` | `flux2-vae.safetensors` |
| Qwen Image 2.1 | `rayQwen21_v1Int8Convrot.safetensors` | `qwen3vl_8b_int8_convrot.safetensors` | `QwenImage/qwen_image_2.1_vae_bf16.safetensors` |
| MiniMax H3 | `minimax_h3_fl2va_pruned_w6a8.safetensors` or [`minimax-h3-fl2va-nvfp4.safetensors`](https://huggingface.co/sfumato-ai/MiniMax-H3-NVFP4/tree/main/dit) with optional [pi-H3 adapter](docs/MODELS.md#pi-h3) | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | `MiniMaxH3/minimax_h3_video_vae_int8_convrot.safetensors`, `MiniMaxH3/minimax_h3_audio_vae_fp32.safetensors` |
| HyperFlow H3 Flash | `minimax_h3_ref2va_hyperflow_flash_14b-int8_convrot.safetensors`, or the `fl2va` file, from the `_comfyui` folders of [its repository](https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash) | as MiniMax H3 | as MiniMax H3 |
| MiniMax-H3-Image | `minimax_h3_image_pruned_int8_convrot.safetensors` or `minimax_h3_image_pruned_nvfp4.safetensors` | as MiniMax H3 | `MiniMaxH3/minimax_h3_image_vae_fp16.safetensors` |
| SenseNova U1.6 | `sensenova_u1.6_8b_mot_int8_convrot.safetensors` from [Comfy-Org/SenseNova-U1](https://huggingface.co/Comfy-Org/SenseNova-U1); its 8-step LoRA goes in `Lora/` | in the checkpoint | none: it samples pixels |
| SD 1.x | `v1-5-pruned-emaonly-fp16.safetensors`, or another SD 1.x checkpoint | in the checkpoint | in the checkpoint, or any SD VAE |
| SDXL | `sd_xl_base_1.0.safetensors`, or another SDXL base checkpoint | in the checkpoint | in the checkpoint, or any SD VAE |

Ming-Image 0.2 Design takes `diffusion_models/ming_image_0.2_design_int8_convrot.safetensors`,
`clip/ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors` and `VAE/MingImage/ming_image_vae_bf16.safetensors`, all from
[Comfy-Org/Ming-Image](https://huggingface.co/Comfy-Org/Ming-Image). Its text encoder is 19.5 GB; the 0.1 one is another file.

Ideogram 4.6 takes `Stable-diffusion/ideogram_4.6_int8_convrot.safetensors` (or the bf16 file, quantized as it loads),
`clip/qwen3vl_8b_int8_convrot.safetensors` (or Comfy-Org's fp8 `clip/qwen3vl_8b.safetensors`, SwarmUI's default,
quantized as it loads) and `VAE/flux2-vae.safetensors`, from
[ideogram-ai/Ideogram-4.6-dev-Comfy](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy). See [Ideogram
4.6](docs/MODELS.md#ideogram-46).

Pixal3D uses other folders: `diffusion_models/Pixal3D/pixal3d_int8_convrot.safetensors`, `clip_vision/dino_v3_L_naf_fp32.safetensors`,
and `VAE/Pixal3D/trellis_2_shape_vae_bf16.safetensors` with `trellis_2_texture_vae_bf16.safetensors`, all from
[Comfy-Org/Pixal3D](https://huggingface.co/Comfy-Org/Pixal3D). An image without a transparent background is cut out
first by BiRefNet, `background_removal/birefnet.safetensors` from [Comfy-Org/BiRefNet](https://huggingface.co/Comfy-Org/BiRefNet).
In SwarmUI it runs from its own tab, the [Pixal3D extension](swarm%20backend/pixal3d-extension/README.md).

SeedVR2, SwarmUI's restoration stage (SeedVR Model), uses `diffusion_models/SeedVR2/seedvr2_3b_int8_convrot.safetensors` and
`VAE/SeedVR2/seedvr2_ema_vae_fp16.safetensors`, from [Comfy-Org/SeedVR2](https://huggingface.co/Comfy-Org/SeedVR2).

RelayVSR, video upscaling x2 or x4, uses `diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors` or
`relayvsr_x4_int8_convrot.safetensors`. Its decoder is `VAE/relayvsr_flash_vae_x2_fp32.safetensors` or
`relayvsr_flash_vae_x4_fp32.safetensors`. All four are from
[Comfy-Org/RelayVSR](https://huggingface.co/Comfy-Org/RelayVSR). In SwarmUI it is a stage added by the [RelayVSR
extension](swarm%20backend/relayvsr-extension/README.md).

Steppe, upscaling 2x, 4x or 8x in latent space, uses `VAE/ayvae_2d.safetensors` and an upscaler in
`latent_upscale_models/`, such as `steppe_ayvae_recursive_500M_1step.safetensors`. Translators in
`latent_translate_models/` take another model's latent straight into AyVAE's. All are from
[TensorForger](https://huggingface.co/TensorForger). In SwarmUI it is a stage added by the
[Steppe extension](swarm%20backend/steppe-extension/README.md); see
[Steppe](docs/MODELS.md#steppe).

RTX Video Super Resolution uses NVIDIA's `nvngx_vsr.dll` in an `upscale_models` folder, such as
`upscale_models/nvidia-vfx/`, with `cudart64_12.dll`, `NVCVImage.dll`, `nvngxruntime.dll`, `NVVideoEffects.dll` and
`nvVFXVideoSuperRes.dll` beside it. All six are in the `nvvfx/libs` folder of NVIDIA's `nvidia-vfx` wheel
(`pip install nvidia-vfx --extra-index-url https://pypi.nvidia.com`), under NVIDIA's license. In SwarmUI it shows as an
upscale model, and runs the `RTXVideoSuperResolution` node the RTXVSRExtension adds; see
[Models](docs/MODELS.md#rtx-video-super-resolution).

Idol uses `diffusion_models/idol_fp16.safetensors`, `clip_vision/dino_v3_vit_h_bf16.safetensors`, and
`VAE/idol_decoder_fp16.safetensors` with the Flux 2 VAE (`flux2-vae.safetensors`, anywhere in `VAE/`), all from
[Comfy-Org/Idol](https://huggingface.co/Comfy-Org/Idol). It runs from the same tab, as its second model.

#### Experimental models

These models run, but they aren't a support focus: problems with them may not get fixed, and new
features may skip them.

Nemotron-Labs-Image uses `diffusion_models/Nemotron-Labs-Image-30B-A3B-nvfp4.safetensors`, one 24 GB file holding the
generator with nvfp4 experts, its tokenizer and its image decoder. `tools/nemotron_image_convert.py` writes it from
[nvidia/Nemotron-Labs-Image-30B-A3B](https://huggingface.co/nvidia/Nemotron-Labs-Image-30B-A3B), one shard at a time,
and a converted copy is at [HDiffusion/Nemotron-Labs-Image-30B-A3B-NVFP4](https://huggingface.co/HDiffusion/Nemotron-Labs-Image-30B-A3B-NVFP4).
Both are under NVIDIA's non-commercial license. It needs about 17 GB of free RAM for the pinned experts. In SwarmUI it
runs through the [Nemotron extension](swarm%20backend/nemotron-extension/README.md).

Beers-CPT uses the folder of [ernie-research/Beers-CPT](https://huggingface.co/ernie-research/Beers-CPT) in
`Stable-diffusion/`, its two bf16 shards read in place and quantized to int8 as they load. In SwarmUI it runs through
the [Beers extension](swarm%20backend/beers-extension/README.md). It isn't worth using: its pictures are weak, and
1024x1024 edits can come out wrong; see [Models](docs/MODELS.md#beers-cpt).

WeGen2 uses `diffusion_models/WeGen2-nvfp4.safetensors`, one 39.6 GB file holding the model with nvfp4 experts, its
tokenizer and its pixel patchify. `tools/wegen2_convert.py` writes it from
[GrayShine/WeGen2](https://huggingface.co/GrayShine/WeGen2), a few shards at a time in RAM, and a converted copy is at
[HDiffusion/WeGen2-NVFP4](https://huggingface.co/HDiffusion/WeGen2-NVFP4). The original repository states no license for
the weights. It page-locks the file's 33 GB of experts, so it needs that much free RAM. In SwarmUI it runs through the
[WeGen2 extension](swarm%20backend/wegen2-extension/README.md); see [Models](docs/MODELS.md#wegen2).

DreamLite2 uses `diffusion_models/DreamLite2/dreamlite2_mobile.safetensors` or `dreamlite2_base.safetensors` with
`text_encoders/qwen3.5_0.8b.safetensors` and `VAE/DreamLite2/taef2.safetensors`, the files of
[ByteDance/DreamLite2](https://huggingface.co/ByteDance/DreamLite2) as released but renamed; the [DreamLite2
extension](swarm%20backend/dreamlite2-extension/README.md), which runs it in SwarmUI, says which is which. The weights
are under CC BY-NC 4.0. See [Models](docs/MODELS.md#dreamlite2).

### Generate from the command line

```bash
target/release/diffusion.exe -p "a red fox in a snowy forest" --seed 42 -o fox.png
```

```bash
target/release/diffusion.exe --anima -p "no humans, scenery, mountain lake at sunrise" -o lake.png
```

```bash
target/release/diffusion.exe --moss -p "a stone lighthouse on a sea cliff at dawn" --steps 20 --cfg 4 -o lighthouse.png
```

```bash
target/release/diffusion.exe --ming -p "a travel poster of a stone lighthouse, no people, the title reads NORTH COAST" -o poster.png
```

```bash
target/release/diffusion.exe --sdxl --scheduler normal -p "no humans, scenery, a lighthouse on a rocky coast at sunset" -o lighthouse_xl.png
```

`--generate-text` writes a detailed prompt from a short one instead of an image, with Krea 2's, Qwen Image 2.1's or
MOSS Image's text encoder ([Text generation](docs/MODELS.md#text-generation)); the server offers the same to SwarmUI through the
[Expand Prompt extension](swarm%20backend/promptexpand-extension/README.md):

```bash
target/release/diffusion.exe --generate-text -p "a lighthouse on a rocky coast"
```

`--tipo` expands booru tags, and writes a caption with `--tipo-caption`, with [TIPO v2.1](docs/MODELS.md#tipo), a small
model made for that; the Expand Prompt button can use it too:

```bash
target/release/diffusion.exe --tipo --te clip/TIPO-v2.1-1B-A200M/model.safetensors -p "no humans, scenery, lighthouse, coast" --tipo-caption
```

Add `--lora path/to/lora.safetensors:0.8` to any of them but Ming-Image, Ideogram 4.6, SD 1.x and SDXL. H3 has its own [example](docs/MODELS.md#minimax-h3).

### Generate from SwarmUI

Set `MODELS_ROOT`, run [`swarm backend/start-backend.bat`](swarm%20backend/start-backend.bat), and add
`http://127.0.0.1:8188` as a "ComfyUI API By URL" backend. Keep a real ComfyUI backend next to it, because anything else
is refused or reaches a mock engine. See the [SwarmUI backend guide](swarm%20backend/README.md).

To have SwarmUI start and stop the server itself, use the comfy-rust backend extension instead. It uses SwarmUI's own model
folders, so `MODELS_ROOT` isn't needed.

1. Build the server with `build.bat` or `build.sh` ([Quick start](#quick-start)). SwarmUI doesn't build it, so repeat
   this after pulling changes.

2. Stop SwarmUI, then link the extension into it. Run this in `cmd` from the SwarmUI folder, with your own repository path:

   ```bat
   mklink /J src\Extensions\ComfyRustBackend "C:\path\to\repo\swarm backend\swarm-extension"
   ```

3. Start SwarmUI, which builds the extension.
4. In Server, Backends, add **comfy-rust Self-Starting** and set Start Script to the full path of
   [`swarm backend/selfstart.bat`](swarm%20backend/selfstart.bat). For MiniMax H3, add `--ffmpeg <path>` to ExtraArgs if
   ffmpeg isn't on `PATH`.

## Documentation

For users:

* [Usage](docs/USAGE.md): command line flags, LoRAs and samplers
* [Activation steering](docs/STEERING.md): Anima's training-free style and concept steering, experimental
* [Supported models by GPU](docs/per-gpu-support.md): which families and features run on which NVIDIA generation
* [Models](docs/MODELS.md): each family's timings, closeness to ComfyUI and limits
* [SwarmUI backend](swarm%20backend/README.md): running the server and what SwarmUI can use
* [Speed compared with ComfyUI](docs/SPEED.md): timings side by side, the settings used and how to repeat them
* [Status](docs/STATUS.md): everything that works and everything left to do

For contributors:

* [AGENTS.md](AGENTS.md): working rules for people and coding agents
* [Technical overview](docs/TECHNICAL_OVERVIEW.md): how the pieces fit and what they're built on
* [Testing](docs/TESTING.md): setting up ComfyUI and SwarmUI to check the engine against them
* [Adding models](swarm%20backend/docs/ADDING_MODELS.md): how to add a model family
* [Input mapping](swarm%20backend/docs/INPUT_MAPPING.md): what SwarmUI sends and what the engine receives
* [Compatibility](swarm%20backend/docs/COMPATIBILITY.md): what the server accepts for every SwarmUI parameter

## License

Licensed under the [GNU GPL v3](LICENSE), like ComfyUI, which this code was written from. Files under `csrc/vendor/` stay
Apache-2.0, see `csrc/vendor/LICENSE.comfy-kitchen` and its attributions in `csrc/vendor/NOTICE.comfy-kitchen`. The
tokenizer files under `assets/` keep their upstream licenses, listed in `assets/README.md`.
