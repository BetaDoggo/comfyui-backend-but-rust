# ComfyUI backend, but Rust

# Overview

This is a heavily vibecoded backend replacement for SwarmUI which aims to be as fast as possible on the hardware I own (An rtx 2060 and an rtx 5070). All model implementations used ComfyUI as a reference, and many of the kernels used are ripped directly from comfy-kitchen. I and my llm claim no ownership over any of the ideas used here. Compared to raw comfyui you can expect anywhere from **1.3-1.9X faster gens** depending on your hardware, though I make no promises. See [the benchmarks](docs/SPEED.md) for some actual numbers.

This backend mimics the comfyui api that SwarmUI uses so that it can be used as a drop-in replacement. It starts in ~4 seconds vs the 1 minute+ that comfy tends to take on slower drives. Smaller models also initialize faster (larger ones are closer because you can't beat hardware limits). It will never have feature parity, it will only support the things I actually use. Things I use most often tend to be the most heavily optimized, and least broken.

# Why it's faster (Generally)
This backend make heavy use of merged and ~~hand~~ llm tuned kernels per model to maximize performance. Comfyui cannot use this same approach because it requires generations to be hookable for many custom nodes to function. In this engine new paths have to be slopped up for every custom features that would normally be done with hooks in Comfyui. As such, this backend will never be anywhere near as flexible.

## Quick start

You need an NVIDIA GPU with a working driver and Git. On Windows x64, install MSVC Build Tools 2022
with **Desktop development with C++**. On Linux x64, install curl, g++ and binutils.
The new SwarmUI installer offers to install [Rust](https://rustup.rs). For an existing SwarmUI or a
build by itself, install Rust first.

Setup uses an existing [CUDA 13 toolkit](https://developer.nvidia.com/cuda-downloads) or offers to download
the parts it needs into `ref/cuda`. You can point `CUDA_PATH` at a toolkit installed elsewhere.

Allow several minutes for the first build. As a guide, a Linux build took about 5 minutes and the checkout
with build files occupied 2.7 GB, excluding CUDA and models. A local CUDA download needs about 2 GB extra
while unpacking on Linux or 1.5 GB on Windows. Build time and disk usage vary by machine.

### Install SwarmUI and the backend together

**For a new SwarmUI**, download just the script for your system using GitHub's **Download raw file** button.

* **Windows:** double-click [install swarm and backend.bat](install%20swarm%20and%20backend.bat).
* **Linux:** open a terminal in the download folder and run [install swarm and backend.sh](install%20swarm%20and%20backend.sh).

  ```bash
  sh "install swarm and backend.sh"
  ```

Choose a new installation folder. At **Models root**, enter the full path to your existing **ComfyUI/models**
or **SwarmUI/Models** folder. Choose the parent containing `checkpoints`, `diffusion_models`, `loras`, and
`vae` or `Stable-Diffusion`, `Lora`, and `VAE`. Press Enter for a new empty folder. Models stay in place.
See [Models](#models) for the files you need.

Press Enter to skip optional extensions. Start SwarmUI when prompted or use `Start.bat` or `./Start.sh` in
the new folder. See [new installation and updates](swarm%20backend/README.md#new-installation-and-updates).

### Install for SwarmUI

**Already have SwarmUI?** Use the steps below to add the backend to it.

Stop SwarmUI first. Setup uses SwarmUI's .NET SDK. Open a terminal in the folder containing your SwarmUI
folder so setup can find it automatically. If prompted, select the folder containing `src/SwarmUI.csproj`.

**Windows (PowerShell)**

```powershell
git clone https://github.com/BetaDoggo/comfyui-backend-but-rust
cd comfyui-backend-but-rust
.\install-swarm.bat
```

**Linux**

```bash
git clone https://github.com/BetaDoggo/comfyui-backend-but-rust
cd comfyui-backend-but-rust
./install-swarm.sh
```

1. Start SwarmUI. Under **Server → Backends**, find **comfy-rust Self-Starting** and note its ID.
2. In **Generate**, choose a [supported model](docs/MODELS.md#support-matrix) from your existing folders.
   Set **Exact Backend ID** to that ID for the first image. Try `no humans, scenery, snowy mountains at sunrise`.

See the [SwarmUI guide](swarm%20backend/README.md#let-swarmui-start-it) for existing installs, optional extensions,
[unattended setup](swarm%20backend/README.md#unattended-installation-and-updates) and
[updates and rollback](swarm%20backend/README.md#updating-from-swarmui).

## Build only

To build the command line program and server without installing anything into SwarmUI, or to rebuild after pulling changes:

* **Windows:** double-click [`build.bat`](build.bat).
* **Linux:** run [`build.sh`](build.sh):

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
`--te` and `--vae` for any other file). Files are read in place, and nothing is copied or converted. Both `Stable-Diffusion` and `Stable-diffusion` are accepted on Linux.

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

These use other folders too:

| Model | Files | From |
|---|---|---|
| [Ming-Image 0.2 Design](docs/MODELS.md#ming-image) | `diffusion_models/ming_image_0.2_design_int8_convrot.safetensors`<br>`clip/ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors` (19.5 GB; not the 0.1 one)<br>`VAE/MingImage/ming_image_vae_bf16.safetensors` | [Comfy-Org/Ming-Image](https://huggingface.co/Comfy-Org/Ming-Image) |
| [Ideogram 4.6](docs/MODELS.md#ideogram-46) | `Stable-diffusion/ideogram_4.6_int8_convrot.safetensors`, or the bf16 file<br>`clip/qwen3vl_8b_int8_convrot.safetensors`, or the fp8 `clip/qwen3vl_8b.safetensors`<br>`VAE/flux2-vae.safetensors` | [ideogram-ai/Ideogram-4.6-dev-Comfy](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy) |
| [Z-Image](docs/MODELS.md#z-image) | `diffusion_models/z_image_turbo_int8_convrot.safetensors`, or the base `diffusion_models/z_image_int8_convrot.safetensors`<br>`text_encoders/qwen_3_4b_fp8_mixed.safetensors`<br>`VAE/Flux/ae.safetensors` | [Comfy-Org/Z-Image-Turbo](https://huggingface.co/Comfy-Org/Z-Image-Turbo), [base](https://huggingface.co/Comfy-Org/Z-Image) |
| [FLUX.1 and Kontext](docs/MODELS.md#flux1-and-kontext) | `diffusion_models/flux1-dev-kontext_fp8_scaled.safetensors`, or the all-in-one `Stable-diffusion/flux1-dev-fp8.safetensors`<br>`text_encoders/t5xxl_fp8_e4m3fn_scaled.safetensors`<br>`text_encoders/clip_l.safetensors`<br>`VAE/Flux/ae.safetensors` | [Kontext](https://huggingface.co/Comfy-Org/Flux-1-Kontext-Dev), [FLUX.1 dev](https://huggingface.co/Comfy-Org/Flux-1-Dev), [text encoders](https://huggingface.co/comfyanonymous/flux_text_encoders) |
| [Chroma](docs/MODELS.md#chroma) | `diffusion_models/Chroma1-HD-fp8mixed.safetensors`<br>`text_encoders/t5xxl_fp8_e4m3fn_scaled.safetensors`<br>`VAE/Flux/ae.safetensors` | [Comfy-Org/Chroma1-HD](https://huggingface.co/Comfy-Org/Chroma1-HD) |
| [Qwen-Image-Edit](docs/MODELS.md#qwen-image-and-qwen-image-edit) | `diffusion_models/qwen_image_edit_2511_int8_convrot.safetensors`<br>`text_encoders/qwen_2.5_vl_7b_nvfp4.safetensors`<br>`VAE/QwenImage/qwen_image_vae.safetensors` | [Comfy-Org/Qwen-Image-Edit_ComfyUI](https://huggingface.co/Comfy-Org/Qwen-Image-Edit_ComfyUI), [encoder](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI) |
| [Stable Diffusion 3.5 Medium](docs/MODELS.md#stable-diffusion-35-medium) | `Stable-diffusion/sd3.5_medium_incl_clips_t5xxlfp8scaled.safetensors`, with its text encoders and VAE inside | [Comfy-Org/stable-diffusion-3.5](https://huggingface.co/Comfy-Org/stable-diffusion-3.5) |
| [FLUX.2 dev](docs/MODELS.md#flux2-dev) | `diffusion_models/flux2-dev-nvfp4.safetensors`<br>`text_encoders/mistral_3_small_flux2_fp4_mixed.safetensors`<br>`VAE/flux2-vae.safetensors` | [FLUX.2-dev-NVFP4](https://huggingface.co/black-forest-labs/FLUX.2-dev-NVFP4), [encoder](https://huggingface.co/Comfy-Org/flux2-dev) |
| [FLUX.2 klein](docs/MODELS.md#flux2-klein) | `diffusion_models/flux-2-klein-4b-fp8.safetensors`<br>`text_encoders/qwen_3_4b_fp8_mixed.safetensors`<br>`VAE/flux2-vae.safetensors` | [FLUX.2-klein-4b-fp8](https://huggingface.co/black-forest-labs/FLUX.2-klein-4b-fp8) |
| [FLUX.3 Image klein](docs/MODELS.md#flux3-image-klein) | `diffusion_models/flux3-image-klein-int8-convrot.safetensors`<br>`text_encoders/qwen3vl_4b.safetensors`<br>`VAE/flux2-vae.safetensors` | [flux-3-image-klein-comfy](https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy), after accepting its licence |
| [LTX 2.5](docs/MODELS.md#ltx-25) | `diffusion_models/ltx-2.5-22b-distilled-transformer-nvfp4.safetensors` (13.6 GB)<br>`text_encoders/gemma4-12b-with-proj-ltx-2.5-nvfp4.safetensors` (11.2 GB)<br>`VAE/ltx-2.5-video-vae-conv-bf16.safetensors`<br>`VAE/ltx-2.5-audio-vae-bf16.safetensors` | [DmitryDB/LTX-2.5-ComfyUI-Quants](https://huggingface.co/DmitryDB/LTX-2.5-ComfyUI-Quants) |
| [Pixal3D](docs/MODELS.md#pixal3d) | `diffusion_models/Pixal3D/pixal3d_int8_convrot.safetensors`<br>`clip_vision/dino_v3_L_naf_fp32.safetensors`<br>`VAE/Pixal3D/trellis_2_shape_vae_bf16.safetensors`<br>`VAE/Pixal3D/trellis_2_texture_vae_bf16.safetensors` | [Comfy-Org/Pixal3D](https://huggingface.co/Comfy-Org/Pixal3D) |
| BiRefNet, for 3D from opaque pictures | `background_removal/birefnet.safetensors` | [Comfy-Org/BiRefNet](https://huggingface.co/Comfy-Org/BiRefNet) |
| [Idol](docs/MODELS.md#triposplat-and-idol) | `diffusion_models/idol_fp16.safetensors`<br>`clip_vision/dino_v3_vit_h_bf16.safetensors`<br>`VAE/idol_decoder_fp16.safetensors`<br>`VAE/flux2-vae.safetensors` | [Comfy-Org/Idol](https://huggingface.co/Comfy-Org/Idol) |
| [SeedVR2](docs/MODELS.md#seedvr2) | `diffusion_models/SeedVR2/seedvr2_3b_int8_convrot.safetensors`<br>`VAE/SeedVR2/seedvr2_ema_vae_fp16.safetensors` | [Comfy-Org/SeedVR2](https://huggingface.co/Comfy-Org/SeedVR2) |
| [RelayVSR](docs/MODELS.md#relayvsr) x2 or x4 | `diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors` or `relayvsr_x4_int8_convrot.safetensors`<br>`VAE/relayvsr_flash_vae_x2_fp32.safetensors` or `relayvsr_flash_vae_x4_fp32.safetensors` | [Comfy-Org/RelayVSR](https://huggingface.co/Comfy-Org/RelayVSR) |
| [Steppe](docs/MODELS.md#steppe) | `VAE/ayvae_2d.safetensors`<br>an upscaler in `latent_upscale_models/`, such as `steppe_ayvae_recursive_500M_1step.safetensors`<br>optional translators in `latent_translate_models/` | [TensorForger](https://huggingface.co/TensorForger) |
| [ESRGAN](docs/MODELS.md#esrgan) | `upscale_models/RealESRGAN_x4plus.safetensors` | [Comfy-Org](https://huggingface.co/Comfy-Org/Real-ESRGAN) |
| [RTX Video Super Resolution](docs/MODELS.md#rtx-video-super-resolution) | `upscale_models/nvidia-vfx/nvngx_vsr.dll` and its runtime | NVIDIA's `nvidia-vfx` wheel |

#### Experimental models

These models run, but they aren't a support focus: problems with them may not get fixed, and new
features may skip them. In SwarmUI each needs its extension.

| Model | Files | From |
|---|---|---|
| Nemotron-Labs-Image, [extension](swarm%20backend/nemotron-extension/README.md) | `diffusion_models/Nemotron-Labs-Image-30B-A3B-nvfp4.safetensors` (24 GB, about 17 GB of free RAM) | [HDiffusion/Nemotron-Labs-Image-30B-A3B-NVFP4](https://huggingface.co/HDiffusion/Nemotron-Labs-Image-30B-A3B-NVFP4), or made with `tools/nemotron_image_convert.py`. Non-commercial license |
| WeGen2, [extension](swarm%20backend/wegen2-extension/README.md) | `diffusion_models/WeGen2-nvfp4.safetensors` (39.6 GB, about 33 GB of free RAM) | [HDiffusion/WeGen2-NVFP4](https://huggingface.co/HDiffusion/WeGen2-NVFP4), or made with `tools/wegen2_convert.py`. No license stated |
| DreamLite2, [extension](swarm%20backend/dreamlite2-extension/README.md) | `diffusion_models/DreamLite2/dreamlite2_mobile.safetensors` or `dreamlite2_base.safetensors`<br>`text_encoders/qwen3.5_0.8b.safetensors`<br>`VAE/DreamLite2/taef2.safetensors` | [ByteDance/DreamLite2](https://huggingface.co/ByteDance/DreamLite2), renamed as its extension's page says. CC BY-NC 4.0 |
| MAGI-2 cut to one set of experts, [extension](swarm%20backend/magi2-extension/README.md). [Switched off](docs/MODELS.md#magi-2), not worth using | `Stable-diffusion/magi2_one_set_27b.safetensors` (13.7 GB)<br>`text_encoders/qwen3.5_27b_w4a8_int.safetensors`<br>`VAE/magi2_video_vae.safetensors`<br>`VAE/magi2_audio_vae.safetensors` | The model is made with `tools/magi2_prune.py`, the others are in [JonathanColetti/MAGI-2-ComfyUI-Turbo](https://huggingface.co/JonathanColetti/MAGI-2-ComfyUI-Turbo). Non-commercial license |
| Beers-CPT, [extension](swarm%20backend/beers-extension/README.md). Not worth using | The repository as a folder in `Stable-diffusion/` | [ernie-research/Beers-CPT](https://huggingface.co/ernie-research/Beers-CPT) |

### Generate from the command line

```bash
target/release/diffusion.exe -p "a red fox in a snowy forest" --seed 42 -o fox.png
```

```bash
target/release/diffusion.exe --anima -p "no humans, scenery, mountain lake at sunrise" -o lake.png
```

Use `--dit` with a checkpoint path for [automatic family detection](docs/USAGE.md#model-family), or choose a family
with a flag as in [Models](docs/MODELS.md). [Usage](docs/USAGE.md) lists the flags,
LoRAs and samplers. The command line program can also [write a detailed prompt](docs/MODELS.md#text-generation) from a short
one, or [expand booru tags](docs/MODELS.md#tipo).

### Generate from SwarmUI

Install the comfy-rust extension and SwarmUI starts and stops the server by itself, with its own model folders. The
[SwarmUI backend guide](swarm%20backend/README.md#let-swarmui-start-it) has the steps, and how to run the server by hand.
Keep a real ComfyUI backend next to it for everything this one refuses.

## Documentation

For users:

* [Usage](docs/USAGE.md): command line flags, LoRAs and samplers
* [Activation steering](docs/STEERING.md): Anima's training-free style and concept steering, experimental
* [Supported models by GPU](docs/per-gpu-support.md): which families and features run on which NVIDIA generation
* [Models](docs/MODELS.md): how to use each family, its speed and its limits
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
