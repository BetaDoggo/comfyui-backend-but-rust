# Speed compared with ComfyUI

How long this backend and [ComfyUI](https://github.com/Comfy-Org/ComfyUI) take to make the same picture on the same
computer, with the settings used and how to repeat it. Measured on 30 December 2026.

## Results

Whole images on an RTX 2060 (6 GB), from sending the request to the saved PNG, with the models already loaded once:

| Model | Size | Steps | ComfyUI | This backend | Speedup |
|---|---:|---:|---:|---:|---:|
| Anima Turbo v1.2, int8 on both | 1024×1024 | 6 | 4.40 s | 2.90 s | **1.52×** |
| MOSS Image Base, int8 | 768×768 | 8 | 9.77 s | 5.20 s | **1.88×** |
| Ideogram 4.6, int8 | 1024×1024 | 12 | 33.39 s | 22.93 s | **1.46×** |
| Anima Turbo v1.2, ComfyUI in fp16 | 1024×1024 | 6 | 4.87 s | 3.07 s | 1.59× |

Each time is the median of ten images per backend. Speedup is ComfyUI's time divided by this backend's. The last row
isn't like for like: it's what each backend does by default with Anima's bf16 file, which this backend quantizes to
int8 and ComfyUI runs in fp16. It also comes from an earlier build, so don't compare its times with the first row's.

Sampling alone, without text encoding, model loading, VAE decoding or saving:

| Model | ComfyUI | This backend | Speedup |
|---|---:|---:|---:|
| Anima Turbo v1.2, int8 on both | 0.57 s/it (1.74 it/s) | 0.41 s/it (2.46 it/s) | 1.41× |
| MOSS Image Base, int8 | 1.00 s/it (1.00 it/s) | 0.51 s/it (1.97 it/s) | 1.97× |
| Ideogram 4.6, int8 | 2.45 s/it (0.41 it/s) | 1.80 s/it (0.56 it/s) | 1.36× |
| Anima Turbo v1.2, ComfyUI in fp16 | 0.64 s/it (1.55 it/s) | 0.43 s/it (2.31 it/s) | 1.48× |

The whole-image times are the fairer comparison: this backend's steps leave out the short CPU work between them.

## Are the pictures the same?

No, there are differences between images due to slightly different math, and rounding errors. Image quality should be very similar.

## Settings

### Computer and versions

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 2060, 6 GB, driver 620.85.02 |
| CPU and RAM | AMD Ryzen 5 3600, 24 GB |
| System | Linux 7.3.9, Python 3.14.10 |
| ComfyUI | 0.50.0, commit [`b123640`](https://github.com/Comfy-Org/ComfyUI/commit/b1236404b5548be324833da7504bf4152eface82) |
| ComfyUI's packages | PyTorch 2.16.0+cu132, comfy-kitchen 0.2.45, comfy-aimdo 0.6.2 |
| This backend | `558d33d`; the fp16 Anima row `c75245d` |

### Models

| Model | Diffusion model | Text encoder | VAE | Sampler and schedule |
|---|---|---|---|---|
| Anima, int8 on both | ComfyUI: `anima-turbo-v1.2-int8convrot`, this backend: `anima-turbo-v1.2` | `qwen_3_06b_base` | `qwen_image_vae` | `er_sde`, `simple` |
| Anima, ComfyUI in fp16 | `anima-turbo-v1.2` | `qwen_3_06b_base` | `qwen_image_vae` | `er_sde`, `simple` |
| MOSS | `moss_image_base_int8_convrot` | `qwen3.5_9b_int8_convrot` | `flux2-vae` | `euler`, `simple` |
| Ideogram | `ideogram_4.6_int8_convrot` | `qwen3vl_8b_int8_convrot` | `flux2-vae` | `euler`, Ideogram 4.6 |

Both backends load the same files, except for Anima in int8. There ComfyUI gets an
[int8 ConvRot file](https://huggingface.co/Bedovyy/Anima-INT8), and this backend quantizes the original as it loads, so it
runs slightly more of the model in int8.

### Method

* One image at a time, CFG 1, no LoRAs, of a lighthouse on a cliff. Each image has its own seed and prompt, so neither
  backend can reuse the last one's work.
* **ComfyUI:** a fresh install without custom nodes, started with `--use-ck-attention --fast`.
* **This backend:** the release server with a [GPU calibration](USAGE.md#gpu-calibration) and `--max-pinned-ram` of 4096 MiB
  for Anima and 6144 MiB for the others.
* Only one backend runs at a time, in a new process for every pass. Each pass makes two images that don't count, then five
  that do, and every model runs in both orders.
* The time includes text encoding, sampling, decoding and saving the PNG, but not starting the server.

## Repeating it

[Testing](TESTING.md#comparing-comfyui-and-the-native-server) covers what to install and every option. With the model
files in place and the release CLI and server built:

```bash
python3 tools/compare_backends.py setup
```

```bash
python3 tools/compare_backends.py run --cases anima-int8 moss ideogram --both-orders
```

That calibrates the GPU first; pass `--profile` to use a calibration you already have. Close SwarmUI and anything else
using the GPU.

`setup` always fetches the same ComfyUI commit, but installs the newest packages that commit allows, so a later install can
differ. Results go under `prof/compare/`.
