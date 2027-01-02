# Usage

How to run the command line, and how LoRAs and samplers behave. To set up, see the [README](../README.md). For each
model, see [Models](MODELS.md).

## Command line flags

These are the most common flags. `--help` lists every one, with its default.

### Model family

Pass a checkpoint with `--dit` to detect the image or video family from its safetensors header. The filename can change.
For example, to use an SDXL base checkpoint with its own text encoders and VAE, run

```bash
target/release/diffusion --dit "models/Stable-diffusion/landscape.safetensors" -p "no humans, scenery, a mountain lake at sunrise"
```

The detected family supplies the same defaults as its flag. Use `--models` or `MODELS_ROOT` for companion files, or
give their paths with `--te` and `--vae`. The path after `--dit` is used as given. Beers-CPT also accepts its folder.

An explicit family flag skips detection, even with `--dit`. If the header is unfamiliar, check the file or pass the
matching flag. With neither a family nor a checkpoint, the CLI runs Krea 2. Text generation and tools still need their flags.

| Flag | Runs |
|---|---|
| `--krea2` | [Krea 2](MODELS.md#krea-2) |
| `--anima` | [Anima](MODELS.md#anima), or [Refrain](MODELS.md#refrain) with its file in `--dit` |
| `--moss` | [MOSS Image](MODELS.md#moss-image) |
| `--qwen21` | [Qwen Image 2.1](MODELS.md#qwen-image-21) |
| `--ming` | [Ming-Image](MODELS.md#ming-image) |
| `--ideogram` | [Ideogram 4.6](MODELS.md#ideogram-46) |
| `--zimage` | [Z-Image](MODELS.md#z-image) |
| `--flux` | [FLUX.1 and Kontext](MODELS.md#flux1-and-kontext) |
| `--chroma` | [Chroma](MODELS.md#chroma) |
| `--flux2` | [FLUX.2 klein](MODELS.md#flux2-klein) and [FLUX.2 dev](MODELS.md#flux2-dev) |
| `--flux3` | [FLUX.3 Image klein](MODELS.md#flux3-image-klein) |
| `--qwen-image` | [Qwen-Image and Qwen-Image-Edit](MODELS.md#qwen-image-and-qwen-image-edit) |
| `--sd3` | [Stable Diffusion 3.5 Medium](MODELS.md#stable-diffusion-35-medium) |
| `--sd`, `--sdxl` | [SD 1.x and SDXL](MODELS.md#sd-1x-and-sdxl) |
| `--h3` | [MiniMax H3](MODELS.md#minimax-h3) video |
| `--ltx` | [LTX 2.5](MODELS.md#ltx-25) video |
| `--h3-image` | [MiniMax-H3-Image](MODELS.md#minimax-h3-image) |
| `--nemotron`, `--beers`, `--dreamlite2`, `--wegen2`, `--magi2` | The [experimental models](MODELS.md#experimental-models) |
| `--pixal3d a.png`, `--triposplat a.png` | [Pixal3D](MODELS.md#pixal3d) and [Idol](MODELS.md#triposplat-and-idol): 3D from a picture |
| `--remove-background a.png` | [BiRefNet](MODELS.md#background-removal-birefnet) |
| `--super-res a.png` | [RTX Video Super Resolution](MODELS.md#rtx-video-super-resolution) |
| `--generate-text`, `--tipo` | [Text generation](MODELS.md#text-generation) and [TIPO](MODELS.md#tipo) |

### Every family

| Flag | Meaning |
|---|---|
| `-p`, `--negative` | The prompt and negative prompt |
| `-o` | The output file, `output.png` or `output.mp4` by default |
| `--width`, `--height` | The size, 1024x1024 by default. Multiples of 16 for most models, 8 for SD 1.x and SDXL, 32 for LTX 2.5 and the experimental ones but Nemotron |
| `--steps`, `--cfg`, `--shift` | Default to the family's own. `--shift` is refused where the model fixes its schedule: SD 1.x, SDXL, LTX 2.5, MiniMax H3 and MiniMax-H3-Image |
| `--sampler`, `--scheduler` | See [Samplers](#samplers) |
| `--seed` | The same seed gives the same noise as ComfyUI's KSampler |
| `-n N` | Images per prompt, each with the next seed |
| `--batch N` | Sample up to N of those images together |
| `--prompt-file f.txt` | Run each line as a prompt, with the models loaded once |
| `--lora path[:strength[:clip_strength]]` | Repeatable, see [LoRAs](#loras) |
| `--models` | The models folder, instead of `MODELS_ROOT` |
| `--dit`, `--te`, `--vae` | The diffusion model, text encoder and VAE files |
| `--te2` | FLUX.1's second text encoder, CLIP-L |
| `--guidance` | FLUX.1 dev and Kontext: the distilled guidance, 3.5 by default. Chroma: 0 by default. FLUX.2 dev: 3.5 |

H3's output file must be a type that holds H.264 and AAC, such as mp4. In prompts for MOSS Image, H3 and Ideogram, write
`\(` and `\)` for plain parentheses. MOSS Image and Qwen Image 2.1 prompts that start with `<|im_start|>` supply their own
chat turns.

### Pictures and other inputs

| Flag | Meaning |
|---|---|
| `--image a.png` | A picture to edit or refer to (repeatable): Krea 2, Qwen Image 2.1, Ideogram 4.6, FLUX.1 Kontext, FLUX.2 klein, FLUX.3, MiniMax H3, MiniMax-H3-Image, Beers-CPT, DreamLite2, WeGen2, and SnapRef and Refrain on their models |
| `--ref-image`, `--ref-method` | Krea 2: [reference latents](MODELS.md#reference-images) |
| `--init-image a.png`, `--denoise` | Anima: start from a picture |
| `--ref-video`, `--ref-video-sound`, `--ref-audio`, `--first-frame`, `--last-frame` | MiniMax H3: [references and keyframes](MODELS.md#reference-pictures-and-keyframes) |
| `--frames N` | MiniMax H3: the clip's length |
| `--context-windows`, `--riflex`, `--sparse` | MiniMax H3: long clips. See [context windows](MODELS.md#context-windows), [RIFLEx](MODELS.md#riflex) and [sparse attention](MODELS.md#sparse-attention) |
| `--snapref file` | Anima's [SnapRef](MODELS.md#snapref) and MOSS Image's [SnapRef Moss](MODELS.md#snapref-moss) |
| `--style-image`, `--concept`, `--steer` | Anima: [activation steering](STEERING.md). Krea 2 takes `--style-image` |

### Speed and memory

| Flag | Meaning |
|---|---|
| `--attention flash` | More exact attention than the default `int8`, and slower: about 15% on Krea 2, and twice as slow on SD 1.x and SDXL. WeGen2 uses it by default |
| `--override-attention` | Ming-Image and Ideogram 4.6: int8 attention on every block, which can spoil the picture |
| `--no-quant` | Run a float or fp8 Anima or MOSS Image file in bf16, or SD's UNet in fp16, instead of quantizing it to int8 |
| `--lossy` | [Faster paths that change the picture](MODELS.md#faster-paths-that-change-the-picture) |
| `--fp16-shortcuts`, `--no-fp16-shortcuts` | [For RTX 20-series cards](MODELS.md#fp16-shortcuts-on-an-rtx-20-series), on by default there |
| `--reserve-vram MB` | VRAM left for other programs, 256 by default |
| `--max-pinned-ram MiB` | Limits the RAM the program locks for the GPU. `4096` allows 4 GiB. Use it when RAM is tight; loading and streaming can get slower |
| `--threads N` | Threads that read the model files, 6 by default. Use 1 on a hard drive or with little RAM |
| `--legacy-offload` | The older way of choosing what stays in VRAM |

Set `PROFILE=1` to print the time each stage takes, transfers and peak memory. ffmpeg is stopped after 1800 seconds;
`COMFY_FFMPEG_TIMEOUT_SECS` changes that.

## GPU calibration

A calibration measures which kernels are fastest on your GPU, and saves the result to a file. Run it once with nothing else
using the GPU. It needs no models.

```bash
target/release/diffusion --benchmark-gpu gpu-profile.json
```

Then add these to a command, or to the [server](../swarm%20backend/README.md#gpu-calibration):

| Option | Effect |
|---|---|
| `--gpu-profile gpu-profile.json` | Uses the fastest int8 kernels measured. Pictures don't change |
| `--auto-attention` | Also picks `int8` or `flash` attention by measured speed. Can change pictures |
| `--auto-fp16-shortcuts` | RTX 20-series: also turns fp16 shortcuts on or off by measured speed. Can change pictures |

Use either an auto option or the matching manual one (`--attention`, `--fp16-shortcuts`), not both. The file identifies your
GPU, so keep it to yourself. Calibrate again after a driver or hardware change.

## LoRAs

Use SwarmUI's LoRA parameter, or repeat `--lora path[:strength[:clip_strength]]`. The text encoder strength defaults to the
model strength.

```bash
target/release/diffusion.exe --moss --lora moss-dmdv1.safetensors --steps 8 --cfg 1 -p "a stone lighthouse on a sea cliff at dawn, no people" -o lighthouse.png
```

LoRAs are baked into the weights in RAM before the first image, as ComfyUI does for quantized models. That takes a few
seconds after a change, about 11 on H3, and sampling is then as fast as without. When RAM can't hold the changed weights,
each block is patched on the GPU every time it's copied there, which makes every step slower. The model file never changes.

Every format ComfyUI reads works: plain LoRA, LoCon, DoRA, LoHa, LoKr, GLoRA, OFT, BOFT, `diff` and `set`. As in ComfyUI,
keys that match nothing in the model are logged and skipped, so a LoRA for another model changes nothing.

* OFT, BOFT and Tucker LoKr apply here, where ComfyUI skips them on int8 models, so pictures differ.
* Large LoHa and LoKr files bake slowly.
* LoRA hooks are refused, and so are different LoRAs on the positive and negative prompts.
* SnapRef files go to `--snapref`, not `--lora`. pi-H3 adapters go to `--lora`, one at a time.
* LTX 2.5, MiniMax-H3-Image, HyperFlow H3 Flash, SeedVR2, RelayVSR and the experimental models take no LoRAs. Nor do the text encoders of
  MiniMax H3, Ming-Image, Qwen-Image and SenseNova U1.6.

## Samplers

Every ComfyUI sampler and scheduler runs on the image models and MiniMax H3, plus SwarmUI's `turbo`, `align_your_steps`,
`flux2`, `ideogram4`, `ideogram4turbo` and `ltxv`. `ltxv-image` is refused. These schedulers belong to one model each:

| Scheduler | For |
|---|---|
| `ideogram46` | [Ideogram 4.6](MODELS.md#ideogram-46) |
| `hyperflow` | [HyperFlow H3 Flash](MODELS.md#hyperflow-h3-flash) |
| `ltx25` | [LTX 2.5](MODELS.md#ltx-25), 8 steps |
| `piflow`, `piflow_1_5` | [pi-H3](MODELS.md#pi-h3) 1.0 and 1.5 |

```bash
target/release/diffusion.exe --anima --sampler dpmpp_2m_sde_gpu --scheduler karras --steps 12 --cfg 4 --negative "lowres" -p "no humans, scenery, mountain lake"
```

* Stochastic samplers and high CFG move the picture further from ComfyUI's than `euler` does.
* `dpm_fast` and `dpm_adaptive` can leave visible noise, as in ComfyUI.
* `turbo` and `align_your_steps` suit few of these models, as in ComfyUI.
* The SDE samplers are slower: 2.4 s for an Anima image with `dpmpp_2m_sde`, against 1.3 s with `euler`.
