# Models

What each model family needs, how to run it, how fast it is and what it refuses. Timings are from an RTX 5070 12 GB with
64 GB of RAM, once warm, unless another card is named. The files each family reads are listed in the
[README](../README.md#models).

Pictures are close to ComfyUI's for the same seed, but not identical, because the math rounds differently. Few-step
models, stochastic samplers and high CFG magnify the difference.

| Family | Generates | Sampler default | Checkpoint this engine accepts |
|---|---|---|---|
| Krea 2 Turbo | Images | `euler`, `simple` | [any ComfyUI format](#file-formats) |
| Anima | Images | `er_sde`, `simple` | [any ComfyUI format](#file-formats) |
| MOSS Image | Images | `euler`, `simple` | [any ComfyUI format](#file-formats) |
| Qwen Image 2.1 | Images with alpha, and edits | `euler`, `simple` | [any ComfyUI format](#file-formats) |
| Ming-Image 0.2 Design | Images with alpha | `euler`, `simple`, 12 steps, CFG 1 | [any ComfyUI format](#file-formats) |
| SD 1.x and SDXL | Images | `euler`, `simple`, 20 steps, CFG 7 on the CLI | fp16, bf16, fp32 or fp8 base checkpoints with their CLIP and VAE |
| MiniMax H3 | Video with audio | `res_multistep`, `simple` | `w6a8`, int8 ConvRot or tela's NVFP4 as they are, and [other ComfyUI formats](#file-formats) |
| HyperFlow H3 Flash | Video with audio, with reference pictures on `ref2va` | `euler` or `res_multistep`, `hyperflow`, 6 steps | int8 ConvRot, ComfyUI's single file of either task |
| LTX 2.5, distilled | Video with sound, also from a first picture | `euler_ancestral`, `ltx25`, 8 steps, CFG 1 | NVFP4, int8 ConvRot or bf16 |
| pi-H3 (2- and 4-step DWD adapters) | Video with audio | `euler`, `piflow` (`piflow_1_5` for 1.5's adapters), the adapter's steps, CFG 1 | the adapter on H3's `w6a8` or NVFP4 checkpoint |
| MiniMax-H3-Image | Images | `euler`, `simple`, 6 steps | int8 ConvRot or ComfyUI NVFP4 as they are, and [other ComfyUI formats](#file-formats). Use `--h3-image` or [automatic detection](USAGE.md#model-family). `--h3` requires video weights |
| SenseNova U1.6 | Images in pixel space, and edits | `euler`, `normal`; 8 steps at CFG 1 with its LoRA | [any ComfyUI format](#file-formats), such as `sensenova_u1.6_8b_mot_int8_convrot` |
| Pixal3D | A 3D mesh from one image | the example workflow's four `euler` samplers | [any ComfyUI format](#file-formats), such as `pixal3d_int8_convrot` |
| Idol (TripoSplat) | A 3D gaussian splat from one image | `dpmpp_2m`, `simple`, 20 steps, CFG 3 | Comfy-Org's fp16 files |
| SeedVR2 3B | A restored copy of a picture (SwarmUI's SeedVR stage) | `euler`, `simple`, 1 step, CFG 1 | [any ComfyUI format](#file-formats), such as `seedvr2_3b_int8_convrot` |
| RelayVSR | A video upscaled x2 or x4 (the RelayVSR extension's stage) | `euler`, `simple`, 1 step, CFG 1 | keyframe models in [any ComfyUI format](#file-formats), fp32 Flash decoders |
| Steppe, with AyVAE | A picture upscaled 2x, 4x or 8x in latent space, and latents translated between VAEs | its own: 1 step, or more on base models | the released files (AyVAE and FLUX.2 upscalers, translators); not the video upscalers |
| [ESRGAN](#esrgan) | RGB pictures upscaled in tiles | none | RRDBNet safetensors |
| RTX Video Super Resolution | A picture or video upscaled up to x4, or deblurred | none: no sampling | NVIDIA's `nvngx_vsr.dll`, with its runtime |
| Ideogram 4.6 | Images, and edits | `euler`, `ideogram46`, 12 steps, CFG 1 | [any ComfyUI format](#file-formats) |
| Z-Image | Images | Turbo: `euler`, `simple`, 8 steps, CFG 1. Base: 25 steps, CFG 4 | [any ComfyUI format](#file-formats) |
| FLUX.1 dev, Kontext and schnell | Images, and edits with Kontext | `euler`, `simple`, 20 steps (schnell 4), CFG 1 | [any ComfyUI format](#file-formats), alone or with the text encoders and VAE inside |
| Chroma | Images | `euler`, `beta`, 26 steps, CFG 4 | [any ComfyUI format](#file-formats) |
| FLUX.2 klein | Images, and edits | `euler`, `flux2`, 4 steps, CFG 1 | [any ComfyUI format](#file-formats) |
| FLUX.2 dev | Images, and edits | `euler`, `flux2`, 20 steps, CFG 1 | [any ComfyUI format](#file-formats) |
| Qwen-Image and Qwen-Image-Edit | Images, and edits | `euler`, `simple`, 40 steps, CFG 4; 4 steps at CFG 1 with a Lightning LoRA | [any ComfyUI format](#file-formats) |
| Stable Diffusion 3.5 Medium | Images | `euler`, `simple`, 40 steps, CFG 4.5 | [any ComfyUI format](#file-formats), alone or with the text encoders and VAE inside |
| FLUX.3 Image klein | Images, and edits | `er_sde`, `simple`, 16 steps, CFG 1 | [any ComfyUI format](#file-formats) |

[Experimental](#experimental-models), and not a support focus:

| Family | Generates | Sampler default | Checkpoint this engine accepts |
|---|---|---|---|
| Nemotron-Labs-Image | Images, as visual tokens from a language model | none: token temperature 0.9 | the file `tools/nemotron_image_convert.py` writes (`nvfp4-v1`) only |
| Beers-CPT | Images in pixels, and edits; not worth using | its own: 75 steps, CFG 4 (6, and image CFG 1.25, for edits) | the bf16 release, quantized to int8 ConvRot at load |
| DreamLite2 | Images, edits and compositions | its own: 4 steps on Mobile, 20 with guidance on Base | the release's files |
| WeGen2 | Images, edits and compositions in pixels | its own: 49 steps, CFG 4 | the file `tools/wegen2_convert.py` writes |
| MAGI-2, cut to one set of experts | Video with sound, as a coloured haze; switched off | its own: 16 steps, or 8 with the turbo LoRA, no CFG | the file `tools/magi2_prune.py` writes |

## Support matrix

What each family does through this backend. **Yes** means it works; the sections below have the details. **Refused**
means the engine returns an error that SwarmUI shows, and never drops the setting.

| | Krea 2 Turbo | Anima | MOSS Image | Qwen Image 2.1 | SD 1.x and SDXL | MiniMax H3 | Pixal3D |
|---|---|---|---|---|---|---|---|
| Makes | Images | Images | Images | Images with alpha | Images | Video with audio | A mesh from one image |
| Checkpoint, best | int8 ConvRot | int8 ConvRot | int8 ConvRot | int8 ConvRot | fp16 with its CLIP and VAE | `w6a8`, int8 ConvRot or NVFP4 | int8 ConvRot |
| [Other ComfyUI formats](#file-formats) | Yes | Yes | Yes | Yes | bf16, fp32 and fp8: yes; an int8 UNet input layer refused | Yes, but for HyperFlow | Yes |
| Every sampler and scheduler | Yes | Yes | Yes | Yes | Yes | Yes | Fixed to the example's four `euler` |
| CFG and negative prompts | Yes | Yes | Yes | Yes | Yes | Yes | - |
| Rescale, Renorm, Zero Star, TCFG | Yes | Yes | Yes | Yes | Rescale refused, the others yes | Refused | - |
| Conditioning multipliers, Zero Negative | Yes | Yes | Yes | Yes | Yes | Yes | - |
| Batch size (sampled together) | Yes | Yes | Yes | Yes | Yes | Refused above 1 | First image only |
| Variation seed | Yes | Yes | Yes | Yes | Yes | Yes | - |
| Live previews | Yes | Yes | Yes | Yes | Yes | First frame only | - |
| LoRAs | Yes | Yes | Yes | Yes | Yes | Yes (the turbo LoRA's ComfyUI file) | - |
| Text encoder LoRAs | Yes | Yes | Yes | Yes | Yes | Yes | - |
| Prompt Images and reference images | Yes | Refused, but for SnapRef and Refrain | Refused, but for SnapRef Moss | Yes | Refused | Yes (pictures, keyframes and videos) | The input itself |
| Prompt weights | `<weight>`: yes | Yes | Yes | `<weight>`: yes | Yes | Yes | - |
| `<break>` | Yes | Yes; weights after it refused | Yes | Yes | Yes | Refused | - |
| `<alternate>`, `<fromto>` | Yes | Yes | Yes | Yes | Yes | Yes | - |
| `<region>`, `<object>` | Yes | Yes | Yes | Yes | Yes | Refused | - |
| Init images, refiners, inpainting (partial sampling) | Yes | Yes | Yes | Yes | Yes | Refused | - |
| VAE tiling (VAE Tile Size) | Yes | Yes | Yes | Yes | Yes | Only the 256 / 64 tile | - |
| Seamless Tileable | Refused | Refused | Refused | Refused | Refused | Refused | - |
| Background removal | - | - | - | - | - | - | Yes (BiRefNet) |

LTX 2.5, HyperFlow H3 Flash, pi-H3, MiniMax-H3-Image, SenseNova U1.6, Ming-Image, Ideogram 4.6, Z-Image, FLUX, Chroma,
Qwen-Image, Stable Diffusion 3.5, Idol, SeedVR2, RelayVSR, Steppe, ESRGAN, RTX Video Super Resolution,
Nemotron-Labs-Image, Beers-CPT, DreamLite2, WeGen2 and MAGI-2 aren't in this matrix; their own sections below say what
they take. ControlNet, IP-Adapter, style models, GLIGEN, LoRA hooks and embeddings are refused on every family. Anima
takes both `(word:1.2)` and `<weight>`; Qwen Image 2.1's encoder reads `(word:1.2)` as plain text. SD 1.x and SDXL take
`(word:1.2)` in a plain prompt and `<weight>` through SwarmUI's text node, which reads parentheses literally, as
SwarmUI's own node does.

### Batches

The images of a batch are sampled together, as many at a time as fit in VRAM. This saves the most time when the model
streams from RAM and the images are small: four 512x512 Krea 2 images took 4.26 s together and 7.83 s one at a time. At
1024x1024 it makes little difference.

### File formats

Diffusion models and text encoders load from any format that ComfyUI itself reads, and one file can mix them layer by layer:

* bf16, fp16 and fp32
* fp8 (`e4m3fn` and `e5m2`), plain, scaled, or in the older `scaled_fp8` files
* int8, with or without ConvRot
* `w3a8`, `w4a8`, `w5a8`, `w6a8`, `convrot_w4a4`, NVFP4 and MXFP8

Files whose tensor names have a prefix, as in a full checkpoint (`model.diffusion_model.`, `model.model.`, `net.` or `model.`), load too.

An int8 ConvRot file (groups of 256) runs as it is and loads fastest. Other formats are turned into int8 ConvRot in RAM as
they load, which takes a few seconds and about a byte of RAM for each weight, so a smaller file such as `w4a8` runs at int8's
speed but saves only disk space. The file itself is only read. When RAM is too short for that, FLUX
models and the Qwen3 and Mistral text encoders convert each layer every time it's read, which is slower. Other models refuse to load.

`--no-quant` (No Quant in the SwarmUI backend's settings) runs float and fp8 files of Anima and MOSS Image in bf16 instead,
and SD's UNet in fp16. It refuses blocks that mix float and quantized weights.

Refused: GGUF, PyTorch pickle files (`.ckpt`, `.pt`, `.pth`, `.bin`), and formats ComfyUI has no name for. MiniMax H3's and Ming-Image's own text encoders, LTX 2.5, HyperFlow H3 Flash and the
[experimental models](#experimental-models) take only the files their sections name. Refrain takes its BF16 and FP8 files.

### Shared features

* **Partial sampling** (init images, refiners, inpainting): a batch of different masks is refused except on MOSS Image.
* **VAE tiling**: a picture that runs out of VRAM whole is tried again in tiles.
* **LoRAs** are baked into the weights before sampling, so they cost no time per step, unless RAM can't hold the changed
  weights. See [LoRAs](USAGE.md#loras).
* **`<break>`** is refused with Prompt Images on Krea 2.
* **Latent operations** are refused on video and audio latents.
* **Model Attention Backend** takes `int8` and `flash` on Krea 2, Anima and MOSS Image, and `fp4`, a test, on Anima.

### Faster paths that change the picture

* **`--lossy`** (Lossy in the SwarmUI backend's settings) speeds up Anima, MOSS Image, [WeGen2](#wegen2) and the reading
  of prompt pictures on Krea 2, Qwen Image 2.1 and MiniMax H3. On Anima and MOSS Image it saves about 3% a step. WeGen2's
  edits move the furthest.
* **`--fp16-shortcuts`**: see [below](#fp16-shortcuts-on-an-rtx-20-series).

### fp16 shortcuts on an RTX 20-series

RTX 20-series cards have no fast bf16, so `--fp16-shortcuts` runs large bf16 products in fp16 there. It is on by default
on those cards only, and `--no-fp16-shortcuts` turns it off. Pictures change slightly, even with int8 checkpoints. With
bf16 weights (`--no-quant`), Anima took 0.86 s an evaluation with it and 3.69 s without on an RTX 2060. It also speeds up
[Steppe](#steppe), [DreamLite2](#dreamlite2), MiniMax-H3-Image edits and [pi-H3](#pi-h3).

## Krea 2

Runs int8 Krea 2 Turbo checkpoints, W8A8 or ConvRot, with the Qwen3-VL 4B text encoder and the Qwen-Image VAE. Defaults:
1024x1024, 8 steps, `euler`, `simple`, CFG 1, shift 1.15.

```bash
target/release/diffusion.exe -p "a red fox sitting in a snowy forest, golden hour, photograph" --seed 42 -o fox.png
```

A Qwen3 4B text encoder without the vision tower is refused.

A 1024x1024 image takes about 5.3 s, at 0.58 to 0.61 s a step (ComfyUI: about 9.0 s). On an RTX 2060 it takes 19 s, at
2.3 s a step.

### Reference images

SwarmUI's Prompt Images reach Krea 2 in one of two ways:

* **Through the text encoder**, the default (`--image`). The prompt can refer to them as `Picture 1`, `Picture 2` and so on.
* **As reference latents** too, with SwarmUI's Enable Reference Latents (`--ref-image`, with `--ref-method index` or
  `index_timestep_zero`). These are for edit LoRAs: the base model mostly copies the reference.

```bash
target/release/diffusion.exe -p "no people, a stone lighthouse at sunset" --image ref_small.png --ref-image ref_full.png --ref-method index
```

The CLI reads PNGs at their own size. SwarmUI scales them to about 384x384 for the text encoder. Other reference methods
are refused.

## Anima

Runs Anima checkpoints with the Qwen3 0.6B text encoder and the Qwen-Image VAE. SwarmUI's default
sampler for it is `er_sde`. Prompts take `(word:1.2)` emphasis.

```bash
target/release/diffusion.exe --anima -p "no humans, scenery, mountain lake at sunrise" --seed 42 -o lake.png
```

An int8 file that keeps some layers in bf16 has those quantized too, where ComfyUI runs them in bf16, except modulation
layers, which stay bf16 when all of them are.

Eight steps at 1024x1024 take 0.87 s to sample (ComfyUI: 1.59 s), and a whole image about 1.0 s. On an RTX 2060 a
6-step image takes 2.93 s.

Anima drifts towards explicit images even on neutral prompts, so choose prompts with care.

### Anima-Gem-2.9B

[Anima-Gem-2.9B v3](https://huggingface.co/aivv73/Anima-Gem-2.9B) is Anima with 40 blocks instead of 28. Put the bf16 or
int8 file in `diffusion_models/` and use Anima's text encoder and VAE.

Its author suggests Euler, `sgm_uniform`, 30 steps and CFG 4.5, at sizes such as 1024x1024, 896x1152 and 1152x896, with
lowercase Danbooru tags and a short description. `Anima-Gem-2.9B-Turbo-LoRA.safetensors` is for 4 to 8 steps at CFG 1
with Euler and `simple`.

LoRAs for the 28-block Anima work: they are moved to the matching blocks as they load. A 40-block LoRA that trains only
blocks below 28 is mistaken for one of those and lands on the wrong blocks. A LoRA with more blocks than the model is
refused.

An evaluation at 1024x1024 takes 0.33 s, and 0.64 to 0.65 s on an RTX 2060.

### FP4 attention (test)

`--attention fp4`, or `fp4` in SwarmUI's Model Attention Backend, runs Anima's attention in FP4 on an RTX 50-series card.
It is about 4% faster than int8, and compositions move further from exact attention. Every other model and card refuses
it.

### FP4 weights (test)

`--fp4-weights` runs a bf16 or fp8 Anima checkpoint's main layers in FP4 on an RTX 50-series card: 87 to 89 ms an evaluation
against 108 to 110 ms for int8, with clearly worse pictures. Int8 files, LoRAs and SnapRef are refused with it. On the
server, `--fp4-yolo` turns on both FP4 tests.

### SnapRef

[SnapRef](https://github.com/ArcAnima/SnapRef) makes Anima draw a character or an art style from pictures, while the
prompt describes the scene. In SwarmUI, use the [SwarmUI-SnapRef](https://github.com/BetaDoggo/SwarmUI-SnapRef) extension.

```bash
target/release/diffusion.exe --anima --snapref Lora/snapref_v2a.safetensors --image robot.png -p "no humans, robot, sitting on a park bench, autumn leaves"
```

| `--snapref-mode` | Takes from the pictures |
|---|---|
| `cs` | Character and style |
| `char` | Character only |
| `style` | Art style only. Needs an adapter with a style branch, such as `v2s-pre1` |
| `mix` | Each picture its own role, from `--snapref-roles char,style`. Needs a style branch too |

* `--snapref-strength` and `--snapref-style-strength` set how much the pictures count, and `--snapref-fidelity` below 1
  follows the prompt more freely. Either one away from 1 is slower.
* `--snapref-two-characters` reads each character picture as a different character, two at most. It needs `v3`.

One picture adds about 225 ms once, and an evaluation takes 183 ms instead of 129 ms.

Refused: `ref_guidance_on`, and more than one SnapRef node.

### Refrain

[Refrain](https://huggingface.co/0ppxnhximxr/Refrain) is an Anima model with reference pictures built in, which runs some
of its blocks more than once. It uses Anima's text encoder and VAE. Its author suggests Euler, `simple`, 28 steps and CFG
4.5. The weights have their own non-commercial license.

* **Passes** (`--refrain-passes`): 1, 2 (the default) or 3. More is slower.
* **Pictures**: up to eight, as character and style (`cs`), `char`, `style`, or `mix` with a role each.
* **Pictures' modes** are set with `--refrain-mode`, `--refrain-roles` and `--refrain-strengths`.
* **Two characters** (`--refrain-two-characters`): two pictures of two different people, each kept to its own side if you
  choose a layout (`--refrain-layout`).

```bash
target/release/diffusion --anima --dit Stable-Diffusion/Refrain-BF16.safetensors --image robot.png --cfg 4.5 --steps 28 --sampler euler -p "no humans, robot, sitting on a park bench, autumn leaves" --negative "worst quality"
```

In SwarmUI, use the [Refrain extension](../swarm%20backend/refrain-extension/README.md). On an RTX 2060 a 1024x1024 step
takes 1.03 s, 1.49 s and 1.95 s at 1, 2 and 3 passes.

Refused: SnapRef, the style reference, activation steering and FP4 on a Refrain file, and LoRAs for more than 28 blocks,
such as Anima-2.9B's.

## MOSS Image

Runs MOSS Image checkpoints with the Qwen3.5 9B text encoder and the Flux 2 VAE. Prompts are literal: there is no `(word:1.2)` emphasis.

```bash
target/release/diffusion.exe --moss -p "a stone lighthouse on a sea cliff at dawn, no people" --steps 20 --cfg 4 --negative "blurry" -o lighthouse.png
```

Twenty steps at 1024x1024 and CFG 4 take 11.0 to 11.5 s (ComfyUI: 12.0 s). On an RTX 2060, 8 steps at 768x768 and CFG 1
take 4.74 s a picture.

### MOSS-TARD

[LyloGummy's MOSS-TARD v1](https://huggingface.co/lylogummy/MOSS-TARD-v1) adds artist styles to MOSS Image. Name artists
in the prompt as `by artist`, `@artist` or an exact name, with `(@artist:0.8)` for a weight.

```bash
target/release/diffusion.exe --moss --dit MossTard_v1_int8_convrot.safetensors -p "no humans, scenery, a stone lighthouse on a cliff, (@wlop:0.8), by mika pikazo" --moss-tard-blend --steps 20 --cfg 3.2 -o lighthouse.png
```

`--moss-tard-strength` goes from 0 to 2.5. With another MOSS Image checkpoint, give the separate engram file with
`--moss-tard-table`. In SwarmUI, use the [MOSS-TARD extension](../swarm%20backend/moss-tard-extension/README.md).

### SnapRef Moss

[SnapRef Moss](https://huggingface.co/0ppxnhximxr/SnapRef-Moss-PRE1) does for MOSS Image what SnapRef does for Anima, with
one to four pictures. In SwarmUI, the SwarmUI-SnapRef extension sends it.

```bash
target/release/diffusion.exe --moss --dit diffusion_models/moss_image_base_bf16.safetensors --snapref Lora/snapref_moss_v1_pre1.safetensors --image robot.png -p "no humans, robot, standing on a beach at sunset, full body" --negative "blurry, low quality" --steps 20 --cfg 4
```

* **Background:** a picture with transparency is read where it is opaque. Otherwise the background is removed with
  `background_removal/isnetis.onnx`. `--snapref-background keep` reads the whole picture.
* **PRE1** reads characters only (`--snapref-mode char`).
* `--skip-layers 22` is the skip-layer guidance its author recommends. The SwarmUI extension turns it on by default.

At 1024x1024 a step takes 618 ms with one picture, against 552 ms without.

Refused: more than four pictures, `--snapref-megapixels`, and more than one SnapRef Moss node.

#### SnapRef Moss v4

[SnapRef Moss v4](https://huggingface.co/0ppxnhximxr/SnapRef-Moss-v4) adds the modes Anima's SnapRef has: `cs`, `char`,
`style` and `mix`, with `--snapref-character-strength` and `--snapref-style-strength`. `--snapref-two-characters` reads
the character pictures as different people. The FP8 file is the smaller one (740 MB, against 2.9 GB).

## Qwen Image 2.1

Runs Qwen Image 2.1 checkpoints with the Qwen3-VL 8B text encoder and an RGBA VAE, so images can have
transparency. Use CFG 1: pictures turn oversharp at 1.5 and break into stripes at 3, in ComfyUI too.

```bash
target/release/diffusion.exe --qwen21 -p "no people, a stone lighthouse on a rocky coast at sunset, calm sea" --steps 8 -o lighthouse.png
target/release/diffusion.exe --qwen21 --image lighthouse.png -p "turn it into a night scene with a starry sky" --steps 8 -o night.png
```

`--image`, or Prompt Images in SwarmUI, are the pictures to edit or combine. Refer to them by number, as in `put the boat
from picture 2 on the sea in picture 1`. SwarmUI drops their transparency, so an edit
of a transparent picture can come back with a pink background. The CLI keeps it.

A 1024x1024 step takes 0.36 s (ComfyUI: 0.46 s), and a step of a 768x768 edit 0.22 s. On an RTX 2060 a warm 1024x1024
picture takes 15.5 s, and a 2048x2048 one 88 s.

## Ming-Image

Runs [Ming-Image 0.2 Design](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design), a model for posters and other
designs, from Comfy-Org's int8 ConvRot files. Ask for a transparent background and you get one. The model card uses 12
steps, CFG 1 and 2048x2048.

```bash
target/release/diffusion.exe --ming -p "a travel poster of a stone lighthouse, no people, the title reads NORTH COAST" -o poster.png
```

Use the 0.2 text encoder: SwarmUI asks for the 0.1 one, which the engine swaps for the 0.2 file when the model's name
contains `0.2`. Leave attention at its default, because int8 on every block (`--override-attention`) ghosts the text.

Twelve steps take 3.92 to 3.98 s at 1024x1024 (ComfyUI: 4.86 s) and 20.4 s at 2048x2048.

Refused: Prompt Images and reference latents, text encoder LoRAs, prompt weights and `<break>`.

## Ideogram 4.6

Runs [Ideogram 4.6 dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) with the Qwen3-VL 8B text encoder and the Flux 2 VAE. Defaults: 12 steps, `euler`, CFG 1, and its
own `ideogram46` schedule. There is no transparency.

```bash
target/release/diffusion.exe --ideogram -p "no humans, scenery, a stone lighthouse on a rocky coast at sunset, calm sea" -o ideogram.png
```

* **Edits:** `--image`, or Prompt Images in SwarmUI. The first picture is the one edited. Showing the pictures to the text
  encoder as well (`--prompt-image`, or SwarmUI's Text Encoded Image) stops many edits from working, so it is off unless
  you ask for it.
* **Magic Prompt:** the Ideogram Magic Prompt parameter in SwarmUI writes Ideogram's JSON caption from a short prompt. It
  needs `qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors` and can't be combined with bounding boxes.

On an RTX 2060 a 1024x1024 picture samples in 22.6 s. The model and text encoder need about 16 GB of page-locked RAM.

Refused: Ideogram 4.0, prompt weights and `<break>`.

## Z-Image

Runs [Z-Image Turbo](https://huggingface.co/Comfy-Org/Z-Image-Turbo) and the base [Z-Image](https://huggingface.co/Comfy-Org/Z-Image) with the Qwen3 4B text encoder and FLUX.1's VAE.

```bash
target/release/diffusion.exe --zimage -p "no humans, scenery, a wooden sailboat on a mountain lake at sunrise" -o lake.png
```

The base model isn't distilled: give it `--steps 25 --cfg 4` and a `--negative` prompt.

On an RTX 2060 a step at 1024x1024 takes 1.2 s, and Turbo's eight steps 9.6 s. The base model takes 2.6 s a step at CFG 4.

Refused: reference images, and the Omni and pixel-space variants.

## FLUX.1 and Kontext

Runs FLUX.1 dev, Kontext and schnell with T5-XXL and CLIP-L. In SwarmUI, put an all-in-one file, with its text encoders and
VAE inside, in `Stable-diffusion/`, and a file of the diffusion model alone in `diffusion_models/`.

```bash
target/release/diffusion.exe --flux --dit flux1-dev-kontext_fp8_scaled.safetensors --image lake.png --guidance 2.5 -p "Change the season to winter with snow on the trees" -o winter.png
```

* **Edits:** `--image`, or Prompt Images in SwarmUI, with Kontext. Several pictures are placed beside each other.
* **Guidance:** `--guidance`, or Flux Guidance Scale in SwarmUI, 3.5 by default. schnell has none.
* **All-in-one files on the CLI:** give the same file to `--dit`, `--te`, `--te2` and `--vae`.
* **RAM:** an fp8 file takes about 12 GB of RAM once it is converted to int8. A LoRA then often doesn't fit beside it and is
  applied at every step instead, which adds about 1.8 s to each on an RTX 2060.

On an RTX 2060 a step at 1024x1024 takes 1.6 s, and 3.6 s on Kontext with one picture of that size.

Refused: embeddings, CLIP Stop At Layer, the Fill, Canny, Depth and Redux models, and the Canny and Depth LoRAs.

## Chroma

Runs Chroma1-HD, and other Chroma models of its shape, with T5-XXL alone and FLUX.1's VAE. It takes a negative prompt.

```bash
target/release/diffusion.exe --chroma --negative "low quality, blurry" -p "no humans, scenery, a stone lighthouse on a rocky coast at sunset, photograph" -o lighthouse.png
```

* **RAM:** the fp8 file takes about 9 GB of RAM once it is converted to int8.
* **Shift:** SwarmUI samples it with a shift of 1. The CLI takes ComfyUI's default, FLUX.1's 1.15.

On an RTX 2060 a step at 1024x1024 takes 3.5 s at CFG 4, and a whole picture 90 s.

Refused: reference images, embeddings, and Chroma Radiance and Zeta Chroma, which make pixels without a VAE.

## FLUX.2 klein

Runs FLUX.2 klein 4B with the Qwen3 4B text encoder, and klein 9B with the Qwen3 8B. It uses the Flux 2 VAE.

```bash
target/release/diffusion.exe --flux2 -p "no humans, scenery, a wooden sailboat on a mountain lake, a sign reads \"RUST LAKE\"" -o lake.png
```

* **Edits:** `--image` (repeatable), or Prompt Images in SwarmUI.

On an RTX 2060 a step of the 4B at 1024x1024 takes 1 s, and a whole picture 5.4 s.

Refused: klein 9B's key-value cache (`FluxKVCache`, which SwarmUI
adds to files with `9b-kv` in their name), and Flux Guidance Scale.

## FLUX.2 dev

Runs FLUX.2 dev with its Mistral Small 3 text encoder and the Flux 2 VAE.

```bash
target/release/diffusion.exe --flux2 --dit flux2-dev-nvfp4.safetensors -p "no humans, scenery, a stone lighthouse on a rocky coast at sunset, photograph" -o lighthouse.png
```

* **Edits:** `--image` (repeatable), or Prompt Images in SwarmUI.
* **Guidance:** `--guidance`, or Flux Guidance Scale in SwarmUI, 3.5 by default.
* **Text encoder:** use a file with the tokenizer inside, such as `mistral_3_small_flux2_fp4_mixed.safetensors`.
* **RAM:** it runs with 24 GB, but then converts the whole model again at every step, which is very slow.

On an RTX 2060 with 24 GB of RAM a step takes 62 s at 768x768, and 20 steps take over 20 minutes.

Refused: klein's text encoders, and Mistral files without the tokenizer.

## FLUX.3 Image klein

Runs FLUX.3 Image klein, distilled or base, with the Qwen3-VL 4B text encoder and the Flux 2 VAE. Its repository asks you to
accept a licence before downloading. The distilled file takes 8 to 16 steps at CFG 1. For the base file use 20 steps or more at
CFG 3.5.

```bash
target/release/diffusion.exe --flux3 --steps 8 --image lake.png -p "Change the season to winter with snow on the trees" -o winter.png
```

* **Edits:** `--image`, or Prompt Images in SwarmUI, which also shows them to the text encoder (`--prompt-image` on the CLI).
  Large changes, such as another season, can come out weak when the text encoder sees the picture, as in ComfyUI.

On an RTX 2060 a step at 1024x1024 takes 1 s, and 2.4 s with one picture of that size to edit.

Refused: reference methods other than `index`, `<break>` with Prompt Images, and Flux Guidance Scale.

## Qwen-Image and Qwen-Image-Edit

Runs Qwen-Image-Edit 2511, 2509 and the first Qwen-Image-Edit, and Qwen-Image, with the Qwen2.5-VL 7B text encoder and the
Qwen-Image VAE. [Qwen Image 2.1](#qwen-image-21) is another model.

```bash
target/release/diffusion.exe --qwen-image --lora Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors --steps 4 --cfg 1 --image lake.png -p "make it winter, snow on the hills" -o winter.png
```

* **Edits:** `--image` (repeatable), or Prompt Images in SwarmUI. Leave the prompt's template at `qwen_image_edit_plus`.
* **Lightning:** the [4-step LoRA](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning) is the practical way to run it on a small card.
  It is applied at every step, as the patched weights don't fit in RAM.
* **RAM:** the int8 file is 20.5 GB and is read in place, so it runs with 24 GB of RAM.
* **Attention:** full attention is the default, as int8 attention loses detail this model needs. `--attention int8` still chooses it.
* **Shift:** SwarmUI samples it with a shift of 3, which is `--shift 1.0986` on the CLI.

On an RTX 2060 a 1024x1024 step takes 12.5 s, and an edit with the 4-step LoRA 77 s in all.

Refused: Qwen-Image-Layered, its ControlNets, text encoder LoRAs, embeddings, and prompt weights inside attention.

## Stable Diffusion 3.5 Medium

Runs Stable Diffusion 3.5 Medium with CLIP-L, CLIP-G and T5-XXL, or only some of them. In SwarmUI, SD3 TextEncs chooses
which. Stable Diffusion 3 Medium has the same shape and loads too.

```bash
target/release/diffusion.exe --sd3 --dit sd3.5_medium_incl_clips_t5xxlfp8scaled.safetensors --steps 20 -p "no humans, scenery, a stone lighthouse on a rocky coast at sunset, calm sea, photograph" -o lighthouse.png
```

* **Text encoders:** taken from the checkpoint when it has them. Otherwise `--te` is T5, `--te2` CLIP-L and `--te3` CLIP-G.
  `--sd3-te clip_l,clip_g` leaves T5 out.

On an RTX 2060 a step at 1024x1024 takes 0.7 s at CFG 4.5, and a 20-step picture 14 s.

Refused: SD 3.5 Large, reference images, embeddings, CLIP Stop At Layer, and sides over 6144 pixels.

## SenseNova U1.6

Runs `sensenova_u1.6_8b_mot_int8_convrot.safetensors` from
[Comfy-Org/SenseNova-U1](https://huggingface.co/Comfy-Org/SenseNova-U1), with or without its 8-step LoRA. It works in
pixels, so there is no VAE. It runs through SwarmUI only, not the CLI. Prompt Images are edited; edits look posterized in
ComfyUI too.

At 1024x1024 a step takes 0.14 s, and 0.43 s on an RTX 2060. It needs about 16 GB of page-locked RAM.

Refused: prompt weights, `<break>`, init images, text encoder LoRAs, and SenseNova Conditioning's tasks that write text.

## SD 1.x and SDXL

Runs SD 1.x and SDXL base checkpoints with the CLIP and VAE inside them. Fp16, bf16, fp32 and fp8 files work, including
v-prediction ones, with or without zero terminal SNR (`ztsnr`). The UNet's transformer layers are quantized to int8 as the file loads; `--no-quant` keeps them in fp16.
Sides can be any multiple of 8.

```bash
target/release/diffusion.exe --sd --width 512 --height 512 --scheduler normal -p "no humans, scenery, a lighthouse on a rocky coast at sunset" --negative "blurry, low quality" -o lighthouse.png
target/release/diffusion.exe --sdxl --clip-layer -2 --scheduler normal -p "no humans, scenery, a lighthouse on a rocky coast at sunset" -o lighthouse_xl.png
```

Twenty steps at CFG 7 take 0.76 s on SD 1.5 at 512x512 (ComfyUI: 1.01 s) and 3.79 s on SDXL at 1024x1024 (ComfyUI:
5.72 s). On an RTX 2060 a 20-step SDXL picture takes 12 s.

Refused: embeddings, GLoRA on convolutions, SD 2.x, the SDXL refiner, EDM models such as Playground v2.5, inpainting and instruct models, files whose UNet input layer is int8, CLIP from
another file, different `text_g` and `text_l` prompts, and Rescale CFG.

## MiniMax H3

Text to video with audio, best from a `w6a8`, int8 ConvRot or NVFP4 checkpoint. The CLI writes an mp4 through `ffmpeg`, which
must be on `PATH`.

```bash
target/release/diffusion.exe --h3 --width 512 --height 512 --frames 5 --steps 4 --lora "$MODELS_ROOT/Lora/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_comfyui.safetensors" -p "a stone lighthouse on a sea cliff at dawn, no people" -o clip.mp4
```

* Defaults: `res_multistep`, `simple`, CFG 1, and 4 steps with the turbo LoRA. Use the LoRA's `_comfyui` file: the
  diffusers one matches no keys.
* Clip lengths are 5, 22, 39 frames and so on, 17 more each time. `--frames` rounds up to the next one.
* One frame makes a still image.
* For NVFP4, use `minimax-h3-fl2va-nvfp4.safetensors` from
  [sfumato-ai/MiniMax-H3-NVFP4](https://huggingface.co/sfumato-ai/MiniMax-H3-NVFP4).

| Clip, 4 steps | ComfyUI | This engine |
|---|---|---|
| 512x512, 5 frames | 1.59 s a step | 0.24 s a step |
| 512x512, 90 frames | 3.46 s a step | 1.99 s a step |
| 768x512, 124 frames | 6.2 s a step | 5.0 s a step |

Reading the text encoder from a slow drive can add minutes to the first clip.

Refused: Rescale, Renorm, Zero Star and TCFG, `<break>`, and VAE tile sizes other than 256 / 64.

### Reference pictures and keyframes

| Input | CLI | In the prompt |
|---|---|---|
| Reference pictures | `--image` | `<Picture 1>` |
| Reference videos | `--ref-video` | `<Video 1>` |
| A video's own sound | `--ref-video-sound` | `<Audio 1>`, numbered before other audio |
| Reference audio | `--ref-audio` | `<Audio 1>` |
| First and last frame | `--first-frame`, `--last-frame` | |

SwarmUI's Prompt Images, prompt videos and audio, Image To Video and Video End Frame send the same. Reference videos are
read at 24 fps and cut to the clip's length.

Two options make long references cheaper, and change the picture:

* `--prune-refs TAU` leaves out the parts of a reference video that barely move.
* `--ref-kv-refresh N` recomputes references and keyframes only every N evaluations. There is no recommended N
  yet, and sparse attention refuses it.

Refused: references or keyframes with context windows or with SwarmUI's sparse attention, pictures on the negative
prompt, and Prompt Images together with references.

### Sparse attention

Sparse attention speeds up long clips by skipping parts of the attention. It needs an RTX 30-series or newer, and works on
H3, HyperFlow H3 Flash and pi-H3. Short clips stay dense.

| Method | CLI | SwarmUI | Notes |
|---|---|---|---|
| Sol-Attn | `--sparse sol` | Use Sparse Attention: `sol` | Can change the composition and leave blocky texture |
| Top-k | `--sparse sla` | Use Sparse Attention: `topk` | Keeps the composition better than `sol` |
| [Sol³](#sol³) | `--sparse sol3` | `--sol3` in the backend's ExtraArgs | Works with references and keyframes |
| [Spark](#spark) | `--sparse spark` | `--spark` in the backend's ExtraArgs | Closest to dense, and the fastest on long clips |

VSA is refused, because it needs weights trained for it.

### Sol³

[Sol³](https://arxiv.org/abs/2611.32562) follows MagoNodes' Sol³ Sparse Attention node. The first step and the first block
stay dense (`--sol3-dense-steps` and `--sol3-dense-blocks`). MagoNodes suggests 2 of each for eight-step HyperFlow. A
362-frame 768x512 clip took 85.0 s instead of 102.0 s, with the framing slightly moved.

### Spark

[Spark-H3](https://github.com/zechengtang/Spark-H3) keeps the best-matching share of the video exact (`--sparse-keep`, 20%
by default) and summarises the rest. The first 20% of the steps stay dense (`--spark-warmup`). A 362-frame 768x512 clip
sampled in 70.9 s instead of 94.6 s, and kept the dense clip's framing.

### Context windows

SwarmUI's Video Context Window, or `--context-windows LENGTH,OVERLAP`, samples a long clip in overlapping stretches. At 4
steps, later windows can break up into blocks and streaks, in ComfyUI too. With pi-H3, a long or large clip may run out of
VRAM at the end.

### RIFLEx

RIFLEx is for clips longer than the 345 frames H3 was trained on. Use `--riflex`, or the comfy-rust extension's RIFLEx
Frequency in SwarmUI. It changes nothing below about 339 frames.

### HyperFlow H3 Flash

[HyperFlow H3 Flash](https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash) is a few-step H3. Use its single files:
`ref2va_int8_convrot_comfyui/` for reference to video, or `fl2va_int8_convrot_comfyui/` for text, first and last frames
to video. The diffusers folders are refused. Use the `hyperflow` scheduler with 4, 6 or 8 steps and `euler`.
`res_multistep` also runs, but can leave blown-out patches.

```bash
target/release/diffusion.exe --h3 --dit "$MODELS_ROOT/Stable-diffusion/minimax_h3_ref2va_hyperflow_flash_14b-int8_convrot.safetensors" --width 512 --height 512 --frames 22 --steps 6 --scheduler hyperflow --image fox.png -p "<Picture 1> trots slowly through the snowy forest at sunset, no people" -o clip.mp4
```

At 512x512 and 22 frames, an evaluation takes 0.53 s. Other samplers and LoRAs are refused.

### pi-H3

[pi-H3](https://huggingface.co/Lakonik/pi-H3) makes clips in 2 or 4 steps, with an adapter loaded as a LoRA on H3's `w6a8`
or NVFP4 checkpoint. Use the int8 ConvRot DWD adapters; the full-precision files are refused.

| Setting | Value |
|---|---|
| Sampler | `euler` |
| Scheduler | `piflow` for pi-H3 1.0's adapters, `piflow_1_5` for 1.5's |
| Steps | The adapter's, 2 or 4 |
| CFG | 1 |

```bash
target/release/diffusion.exe --h3 --dit "$MODELS_ROOT/Stable-diffusion/minimax_h3_fl2va_pruned_w6a8.safetensors" --lora "$MODELS_ROOT/Lora/pi_h3_2step_dwd_adapter_int8_convrot.safetensors" --sampler euler --scheduler piflow --steps 2 --cfg 1 --width 512 --height 384 --frames 22 -p "a stone lighthouse on a sea cliff at dawn, waves crashing on the rocks, no people" -o clip.mp4
```

The engine can't tell a 1.5 adapter from a 1.0 one, so choose the scheduler that matches the file. Clips made from a
keyframe come out a little darker than it; the [Long Video extension](../swarm%20backend/longvideo-extension/README.md)
corrects that.

In SwarmUI, choose the adapter as a LoRA at strength 1. If SwarmUI leaves it out of the LoRA list, set its architecture to
`minimax-h3/lora`. In a workflow of your own, use `SwarmKSampler`: `SamplerCustomAdvanced` isn't supported.

At 512x384 and 22 frames, the two evaluations take 0.79 to 1.07 s (ComfyUI: 15.08 s).

Refused: more than one adapter, regional prompts, HyperFlow, MiniMax-H3-Image, and CFG other than 1.

#### pi-H3 on the RTX 2060

Use the NVFP4 checkpoint, with `--max-pinned-ram 4096` if RAM is tight. Start small, with 256x192 and 5 frames. With the 1.5 two-step adapter, sampling took 5.43 s
for 39 frames at 448x320 once loaded, 10.72 s for 56 frames at 576x384, and 129.5 s for 124 frames at 832x1216.

Above 16,384 tokens the engine switches to a slower mode that needs less VRAM. `--h3-compact` always uses it and
`--no-h3-compact` never does.

## LTX 2.5

LTX 2.5's distilled model makes video with 48 kHz sound from a prompt, and from a picture the clip starts with. The files are in
[DmitryDB/LTX-2.5-ComfyUI-Quants](https://huggingface.co/DmitryDB/LTX-2.5-ComfyUI-Quants); take the video VAE with `conv` in its name.

```bash
target/release/diffusion --ltx --width 768 --height 512 --frames 97 -p "waves roll onto a rocky coast at sunset, gulls call, no people" -o coast.mp4
```

* In SwarmUI, set Steps to 8, CFG Scale to 1, the sampler to Euler Ancestral and the scheduler to `ltx25`, the steps the model
  was distilled on. The CLI does so by itself.
* SwarmUI downloads the text encoder in int8 by itself (15.4 GB). To use the NVFP4 one, which is smaller, choose
  `gemma4-12b-with-proj-ltx-2.5-nvfp4` as Gemma Model, under Advanced Model Addons.
* Sizes are multiples of 32, and clips 8n + 1 frames long: 25, 49, 97. `--fps` is 24 by default.
* `--first-frame a.png`, or an Init Image in SwarmUI's image to video, is cropped to the clip's shape and kept as its first frame.
* The transformer and the text encoder run in int8 whatever the file holds, and the video VAE in fp16. Both models stream from
  their files where VRAM is short, so keep them on a fast drive.
* The LTX-2.x Community License asks companies with a yearly revenue of 10 million dollars or more to buy a licence.

On an RTX 2060 a 49-frame clip at 512x320 takes 63 s, loading included. A step takes 2.7 s once the files are in memory.

Refused: older LTX models, LoRAs, a last frame, sound to follow, the latent upscaler, the video VAE without `conv`, batches,
int8 files without ConvRot, regional prompts, prompt weights, `<break>`, prompts over 1024 tokens, masks over part of a
frame, and Rescale, Renorm, Zero Star and TCFG.

## MiniMax-H3-Image

[MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) makes and edits still images with H3's transformer
in 6 steps. It takes the int8 ConvRot and NVFP4 files, with H3's text encoder and its own VAE. In SwarmUI, set Steps to 6
and CFG Scale to 1.

```bash
target/release/diffusion.exe --h3-image --width 2048 --height 2048 -p "a stone lighthouse on a sea cliff at dawn, waves crashing on the rocks below, soft golden light, no people" -o image.png
```

`--image`, or Prompt Images in SwarmUI, are the pictures to edit, `Picture 1` in the prompt.

A step takes 0.35 s at 1024x1024 (ComfyUI: 0.68 s) and 1.07 s at 2048x2048 (ComfyUI: 1.34 s). On an RTX 2060 the NVFP4 file
makes a 1024x1024 picture in 30.9 s, loading included. Edits there use a lot of RAM: with 24 GB the desktop may stall.

Refused: LoRAs, init images, noise masks, `<break>`, context windows, sparse attention, and a batch size above 1 (use Images).

## Pixal3D

Turns one photo of an object into a vertex-coloured mesh, a GLB. In SwarmUI it has its own tab, from the
[Pixal3D extension](../swarm%20backend/pixal3d-extension/README.md).

```bash
target/release/diffusion.exe --pixal3d teapot.png --resolution 1536 -o teapot.glb
```

* The picture's transparency is the object's mask. An opaque picture is [cut out first](#background-removal-birefnet).
* `--fov` is the photo's horizontal field of view, 49.13 degrees by default.
* `--max-faces` simplifies the mesh, to 700,000 triangles by default. 0 keeps everything, about 16 million at 1536.
* `--no-texture` makes a grey mesh.

A mesh takes 40 s at 1024 and 110 to 128 s at 1536.

Not done: multi-view, estimating the field of view, UV unwrapping and texture baking.

### Background removal (BiRefNet)

`--remove-background` cuts an object out of a picture with `background_removal/birefnet.safetensors`. The server has the
stock `LoadBackgroundRemovalModel` and `RemoveBackground` nodes. SwarmUI's own Remove Background parameter uses another
model and is refused.

```bash
target/release/diffusion.exe --remove-background teapot.png -o teapot_cut.png
```

## TripoSplat and Idol

Idol, Comfy-Org's fine-tune of TripoSplat, turns one photo of an object into a 3D gaussian splat, a PLY. In SwarmUI it is
the second model of the [Pixal3D tab](../swarm%20backend/pixal3d-extension/README.md). Defaults: 20 steps, CFG 3 and
262144 gaussians.

```bash
target/release/diffusion.exe --triposplat teapot.png --vae VAE/flux2-vae.safetensors -o teapot.ply
```

A splat takes 14.3 to 14.6 s.

## SeedVR2

ByteDance's one-step restoration model, run by SwarmUI's SeedVR stage on pictures and clips. Only the 3B model
runs. The files are from [Comfy-Org/SeedVR2](https://huggingface.co/Comfy-Org/SeedVR2). Pictures and clips that don't fit in
VRAM are tiled by themselves.

In SwarmUI, enable **SeedVR** and select the 3B model under **SeedVR Model**. Set **SeedVR Upscale** to
`2` with the default Lanczos method to double the width and height. At `1`, SeedVR restores the picture at its original size.

A picture restored at 1024x1024 takes 0.79 s, and at 4096x4096 15.7 s. On an RTX 2060, 1536x1536 takes 5.4 s and 3072x3072
22.3 s.

For long clips, SeedVR Split Latent samples in chunks. Its `auto` setting picks other chunk sizes than ComfyUI's.

### What SeedVR2 is missing here

These are refused:

* The 7B models
* Variation Seed or a noise mask on a clip
* `pidmodel-*` and `model-*` methods other than [ESRGAN](#esrgan) and [RTX Video Super Resolution](#rtx-video-super-resolution)
* LoRAs that patch SeedVR2

## RelayVSR

Upscales a video by 2 or 4 with Comfy-Org's [RelayVSR](https://huggingface.co/Comfy-Org/RelayVSR). It runs in SwarmUI, as a
stage after the generation, from the [RelayVSR extension](../swarm%20backend/relayvsr-extension/README.md). It needs an
RTX 30-series or newer, the keyframe model, and the Flash decoder of the same factor.

Seventeen frames at 640x360 took 371 ms to sample and 425 ms to decode.

Refused: LoRAs, CFG other than 1, Variation Seed and noise masks.

## Steppe

[ComfyUI-Steppe](https://github.com/tensorforger/ComfyUI-Steppe)'s latent upscalers and translators, with their AyVAE. The
[Steppe extension](../swarm%20backend/steppe-extension/README.md) adds them to SwarmUI as a stage.

* **Upscalers** double a picture's sides per pass, for 2x, 4x or 8x. The 500M model is the best and the 20M one the fastest.
* **Translators** turn another model's latent straight into AyVAE's, which skips a decode and an encode. Colours and fine
  detail can shift slightly.

On an RTX 2060, 1024x1024 to 2048x2048 takes 4.2 to 4.6 s with 500M and 0.6 s with 20M, plus the AyVAE encode and decode.

Refused: the Wan 2.1 and MiniMax H3 video upscalers, `float32`, and a latent from another VAE than the model's. Nothing is
downloaded.

## ESRGAN

Put an RGB RRDBNet `.safetensors` file such as [RealESRGAN_x4plus](https://huggingface.co/Comfy-Org/Real-ESRGAN)
in `upscale_models/`. Refresh SwarmUI's model list. Under **Refiner**, set **Refiner Upscale** above 1
and select the file under **Refiner Upscale Method → Model**. SwarmUI resizes the model's output to the requested size.

In a workflow, connect **Load Upscale Model** and an RGB image to **Upscale Image (using Model)**.
The model sets the output scale. The engine supports 2×, 4× and 8× RRDBNet with nearest-neighbor upsampling.
Keep alpha separate and rejoin it after resizing. PyTorch pickle files (`.pth`), ESRGAN+, compact SRVGG and
SwinIR are refused.

## RTX Video Super Resolution

NVIDIA's video super resolution, for pictures and videos, up to 4x. It runs on Windows only and uses NVIDIA's own
libraries, under NVIDIA's license.

**Files.** Put `nvngx_vsr.dll` in an `upscale_models` folder, such as `upscale_models/nvidia-vfx/`, with
`cudart64_12.dll`, `NVCVImage.dll`, `nvngxruntime.dll`, `NVVideoEffects.dll` and `nvVFXVideoSuperRes.dll` beside it. They
are in the `nvvfx/libs` folder of version 0.2.0.0 of the `nvidia-vfx` wheel
(`pip install nvidia-vfx --extra-index-url https://pypi.nvidia.com`).

**In SwarmUI** it shows in the upscale model lists, and works through the RTXVSRExtension's own parameters, which also
offer deblurring.

**On the CLI**, use `--super-res image.png` with `--vsr-scale` (1 to 4) and `--vsr-mode` (`low`, `medium`, `high` or `ultra`).
The `denoise-*` and `deblur-*` modes keep the size. `--vsr` gives the path of `nvngx_vsr.dll` if it is elsewhere.

A 512x768 frame takes 7 to 10 ms to 2x. Images with alpha are refused; SwarmUI splits the alpha off by itself.

## Text generation

The text encoders of Krea 2 (Qwen3-VL 4B), Qwen Image 2.1 (Qwen3-VL 8B) and MOSS Image (Qwen3.5 9B) can write text, for
expanding prompts or chatting. Use `--generate-text`, the [Expand Prompt
extension](../swarm%20backend/promptexpand-extension/README.md) in SwarmUI, or the server's
[`/v1/chat/completions`](../swarm%20backend/README.md#text-generation).

```bash
target/release/diffusion.exe --generate-text -p "a lighthouse on a rocky coast"
```

This uses the 4B unless `--te` gives another encoder. `--system` replaces the instruction, and `--max-tokens` limits the
reply.

A token takes 7.8 to 8.4 ms on the 4B, 13.6 to 14.3 ms on the 8B and 15.1 to 15.7 ms on the 9B, when the encoder fits in
VRAM. The 9B can think first (`--thinking`), which took 17 to 50 s for most prompts and sometimes never reached a reply.

Refused: conversations past 8192 tokens, and encoders without all of their layers.

## TIPO

[TIPO v2.1](https://huggingface.co/KBlueLeaf/TIPO-v2.1-1B-A200M) is a small model that expands booru tags, and can write a
caption after them. Put its `model.safetensors` and `tokenizer.json` in a folder of the text encoder folder, such as
`clip/TIPO-v2.1-1B-A200M/`. Use `--tipo`, the Expand Prompt extension, or the server's
[`POST /tipo`](../swarm%20backend/README.md#tipo).

```bash
target/release/diffusion.exe --tipo --te clip/TIPO-v2.1-1B-A200M/model.safetensors -p "no humans, scenery, lighthouse, coast" --tipo-caption
```

The prompt's own tags stay as written, and TIPO's follow. Quality and rating tags such as `masterpiece`, `newest` and
`safe` steer what it writes, and so does the image's shape. Unlike KGen, it makes one pass, without a ban list and without
sorting tags by category.

A request takes about 1.3 s, most of it reading the model into VRAM. Prompt and reply past 4096 tokens are refused.

## Experimental models

These models run, but they aren't a support focus: problems with them may not get fixed, and new
features may skip them. None of them takes LoRAs, or samplers other than its own.

### Nemotron-Labs-Image

[Nemotron-Labs-Image 30B-A3B](https://huggingface.co/nvidia/Nemotron-Labs-Image-30B-A3B) isn't diffusion: a language model
writes the image as tokens. Run it with `--nemotron`, or in SwarmUI with the
[Nemotron extension](../swarm%20backend/nemotron-extension/README.md). It needs the 24 GB file that
`tools/nemotron_image_convert.py` writes and about 17 GB of free RAM.

Use the model card's sizes: 1024x1024, 1184x880, 1248x832 or 880x1184. The model chooses its own size, and the image is
refused when that isn't the one you asked for, as happened at 512x512. A 1024x1024 image takes 98.8 s, and two together
138.9 s.

Refused: reference and init images, batches above 8, and sizes that aren't multiples of 16.

### Beers-CPT

[Beers-CPT](https://huggingface.co/ernie-research/Beers-CPT) isn't worth using: its pictures are weak, and 1024x1024 edits
can come out wrong. Run it with `--beers`, or in SwarmUI with the
[Beers extension](../swarm%20backend/beers-extension/README.md). At 1024x1024, 75 steps take 17.8 s, and an edit 26 to
28 s.

Refused: sizes that aren't multiples of 32, and a CFG or image CFG below 1.

### DreamLite2

[DreamLite2](https://huggingface.co/ByteDance/DreamLite2) is a small, fast model that makes, edits and combines pictures.
Mobile takes 4 steps and Base 20, with guidance. Base follows edits better. Run it with `--dreamlite2`, or in SwarmUI with
the [DreamLite2 extension](../swarm%20backend/dreamlite2-extension/README.md), which lists the files. The weights are under
CC BY-NC 4.0, which doesn't allow commercial use.

At 1024x1024 on an RTX 2060:

| | Text to image | Edit of one picture |
|---|---|---|
| Mobile, 4 steps | 0.59 s | 1.0 s |
| Base, 20 steps | 4.1 s | 10.6 s |

Refused: sizes that aren't multiples of 32, and guidance below 1.

### WeGen2

[WeGen2](https://huggingface.co/GrayShine/WeGen2) is a 61B mixture-of-experts model that makes, edits and combines pictures.
Run it with `--wegen2`, or in SwarmUI with the [WeGen2 extension](../swarm%20backend/wegen2-extension/README.md). It needs an
RTX 30-series or newer, the 39.6 GB file that `tools/wegen2_convert.py` writes, and about 33 GB of free RAM.

Its authors rewrite every prompt with another model first. This engine doesn't, so write prompts out in detail. A
1024x1024 image takes 37.1 s at the default 49 steps and CFG 4. `--lossy` is slightly faster, but moves edits a long way
from the model's own output.

Refused: negative prompts, sizes that aren't multiples of 32, and guidance below 1.

### MAGI-2

[MAGI-2](https://huggingface.co/JonathanColetti/MAGI-2-ComfyUI-Turbo) makes video with sound, with a mixture of experts far
too large for a home PC. This engine runs it only cut down to one fixed set of experts, about 27B weights in a 13.7 GB
file, and **it isn't worth using**: clips come out as a coloured haze, with or without the turbo LoRA.

It is **switched off**, and kept for work on a PC that can hold more of it. To run it, set the environment variable
`MAGI2_UNLOCK=1` for the command, or for the server and whatever starts it, such as SwarmUI. Notes for taking it up again are at
the top of [`src/magi2.rs`](../src/magi2.rs).

Write the file with `tools/magi2_prune.py`, which fetches only the parts it keeps from Hugging Face. The text encoder, the
two decoders and the turbo LoRA come from the same repository as they are. Then run it with `--magi2`, or in SwarmUI with the
[MAGI-2 extension](../swarm%20backend/magi2-extension/README.md):

```bash
MAGI2_UNLOCK=1 target/release/diffusion --magi2 -p "waves on a rocky coast, no people" --width 320 --height 320 --frames 9 -o coast.mp4
```

* For a larger file (23.8 GB) that keeps 32 experts a head and routes every token to 8 of them, add
  `--experts tools/magi2_experts_32.json` to `tools/magi2_prune.py`, and `--base` with the smaller file if you have it. Pass it
  with `--dit`, or pick it in SwarmUI. It streams more than most PCs' RAM holds, so expect it to read from the disk every step.
* `--frames` is rounded up to 4k + 1 at `--fps 12.5`, the default, and to 4k + 2 at `--fps 25`.
* It streams from the file and uses about 12 GB of page-locked RAM, or less with `--max-pinned-ram`. 9 frames at 320x320 take
  about 3 s a step on an RTX 2060, after a slower first step or two that read the file.
* The MAGI Model Community License allows non-commercial use only.

Refused: the whole model, pictures to start from or refer to, negative prompts and CFG, samplers and schedulers, `int8`
attention, text encoder LoRAs, and sizes that aren't multiples of 16.
