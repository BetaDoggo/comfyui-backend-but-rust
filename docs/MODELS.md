# Models

What each model family needs, how fast it is and how close it comes to ComfyUI. Unless noted, timings are from an RTX 5070 12 GB with
PCIe 5.0 and 64 GB of RAM. The files each family reads are listed in the [README](../README.md#models).

| Family | Generates | Sampler default | Checkpoint this engine accepts |
|---|---|---|---|
| Krea 2 Turbo | Images | `euler`, `simple` | W8A8 int8 only |
| Anima | Images | `er_sde`, `simple` | int8 ConvRot or bf16 |
| MOSS Image | Images | `euler`, `simple` | int8 ConvRot or bf16 |
| Qwen Image 2.1 | Images with alpha, and edits | `euler`, `simple` | int8 ConvRot only |
| Ming-Image 0.2 Design | Images with alpha | `euler`, `simple`, 12 steps, CFG 1 | int8 ConvRot only |
| SD 1.x and SDXL | Images | `euler`, `simple`, 20 steps, CFG 7 on the CLI | fp16 base checkpoints with their CLIP and VAE |
| MiniMax H3 | Video with audio | `res_multistep`, `simple` | `w6a8` or NVFP4 |
| HyperFlow H3 Flash | Video with audio, with reference pictures on `ref2va` | `euler` or `res_multistep`, `hyperflow`, 6 steps | int8 ConvRot, ComfyUI's single file of either task |
| pi-H3 (2- and 4-step DWD adapters) | Video with audio, frames from the adapter's pixel head | `euler`, `piflow` (`piflow_1_5` for 1.5's adapters), the adapter's steps, CFG 1 | the adapter on H3's `w6a8` or NVFP4 checkpoint |
| MiniMax-H3-Image | Images | `euler`, `simple`, 6 steps | int8 ConvRot or ComfyUI NVFP4 |
| SenseNova U1.6 | Images in pixel space, and edits | `euler`, `normal`; 8 steps at CFG 1 with its LoRA | int8 ConvRot (`sensenova_u1.6_8b_mot_int8_convrot`) only |
| Pixal3D | A 3D mesh from one image | the example workflow's four `euler` samplers | int8 ConvRot (`pixal3d_int8_convrot`) only |
| Idol (TripoSplat) | A 3D gaussian splat from one image | `dpmpp_2m`, `simple`, 20 steps, CFG 3 | Comfy-Org's fp16 files |
| SeedVR2 3B | A restored copy of a picture (SwarmUI's SeedVR stage) | `euler`, `simple`, 1 step, CFG 1 | int8 ConvRot (`seedvr2_3b_int8_convrot`) only |
| RelayVSR | A video upscaled x2 or x4 (the RelayVSR extension's stage); works in SwarmUI, compared with ComfyUI through the CLI | `euler`, `simple`, 1 step, CFG 1 | int8 ConvRot keyframe models, fp32 Flash decoders |
| Steppe, with AyVAE | A picture upscaled 2x, 4x or 8x in latent space, and latents translated between VAEs; works in SwarmUI | its own: 1 step, or more on base models | the released files (AyVAE and FLUX.2 upscalers, translators); not the video upscalers |
| RTX Video Super Resolution | A picture or video upscaled up to x4, or deblurred, by NVIDIA's VFX SDK; works in SwarmUI, byte-identical to ComfyUI's node | none: no sampling | NVIDIA's `nvngx_vsr.dll` from `nvidia-vfx` 0.2.0.0, with its runtime |
| Nemotron-Labs-Image | Images, as visual tokens from a language model | none: token temperature 0.9 | the file `tools/nemotron_image_convert.py` writes (`nvfp4-v1`) only |
| Beers-CPT | Images in pixels, and edits; not worth using | its own Euler on a two-end-dense schedule, 75 steps, CFG 4 (6, and image CFG 1.25, for edits) | the bf16 release, quantized to int8 ConvRot at load |

## Support matrix

What each family does through this backend. **Yes** means it produced real output; the sections below and
[STATUS](STATUS.md) say how it was tested and against what. **Refused** means the engine returns an error that SwarmUI
shows, and never drops the setting. **Not tested** means the code accepts it but nothing has run it on that family.

| | Krea 2 Turbo | Anima | MOSS Image | Qwen Image 2.1 | SD 1.x and SDXL | MiniMax H3 | Pixal3D |
|---|---|---|---|---|---|---|---|
| Makes | Images | Images | Images | Images with alpha | Images | Video with audio | A mesh from one image |
| Checkpoint | W8A8 int8 | int8 ConvRot | int8 ConvRot | int8 ConvRot | fp16 with its CLIP and VAE, linears quantized to int8 at load | `w6a8` | int8 ConvRot |
| Other file formats (bf16, fp8, ...) | Refused | Refused | Refused | Refused | bf16 and fp32 not tested; int8 and fp8 refused | Refused | Refused |
| Run through SwarmUI itself | Yes | Yes | Yes | Yes | Yes | Yes | Not yet (CLI and `comfy-server` only) |
| Every sampler and scheduler | Yes | Yes | Yes | Yes | `euler` on the models; all match ComfyUI's EPS code on a mock | Yes | Fixed to the example's four `euler` |
| CFG and negative prompts | Yes | Yes | Yes | Yes | Yes | Yes | - |
| Rescale, Renorm, Zero Star, TCFG | Yes | Yes | Yes | Not tested | Rescale refused, the others not tested | Refused | - |
| Conditioning multipliers, Zero Negative | Yes | Yes | Yes | Not tested | Not tested | Not tested | - |
| Batch size (sampled together) | Yes | Yes | Yes | Yes (CLI) | Yes (CLI) | Refused above 1 | First image only |
| Variation seed | Yes | Not tested | Not tested | Not tested | Not tested | Yes | - |
| Live previews | Yes | Yes | Yes | Not tested | Not tested | First frame only | - |
| LoRAs | Yes | Yes | Yes | Yes | Refused | Yes (the turbo LoRA's ComfyUI file) | - |
| Text encoder LoRAs | Yes | Yes | Yes | Not tested (the code is shared with Krea 2) | Refused | Not tested | - |
| Prompt Images and reference images | Yes | Refused | Refused | Yes (one and two tested) | Refused | Yes (pictures and keyframes, not compared with ComfyUI) | The input itself |
| Prompt weights | Refused | Yes | Yes | Refused | Yes | Yes | - |
| `<break>` | Yes | Refused | Yes | Refused | Yes | Refused | - |
| `<alternate>`, `<fromto>` | Refused | Refused | Refused | Refused | Refused | Refused | - |
| Init images, refiners, inpainting (partial sampling) | Yes | Yes (refiner not tested) | Yes | Yes (refiner not tested) | Init images (`comfy-server`); refiner and inpainting not tested | Refused | - |
| VAE tiling (VAE Tile Size) | Yes | Yes | Yes | Yes | Yes | Only the 256 / 64 tile | - |
| Seamless Tileable | Refused | Refused | Refused | Refused | Refused | Refused | - |
| Background removal | - | - | - | - | - | - | Yes (BiRefNet) |

HyperFlow H3 Flash, pi-H3, MiniMax-H3-Image, SenseNova U1.6, Ming-Image, Ideogram 4.6, Idol, SeedVR2, RelayVSR, Steppe, RTX Video Super Resolution, Nemotron-Labs-Image, Beers-CPT, DreamLite2 and WeGen2 aren't in this matrix; their own sections below say what they
take. ControlNet, regions, IP-Adapter, style models, GLIGEN, LoRA hooks and embeddings are refused on every family. Anima
takes both `(word:1.2)` and `<weight>`; Qwen Image 2.1's encoder reads `(word:1.2)` as plain text. SD 1.x and SDXL take
`(word:1.2)` in a plain prompt and `<weight>` through SwarmUI's text node, which reads parentheses literally, as
SwarmUI's own node does.

### Batches

The images of a batch go through the diffusion model together, as one batch in every block, and the sampler steps them
together as ComfyUI does. When they don't all fit in VRAM, the engine samples as many at a time as fit, after moving
blocks out to make room. With `euler`, each image of a batch of 2 was pixel-identical to its own render at batch 1 on
Krea 2, Anima, MOSS Image and Qwen Image 2.1, at CFG 1 and with a negative prompt (CFG 2 or 3). That held through the
CLI and, for Anima, through `comfy-server` over HTTP. Krea 2 matched too at batch 8, which ran with 7 of its 28 blocks
left in VRAM, and when forced to sample a batch of 3 one image at a time.

Sampling time, the same images one at a time against all together:

| Family, size | One at a time | Together | PCIe streamed |
| --- | --- | --- | --- |
| Krea 2, 4 at 512² | 7.83 s | 4.26 s | 139 GB → 38 GB |
| Krea 2, 2 at 1024² | 9.1 s | 9.05 s | 83 GB → 42 GB |
| Krea 2, 8 at 1024² | not run (4.56 s per image alone) | 37.0 s | 21 of 28 blocks streamed |
| Anima, 4 at 512² | 0.98 s | 0.89 s | none (resident) |
| MOSS Image, 4 at 512² | 2.16 s | 1.98 s | |
| MOSS Image, 2 at 1024², CFG 3 | 9.0 s | 8.72 s | |
| Qwen Image 2.1, 2 at 1024², CFG 3 | 11.47 s | 11.63 s | |

Batching pays when the model streams blocks and each image is small: every streamed block is then copied once per step
for the whole batch. At 1024² these models are compute-bound, so a batch takes as long as its images one at a time.
Not measured: other sizes and Qwen Image 2.1 below 1024².

## Fused int8 on the RTX 2060

On Linux with 6 GB of VRAM, the CLI ran the same lighthouse prompt and seed 42 with CFG 1, int8 weights and
attention, one loader thread and `PROFILE=1`. The previous build used cuBLASLt and a separate dequantization
kernel. The new build fuses selected projections on sm_75. Each pair produced byte-identical PNGs.

| Model | Size | Steps | Sampling before | Sampling fused | Mean evaluation after the first, before → fused |
|---|---|---:|---:|---:|---:|
| Anima turbo v1.2, quantized on load | 1024×1024 | 6 | 2.82 s | 2.56 s | 462 → 422 ms |
| MOSS Image base int8 | 768×768 | 8 | 5.00 s | 4.52 s | 602 → 549 ms |
| Ideogram 4.6 int8 | 1024×1024 | 12 | 24.44 s | 22.59 s | 2022 → 1878 ms |

These are single runs in separate processes. Anima held all 28 blocks in VRAM, MOSS 28 of 42 and Ideogram
9 of 34 in both builds. Only Ideogram used `--max-pinned-ram 9216`, with the fused build run first.
Its prompt encoding took 8.17 s against 4.79 s, so the CLI time from prompt through saving increased
from 29.95 to 31.48 s despite faster sampling. File caching and desktop activity varied.
The maintainer confirmed this build works in SwarmUI on the RTX 2060. The timings and image comparisons
above are from the CLI. Other Turing cards remain untested.

A later change extended the fused int8 kernel to more projections and smaller images and sped up
conversion for aligned bf16 inputs with FP16 shortcuts. The following are isolated products on the
same card, measured with CUDA events on synthetic inputs. Each time is the median of 11 alternating
measurements after warmup. FP16 times include packing and average three calls per measurement.

| Product | Rows × output columns × input columns | Before | After |
|---|---|---:|---:|
| Anima int8 QKV | 512 × 6144 × 2048 | 0.395 ms | 0.209 ms |
| Qwen Image 2.1 int8 gate and up | 1024 × 24576 × 4096 | 3.541 ms | 2.622 ms |
| Krea 2 int8 MLP input | 4096 × 32768 × 6144 | 26.243 ms | 22.870 ms |
| H3 int8 MLP input | 1833 × 28672 × 5376 | 9.714 ms | 7.910 ms |
| pi-H3 rank-32 FP16 shortcut | 1833 × 32 × 5376 | 0.373 ms | 0.293 ms |
| pi-H3 rank-64 FP16 shortcut | 1833 × 64 × 14336 | 1.223 ms | 0.811 ms |

Some wider FP16 products changed little or ran slightly slower. These measurements do not predict
whole-clip time. H3 and Krea 2 were not run end to end for this change.

With the same CLI settings as the lighthouse runs above, a 4096 MiB pin limit and process swap disabled,
Anima turbo v1.2 at 384×384 (six steps, `er_sde`) produced identical PNGs. The median evaluation after
the first fell from 64 to 60 ms, with sampling rounding to 0.42 s in both runs.
Qwen Image 2.1 Turbo at 512×512 (eight steps, `euler`) also reproduced the PNG byte for byte. Its
median QKV and gate/up times after the first step fell from 52 and 109 ms to 44 and 88 ms. The total
interval between blocks, including waiting for weights, rose from 358 to 435 ms per evaluation.
Sampling took 5.60 s before and 5.64 s after. Each build ran once per model in a fresh process, the
new build first for Qwen. Both Qwen runs preceded the change to encoder staging under a pin limit.

The [standard CLI benchmark](TESTING.md#benchmarking-the-rust-cli) on this 2060 with the fused build,
profiling off and the default pinned RAM limits gave the following results. Each row is one fresh process
and three repeats of the same prompt and seed. All four PNGs for each model matched byte for byte.
The first image includes loading. The OS file cache was uncontrolled.

| Case | First image | Median warm image | Warm range | Median warm sampling | Median steady evaluation |
|---|---:|---:|---:|---:|---:|
| Anima | 9.89 s | 2.93 s | 2.927–2.934 s | 2.50 s | 412 ms |
| MOSS Image | 16.57 s | 4.74 s | 4.734–4.855 s | 4.39 s | 544 ms |

## Krea 2

Runs the W8A8 int8 Krea 2 Turbo checkpoint `kroma-v0.3.1-turbo-opd-W8A8` with the Qwen3-VL-4B text encoder and the
Qwen-Image (Wan 2.1) VAE. Files are read in place. Its defaults follow ComfyUI's Krea-2 Turbo blueprint
(`blueprints/Text to Image (Krea-2 Turbo).json`): 1024², 8 steps, `euler` / `simple`, CFG 1, shift 1.15. Every sampler
and scheduler works, at any CFG, with negative prompts, as on the other families.

```bash
target/release/diffusion.exe -p "a red fox sitting in a snowy forest, golden hour, photograph" --seed 42 -o fox.png
```

1024×1024, 8 steps, warm page cache:

| | ComfyUI (main.py, DynamicVRAM) | This engine (`--attention flash`) | This engine (default, `int8`) |
| --- | --- | --- | --- |
| per step | ~1.00 s | ~0.69–0.72 s | ~0.58–0.61 s |
| per image (text + sample + VAE) | ~9.0 s | ~6.2 s | ~5.3 s |
| process start → models ready | (server) | ~3.8 s | ~3.8 s |

Parity with ComfyUI (`tools/ref_dump.py` + `tools/compare.py`, same prompt, seed and noise):
identical tokens, bit-identical seed noise, text-encoder hidden states within ~1e-6 relative,
one DiT evaluation within 0.7% (bf16 rounding level), final image 36–38 dB PSNR (mean ≈1.4/255 per
channel). Turbo trajectories amplify rounding differently per prompt: on some prompts fine details
move, but changing only the attention tile order in this implementation moves them as much.

The text encoder can also be the fp8 `qwen3vl_4b.safetensors` whose layers are named `model.layers.*`. It is quantized to
int8 ConvRot in RAM as it loads, like [the fp8 Qwen3-VL 8B](#the-fp8-qwen3-vl-8b). On a 19-row conditioning its taps were
1.9% from ComfyUI's on the same file (1.0% on the first tap, 2.1% on the last). It writes text through `comfy-server` as
well. LoRAs and reference images on this file weren't tried. A Qwen3 4B without the vision tower is refused.

Int8 ConvRot files saved as a ComfyUI checkpoint are read too: keys under `model.diffusion_model.`, the small tensors in
fp16 or fp32, and the text fusion's linears in int8, which are dequantized to bf16 in RAM as the file loads and run in
bf16 (ComfyUI runs them in int8). On `Moody-Krea-Mix-v8_00001__clean-int8_convrot` every layer was laid out as Krea 2
Turbo's and the weights compared, the dequantized ones included, had a cosine of 0.998 or more with them. It works in
SwarmUI itself on an RTX 2060, per the maintainer; not timed or compared with ComfyUI.

On an RTX 2060 (6 GB, Linux), `krea2_turbo_int8_convrot` with that encoder took 2.3 s a step at 1024x1024, 24 of its 28
blocks streamed from RAM, and 19 s an image once loaded. Run through `comfy-server` over HTTP, not in SwarmUI itself, and
the image wasn't compared with ComfyUI's.

### Reference images

Krea 2 takes images two ways, both as in ComfyUI, and SwarmUI's Prompt Images use them:

* **Through the text encoder**, the default. Each image goes through Qwen3-VL's vision tower ([`src/vision.rs`](../src/vision.rs)) and
  its tokens follow the prompt as `Picture N:`, on the negative prompt too.
* **As reference latents**, with SwarmUI's Enable Reference Latents. The image is also VAE encoded and joins the DiT's tokens,
  with `index` or `index_timestep_zero`. These are for edit LoRAs; the base model mostly copies the reference.

```bash
target/release/diffusion.exe -p "no people, a stone lighthouse at sunset" --image ref_small.png --ref-image ref_full.png --ref-method index
```

The CLI reads PNGs at their own size. SwarmUI scales them first, to about 384x384 for the text encoder and to the generation's
size for the latent.

Compared with ComfyUI's own code and SwarmUI's own text node (`tools/krea_image_ref.py`, `tools/krea_image_cmp.py`), at 768x768 with 8 steps:

| Case | ComfyUI | This engine | Image against ComfyUI |
|---|---|---|---|
| Two prompt images, flash attention | 694 ms/evaluation | 430 ms | 40.8 dB |
| One prompt image and an `index` reference | 1040 ms/step | 787 ms flash, 651 ms int8 | 24.7 dB |
| The same with `index_timestep_zero`, CFG 2 | 1660 ms/step | 1183 ms flash, 1011 ms int8 | 24.9 dB |

Reference latents are sensitive to rounding: the same picture appears, but int8 and flash attention here differ from each other
by 27 dB and 19 dB on those two cases, so a gap of that size is expected from rounding. Passing ComfyUI's exact latent to this
engine changed nothing. The model's first output is within about 1% in every case, the vision tokens within 0.25%, and the VAE encoder's latent within 0.6%.

A prompt image at about 384x384 costs 130 ms in the vision tower and a VAE encode about 50 ms. A 1024x1024 picture, as the CLI
reads one or SwarmUI's Large Text Encoded Image sends it, takes about 540 ms in the vision tower, and then 0.8 s in the
text encoder for its 1049 tokens, down from 2.0 s before the text encoders' attention went to 64-row tiles (warm, CLI,
512x512, 2 steps). Against the build before, the conditioning moved by 1.7e-4 and the image by 33.7 dB, from rounding
that the int8 blocks magnify. Works in SwarmUI itself; not timed there.

**`--lossy`** runs the vision tower's attention in bf16 flash attention, with the 8B and 32B towers' heads of 72 padded
with zeros to 128, instead of ComfyUI's f32. On a synthetic 1024x1024 landscape (`examples/vision_flash_check.rs`, warm,
2026-12-04) the 4B tower took 429 ms in f32 and 251 ms with `--lossy`, the 8B tower 648 ms and 359 ms. The merged tokens
moved by 1.7% (4B) and 2.3% (8B) relative to their norm, cosine 0.9999 and 0.9997, and the DeepStack features by 0.1-1.1%.
Its effect on generated images hasn't been measured, nor has it been run in SwarmUI.

Differences to know about:

* `input_image_N` in a prompt stays plain text. SwarmUI's code means to replace it, but ComfyUI's tokens keep the text, so these do as well.
* No edit LoRA for Krea 2 is installed here, so reference latents have only run on the base model.
* The other reference methods (`offset`, `uxo/uno` and so on) are refused, and so are references on the negative prompt, which SwarmUI doesn't send.

## Anima

### Anima-Gem-2.9B

[Anima-Gem-2.9B v3](https://huggingface.co/aivv73/Anima-Gem-2.9B) uses 40 transformer blocks with the same
width and conditioning as base Anima. The BF16 `net.*` checkpoint uses the existing Anima loader, including
its load-time int8 quantization. Put `Anima-Gem-2.9B-v3.safetensors` in `diffusion_models/` and use the usual
`qwen_3_600m.safetensors` text encoder and `qwen_image_vae.safetensors` VAE. `Anima-Gem-2.9B-v3-int8.safetensors`
(3.3 GB) loads too: its projections are int8 ConvRot and its modulation layers bf16, which run in bf16, as in ComfyUI.

The model author recommends Euler with `sgm_uniform`, 30 steps and CFG 4.5 as a starting point. Suggested
sizes include 1024x1024, 896x1152 and 1152x896. Use lowercase Danbooru tags with spaces and a short natural-language
description of the scene and lighting. The author's alternative samplers are `er_sde` with `simple` at CFG around 4,
and `res_multistep` with `linear_quadratic` for composition.

LoRAs trained for the 40-block architecture apply as they are. The 28-block Anima's are moved as they load to where the
expansion put the base model's blocks, by Anima-2.9B's published layout; the 12 inserted blocks get nothing, and the log
says so. The file doesn't name its model, so one whose highest block is below 28 is taken for the base model's: a 40-block
LoRA that trains only early blocks would be moved wrongly. A LoRA with more blocks than the model is refused. Checked with
this repository's Turbo LoRA cut to the base blocks and renumbered as a 28-block one: at 768x768, 8 steps, the picture is
byte-identical to the cut LoRA's under its own numbers. The maintainer confirmed the remap works in SwarmUI. A base turbo
LoRA leaves the inserted blocks undistilled, so this model's own may do better.

The v3 checkpoint generated a 1024x1024 scenery image through the native server's HTTP API on an RTX 5070 (12 GB)
with the recommended Euler settings and CFG 4.5. Sampling took 9.79 s (326 ms/evaluation) with all 40 blocks
resident in VRAM. The maintainer confirmed it works in SwarmUI. LoRAs and parity with ComfyUI were not tested on it.

`Anima-Gem-2.9B-Turbo-LoRA.safetensors`, from the same repository, is for 4 to 8 steps at CFG 1 with Euler and `simple`,
at strength 1. On an RTX 2060 (6 GB) under Linux, with the int8 file, through `comfy-server` over HTTP at 1024x1024:

| | Per evaluation | Whole picture, warm |
|---|---:|---:|
| Turbo LoRA, 4 steps | 0.64 s | 3.0 s |
| Turbo LoRA, 6 steps | 0.64 s | 4.4 s |
| Turbo LoRA, 8 steps | 0.65 s | 5.6 s |
| No LoRA, 30 steps, CFG 4.5, `sgm_uniform` | 1.29 s a step, two evaluations | 40.7 s |

All 400 of the LoRA's patches bake, in 2.1 s once its file is in RAM. A repeat, and a picture made after taking the LoRA
off and putting it back, were byte-identical. Against ComfyUI on the same files, seed and GPU, one step with the LoRA is
33.8 dB, six steps 22.5 dB (the same picture with small shapes moved) and six steps without it 32.6 dB. ComfyUI's
sampling took 7.6 s for the six steps, warm, and this engine's 3.8 s. Not tested: the LoRA on the bf16 file, the int8
file or the LoRA in SwarmUI, and either on an RTX 5070.

### Base Anima measurements

On an RTX 5070 (12 GB), the CLI's default turbo V11 int8 file with 8 steps and CFG 1 took 0.28 s at 512x512
and 1.03 s at 1024x1024 for the second of two identical prompts in each process (seed 42, `PROFILE=1`).
Sampling took 0.24 and 0.90 s respectively. Both pairs of PNGs matched byte for byte.
Setup was separate. At 512x512 the initial VAE, DiT and encoder timers summed to 31.1 s. Two later fresh
CLI processes using the same files reached encoder readiness in 1.21 and 1.22 s from launch. Windows can
retain mapped file pages after the process exits.

A repeat at 1024x1024 reproduced the same PNG and took 1.03 s warm, including 0.89 s sampling.
All blocks were resident. Across eight warm evaluations, self-attention took 25–26 ms per evaluation,
the two MLP stages together 39–42 ms, and cross-attention 5–6 ms excluding projections.

Isolated experiments on the same GPU, with synthetic inputs and the existing int8 precision:

- A fixed-width GELU and ConvRot quantizer at 4,096 rows took 187–189 µs against 213–215 µs.
  The int8 codes and scales matched byte for byte.
- Combining four images' cross-attention queries against one shared 512-token context took 189 µs
  against 303 µs at 1,024 rows per image. Output matched at 1,024, 2,304 and 4,096 rows per image
  but differed at 4,095. Combining unaligned rows can change the quantization groups.
- Capturing one resident block with CUDA Graphs, including setup for eight passes, saved 4–5% at
  1,024 rows and under 2% at 4,096. This used fixed addresses and precomputed modulation.

These isolated timings exclude the rest of image generation. The engine now uses fixed-width
quantizers and combines aligned cross-attention queries. CUDA Graphs remain experimental.

With those changes and shared temporary buffers, the same RTX 5070 ran the default turbo V11 int8
file at CFG 1, eight steps, seed 42 and `PROFILE=1`. Each CLI process ran the same scenery prompt
three times. The table gives medians of the four warm timings per build and size, with the build
order reversed for the second pair of processes. All processes ran sequentially.

| Images per batch | Sampling before | Sampling after | Whole warm batch before | Whole warm batch after |
|---|---:|---:|---:|---:|
| 1 at 1024×1024 | 0.925 s | 0.870 s | 1.065 s | 0.995 s |
| 4 at 512×512 | 0.840 s | 0.775 s | 0.965 s | 0.900 s |

Every PNG matched the previous build byte for byte, including a separate two-image batch at
544×544 where the query tiles don't align. These checks covered the default dense int8 path.
The maintainer confirmed the optimized Anima path works in SwarmUI. SnapRef, steering, other
attention backends and bf16 checkpoints weren't retested.

Runs int8 ConvRot Anima checkpoints with the Qwen3 0.6B text encoder and the Qwen-Image VAE. Files are read in
place. Every sampler and scheduler works (see [Samplers](USAGE.md#samplers); SwarmUI's default is `er_sde`), at any CFG, with
negative prompts and `(word:1.2)` emphasis.

```bash
target/release/diffusion.exe --anima -p "no humans, scenery, mountain lake at sunrise" --seed 42 -o lake.png
```

bf16 checkpoints (such as `anima-turbo-v1.2`) load too. By default their blocks are quantized to int8 ConvRot as they load,
in RAM, with the arithmetic described under [MOSS Image](#moss-image); the file is only read. Pass the file as `--dit`.
`--no-quant` on the CLI or the server, or No Quant in the SwarmUI backend's settings, runs them in bf16 instead. Files whose
blocks mix formats are refused, but for int8 blocks with bf16 modulation layers, as Anima-Gem's int8 file has. LoRAs bake on the quantized weights as on an int8 file, or in bf16 like ComfyUI. bf16 files
have only run from the CLI, with `anima-turbo-v1.2`: at 1024x1024 and 8 steps, three scenery images a run, int8 from it
took 108 to 110 ms per evaluation and bf16 (`--no-quant`) about 267 ms, with clean pictures 24.8 to 29.0 dB apart. Not
tested: ComfyUI comparison, SwarmUI, LoRAs on a bf16 file. The numbers below are from an int8 file.

Measured at 1024x1024 with 8 steps, CFG 1 and `er_sde`, after warm-up:

| | ComfyUI | This engine (`--attention flash`) | This engine (default, `int8`) |
|---|---|---|---|
| Sampling | 1.59 s (199 ms/step) | 1.31 s (164 ms/step) | 0.90 s (113 ms/step) |

A whole warm image takes about 1.01 s from the command line, decode included. Through SwarmUI it took 1.14 s before
the quantizer's rotation and the VAE decode were sped up, and hasn't been timed there since. The int8 column is the
average of warm steps over four runs alternated with the previous build, which averaged 116.5 ms/step on the same runs.
Batching the modulation GEMMs and normalizing the cross-attention queries inside the int8 quantizer later took steps from
110 to 108 ms at 1024x1024 and from 32 to 30 ms at 512x512, with bit-identical images.
Steps vary from 111 to 119 ms between runs as the GPU warms. The faster rotation gives bit-identical images and was
tested through SwarmUI.

On the RTX 2060 (6 GB, Linux), the CLI gave byte-identical PNGs before and after compacting the prompt cache
and changing Turing's int8 GEMM. Anima turbo v1.2 ran at 1024x1024 with int8 weights and attention, six steps,
CFG 1 and seed 42. For this 20-token T5 prompt the cached keys and values occupy 4.375 MiB instead of 112 MiB,
calculated from the buffer dimensions. The engine restores the zero rows in temporary space for attention. Evaluations
2 to 6 averaged 471 ms before and 460 ms after in one pair of runs. Their ranges overlapped.

Repeating the pair from an NVMe SSD gave the same PNGs. With one loader thread, the original build ran first
on both drives. Its model, text encoder and VAE load times added up to 61.9 s on the hard drive and 5.6 s on NVMe.
None of the model files were cached before the SSD run. The updated build ran second with much of the data
cached and loaded in 2.7 s and 2.6 s respectively. On NVMe, evaluations 2 to 6 averaged 470 ms on the original
build and 456 ms on the updated build.

Reusing Qwen3's attention buffers for the MLP removes 24 KiB of scratch per Qwen3 token (408 KiB for
the 17 tokens here) and a copy in each of the 28 layers. The six-step CLI check on the 2060 produced
the same PNG byte for byte. This change affects prompt encoding only. No speedup was established.

With `--max-pinned-ram 0` the same six-step run reproduced the PNG, with a reported peak of
0 MiB pinned by the backend. All 28 diffusion blocks fit in VRAM. Sampling took 2.81 s.

**`--lossy`** (Lossy in the SwarmUI backend's settings). The prompt is padded to 512 rows of zeros, as in ComfyUI, and
those rows take part in the cross-attention softmax. Their keys and values are exactly zero, so each only adds
`exp(0 - max)` to the denominator. With `--lossy`, int8 cross-attention reads only the prompt's own rows and adds the
padding to the denominator itself, with the key anchor off so a zero key scores zero. That is exact in the math, but the
padding's probabilities are no longer rounded to int8, so the image changes. Measured at 1024x1024 with 8 steps, seed
42, in alternated runs with the profiler: cross-attention 6 to 2 ms per step, steps about 110 to 107 ms. The image is
23.5 dB PSNR from the default one and 22.4 dB from `--attention flash`, against the default's 21.0 dB from flash, so
it moves no further from exact attention. It changes nothing with `--attention flash` or with prompts of 512 tokens or more. Not
tested: SwarmUI, concept steering (its reads take the same path); a batch of two only ran, without a comparison.

The VAE decode of a 1024x1024 image takes about 88 ms of GPU time, down from about 115 ms, with bit-identical output at
768x1280, 1280x768, 1024x1024 and 2048x2048. Convs now use the widest tile that divides their output channels, the
residual add runs in the epilogue of each block's last conv, and the upsample and the mid-block softmax read their
input once. Its 3x3 convs run at 60 to 80 TFLOPS, about this GPU's bf16 rate with float32 accumulation, which ComfyUI
also uses. This VAE also serves Krea 2, whose decode wasn't timed. Tested through SwarmUI, where the maintainer found it faster.

Where the time goes per step: int8 GEMMs about 60 ms, at or near this GPU's int8 peak, self-attention about 19 ms plus
7 ms quantizing and rotating its inputs, row quantization about 13 ms, and cross-attention about 5 ms, most of it
spent on the prompt's padding to 512 tokens.

Where it is faster than ComfyUI:

* Each block's cross-attention k and v depend only on the prompt, so they're computed once per prompt.
* Block modulation depends only on sigma, so it's cached per sigma across images.
* `silu(t_emb)` is quantized once for all 84 modulation networks, and the all-zero padding-mask channel is
  dropped from the patch embedding.

The output is not pixel-identical to ComfyUI. Tokens, Qwen3 hidden states (error 1e-6), the sigma schedule and
the sampler's noise match, including torch's CUDA Philox layout, which depends on the GPU's core count. The LLM
adapter output differs by about 1.7%, and that is bf16 rounding, not a bug: ComfyUI's own adapter is 1.5% from the same
module run in float32, and this engine's is 1.4%. The adapter amplifies rounding, so moving any one rounding point (rope
or attention in float32 instead of bf16) moves its output by about 1.8% in a torch emulation that otherwise matches
ComfyUI bit for bit. The same seed gives the same picture at 25 dB PSNR with flash attention and 24 dB with int8.

Measured at 1024x1024, 8 steps, `er_sde`, seed 42, with a scenery prompt, on `ref/ComfyUI`: ComfyUI fed this engine's
context instead of its own is 25.1 dB from its own image and 29.7 dB from this engine's flash image, so the adapter
accounts for most of the difference and the diffusion model, sampler and VAE for the rest. ComfyUI with its adapter in
float32 is 25.9 dB from its own image. Only one prompt and seed were measured for these.

Running the adapter here in float32 was tried and dropped. Its output came within 0.2% of the float32 module's, but the
images were not reliably closer to ComfyUI's: on three scenery and still-life prompts with different seeds, PSNR to
ComfyUI changed by +1.9, -4.1 and +2.0 dB with flash attention and +1.7, +0.3 and +1.4 dB with int8.

Anima drifts towards explicit images even on neutral prompts, so choose prompts with care.

### fp16 shortcuts on an RTX 20-series

The CLI and server enable `--fp16-shortcuts` by default on Turing (sm_75) only. Use `--no-fp16-shortcuts`
to restore the previous precision setting. Turing tensor cores support fp16 and lack bf16, so the engine
scales each row into fp16 range, multiplies in fp16 with f32 accumulation and scales the result back.
Different rounding can change the image. Small products and LoRA baking generally stay in bf16.
The corrections of pi-H3's NVFP4 linears are an exception. The flag also runs those linears
[in int8](#pi-h3-in-int8-on-the-rtx-2060).

On an RTX 2060 (6 GB, Linux), Anima turbo v1.2 through the CLI at 1024x1024, 8 steps, CFG 1, one prompt and seed:

| | Per evaluation | Against `--no-quant --no-fp16-shortcuts` |
|---|---:|---:|
| `--no-quant --no-fp16-shortcuts` | 3.69 s | |
| `--no-quant --fp16-shortcuts` | 0.86 s | 33.6 dB |
| int8 with shortcuts disabled | 0.46 s | 26.3 dB |

Int8 blocks take the same time with the option, but the picture still moves, by 36.6 dB here, because the parts around
them that stay in bf16 use it too: on Anima the final layer at every step, the VAE's attention, and the text adapter for
prompts of 64 T5 tokens or more. These are too small to change the time of a picture much. The same seed gives
the same picture again. Works in SwarmUI itself, per the maintainer; not timed there. It also makes [Steppe](#steppe)'s upscalers
about three times as fast with the 500M model. Not tested: other families, SnapRef, and a comparison with ComfyUI.

### FP4 attention (test)

`--attention fp4` on the CLI, or `fp4` in SwarmUI's Model Attention Backend, runs Anima's self- and cross-attention
in NVFP4 on the RTX 50-series FP4 tensor cores ([`csrc/attn_fp4.cu`](../csrc/attn_fp4.cu)), in the manner of
SageAttention3: q, k, the softmax probabilities and v are each e2m1 values with an e4m3 scale per 16 and an f32 scale
per row or channel, and k's mean over the keys is taken off first. It is a test option, and Anima's alone: other models
refuse it, as do builds for a CUDA_ARCH other than 120 or 121.

Measured at 1024x1024, 8 steps, `er_sde`, CFG 1, scenery prompt, three images a run. Step times are from three runs of
each backend, alternated so the GPU's clocks drift alike:

| | `flash` | `int8` | `fp4` |
|---|---|---|---|
| Warm step | 161 ms (one earlier run) | 109 to 110 ms | 105 to 106 ms |
| Self-attention per step, q/k norm and RoPE included | 68 ms | 25 to 26 ms | 24 ms |
| Cross-attention per step | | 6 ms | 3 ms |
| PSNR from `flash`, seeds 42 and 43 | | 19.3 and 15.9 dB | 11.2 and 10.7 dB |

FP4 fuses Anima's q/k RMSNorm and RoPE into its quantizers, as int8 does, and runs cross-attention for the whole batch
in one call. At locked clocks (Nsight Compute) one 4096-token, 16-head self-attention call takes 630 µs in the FP4
kernel against 857 µs in int8's, plus about 165 µs of quantizing and k statistics in FP4 against 154 in int8. Without locked
clocks, on random inputs, the call takes 0.66 ms in FP4, 0.85 ms in int8 and 2.3 ms in flash. The FP4
kernel is limited by issuing instructions, not by the tensor cores: the softmax between its two multiplies is the cost.

The FP4 images are clean, but their composition moves further from flash than int8's does: different cloud shapes and
dock placement, with seed 42 showing heavier, more saturated clouds. Whether that holds across prompts isn't known.

Tried and dropped, all slower: a polynomial in place of `ex2` for half the scores, overlapping the next tile's QK with
the softmax (it needs 168 registers), and 128-query tiles with eight warps.

The kernel matches a CPU emulation of the same rounding to 1.0 to 1.3% relative, and the emulation is 20% from
exact attention on random inputs (`examples/fp4_attn_check.rs`). On those inputs int8 is 0.5 to 3% from flash and FP4 5 to
32%, depending on how peaked the softmax is. Rounding q and k to FP4 costs the most: with exact q and k the emulation
is 8% from exact, while exact probabilities or exact v leave it at about 20%. Not tested: SwarmUI, LoRAs, concept steering
and style transfer, SnapRef (whose merged reference reads stay flash), and `--lossy`, which only changes int8.

### FP4 weights (test)

`--fp4-weights` on the CLI quantizes a bf16 checkpoint's block projections over the image's tokens (self-attention q,
k, v and output, cross-attention q and output, both MLP layers) to NVFP4 as it loads, and runs them as w4a4 GEMMs on the
RTX 50-series FP4 tensor cores ([`csrc/gemm_fp4.cu`](../csrc/gemm_fp4.cu)). Weights and activations are rotated as
ConvRot rotates them, then stored as e2m1 values with an e4m3 scale per 16 and an f32 scale per row. The cross-attention
k and v (the prompt's few rows) and the modulations stay int8 ConvRot. It needs a bf16 file: an int8 one is refused, as
are LoRAs, SnapRef and builds for a CUDA_ARCH other than 120 or 121. Other models refuse the flag.

On the server, `--fp4-yolo` (in the SwarmUI backend's ExtraArgs) turns on both FP4 tests for Anima: FP4 weights for
bf16 files, and FP4 attention unless a generation sets Model Attention Backend. While it is on, int8 Anima files, LoRAs
and SnapRef on Anima are refused; other models run as without it. It needs `--engine native` and contradicts
`--no-quant`. The maintainer has generated with it in SwarmUI: it runs, and the pictures look clearly worse than int8's.

Measured with `anima-turbo-v1.2` (bf16) at 1024x1024, 8 steps, `er_sde`, CFG 1, three scenery images a run, two runs
of each alternated:

| | `int8` weights | `--fp4-weights` | `--fp4-weights --attention fp4` |
|---|---|---|---|
| Evaluation, warm | 108 to 110 ms | 87 to 89 ms | 83 to 85 ms |
| GEMMs per step (profiler) | 64 ms | 42 ms | |
| PSNR from bf16 weights, three seeds | 24.8 to 29.0 dB | 17.2 to 18.3 dB | 12.9 to 14.7 dB |

The FP4 images are clean but move further from bf16 than int8's do: different composition, softer and less contrasted.
With FP4 attention as well, clouds and the dock smear visibly. On random rows with a few large channels, an FP4 product
is 13.7% from bf16, against 1.3% for int8 ConvRot. The kernel matches an exact product of the same FP4 values to 0.17%,
which is its bf16 output (`examples/fp4_gemm_check.rs`).

With the profiler at Anima's shapes (4096 rows), the GEMMs run at 340 to 430 TOPS against int8's 210 to 260: about
100 µs for a 2048-wide projection, 370 µs for the first MLP layer and 320 µs for the second. The quantizers cost about
2 ms per step more than int8's. Not tested: SwarmUI, batches, other resolutions, ComfyUI comparison.

### SnapRef

[SnapRef](https://github.com/ArcAnima/SnapRef) is a reference adapter for Anima: pictures of a character, and a prompt
that describes only the scene. SwarmUI's [SwarmUI-SnapRef](https://github.com/BetaDoggo/SwarmUI-SnapRef) extension sends
its `SnapRef` node, which this backend runs natively ([`src/snapref.rs`](../src/snapref.rs)). Each picture is shrunk
to `ref_megapixels`, VAE-encoded, and run once through the model at sigma 0 with the adapter's reference LoRA and mode
embedding; every block's self-attention keys and values are kept (about 0.9 GB per 1 MP picture) and prepended in every
target evaluation, which runs with the adapter's target LoRA. The keys are cached until the pictures, caption, mode,
size, LoRAs or model change, and dropped when the backend goes idle.

Style mode (`v2s-pre1` and later) takes only the art style of the pictures; the prompt describes the character and the
scene. It runs through the adapter's mode-gated branches, extra LoRAs that the node adds after the reference or target
LoRA only in the modes they list, a target branch only in evaluations that read the pictures. This engine merges each
projection's LoRA and branches into one LoRA of their summed rank at load time, so the sum is rounded to bf16 once
instead of once per LoRA. An adapter without a style branch is refused in Style mode, as the node refuses it, and so is
a branch that targets a projection this engine doesn't apply LoRAs to. `cs` and `char` load exactly as before,
including on `v2s`, whose branches they don't use. `v2s-pre1` has one branch, on the reference stream: rank 64 on every
projection the reference LoRA covers, so those projections run a rank-192 LoRA in Style mode.

Style mode on `v2s-pre1`, compared with the SwarmUI-SnapRef extension's copy of the node in the same setup as above (a
1024x1024 woodblock-print scenery as the picture, a lighthouse prompt, 8 turbo steps, this engine's reference latent):

| | Style | `cs` on `v2s-pre1` |
|---|---|---|
| Reference keys / values, first block | 0.34% / 0.29% | 0.16% / 0.04% |
| Reference keys / values, last block | 0.56% / 0.99% | 0.59% / 1.6% |
| Target first block, first evaluation | 1.3% | 1.2% |
| Image PSNR | 20.2 dB | 15.6 dB |

Both images look the same as ComfyUI's. In Style mode the lighthouse keeps the prompt's scene and takes the picture's
outlines and flat colors; `cs` also copies the picture's wave.

Mix (the node pack's SnapRef (Mix) node, `SnapRefMixSockets`, from 2026-12-02; experimental upstream, never trained)
takes a character from some pictures and an art style from others in one generation. Each picture is encoded in its
own mode at 1 megapixel with an empty caption: the character pictures in `char` (or `cs`), the style pictures in
`style` with the reference-stream branch. The target reads them all, each at the log of its side's strength, but a
style picture only from block 10 of 28 on (14 of 40 on Anima 2.9B); before that its keys are left out. The target
branches run in every evaluation that reads a style picture. Fidelity works as in the other modes. The SwarmUI-SnapRef
extension sends it as its Mix mode. Compared with the node in ComfyUI on `v2s-pre1`, with the robot from above as
the character, a 1024x1024 woodblock-print scenery as the style, 8 turbo steps at 1024x1024 and this engine's
reference latents:

| | Strength 1, CFG 1 | `cs` at 1.25, style at 0.8, Fidelity 0.5, CFG 3 |
|---|---|---|
| Reference keys / values (both pictures), first block | 0.26% / 0.22% | |
| Reference keys / values, last block | 0.53% / 1.0% | 0.56% / 1.2% |
| Target first block, first evaluation | 1.1% | 1.1%, the negative's 1.2% |
| Target last block, first evaluation | 3.7% (`char` alone: 3.4%) | 3.6% |
| Image PSNR, flash / int8 attention | 15.2 / 15.1 dB | 13.9 / 14.5 dB |
| This engine's int8 against its flash | 15.8 dB | 14.9 dB |

The pictures look the same as ComfyUI's: the robot, drawn with the scenery's thick outlines and flat fills. The first
block's error equals `char` mode's to four digits, as it should when neither engine reads the style picture there.
Through `comfy-server` over HTTP the image is byte-identical to the CLI's. Mix was not run in SwarmUI itself, and
the extension's Mix mode only compiled. Not run: `character_2`, `style_2`, IMAGE batches, and the simple node's Mix
mode, which this server doesn't have (it loads its pictures by file name from ComfyUI's input folder). A Mix node
replaces a SnapRef node earlier on the same model, as the node does.

`v3` (2026-12-12, [snapref-v3](https://huggingface.co/0ppxnhximxr/snapref-v3)) is one file with a retrained main
adapter, a style branch and a two-character branch, in the same weight format. Its node adds `two_characters` to
SnapRef (Advanced) and SnapRef (Mix): every character picture is a different character, two at most, still encoded one
at a time with their keys joined. The character pictures are then read in a two-character mode: `cs` as `duo`, the
adapter's own mode with its embedding row and its `duo_ref` and `duo_tgt` branches, and `char` as `char_duo`, the
`char` row with the same branches. `duo_tgt` is the first branch on the target stream: it runs only in evaluations
that read the pictures, so on the negative only below Fidelity 1. In Mix, a target evaluation runs the target branches
of every mode it reads; this engine refuses two different modes with target branches, which no adapter has. As the
node does, the check does nothing in Style, and is refused with stitched pictures and with more than two character
pictures. Compared with the node in ComfyUI (the copy in the SwarmUI-SnapRef extension) on `v3`, a red robot and a fox
in a scarf as the pictures (each 1024x1024), 8 turbo steps at 1024x1024 and this engine's reference latents:

| | Two characters, `cs` | Mix, two characters in `char` and a style picture: 1.25 / 0.8, Fidelity 0.5, CFG 3 | `cs`, the robot alone | Style, a woodblock print |
|---|---|---|---|---|
| Reference keys / values, first block | 0.31% / 0.28% | 0.31% / 0.28% | 0.19% / 0.06% | 0.31% / 0.29% |
| Reference keys / values, last block | 0.47% / 1.1% | 0.46% / 0.78% | 0.42% / 1.2% | 0.47% / 0.91% |
| Target first block, first evaluation | 1.4% | 1.4%, the negative's 1.5% | 1.3% | 1.3% |
| Image PSNR | 17.9 dB | 15.0 dB | 15.4 dB | 21.0 dB |
| This engine's int8 against its flash | 20.1 dB | | 14.4 dB | |

The two-character pictures look the same as ComfyUI's: the robot and the fox side by side on the bench, each like its
own picture; in Mix both are drawn with the woodblock print's outlines and flat colors. The same pictures read without
two characters are 7.2% from the node's two-character run at the first block (10.5 dB), and the node with its
`duo_tgt` branch taken out is 5.6% from this engine (12.0 dB), so both branches are applied. `v3` with Two characters
works in SwarmUI itself through the SwarmUI-SnapRef extension, per the maintainer, on this backend and on ComfyUI.
`char_duo` outside Mix was not compared with ComfyUI.

```bash
target/release/diffusion.exe --anima --snapref Lora/snapref_v2a.safetensors --image robot.png -p "no humans, robot, sitting on a park bench, autumn leaves"
```

`--snapref-mode`, `--snapref-strength`, `--snapref-fidelity` and `--snapref-megapixels` are the extension's parameters,
and `--snapref-two-characters` is the node's `two_characters` (`v3` on; each `--image` a different character).
For Mix, `--snapref-mode mix` with `--snapref-roles`, each `--image`'s mode in order (`char,style`; without it the first
picture is the character and the others the style, as the node's `mix_roles`), and `--snapref-style-strength` for the
style pictures:

```bash
target/release/diffusion.exe --anima --snapref Lora/snapref_v2s_pre1.safetensors --snapref-mode mix --image robot.png --image woodblock.png -p "no humans, robot, sitting on a park bench, autumn leaves"
```

Compared with ComfyUI's own node (`tools/snapref_ref.py`, `tools/snapref_cmp.py`) on v2a, a 1024x1024 picture of a
robot and an 8-step turbo run at 1024x1024, both engines start from this engine's reference latent:

| | Relative error |
|---|---|
| Reference keys / values, first block | 0.17% / 0.04% |
| Reference keys / values, last block | 0.55% / 1.3% |
| Target first block, first evaluation (strength 1, strength 1.5, the negative at Fidelity 0.5 and CFG 3) | 1.2%, 1.2%, 1.3% |

The VAE encode of that picture differs from ComfyUI's by 2.2%, which moves the first block's reference keys by 10%.
Images are 17 to 18 dB from ComfyUI's, the same as this engine's int8 and flash attention are from each other (17.3 dB),
and show the same character in the same pose. Only v2a, v2s-pre1 and v3 were compared; v1a and v1b were not run.

Speed at 1024x1024 with one 1 MP picture: encoding the picture's keys takes about 225 ms once. Each evaluation takes
183 ms instead of 129 ms. A strength other than 1, or Fidelity below 1 on the negative, uses bf16 flash attention with a
log-sum-exp merge, which takes 264 ms per evaluation.

Refused: `ref_guidance_on`, which needs an extra model call per step (SwarmUI never sends it), a CLIP other than the
prompt's, and more than one SnapRef node. `multi_layout` stitch, `use_batch`, the per-picture weights and the fourth and fifth
pictures (`image_4`, `image_5`, which the extension's copy of the node adds) are implemented but were only run through
the mock server, not on real output. Style mode with `v2s-pre1` works in SwarmUI itself, through the extension; the
other modes were tested through `comfy-server` over HTTP and through the CLI, not in SwarmUI.

### Refrain

[Refrain](https://huggingface.co/0ppxnhximxr/Refrain) is a model made from Anima-2.9B: 28 of its 40 blocks, twelve of
which run again in place of the ones left out, with SnapRef's reference pictures built in. It uses Anima's text encoder
and VAE. Its author suggests Euler, `simple`, 28 steps and CFG 4.5. The weights have their own non-commercial license.

* **Passes**: 1, 2 or 3, for 28, 40 or 52 block runs per evaluation. 2 is the default.
* **Pictures**: up to eight, as character and style (`cs`), `char`, `style`, or `mix` with a role each. Each has a
  strength, and Fidelity works as SnapRef's.
* **Two characters**: two character pictures of two different people, and in Mix style pictures beside them. This takes
  the file's second set of corrections (Duo), which repeats the middle twelve blocks as a group. A placement can keep the
  two apart: each side of the image then reads its own character.

[`src/refrain.rs`](../src/refrain.rs) holds the order of the block runs and the corrections, and
[`src/anima.rs`](../src/anima.rs) runs them. The BF16 file (5.8 GB) loads as an Anima file whose projections are quantized
to int8 ConvRot in RAM, about 2 GB. The modulations, which each repeated run has its own weights for, stay bf16. Nothing
is written to disk. `--no-quant` runs it all in bf16.

A picture's keys and values are kept for every block run: 0.75 GB for a 768x768 picture at 2 passes. Over a quarter of
the card's VRAM they stay in page-locked RAM and come over run by run, and the request is refused when the free RAM
can't hold them. They are reused until the pictures, their roles, the passes, the size, the LoRAs or the model change;
strength, fidelity and placement don't touch them.

Against the node's own block code (`tools/refrain_ref.py`, bf16, one evaluation at 512x512, both prompts), the last block
run's output is 0.4% to 0.5% off with `--no-quant`, at 1, 2 and 3 passes, without pictures and in every mode, with
strengths, Fidelity and both placements. In between, the error peaks at 1.3% to 5.7% in the middle blocks, with and
without pictures. With int8 weights and attention the last run is 0.7% to 0.8% off in Character & Style. Whole images
weren't compared with ComfyUI.

On an RTX 2060 (6 GB) with every block in VRAM, one evaluation of both prompts at 1024x1024 takes 1.03 s, 1.49 s and
1.95 s at 1, 2 and 3 passes, and 1.77 s at 2 passes with one 768x768 picture, which takes 0.8 s to encode once.

```bash
target/release/diffusion --anima --dit Stable-Diffusion/Refrain-BF16.safetensors --image robot.png --cfg 4.5 --steps 28 --sampler euler -p "no humans, robot, sitting on a park bench, autumn leaves" --negative "worst quality"
```

In SwarmUI, the [Refrain extension](../swarm%20backend/refrain-extension/README.md) recognises the file and sends
`RefrainSwarmLoader` (the model with its passes), and the node pack's `RefrainImages` and `RefrainPlacement`. The same
graph runs on ComfyUI with the author's nodes, and works in SwarmUI there. On this server it ran over HTTP on real
output.

Refused: SnapRef, the style reference, activation steering and FP4 on a Refrain file; Refrain's settings on any other
model; and LoRAs with blocks past the 28th, such as Anima-2.9B's, which would land on the wrong blocks. LoRAs for the
28-block Anima need no remap, as the blocks keep its numbers, and act on every pass of a repeated block. Only a LoRA
renumbered from Anima-2.9B's Turbo LoRA was run, which bakes and makes a picture; one trained on the base model wasn't
tried. The FP8 file is read as bf16 and quantized the same way;
only its decoding of small arrays was tested, not the file. The node pack's loader (`RefrainStudio`) and card nodes
(`RefrainCards`, `RefrainSetup`) aren't ported.

## MOSS Image

Runs int8 ConvRot MOSS Image checkpoints, the Qwen3.5 9B text encoder and the Flux 2 VAE. Both
published key layouts of that VAE load, with its encoder, whose latents have a cosine similarity of 0.99984 with ComfyUI's on a 768x512 picture. Every sampler and scheduler works, at any CFG (see [Samplers](USAGE.md#samplers)); SwarmUI's default is `euler`.
Prompts are literal: like ComfyUI, this encoder has no `(word:1.2)` emphasis.

Files that store q, k and v apart (`proj.q`, `proj.k`, `proj.v`, such as MossRAEL preview) load too: each block stacks
them into its fused q/k/v weight as it loads, with their row scales, which is exact, since one input feeds all three and
so shares one ConvRot rotation. MossRAEL preview's int8 file gave a clean 1024x1024 image in 20 steps from the CLI, at
532 ms/evaluation with every block in VRAM; it hasn't been compared with ComfyUI or tried in SwarmUI.

bf16 checkpoints (such as MossYume) load too. By default their blocks are quantized to int8 ConvRot as
they load, in RAM; the file is only read. The arithmetic is convert_to_quant's `--int8 --scaling_mode row --convrot
--simple`, which most published int8 ConvRot files use: float32, rotated in groups of 256, row absmax scales, rounded to
nearest. Against a torch reproduction of it on layer 0's q/k/v, 1 of 28.3 million values differs, by one. The
stochastic rounding ComfyUI uses after a LoRA had 1.4 times the weight error and gave a different composition. `--no-quant` on the CLI or the
server, or No Quant in the SwarmUI backend's settings, runs them in bf16 instead. Measured on MossYume v0.1 at
1024x1024, 20 steps, CFG 4:

| | Load | Sampling | First evaluation against ComfyUI on the same bf16 file | Image after 4 steps against ComfyUI's |
|---|---|---|---|---|
| int8 (default) | 6.6 s to quantize, 4.5 GB of blocks | 574 ms/evaluation, every block in VRAM | 0.98% | 27.6 dB |
| `--no-quant` | 9.1 GB of blocks | 1439 to 1529 ms/evaluation, 7 of 42 blocks streamed | 0.7% | 27.3 dB |

At 20 steps the int8 picture is 29.5 dB from the bf16 one, the same composition. LoRAs bake on both: in
bf16 like ComfyUI, and on the quantized weights as on an int8 file. An fp8 weight dtype from `UNETLoader`, which
SwarmUI picks by default for MOSS Image, asks for 8-bit weights: a bf16 file gets them as int8, quantized as it loads
(run through `comfy-server` over HTTP with `fp8_e4m3fn_fast`, and works in SwarmUI itself per the maintainer), and is refused under `--no-quant`, which
would keep it bf16. The maintainer reports MossYume works in SwarmUI; the measurements, `--no-quant` and LoRAs were run through the CLI.

```bash
target/release/diffusion.exe --moss -p "a stone lighthouse on a sea cliff at dawn, no people" --steps 20 --cfg 4 --negative "blurry" -o lighthouse.png
```

Measured at 1024x1024, 20 steps, CFG 4 (two model evaluations per step), after warm-up:

| | ComfyUI | This engine (`--attention flash`) | This engine (default, `int8`) |
|---|---|---|---|
| Sampling | 12.0 s (601 ms/step) | 15.2 s (760 ms/step) | 11.0 to 11.5 s (550 to 573 ms/step) |
| Text, one prompt | 437 ms | 248 ms | 248 ms |
| VAE decode | 530 to 780 ms | 190 ms | 190 ms |

The VAE decode, timed on its own with a synthetic 1024x1024 latent, took 230 ms before its GroupNorm,
upsample and attention softmax kernels were sped up, 188 to 194 ms after, with the same bytes. Not tested through SwarmUI.

Where the time goes in one evaluation (about 275 ms): the int8 GEMMs take 173 ms and attention 58 ms. Those are the
same kernels ComfyUI uses, so sampling gains little. The text encoder is streamed from pinned RAM here and timed with
ComfyUI's held in VRAM.

The prompt's text embedder runs once, and the modulation is cached per sigma across images.

On the RTX 2060 (6 GB, Linux), sharing the denoiser's QKV and MLP storage and reusing the projection input for
attention saved 59.2 MiB of temporary buffers at 768x768 with 27 text tokens, calculated from the allocation sizes.
The CLI gave byte-identical PNGs with the int8 base model before and after this change and the Turing int8 GEMM
update. The three-step check (CFG 1, seed 42) gave a blurry image and only checks repeatability. Evaluations 2 and 3
averaged 574 ms before and 594 ms after. The two runs streamed 11 and 13 blocks respectively. No sampling speedup
was measured. Neither this change nor Anima's smaller cache has been checked in SwarmUI or on other GPUs.

The same CLI check on an NVMe SSD reproduced both PNGs byte for byte. The updated build ran first on both
drives with one loader thread. Its model, text encoder and VAE load times totaled 186.0 s on the hard drive
and 13.0 s on NVMe (5.5 s, 7.1 s and 0.4 s respectively), with no model files cached before the SSD run.
On NVMe, evaluations 2 and 3 averaged 605.5 ms on the original build and 608.5 ms on the updated build.
The original build streamed 14 blocks and the updated build streamed 11.

### MOSS int8 with a pinned RAM limit

On the RTX 2060 (6 GB, Linux), the CLI ran the base int8 ConvRot checkpoint with the Qwen3.5 9B int8
encoder and Flux 2 small VAE. Both builds included the fused small int8 projections and the same
`PROFILE=1` timings. The change gave the denoiser priority over the prompt encoder in pinned RAM and
specialized ConvRot quantization for Turing. The 384×384 run used the initial four groups per warp
for SiTU. The 512×512 and 1024×1024 runs used the final two groups per warp for exact SiTU.
Each pair gave byte-identical PNGs. The CLI ran in fresh processes with a 35-token lighthouse prompt,
seed 42, eight Euler steps, simple scheduler, CFG 1, int8 attention, one loader thread, DynamicVRAM,
`--max-pinned-ram 4096`, a 14 GiB memory high threshold and process swap disabled.

| Size | Median evaluation 2–8 | Sampling | CLI prompt through save | Peak pinned RAM | Streamed blocks |
|---|---:|---:|---:|---:|---:|
| 384×384, baseline first | 249 → 138 ms | 6.12 → 2.50 s | 12.56 → 5.33 s | 4049 → 1298 MiB | 13 → 12 |
| 512×512, optimized first | 256 → 243 ms | 3.72 → 4.14 s | 6.77 → 5.83 s | 4049 → 1622 MiB | 12 → 15 |
| 1024×1024, baseline first | 1029 → 1010 ms | 9.19 → 8.46 s | 12.51 → 10.55 s | 4049 → 1730 MiB | 14 → 16 |
| 1024×1024, optimized first | 1037 → 1022 ms | 8.85 → 8.50 s | 12.12 → 10.28 s | 4049 → 1730 MiB | 14 → 16 |

**At 1 MP**, all four PNGs matched byte for byte. The average prompt-to-save time fell 15.4%,
with text encoding down from 2.83 to 1.48 s. Sampling fell 6.0% and the mean of the two later-step
medians fell 1.6%. Despite streaming two more blocks, the median wait for blocks rounded to 0 ms
in both builds after the first step. The optimized runs spent 645–655 ms per evaluation on the four
int8 matrix products combined and 254–258 ms on attention (medians for evaluations 2–8). SiTU
quantization fell from 85–86 to 59 ms. Device-wide VRAM usage sampled every 200 ms peaked at
5144–5270 MiB before and 5236–5244 MiB after. All four process groups recorded zero swap and
no memory high events. These CLI runs did not measure prompt cache reuse or SwarmUI latency.

File caching and block residency varied. The 384×384 baseline spent 3.90 s acquiring blocks on the
first evaluation alone. At 512×512 the optimized run spent 511 ms acquiring blocks on evaluation two,
which outweighed the later sampling gains. Text encoding fell from 2.94 to 1.59 s. Across evaluations
2–8, median block acquisition time fell from 15 ms to less than 1 ms and SiTU quantization from
22 to 15 ms. The up/gate product took 74 ms, the largest remaining stage. A different prompt can
require another read of the encoder weights.

On Turing, Qwen3.5 can expand its int8 gate and up weights in two halves, reducing the largest temporary
f32 weight from 384 to 192 MiB. The full weight is the fallback if cuBLASLt rejects the smaller shape
with the original algorithm. Sharing attention and MLP storage also saves 96 KiB per prompt token by
the buffer dimensions. These savings apply during prompt encoding, outside the denoiser.

On the RTX 2060, synthetic projections in [the GPU test](../tests/qwen35_gemm.rs) matched the full
f32 results byte for byte. For the 24576 by 4096 weight, expansion and multiplication took 3.75 ms
before and 3.74 ms after at 27 tokens, and 6.54 ms before and 6.99 ms after at 128 tokens (CUDA event
medians of seven alternating groups of three). A 64 MiB tile took 8.19 ms at 128 tokens. The encoder
changes reproduced the 768x768 MOSS Image PNG exactly. Text encoding took 884 ms against 902 ms
in the earlier run. Text generation with these changes is untried.

**`--lossy`** (Lossy in the SwarmUI backend's settings) computes the int8 blocks' SiTU activation,
`4 tanh(g / 4) sigmoid(g) * 25 tanh(h / 25)`, with the GPU's approximate tanh, fast exponential and fast division. Its
kernel is compute-bound, and the result is rounded to int8 right after. Measured on the int8 ConvRot base checkpoint at
1024x1024, 8 evaluations, seed 42, three alternated runs each: 279 to 271 ms per evaluation on average. The image is 36.0 dB
PSNR from the default one; the default is 37.8 dB from `--attention flash` on the same seed, so it moves about as far as
the attention choice does. bf16 blocks under `--no-quant` keep the exact activation. Not tested: SwarmUI, comparison
with ComfyUI's hidden states.

The output is not pixel-identical to ComfyUI. Token ids match, Qwen3.5 hidden states match to 3e-6 (the GatedDeltaNet
layers run as the plain delta-rule recursion on the GPU), and the image embedder matches exactly. The text embedder
differs by 0.5%, because torch's bf16 GEMM isn't exact at those sizes. The same seed gives the same picture at about
34 dB PSNR with int8 attention and 33 dB with flash.

### MOSS-TARD

[LyloGummy's MOSS-TARD v1](https://huggingface.co/lylogummy/MOSS-TARD-v1) uses the MOSS Image Qwen3.5-9B
text encoder and Flux 2 VAE. The model's embedded artist vectors are read on demand from the checkpoint and prepended
to the Qwen conditioning. Artist weights become key biases in the text embedder and in the DiT's attention. With no
artist bias, the selected attention backend applies as usual. The native matcher uses exact bare names and a separate
typo match for explicit triggers such as `by artist` or `@artist`. Python ComfyUI uses the upstream matcher.

```powershell
target/release/diffusion.exe --moss --dit MossTard_v1_int8_convrot.safetensors -p "no humans, scenery, a stone lighthouse on a cliff, (@wlop:0.8), by mika pikazo" --moss-tard-blend --steps 20 --cfg 3.2 -o lighthouse.png
```

The [MOSS-TARD SwarmUI extension](../swarm%20backend/moss-tard-extension/README.md) supports Python ComfyUI
with the upstream custom node and the native backend. A 384x384 weighted mix from the INT8 checkpoint was 23.25 dB
from headless ComfyUI's output. Both showed color artifacts on that prompt. The artist vectors matched exactly, and
the Qwen rows differed by 6.3e-6 in relative norm. A separate 768x768 run exercised the native blend mode.
The maintainer confirmed MOSS-TARD works in SwarmUI.

### SnapRef Moss

[SnapRef Moss](https://huggingface.co/0ppxnhximxr/SnapRef-Moss-PRE1) is a reference adapter for MOSS Image: one to four
pictures of one character, and only the scene in the prompt. This backend runs its `SnapRefMossAdvanced` node natively
([`src/snapref_moss.rs`](../src/snapref_moss.rs), the read in [`src/moss.rs`](../src/moss.rs)), and the SwarmUI-SnapRef
extension sends it when SnapRef Model is *Moss PRE1 (MOSS Image)*. Each picture is fitted to at most 0.5 megapixels and
encoded once at t = 0 through the blocks with the adapter's reading LoRA and role vector; the kept tokens' keys and
values are stored, turned along the f axis to the prompt's length, and every block's image tokens attend to them with
the drawing LoRA, a gain per head and Strength. Several pictures of different weights are attended to separately and
merged by their log-sum-exp. Fidelity below 1 makes the negative read too, scaled by 1 - Fidelity.

A picture with transparency (or a Load Image mask) is read where it is opaque. Otherwise the background is found by
isnetis ([`src/isnetis.rs`](../src/isnetis.rs)), the anime segmentation model the adapter was trained with, read from
`background_removal/isnetis.onnx` and run on the GPU: its ONNX graph is parsed and run in float32 as ONNX Runtime runs
it. Against ONNX Runtime through the node's own code (`tools/isnetis_ref.py`, `--isnetis-check`), its output differs by
at most 6e-6 and the mask by at most 1.2e-5, and the kept tokens are the same, on a 720x720 and a 1104x432 picture. It
takes 0.3 s. `--snapref-background keep` reads the whole picture; `remove` refuses to when there is no mask or isnetis.

```bash
target/release/diffusion.exe --moss --dit diffusion_models/moss_image_base_bf16.safetensors --snapref Lora/snapref_moss_v1_pre1.safetensors --image robot.png -p "no humans, robot, standing on a beach at sunset, full body" --negative "blurry, low quality" --steps 20 --cfg 4
```

`--snapref-strength`, `--snapref-fidelity`, `--snapref-weights 1,0.5` (one per `--image`) and `--snapref-background`
are the node's inputs. From node 4.1 the largest weight also scales the read, as the node does whenever it is given its
roles, which the Advanced node always is. `--snapref-megapixels` is Anima's and is refused. PRE1 has one mode: pass
`--snapref-mode char` (Character & Style and Style are refused, as the node refuses them without a style branch); the
extension sends no mode with PRE1, and the node's Auto reads Character.

Compared with ComfyUI's node (`tools/snapref_moss_ref.py`) on MOSS Image Base in bf16 (`--no-quant --attention flash`),
a 720x720 picture with its background kept, seed 3, CFG 4, both engines starting from this engine's reference latent:

| | Relative error |
|---|---|
| Reference keys / values, block 0 | 0.009% / 0.008% |
| Reference keys / values, blocks 10, 20, 30 | 0.74% / 0.99%, 0.96% / 1.3%, 1.6% / 2.5% |
| Reference keys and values, last block | 5.5% (this engine's int8 attention against its flash attention: 7.5%) |
| First evaluation, positive's block 0 / block 41 | 0.42% / 2.4% |
| Latent after one step | 2.9% |

The error grows smoothly with depth, and this engine's two attention kernels are further apart than this engine and
ComfyUI are, so it is rounding: the clean picture at t = 0 makes the encoding sensitive to it. After 20 steps the image
is 24.3 dB from ComfyUI's, the same robot in the same pose.

Speed on Base quantized to int8 as it loads (the default), 1024x1024, CFG 4, with one 720x720 picture: 618 ms per step
against 552 ms without SnapRef, and 689 ms with Fidelity 0.75. Encoding the picture takes 277 ms once (455 ms for two),
and loading the adapter 0.7 s. The int8 picture, two weighted pictures with `remove`, and the server's path for a picture
with and without transparency were run for real output (the server through `comfy-server` over HTTP). It works in
SwarmUI itself through the SwarmUI-SnapRef extension, per the maintainer, on the bf16 Base file.

Upstream evaluated the adapter with skip-layer guidance: block 22 is left out of the negative prompt's pass on every
step (ComfyUI's `SkipLayerGuidanceDiTSimple`, single layers `22`), which the SwarmUI-SnapRef extension now sends by
default. `--skip-layers 22` does the same on the CLI, and the server runs the node natively for MOSS Image. Measured on
Base in bf16 with flash attention, one picture with `keep`, CFG 4: after one step the skip moves the result 6.2% in
ComfyUI and 6.4% here, and the two stay 2.9% apart with it as without it. After 20 steps the image is 19.5 dB from
ComfyUI's, and this engine's own int8 and flash runs are 19.4 dB apart, the same robot in all three: guidance with a
skipped block magnifies rounding. Its speed wasn't compared with a run without it.

#### SnapRef Moss v4

[SnapRef Moss v4](https://huggingface.co/0ppxnhximxr/SnapRef-Moss-v4) (2.9 GB, or 740 MB stored as FP8 with a scale per
row, read back as bf16) is one file with three sets of weights: rank-128 matrices that end in a style branch, the
character base in their first 64 ranks (with `character.lam` as its gain), and a group branch (`multi.*`) for several
different people. The node (from 4.1 of the node pack, which reads PRE1 too) then has Anima's modes, and this backend
runs them:

- *Character & Style*: the same pictures give two reads, the character's and the style's, each with its own adapter,
  keys, gain and output increment, added before the output projection.
- *Character*: the embedded character base, as PRE1 reads. *Style*: the style arm over every key of the whole picture,
  with no background removal.
- *Mix*: `mix_roles` gives each picture a role (`cs`, `char` or `style`); the first is the character and the rest the
  style without it.
- In *Character & Style* and Mix, `character_strength` and `style_strength` (0 to 2) multiply each read on top of
  Strength. A `style_share` from 0 to 1 overrides both, as in older graphs; below 0 (what the extension sends) the two
  strengths stand.
- `multi_character`: two or more character pictures are different people, read with the group branch. With one picture
  it does nothing.

Only the branches a request reads are loaded. SwarmUI-SnapRef lists *Moss v4 (MOSS Image)* and *Moss v4 FP8 (MOSS
Image)* and sends these inputs once the backend's `SnapRefMossAdvanced` has a `mode` input, which this server's has. On
the CLI: `--snapref-mode cs|char|style|mix`, `--snapref-character-strength`, `--snapref-style-strength`,
`--snapref-roles` (Mix) and `--snapref-two-characters`.

Measured as above but on MOSS Image Base int8 as it ships, a 512x512 picture with every key, 512x512, 4 steps, both
engines starting from this engine's reference latent, ComfyUI under `--novram` (the model doesn't fit otherwise on the
6 GB card this was run on):

| | PRE1, Character | v4 FP8, Character & Style |
|---|---|---|
| Reference keys and values, character read: block 0, block 10, block 30, last | 0.72%, 1.8%, 6.8%, 9.5% | 0.76%, 1.6%, 5.5%, 24.8% |
| Reference keys and values, style read | | 0.74%, 1.6%, 5.2%, 24.9% |
| First evaluation, positive's block 0 / block 41 | 0.42% / 2.8% | 0.44% / 5.9% |

Without SnapRef the same run is 0.5% from ComfyUI at block 0 and 6% at block 41, so the first block is the read's own
error, and it is as small as PRE1's. The v4 file's last blocks are further from ComfyUI's than PRE1's; the picture was
clean. Style, Mix, separate characters and Character at strength 0 were run for real output (2 steps, 512x512) and not
compared with ComfyUI. Not tested: the 2.9 GB float32 file, Base in bf16, 20-step images, and SwarmUI itself with v4.

Limits:

Streamed, as the node does while ComfyUI streams the model: when the model's blocks are streamed, or the adapters and
the keys don't fit in what's free, the matrices and every block's keys and values stay in page-locked host memory and
each block's share is copied up before the block runs, for the encoding and for every step. On VRAM that leaves one
block's share of each (a few MB); the log says `streamed from the host`. With the int8 Base file on a 6 GB card, v4 FP8
in Character & Style with two pictures (one of them 0.5 MP, 6,098 keys) then ran in the default offload mode: keys 0.76%
and 0.74% from ComfyUI's at block 0, first block 0.72%, the same lighthouse by the lake. PRE1 streamed is as far from
ComfyUI's node as resident (6.8% at block 30 either way). It is slower per step, as every block copies its share.
- A v4 file whose character base isn't embedded is refused, where the node looks for the base file by its hash.
- An adapter with a reference RoPE step (`ref_rope_step`) other than 0 is refused.

Refused: more than four pictures, a VAE other than MOSS Image's, the pixel-space VAE, more than one SnapRef Moss node on
a model, and SnapRef Moss on any other model. The node with a picture picker (`SnapRefMoss`) isn't ported; the extension
sends the Advanced one.

## Qwen Image 2.1

Runs int8 ConvRot Qwen Image 2.1 checkpoints with the Qwen3-VL 8B text encoder and its RGBA VAE (64 channels at 1/16, so
the image can have alpha). Every sampler and scheduler works. The model is a CFG 1 model: at CFG 1.5 the picture turns
oversharp, and at 3 it breaks into stripes, exactly as in ComfyUI. Init images and inpainting work, 47.6 and 51.7 dB from ComfyUI through SwarmUI.

```bash
target/release/diffusion.exe --qwen21 -p "no people, a stone lighthouse on a rocky coast at sunset, calm sea" --steps 8 -o lighthouse.png
target/release/diffusion.exe --qwen21 --image lighthouse.png -p "turn it into a night scene with a starry sky" --steps 8 -o night.png
```

**Edits.** Each `--image` is shown to the text encoder (through the 8B vision tower, which is 334 ms for a 768x768
image) and VAE-encoded as a reference latent. The sequence is the text with each image spliced in at its slot, then the
image being made. The text and the references are modulated as if at t = 0 and attend only to what comes before them, so
their keys and values are the same at every step: they are computed once and kept (a cache of 2.2 GB per 1024x1024
reference, per prompt). A step then runs only the new image's rows. With no room, up to 3 GiB per prompt, the prefix
runs again in every step instead, which gives the same picture byte for byte (`QWEN21_NO_CACHE=1` forces it).

Measured here (RTX 5070, 12 GB), 8 steps, after warm-up:

| | ComfyUI | This engine |
|---|---|---|
| 1024x1024 text to image, sampling | 0.46 s/step (3.68 s) | 0.36 s/step (2.90 s) |
| 768x768 edit, one reference, sampling | not timed | 0.22 s/step cached, 0.48 s/step without the cache |
| 1024x1024 edit, one 1024x1024 reference | not timed | 0.44 s/step, part of the blocks streaming to make room for the cache |
| VAE decode, 1024x1024 | not timed | 0.31 s |
| Text encoder, a short prompt | not timed | 0.3 s |

Writing the q, k and v projections in place for attention, and normalizing the queries inside the int8 quantizer, later
took a 1024x1024 evaluation from 344 to 333 ms, with bit-identical images; the table wasn't timed again.

The VAE decode, timed on its own with a synthetic latent, took 387 ms before its convs took tiles that fit
its 144, 288 and 576 channels and its residual adds moved into the convs, 311 to 325 ms after, with the same bytes. Not
tested through SwarmUI.

On an RTX 2060 (6 GB, Linux) with `qwen_image_2.1_turbo_int8_convrot`, 8 steps through `comfy-server`, nearly every block
streamed from RAM: 1.44 s a step at 1024x1024 and 15.5 s for a warm picture; 0.91 s a step for a 768x768 edit of one
1024x1024 picture, 10.8 s warm; 7.7 s a step at 2048x2048, 88 s warm, 24 s of it the VAE decode, which runs out of VRAM
whole and falls back to tiles of 1024. The same seed gives the same picture again. Not compared with ComfyUI there.

In one step at 1024x1024 the int8 GEMMs take 241 ms (gate and up 110, down 57, qkv 54, o 20) and attention 68 ms.

**Against ComfyUI** (same seed and noise, its own code on the same files):

| | Difference |
|---|---|
| Text encoder output, with and without an image | 1.7e-3 and 6.8e-3 relative |
| First model evaluation, each block's image rows | 6e-3 to 2e-2 relative; the prefix rows 2e-3 to 9e-3 |
| VAE decode of a random latent | 3.3e-3 relative |
| VAE round trip of a picture | 39.01 dB from the original, ComfyUI's 38.98 dB; ours against theirs 54.5 dB |
| 512x512 text to image, 4 steps | latent 3.8e-2 relative, picture 36.6 dB |
| 768x768 edit, 4 steps | latent 1.2e-2 relative, picture 46.1 dB |

**LoRAs.** They are baked into the int8 weights as ComfyUI does (dequantize, patch in bf16, requantize with stochastic
rounding seeded by the module name), for the DiT and for the 8B text encoder. Tested with `qwen-image-2.1-fix-1.0`, a
rank 32 DoRA on 22 blocks' attention and MLP weights (132 weights): block 5's four modules match ComfyUI's baked weights
to 0.05% of values differing (the requantized int8 codes differ in 0.003% by one step), and the picture at 768x768 and 8
steps is 45.1 dB from ComfyUI's. The first generation with it takes 23 s to bake, then it costs nothing, and switching the
LoRA off restores the weights in 1.3 s with a picture identical to one made before it was loaded (checked through
`comfy-server`). That bake was 63 s before the DoRA arithmetic ran on every core. The maintainer reports that it and the other LoRA formats work through SwarmUI; I only ran the DoRA above, through
`comfy-server` and the CLI. A LoRA with text encoder keys wasn't tried.

**Transparent references.** SwarmUI's image loader (`SwarmLoadImageB64`) drops the alpha channel, here and in ComfyUI, so a
reference with a transparent background reaches the model as an opaque picture of whatever colour is stored under the
transparent pixels. Qwen Image 2.1's own transparent areas are stored as magenta, so an alpha picture it made and then
edited through SwarmUI comes back with a pink opaque background. From the CLI (`--image`) the alpha is kept: the VAE encoder
matches ComfyUI's with alpha in the picture (round trip 44.6 dB in alpha and 48.7 dB in colour where opaque), and the
edit keeps its transparency.

Not tested: SwarmUI itself (the two graphs SwarmUI makes for alpha text to image and a two-picture edit ran through
`comfy-server` over HTTP, 8 s and 11 s from a cold start), more than two reference images, and the fp8 and bf16 files,
which are refused.

## Ming-Image

Runs Comfy-Org's int8 ConvRot files of [Ming-Image 0.2 Design](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design),
a text to image model for posters and other designs: a Z-Image style DiT, the Ling-mini 2.0 text encoder and an RGBA VAE,
so a prompt that asks for a transparent background gets one. The model card samples 12 steps at CFG 1 and 2048x2048.

```bash
target/release/diffusion.exe --ming -p "a travel poster of a stone lighthouse, no people, the title reads NORTH COAST" -o poster.png
```

**Text encoder.** Ling is a 20-layer language model whose layers, but the first, choose 8 of 256 experts for every token.
256 learned query tokens after the prompt go through it and a 28-layer connector to become the first part of the
conditioning; the prompt's own hidden states, from three depths, are the second. The 17 GB of int8 weights stream from
RAM: a new prompt takes 0.74 s once they are warm, and 3.2 to 4.2 s for the first prompt of a process with the file in
the page cache. A first read from disk took 31 s.

**Attention.** The checkpoint marks which main blocks take int8 attention, all but 16 to 18, and ComfyUI follows it. So
does this engine, the one exception to int8 attention everywhere: those three blocks use flash. `--override-attention`
(CLI and `comfy-server`) uses int8 on every block instead, and `--attention flash` flash on every block. On a poster
prompt at 1024x1024, int8 on every block drew ghosted text and bands where ComfyUI drew a poster with transparent margins:

| Against ComfyUI, 12 steps | First model evaluation | RGB | Alpha | ms/evaluation |
|---|---|---|---|---|
| As the checkpoint marks | 4.0e-2 relative | 34.6 dB | 33.9 dB | 327 to 338 |
| `--override-attention` | 2.6e-1 relative | 11.2 dB | 3.7 dB | 319 to 337 |

Measured here (RTX 5070, 12 GB), all blocks in VRAM:

| | ComfyUI | This engine |
|---|---|---|
| 1024x1024, 12 steps, sampling | 4.86 s (0.41 s/step, second run on) | 3.92 to 3.98 s (0.33 s/step) |
| 2048x2048, 12 steps, sampling | 27.0 s (one run, its load included) | 20.4 s in `comfy-server`, 22.2 s on the CLI |
| VAE decode, 1024x1024 and 2048x2048 | 0.41 s and 1.66 s | 0.13 to 0.22 s and 0.53 s |

**Against ComfyUI** (same seed and noise, its own code on the same files):

| | Difference |
|---|---|
| Tokens | equal, through SwarmTextEncodeAdvanced |
| Text encoder: every layer, and both parts of its output | below 5e-6 relative |
| VAE encode of random pixels; decode of the same latent | 9.7e-3 and 3.2e-3 relative |
| DiT: patch embedder, context refiner, last block, output of the first evaluation | 0, 4.6e-3, 2.3e-2, 2.3e-2 relative |
| A lighthouse photograph at 1024x1024, 12 steps | 29.2 dB |
| The same at 2048x2048 | 27.5 dB |

**Versions.** Ming-Image 0.1 and 0.2 have different text encoders in files of the same layout, and only the file names tell
the models apart. A 0.2 diffusion model named so, given the 0.1 encoder, takes the 0.2 one beside it, or is refused when it
isn't there; SwarmUI asks for the 0.1 encoder whatever the model. The 0.1 models weren't tested.

Through `comfy-server` over HTTP: text to image at 1024x1024 and 2048x2048, two images at CFG 2 with a negative prompt, an
image encoded and sampled on from step 8, and a transparent background. It works in SwarmUI itself, per the maintainer.
Not tested here: samplers other than `euler`, inpainting, refiners, previews, variation seeds, multipliers and per-step
prompts.

Refused: Prompt Images and reference latents (the vision tower isn't ported), LoRAs, prompt weights, `<break>`, and
checkpoints and encoders that aren't int8 ConvRot.

## Ideogram 4.6

Runs on the CLI and through `comfy-server`, compared with ComfyUI below. SwarmUI has Ideogram 4.6 itself since December
2026, and this backend follows its graph; that graph hasn't been run in SwarmUI against this backend yet.

Runs [Ideogram 4.6 dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev), as ComfyUI's PR 18322 does: a 34-block
single-stream DiT on the Flux 2 VAE's latent, conditioned on 13 layers of Qwen3-VL 8B, with no CFG. The model card
samples 12 steps without guidance, which are this family's defaults (CFG 1, `euler`).

```bash
target/release/diffusion.exe --ideogram -p "no humans, scenery, a stone lighthouse on a rocky coast at sunset, calm sea" -o ideogram.png
```

On an RTX 2060 (6 GB, Linux), through `comfy-server` with the int8 ConvRot files at 12 steps, nearly every block streamed
from RAM: 2.8 s a step at 1024x1024 and 34.5 s for a warm picture; 2.1 s a step for a 768x768 edit of one 1024x1024
picture, given as a reference only, 27 s warm. At 2048x2048 a step took 24.6 s, over two steps to test memory, and the
VAE decode ran out of VRAM whole and took 16.5 s in tiles of 1024. The same seed gives the same picture again. The model
and text encoder take 16 GB of page-locked RAM; from a hard drive the first picture took 3 to 5 minutes more. The pictures
weren't compared with ComfyUI's there. The VAE in tiles shifts a picture's brightness smoothly: on one of these, tiles of
512 were 41.6 dB from whole, 41.7 dB in ComfyUI, and the tiled ones 50.3 dB from each other.

On the same 2060, two CLI runs of the int8 checkpoint at 1024x1024, 12 steps, CFG 1, seed 42 and
26 text tokens gave byte-identical PNGs. Sampling went from 34.51 to 24.07 s after increasing the
Turing flash attention query tile, splitting wide int8 products by column and sharing the QKV and
gate/up buffers and the quantization and attention scratch. The shared buffers saved 157 MiB by
their dimensions. The second run held 10 blocks in VRAM instead of 9 and streamed 78.59 GB over
PCIe against 81.24 GB. Loading, text encoding and VAE decoding are outside those sampling times.
The new path hasn't been timed through the server or tested with edits.

**Edits.** Pictures reach the model two ways, both as in ComfyUI, and SwarmUI's Prompt Images use both:

* **As reference latents**, `--image` on the CLI or `ReferenceLatent` in a graph: each picture is VAE-encoded and goes into
  the sequence between the prompt and the image, as 4.6's own projection reads it, the first being the one edited. A
  latent of odd size wraps round to whole tokens, as ComfyUI pads it.
* **Through the text encoder**, `--prompt-image` on the CLI or SwarmTextEncodeAdvanced's `images`: each picture goes
  through the Qwen3-VL vision tower and sits before the prompt, one vision block each, as ComfyUI's Qwen3-VL tokenizer puts
  pictures when no template is given. Its tokens are part of the 13 taps the model reads. A prompt that brings its own
  `<|im_start|>` turns has to bring an `<|image_pad|>` for each picture, or it is refused. **This hurts edits**, and
  Ideogram's own pipeline never does it: it runs the text encoder text-only. It is here because ComfyUI does it when a
  graph asks.

With the same picture as a reference at 768x768 and seed 7, adding a picture in the text encoder too stopped two of three
edits: "make it a snowy winter scene" came back unchanged (34.7 dB from the source, against 14.8 dB with the reference
alone), and "change the sign text to SEA VIEW" kept the old sign. "Add a small red sailboat on the sea" worked either way.

SwarmUI's graph gives each Prompt Image to the positive prompt as a `ReferenceLatent`, and to both text encodes as a
picture. On comfy-rust, the backend extension takes the pictures back off the text encodes, so edits come from the
references alone, as in Ideogram's pipeline; choosing Small or Large in SwarmUI's Text Encoded Image parameter keeps
them. With Smart Image Prompt Resizing on (its default), SwarmUI keeps references at their own size; with it off, it
scales them to the output's area. The output is the resolution you set. ComfyUI checks no limits on references, and
neither does this engine; Ideogram's own pipeline refuses sides under 256 pixels and shapes past 6:1.

Compared with ComfyUI (SwarmUI's copy, `tools/ideogram_ref.py` and `ideogram_cmp.py`), editing a 768x768 picture given both
ways, to check the text encoder's path, 12 steps, CFG 1, int8 ConvRot DiT and text encoder:

| Stage | Against ComfyUI |
|---|---|
| Tokens | the same 20 ids, 595 rows with the picture's 576 |
| Text rows of the 13 taps (text only, no picture) | identical in f32 |
| The picture's rows in the taps, first to last | 1.9% to 18.6% relative error (1024x1024 picture); 4.2% at the last tap with a 384x384 one |
| The vision tower's merged tokens | 2.1% at 1024x1024, 0.74% at 384x384; its first block 0.03% |
| Model input, first evaluation's output | 1.7%, 2.3% |
| Picture | 50.7 dB with int8 attention, 49.0 dB with flash (the two differ from each other by 49.4 dB) |

The vision tower's gap grows with the picture's size and isn't from attention precision: bf16 flash attention in the
tower (`--lossy`) is as far from ComfyUI. The same edit through `comfy-server`, on a graph shaped as SwarmUI builds it, is
50.5 dB from ComfyUI's picture. With the pictures taken off the text encodes, as the extension leaves SwarmUI's graph, the
server's edit is byte-identical to the CLI's with `--image` alone. At CFG 2, with the empty negative prompt carrying the picture but no reference as in
SwarmUI's graph, ComfyUI and this engine both wash the lower half of the picture out in the same way: the model does it.

**Magic Prompt.** The PR's `Ideogram46MagicPrompt` node, in `comfy-server`: Qwen3-VL 8B with the magic prompt LoRA
(`qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors`, from Ideogram's Hugging Face repository) writes the JSON
caption from a short prompt, in two turns (a brief, then the caption), or with reference images one turn that writes an
edit's instruction caption. It uses the system prompts the LoRA was trained with and the PR's key order and clean-up. The
engine's text generation takes the clip's LoRAs and the pictures for it, and refuses a LoRA with any module it can't put
in the encoder or its vision tower, which would otherwise be passed over. The magic prompt LoRA patches both: all 368 of its
modules map to weights the engine stores, 252 in the language model and 116 in the vision tower. References over 1024 pixels are shrunk with PIL's bicubic, as in
training, but re-encoded as JPEG with this server's codec, so they're close to ComfyUI's, not the same; replies differ
anyway, as the sampler draws its own random numbers. In SwarmUI, the **Ideogram Magic Prompt** parameter (comfy-rust
extension; SwarmUI has no magic prompt of its own) loads the LoRA onto the text encoder and encodes its caption in place of
the prompt, and saves the caption in the image's metadata as `ideogram_magic_prompt`, shown with its parameters; boxes
with it are refused, since its caption has none. Run through `comfy-server` for text to image (a 292-token brief prompt,
then a 615-token caption prompt), and for an edit with one 768x768 picture (a 292-token caption);
not yet in SwarmUI. Warm, with the LoRA already baked, the node took
11.5 s: the brief 396 tokens at 13.4 ms each, the caption 507 at 9.1 ms, which the drafting described under
[Text generation](#text-generation) speeds up. Before the drafting and the kernels' prefetch, the same workflow wrote
15.1 and 15.5 ms a token.

**Snapback.** The PR's `Ideogram46Snapback` node, in `comfy-server`, on the CPU: kornia's blur and Lab conversion, an
exact distance transform in place of scipy's, and torch's bicubic resize. SwarmUI adds it to every edit itself, after the
base model's VAE decode, against the first Prompt Image, unless Model Specific Enhancements is off. It ran through
`comfy-server` on that graph; not compared with ComfyUI's node.

**Transparency.** None: the Flux 2 VAE decodes RGB, and the model has no alpha output.

**Schedule.** 4.6 has its own: ComfyUI's Ideogram 4 Scheduler at 4.6's values (mu 1.25, std 2.25, alpha 0.25), the CLI's
default for it as `ideogram46`. SwarmUI picks `ideogram4`, which its sampler gives 4.6's values on a 4.6 model, and so does
this engine, which runs no other Ideogram. `ideogram46` is still in SwarmKSampler's list here. SwarmUI's Sigma Shift
(`ModelSamplingAuraFlow`, 5 by default) leaves this schedule alone, as in ComfyUI, and only moves the others.

**Latents.** Outside the sampler they're Flux 2's, as ComfyUI's `LATENT` holds them, and 4.6's own per-channel scale and
shift apply only while sampling. So VAE nodes, latent operations and reference latents are MOSS Image's.

**Attention.** As on Ming-Image, the checkpoint marks which blocks take int8 attention, and the others use flash;
`--override-attention` puts int8 on every block.

**Text encoder.** The full Qwen3-VL 8B (Qwen Image 2.1's file layout), as ComfyUI's `ideogram4` CLIP type loads it. Its
13 taps are raw layer outputs, as the PR now reads them. Either of two files: the int8 ConvRot one, or Comfy-Org's fp8
`qwen3vl_8b.safetensors`, SwarmUI's default; see [The fp8 Qwen3-VL 8B](#the-fp8-qwen3-vl-8b).

#### The fp8 Qwen3-VL 8B

Comfy-Org's `qwen3vl_8b.safetensors` holds the language model's projections in float8_e4m3fn with one scale each, and
the embedding and output head in bf16. As it loads, the encoder quantizes them to int8 ConvRot in RAM, as the int8 file
holds them (rotated in groups of 256, a scale per row), from the fp8 values times their scale, as comfy_kitchen
dequantizes them. The vision tower is bf16 in both files and is read as it is. So encoding, LoRAs and text generation
run as they do on the int8 file; the file itself is only read. On this machine the conversion took 10 s, and the
converted weights take about 9 GB of RAM while it is loaded.

ComfyUI runs the fp8 file in fp8. On a 28-token prompt, 13 taps against ComfyUI on the same file:

| | Taps 1 to 12 | Last tap |
|---|---|---|
| This engine, fp8 file | 0.7% relative error | 3.8% |
| ComfyUI, int8 file (for scale) | 1.9% | 7.9% |

The model's first evaluation at 768x768 was 1.74% from ComfyUI's on the fp8 file, and 1.83% with this engine on the
int8 file. The pictures after 12 steps were 24.6 dB and 30.8 dB from ComfyUI's, the same scene composed differently: one
seed's composition moves with small differences in the conditioning. Text generation from the fp8 file, with and without
Ideogram's magic prompt LoRA (all 252 of its language-model modules baked), wrote sensible text on the CLI. Through
`comfy-server`, on a graph shaped as SwarmUI builds it, two 768x768 edits with the fp8 file took (a snowy restyle, and a
sign's new text through Magic Prompt, whose caption ran at 15.2 ms a token); not yet in SwarmUI. Qwen Image 2.1 reads
the same encoder and should take the fp8 file too; not tried.

Refused: Ideogram 4.0 (no reference projection), LoRAs on the diffusion model, prompt weights (ComfyUI's tokenizer drops
them), `<break>`, a prompt template with pictures (SwarmUI sends none), and files that are neither int8 ConvRot nor bf16.

## SenseNova U1.6

Runs `sensenova_u1.6_8b_mot_int8_convrot.safetensors` from [Comfy-Org/SenseNova-U1](https://huggingface.co/Comfy-Org/SenseNova-U1),
ComfyUI's `sensenova_u15` class, with or without its 8-step LoRA. It is a mixture of two transformers in one file, and it
samples pixels, so there is no VAE: ComfyUI's `pixel_space` VAE only maps -1..1 to 0..1. It runs through `comfy-server`
only; there is no CLI. The maintainer reports it works in SwarmUI; the numbers below are from `comfy-server` over HTTP.

* **The text tower** reads the prompt once and keeps each layer's keys and values. Its int8 ConvRot weights are
  dequantized to f32, where ComfyUI runs bf16.
* **The generation tower** is W8A8 int8 with int8 attention by default. It attends to the text tower's keys and values,
  and predicts the clean picture; the velocity is `(x - prediction) / max(1 - t, 0.02)`, as ComfyUI computes it.
* **Noise** is scaled by the size, as ComfyUI's `noise_scaling` does. `SenseNovaSamplingOptions` sets the shift, 3 by
  default.

**Edits.** `HiDreamO1ReferenceImages` attaches pictures to both prompts. Each picture keeps its size, padded to a
multiple of 32 by wrapping round, and goes through the text tower's own patch embedding. Its tokens sit in the prompt
as SenseNova Conditioning's `image` task places them, labelled `Image-N` when there is more than one. The negative
prompt becomes the pictures alone. The engine does this whenever pictures are attached, so SwarmUI's graph, which has no
SenseNova Conditioning, gives the same picture as ComfyUI's graph with it. That node's other tasks generate text first
and are refused. The edit outputs look posterized in ComfyUI too.

Measured here (RTX 5070, 12 GB), `euler`, `normal`, after warm-up:

| | ComfyUI | This engine | Apart |
|---|---|---|---|
| 1024x1024, 8 steps, CFG 1 | about 1.04 s/step (legacy memory path) | 1.12 s (0.14 s/step) | 45.97 dB |
| 1024x1024, 8 steps, the 8-step LoRA | not timed | not timed | 39.68 dB |
| 1280x768, 20 steps, CFG 4, shift 2.5 | not timed | 4.3 s (215 ms/evaluation) | 26.45 dB |
| 2048x2048, 8 steps, the 8-step LoRA | not timed | 3.49 s | not compared |
| Edit, one picture, the 8-step LoRA | not timed | not timed | 30.84 dB |
| Edit, base model, 20 steps, CFG 4 | 9.2 s (DynamicVRAM) | 4.4 s | 20.2 dB |

Sampling times leave out the text tower: 1.7 s for an edit's 1293 tokens. The first evaluation's velocity is within
0.18% of ComfyUI's on a text prompt. At CFG 4 this engine's int8 and flash attention are as far apart as it is from ComfyUI
(26.06 and 20.5 dB), so the gap there is guidance magnifying rounding. On an edit the picture's keys and values drift
smoothly from ComfyUI's, to 14 to 27% at the last layer, from ComfyUI's bf16 against this engine's f32. The LoRA's 294
tensors bake in 1.29 s. A cold load after another program pushed the file out of the page cache took about 65 s.

On an RTX 2060 (6 GB, Linux), through `comfy-server` at 1024x1024 with the 8-step LoRA: 0.43 s a step, 3.7 s for a warm
picture, and 0.46 s a step for an edit of one picture, 9 s with its 5.1 s of text tower. About half of the generation
tower stays in VRAM. Both towers sit in page-locked RAM, 16.2 GB. The same seed gives the same picture again.

Refused: prompt weights and `<break>`, text tower LoRAs, Prompt Images through SwarmUI's text node (Prompt Images reach
the model through `HiDreamO1ReferenceImages`), VAE Encode (so init images), pictures under 16 pixels a side, and
SenseNova Conditioning's text-generating tasks. Not tested: samplers other than `euler`, live previews, and edits in
SwarmUI itself.

## SD 1.x and SDXL

Runs SD 1.x and SDXL base checkpoints, each one file with the CLIP text encoders and VAE it carries. Tested on SD 1.5
(`v1-5-pruned-emaonly-fp16`) and SDXL base 1.0 (`sd_xl_base_1.0`), both fp16. On an RTX 2060 (Turing), SD 1.5 at
512x512 takes 0.11 s a step, and SDXL at 1024x1024 with CFG 7 0.55 s, 12 s for a 20-step picture through `comfy-server`
once the checkpoint is loaded; the same seed gives the same picture again. The text encoders and then the UNet move to
RAM there when the next step needs their VRAM. At 2048x2048 an evaluation took 2.9 s, over two steps to test memory,
and the VAE decode ran out of VRAM whole and took 15.9 s in tiles of 512. As ComfyUI runs them, the UNet computes in
fp16 with float32 accumulation, CLIP in float32 from fp16-rounded weights and the VAE in bf16. By default the UNet's
transformer linears are quantized to int8 per row as the file loads, and attention runs int8; `--no-quant` keeps the
linears in fp16, and `--attention flash` runs exact fp16 attention (a GEMM and a softmax, not FlashAttention).
Convolutions, norms and everything else stay fp16. A checkpoint with ComfyUI's `v_pred` key samples as v-prediction, and
`ModelSamplingDiscrete` can set either prediction type; no v-prediction checkpoint was tried.

```bash
target/release/diffusion.exe --sd --width 512 --height 512 --scheduler normal -p "no humans, scenery, a lighthouse on a rocky coast at sunset" --negative "blurry, low quality" -o lighthouse.png
target/release/diffusion.exe --sdxl --clip-layer -2 --scheduler normal -p "no humans, scenery, a lighthouse on a rocky coast at sunset" -o lighthouse_xl.png
```

Measured here (RTX 5070, 12 GB), 20 steps of `euler` with `normal` at CFG 7, sampling after warm-up. ComfyUI ran the
same files with its PyTorch attention:

| | ComfyUI | int8 (default) | `--no-quant` | `--no-quant --attention flash` |
|---|---|---|---|---|
| SD 1.5, 512x512 | 1.01 s | 0.90 s | 0.91 s | 1.61 s |
| SDXL, 1024x1024 | 5.72 s | 3.79 s | 5.29 s | 9.25 s |

Int8 linears with exact attention (`--attention flash` alone) took 1.61 s and 8.16 s. Two SD 1.5 images sampled
together took 1.51 s. The VAE decodes 1024x1024 in about 190 ms, against 242 ms before its GroupNorm statistics spread over the whole GPU,
with the same bytes (timed on its own with a synthetic latent, not tested through SwarmUI); 512x512 took about 170 ms
before and wasn't timed again. Before GroupNorm stopped
dividing in double precision and the small levels' convolutions took smaller tiles, SD 1.5 took 1.37 s.

Fewer launches per evaluation since then (residual adds in the GEMM and conv epilogues, GroupNorm and LayerNorm fused
with the int8 quantizer, the prompt's keys and values padded once per prompt) gave bit-identical images and, on SD 1.5
in alternated runs of the two builds: 0.875 to 0.76 s at 512x512, 1.16 to 1.02 s at 512x768, 1.40 to 1.23 s for two
images together, 0.88 to 0.82 s with `--no-quant` and 1.93 to 1.45 s with `--attention flash`. SDXL wasn't timed again:
no SDXL checkpoint was at hand.

**Against ComfyUI** (same seed and noise, its own code on the same files, `tools/sd_ref.py`):

| | fp16 | int8 |
|---|---|---|
| CLIP output: plain, a weighted prompt of two chunks, CLIP skip 2 | 4.5e-7 to 1.5e-6 relative; SDXL's pooled output 7e-7 to 1.1e-6 | the same: the text encoders don't change |
| First evaluation's prediction, at the highest sigma | 2.2 to 3.3% relative | 2.5 to 9.1% relative, the most on SD 1.5 |
| Picture after 20 steps | 27.2 to 43.9 dB | 26.1 to 33.4 dB |
| VAE round trip of a picture | SDXL 31.70 dB from the picture, ComfyUI's 31.70, ours against theirs 35.4 dB; SD 1.5 31.03 against 31.24, 48.4 dB apart | - |

The pictures compared were SD 1.5 at 512x512 and 512x768 and SDXL at 1024x1024 and 832x1216, of scenery; they show the
same scene with small differences in detail. Batched images came out 32.4 and 41.5 dB from the same images sampled one at
a time with int8, which is within the int8 and fp16 spread above.

**Through the server.** `CheckpointLoaderSimple` hands out the checkpoint's CLIP and VAE with the model. SwarmUI's
`CLIPTextEncodeSDXL`, its size conditioning (SwarmUI sends 1.5 times the size for the positive prompt and 0.8 times for
the negative) and `SwarmTextEncodeAdvanced`'s width and height go to SDXL's `adm` input; a prompt without them takes the
latent's size, as ComfyUI does. `CLIPSetLastLayer` (CLIP Stop At Layer) is honoured. Latents pass between nodes raw, as in
ComfyUI, and are scaled only while sampling, so a separately loaded SD VAE decodes either family. An SDXL graph with
`CLIPTextEncodeSDXL` and CLIP skip at 832x1216, and an SD 1.5 img2img graph with `SwarmTextEncodeAdvanced`, `<break>` and a
weighted plain negative, ran through `comfy-server` over HTTP with the real engine. SD 1.x and SDXL work in SwarmUI itself.

Refused: LoRAs, embeddings, SD 2.x, the SDXL refiner, inpainting and instruct UNets, int8 and fp8 checkpoint files, CLIP
files loaded apart from a checkpoint, a CLIP from another checkpoint than the model's, different `text_g` and `text_l`
prompts, and RescaleCFG (only its flow branch is ported). Sides can be any multiple of 8, as in ComfyUI: the UNet rounds
odd sides up as it downsamples and crops each upsample to its skip connection. SD 1.5 at 520x584 and SDXL at 1000x1080
came out 45.7 and 41.8 dB from ComfyUI in fp16 (first evaluation 2.4 and 2.0% relative), 32.4 and 34.1 dB with int8, and
two SD 1.5 images batched at 520x584 matched the single image at 39.2 dB. Not tested: samplers other than `euler` on the real models, live
previews, Variation Seed, inpainting, refiners, bf16 and fp32 checkpoints, and SD VAE files loaded on their own.

## MiniMax H3

H3 runs text to video with audio, from SwarmUI or with `--h3` on the CLI: the `w6a8` checkpoint, the nvfp4 text encoder, and the turbo LoRA in its ComfyUI form.
The CLI writes an mp4 through `ffmpeg`, which must be on `PATH`.

```bash
target/release/diffusion.exe --h3 --width 512 --height 512 --frames 5 --steps 4 --lora "$MODELS_ROOT/Lora/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_comfyui.safetensors" -p "a stone lighthouse on a sea cliff at dawn, no people" -o clip.mp4
```

`--frames` snaps up to the model's 17k + 5 grid, so 12 becomes 22. The defaults are ComfyUI's template: `res_multistep`, `simple`, CFG 1, 4 steps with the LoRA.

Warm files, 512x512, 4 steps, turbo LoRA, on this machine:

| Stage | ComfyUI, 5 frames | Here, 5 frames | Here, 22 frames |
|---|---|---|---|
| Text encoding | 13.1 s | 2.2 s | 2.3 s |
| Per step, warm | 1.59 s | 0.24 s | 0.53 s |

Through real SwarmUI with everything warm, a repeat generation took 2.6 s at 5 frames and 3.8 s at 22, because the bake, the encoded prompt and both decoders are kept.
That covers sampling, video decode and audio decode. ComfyUI took 28.3 s for video decode and 3.6 s for audio decode alone.
The first video decode reads 2.4 GB from the file, about 23 s on this drive.

Baking the LoRA adds about 11 s when it changes, and text encoding from a cold disk takes about 140 s on both engines, as the drive reads at about 100 MB/s.
ComfyUI's text encoding took 151 s cold.

A prompt of up to 128 tokens multiplies the encoder's nvfp4 weights as it decodes them, rather than writing each weight
out as float32 for cuBLAS; longer prompts, where cuBLAS is faster, still do that. With the models warm, a new short
prompt then encoded in 0.55 to 0.58 s, against 0.87 to 1.0 s before, which is about what copying the encoder's 13 GB to
the card takes. Its output moved by 3e-7 relative. The token refiner's int8 activations round that differently, so the
context moved by 1.3% and the clips by as much as two runs of the two engines differ; see [pi-H3](#pi-h3).

Longer clips, per step once warm, 4 turbo LoRA steps, against ComfyUI run with SwarmUI's flags (`--fast --use-ck-attention`,
comfy-kitchen's int8 attention):

| Clip | Tokens | ComfyUI | Here, int8 (default) | Here, `--attention flash` |
|---|---|---|---|---|
| 512x512, 90 frames | about 7k | 3.46 s | 1.99 s | 2.75 s |
| 768x512, 124 frames | about 12k | 6.2 s | 5.0 s | 8.37 s |

H3 used to default to flash attention. Attention grows with the square of the length, so past about 100 frames flash
fell behind ComfyUI: at 768x512 and 124 frames it took 5.4 s of the 8.4 s step, where int8 takes 1.9 s. Offloading didn't
matter: 25 of the 50 blocks were streamed, and the waits for their copies came to 0 to 11 ms per step. The GEMMs, 2.5 s
of the step, run at about 230 TOPS, near this card's int8 peak. These int8 runs sampled, but their clips weren't
watched, and int8 and flash weren't compared on H3. Nothing above 768x512 or 124 frames was tried.

Compared with ComfyUI on the same noise, the context is within 8.6e-4, and the first step within 3.4% on video. Frames come to 21 dB with the same composition.
That gap is rounding: both engines are about 1.2% from an exact float32 run of the token refiner (`tools/h3_refiner_check.py`), and differ by 1.5% from each other because their int8 activations round differently.
The audio's first-step figure isn't given, because it was measured on the denoised latent: at sigma 1 that is the noise
less a velocity of nearly the same size, since the audio's predicted latent is small, so it multiplies the network's
error several times (it read 13% here). In the same trace the audio rows' hidden states after the last block were 3.75%
from ComfyUI's, closer than the video's 6.2%. `tools/h3_cmp.py` now also prints the network's own outputs; they haven't
been measured again.
The audio hasn't been listened to or judged by ear. `tools/h3_ref.py` and `tools/h3_cmp.py` repeat the comparison.

The LoRA's diffusers file, `minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors`, matches no key here or in ComfyUI. Use the `_comfyui` file.

SwarmUI's Sigma Shift, CFG, every sampler and LoRAs work. These are refused with an error: Rescale CFG, Renorm CFG, CFG Zero Star and TCFG, `<break>`, and VAE tile sizes other than 256 / 64.

Single image mode (1 frame) samples one latent frame and decodes it as ComfyUI does: a chunk of five copies through the
video decoder, keeping the first real frame. A 768x512 still at 20 steps and CFG 5 took about 1 s per step once warm, through
`comfy-server` over HTTP; not compared with ComfyUI's picture, and not run through SwarmUI itself.

### Reference pictures and keyframes

Pictures and keyframes were tried through SwarmUI, where the maintainer found them working; which modes wasn't recorded.
Reference videos work in SwarmUI per the maintainer; only the CLI runs below were measured. They follow ComfyUI's code.

Compared with ComfyUI (`tools/h3_ref.py --ref-image` or `--ref-video`, then `tools/h3_cmp.py`), the base model with no
LoRA, 640x640, 22 frames, seed 11, the same noise, one reference of 640x640:

| Reference | Text encoder output | Reference latent | First evaluation, video |
|---|---|---|---|
| A picture (a clip's first frame) | 2.3% | 0.12% | 4.3% |
| A 22-frame clip | 1.5% | 0.13% | 4.3% |

Before 2026-11-24 the vision tower's DeepStack features were overwritten on the 32B tower, whose merger is wider than the
4B's and 8B's: the text encoder output was 108% from ComfyUI's with a picture, and the first evaluation 9.7% on video.
Pictures still showed in the clips, through the merged tokens and the reference rows.

* **Pictures** go through the 32B text encoder's vision tower (the 8B's tower with a 5120-wide merger, under `visual.`),

* **Pictures** go through the 32B text encoder's vision tower (the 8B's tower with a 5120-wide merger, under `visual.`),
  shown as `<Picture i>: ` then the vision block, before the prompt, with Qwen3-VL's MRoPE positions and DeepStack. The
  vision tokens, with their start and end tokens, take the video modality's modulation in the DiT. With a VAE, each
  picture is also encoded and packed as reference rows between the text and the targets, as `PackedLayout` does.
  SwarmUI's references (`SwarmMiniMaxH3CollectReferences`) are scaled to the clip's area (`match`) or a 2048 short edge
  (`max`), with lanczos, to multiples of 32. Its Prompt Images on `SwarmTextEncodeAdvanced` only reach the text encoder.
* **Videos** (`SwarmMiniMaxH3CollectReferences`' `ref_videos`, from SwarmUI's prompt videos at 24 fps) are resized
  to a 768 short edge capped at 768x1344 (never up), cut to the clip's length and down to the 17k + 5 grid. The text
  encoder sees `<Video k>: `, then for every two frames at 2 fps a `<T.T seconds>` label and one vision block whose
  temporal patch holds both frames. The video VAE encodes all the frames into reference rows after the pictures', on
  the video's own grid, spanning its frames' time.
* **Audio** (`SwarmMiniMaxH3CollectReferences`' `ref_audios`, from SwarmUI's prompt audios, and `ref_video_audios`, a
  video's soundtrack, which SwarmUI itself doesn't send) is resampled to 32 kHz with ComfyUI's windowed sinc and encoded by
  the audio VAE: a DAC encoder for each stereo channel, then one causal attention layer, in f32. The text encoder sees only
  `<Audio j>: `, a soundtrack's just before its `<Video k>: ` and the others after every video. A soundtrack's rows pack
  before its video's, at the same time and on the video's grid. Other audio follows the videos, each taking its own
  length of time. Both run at time 1 with no noise, as `_cond_audio_rows` does. A video's soundtrack works in SwarmUI per the
  maintainer, through the Long Video tab. Audio on its own hasn't been run, and the model's output with either hasn't been
  compared with ComfyUI's. What has been: the encoder's latent against
  ComfyUI's `MiniMaxH3AudioVAE` on 1.4 s of synthetic stereo sound, 3e-6 apart (relative); the resampler, 5e-6; the tokens,
  identical; and every reference audio row's position, identical to `PackedLayout`'s. 15 s of sound encodes in 1.0 s, and
  1.4 s in 0.3 s, with the weights' file already read.
* **Keyframes** (`SwarmMiniMaxH3AddKeyframes`: Image To Video's first frame, Video End Frame) are encoded by the video
  VAE and packed on the target's grid at their frame's time.
* Both kinds of rows run at time `max(t, 0.999)` and are mixed with 0.1% of noise from the sampler's seed, as ComfyUI's
  `_cond_video_rows` does.
* The VAE encoder ([`h3vae::Encoder`](../src/h3vae.rs)) runs ComfyUI's 3D causal CNN with reflect padding and per-frame
  GroupNorm, in fp16 on 256px tiles blended on the host, as `tiled_encode` does. One frame takes each conv's last
  temporal tap alone. A clip is encoded 17 frames at a time, the last ones padded with copies of the last frame, and
  loses its last three latents, as `encode_temporal` does. 22 frames at 640x640 take about 12.5 s. The video VAE takes the posterior's mean. MiniMax-H3-Image's VAE samples it with seed 42, as
  ComfyUI does.

On the CLI, `--image` adds a reference picture, `--ref-video` a reference video (read by `ffmpeg` at 24 fps), and
`--first-frame` and `--last-frame` add keyframes (stretched to the clip). With the pi-H3 4-step adapter, the prompt
`The same scene as <Video 1>, continuing, no people` and a generated clip of a wooden sailboat in a turquoise bay, the
output keeps the boat, the bay and the shore. `--ref-audio` adds reference audio (anything `ffmpeg` reads), and
`--ref-video-sound` passes each `--ref-video`'s soundtrack with it. Refused with an error: references or keyframes with context windows or sparse attention, pictures on the negative prompt,
and SwarmUI Prompt Images together with references.

`--prune-refs TAU` (a server flag too) drops the tokens of a reference video that barely move: the first latent frame
stays whole, and after it a token (its 24 latent channels over 2x2 positions) is left out while its mean absolute change
from the last copy of it that was kept is under TAU standard deviations of the video's latent. The kept tokens keep their
positions and the noise they would have had, and the rest of the sequence gets shorter, so every block and the attention
run on fewer rows. Each run prints how many tokens it kept. Added 2026-12-04 and only unit-tested: no clip has been made
with it, so there is no measured speed, no quality comparison and no recommended TAU yet. It isn't byte-identical to a
run without it.

`--ref-kv-refresh N` (a server flag too) computes the keyframes' and references' rows every N evaluations of each prompt
side and reuses their keys and values in between. On an evaluation that computes them, each block's keys and values of
those rows, after RoPE, go to page-locked RAM (28.7 KB a row a block, so about 1.4 MB a row over the 50 blocks, for each
prompt side with conditions). On the evaluations between, those rows are left out of every block, and attention reads
their stored keys and values after the computed rows' own. It is an approximation: the conditioning rows also attend to
the noisy video, so their real keys and values drift from step to step. 0 or 1, the default, computes them every time.
It is refused with sparse attention (and on the server with `--sol3`). Each run prints the RAM it takes. Added
2026-12-04 and only unit-tested: a GPU test checks that the reordered keys and the split RoPE attend as the whole layout
does (0.3% of the output's range with flash attention, 2% with int8). No clip has been made with it, so there is no
measured speed, no quality comparison and no recommended N yet.

**Which NVFP4 file to use:** `dit/minimax-h3-fl2va-nvfp4.safetensors` from
[sfumato-ai/MiniMax-H3-NVFP4](https://huggingface.co/sfumato-ai/MiniMax-H3-NVFP4), tela's release. It is the only NVFP4 video
file run here, and other NVFP4 layouts are refused.

That file loads from the CLI and the server. Its block linears use SVDQuant NVFP4 (W4A4). The engine divides the input by
`smooth_scale`, quantizes it to NVFP4 and multiplies it by the packed weight. It then adds the rank-32
bf16 correction, with `1/smooth_scale` folded into `lora_down` when the file loads.

The engine reads the file in place. Its block scales are rearranged into the GEMM's tile order in RAM (about 1.2 GB). The refiner is
bf16. The patch projections and output heads run in float32 even when stored in bf16. The RTX 50-series uses
native FP4. On builds or GPUs without that kernel the engine unpacks tiles of both operands into fp16 on the GPU,
accumulates in float32 and applies the same row scales and low-rank corrections. With a pi-H3 DWD adapter, Turing
runs these linears [in int8](#pi-h3-in-int8-on-the-rtx-2060) instead. LoRAs on the block linears run
beside them as bf16 pairs in VRAM, as tela's `:branch` does; only plain LoRA pairs can, and others are refused. LoRAs
on any other tensor bake as usual. A LakonLab adapter such as pi-H3's DWD adapter works too:
- its small tensors and head replace the file's;
- its LoRA pairs run as branches;
- its int8 ConvRot replacements of four blocks' linears run in place of the NVFP4 ones, W8A8, from page-locked RAM.

On Linux with an RTX 2060 (6 GB) and 24 GB of RAM, SwarmUI generated a 256x192 lighthouse clip with
pi-H3 1.5's two-step DWD adapter at strength 1, `euler`, `piflow_1_5`, CFG 1 and seed 42. The backend used
`--fp16-shortcuts --max-pinned-ram 4096` and dense int8 attention. SwarmUI reported 3.02 s preparation and
37.36 s generation on the first successful request. An identical request with the model loaded took 0.81 s
and 6.50 s. The repeat also used a 14 GiB systemd MemoryHigh setting. Both runs disabled swap for the
backend. Disk swap stayed unused, though system-wide zram use rose by about 1 GiB during the first request.
The MP4 contained five frames at 24 fps and stereo AAC. The lighthouse held steady as waves moved.

Before the up projections were fused, a fresh SwarmUI backend ran these requests with the same prompt,
seed and settings. The 14 GiB soft limit and backend swap restriction applied throughout. Each time covers one SwarmUI API request
including encoding the MP4. The first includes model loading. The rest reuse the model and prompt.
VRAM is the highest reading for the whole GPU, including the desktop, sampled about every 200 ms.

| Resolution | Frames at 24 fps | Elapsed | Sampled VRAM |
|---|---:|---:|---:|
| 320x224 | 5 | 26.58 s | 5220 MiB |
| 320x224 | 22 | 4.11 s | 5237 MiB |
| 448x320 | 22 | 6.49 s | 5120 MiB |
| 448x320 | 39 | 9.28 s | 5191 MiB |
| 576x384 | 39 | 14.16 s | 5103 MiB |
| 576x384 | 56 | 19.15 s | 5240 MiB |
| 768x448 | 56 | 29.62 s | 5271 MiB |
| 768x448 | 73 | 38.80 s | 5263 MiB |

All clips decoded with the requested frame counts and stereo AAC. Backend swap and disk swap stayed
at zero. System-wide zram use rose by about 181 MiB on the first request. Audio quality, longer clips
and parity with ComfyUI on this GPU remain untested.

A separate CLI profile on the 2060 (`PROFILE=1`, 448x320, 39 frames, the same prompt and memory
limits) took 35.4 s from a fresh process. Text encoding took 10.54 s, including 7.07 s waiting on
weights. The first evaluation took 7.10 s, including 2.91 s waiting for blocks. The second took
4.06 s, of which 3.83 s went to projections, 0.14 s to attention and under 1 ms to block waits.
The `fp4` timer includes low-rank corrections, int8 replacements and their serial copies. The DWD
head took 1.15 s and audio decoding 0.83 s. These are separate measurements from the SwarmUI runs.

For one synthetic block at 1,833 rows, the four tiled base products took 64.0 ms in total and
the rank-32 and rank-64 corrections took 14.4 ms (sums of seven-run medians). In a separate
comparison at 7,659 rows, increasing the row tile from 2,048 to 4,096 (2,560 for the MLP down
projection) reduced the four base products from 263.8 to 254.3 ms, medians of nine alternating
pairs. Some bf16 results changed.

On the RTX 2060 with `--fp16-shortcuts`, a later build combined the rank-32 and rank-64 up
projections in the output kernel and used up to 4,096 rows (2,304 for MLP down) within the existing 147 MiB buffer.
With the same CLI settings above, the second evaluation fell from 4.06 to 3.58 s, including 3.37 s
for projections. Waiting for blocks took under 1 ms. The two evaluations together took 10.25 s
against 11.15 s. The fresh process took 40.9 s overall against 35.4 s. Text encoding still took
10.01 s, including 6.62 s waiting for weights. The two runs had different free VRAM and held 15
and 14 blocks respectively. The decoded clips measured 25.81 dB PSNR against each other. The
lighthouse stayed in place but its details and the breaking waves changed.

With the fused kernel, SwarmUI took 34.63 s for the first request at 448x320 and 39 frames
(5226 MiB peak device usage). The next request at 576x384 and 56 frames took 17.62 s
(5110 MiB), down 8% from 19.15 s for the earlier warm request. These are single runs.
Both clips decoded with stereo AAC, with 25.80 and 25.86 dB PSNR against the corresponding
earlier SwarmUI clips. Backend swap and disk swap stayed at zero. System-wide zram use
rose by 90 MiB and 44 MiB respectively.

#### pi-H3 in int8 on the RTX 2060

On sm_75 with `--fp16-shortcuts`, its default, pi-H3's NVFP4 linears now multiply in int8 instead of tiled fp16.
The GPU decodes each weight, applies ConvRot's rotation and rounds every row to int8 just before its product. The
activations take the same rotation in place of FP4. `--no-fp16-shortcuts` keeps the file's FP4 values, in tiled fp16.

CLI runs before and after, with pi-H3 1.5's two-step adapter, `euler`, `piflow_1_5`, CFG 1, seed 42,
`--max-pinned-ram 4096`, `PROFILE=1` and a 14 GiB soft memory limit. The first two rows are two prompts in one
process. Each figure is from a single run.

| Clip | Second evaluation | Its projections | Both evaluations | PSNR between builds |
|---|---:|---:|---:|---:|
| 448x320, 39 frames | 3.57 → 2.10 s | 3.35 → 1.71 s | 11.22 → 9.50 s | 29.1 dB |
| 448x320, 39 frames, next prompt | 3.56 → 1.96 s | 3.34 → 1.71 s | 7.78 → 5.78 s | 27.6 dB |
| 576x384, 56 frames | 7.59 → 4.24 s | 6.92 → 3.51 s | 16.40 → 11.94 s | 27.3 dB |

The first evaluation of a clip still waits for blocks, now for longer since it computes faster: 1.89 s against
0.64 s for the second prompt. In the frames inspected the scenes and their motion matched, with changes in detail.
With `--no-fp16-shortcuts` the first clip's second evaluation took 3.91 s. It was 28.3 dB from the earlier build's
clip, so rounding between the two fp16 paths alone moves the pixels about as far.

In isolation, one block's four products with both corrections took 26 ms at 1,833 rows and 106 ms at 7,659, against
62 and 245 ms in tiled fp16. The base products of blocks 0 and 2 were compared with the same weights times unquantized
activations, some from a real run and some synthetic. Int8 came within 1.2 to 1.7% and FP4 activations within 6 to 10%.
The maintainer confirmed that this build works in SwarmUI. No clip was compared with ComfyUI or with an unquantized
model, and the timings above are from the CLI.

A later build uses wider tiles for the int8 product and adds the low-rank pairs into the int8 weight instead of
correcting the output. Same settings, both builds run again, single runs:

| Clip | Second evaluation | Its projections | Both evaluations | PSNR between builds |
|---|---:|---:|---:|---:|
| 448x320, 39 frames | 1.94 → 1.84 s | 1.70 → 1.56 s | 9.21 → 9.28 s | 33.0 dB |
| 448x320, 39 frames, next prompt | 1.95 → 1.81 s | 1.70 → 1.56 s | 5.71 → 5.43 s | 34.8 dB |
| 576x384, 56 frames | 4.19 → 3.58 s | 3.46 → 2.81 s | 11.67 → 10.72 s | 30.6 dB |

The first evaluation after loading the adapter also finds the weights' scales, about 0.3 s. With the wider tiles
alone, clips were byte-identical. On the real inputs of blocks 0, 12, 24, 35 and 45, about 200 rows each in both
evaluations, a prototype of the merged weight came as close to the unquantized product with its pairs as separate
corrections did: 0.72% against 0.71% for QKV and within 0.01 points for the others (0.98 to 1.35%). The
maintainer confirmed that this build works in SwarmUI. The wider tiles haven't been timed in other models.

At 832x1216 and 124 frames, sampling used to stop with `cudaMallocAsync of 1011 MB: out of memory`: the weights
were already streamed, but the buffers for the clip's own rows didn't fit. Above 16,384 tokens the evaluation now shares
its buffers and runs the MLP in two parts, and the pixel head frees its features early and works in smaller pieces when
VRAM is short. One CLI run with the settings above then finished in 157.9 s, 129.5 s of it for the two evaluations and
5.35 s for the pixel head. `nvidia-smi` peaked at 5,255 MiB, with about 700 MiB in use before the run. The video and
stereo audio were saved and the frames inspected looked clean; the sound wasn't judged.

Neither change moves the output in int8. With the shared buffers forced on, a 448x320 clip of 39 frames was byte-identical, and its
second evaluation took 2.28 s against 1.92 s, since each MLP weight is made twice. Forced on again
in three later runs it took 2.13 to 2.89 s: the products still cost about 0.3 s more, and the rest was waiting for blocks to
stream, which varied from run to run. With `--no-fp16-shortcuts` the shared buffers alone were byte-identical too, but
the two-part MLP changes the row counts cuBLAS sees, and that clip was 30.0 dB from the usual one. The pixel head alone gave the same
bytes at 832x1216 and 124 frames, in 6.1 s either way. SwarmUI hasn't been tried at this size.
`--h3-compact` always shares the buffers and `--no-h3-compact` never does.

W4A8 isn't built for native FP4. On an RTX 5070 (12 GB), one CLI run of NVFP4 with pi-H3 1.5's 2-step DWD adapter,
`euler`, `piflow_1_5`, CFG 1, seed 42 and `PROFILE=1` made a 512x384 clip of 22 frames at 24 fps with stereo
audio. The lighthouse and shoreline stayed consistent across the frames. The first job took 136.4 s including
89.70 s encoding text, 26.42 s sampling (25.97 and 0.46 s per evaluation) and 2.23 s for the DWD head.
With [overlapped replacement copies](TECHNICAL_OVERVIEW.md), both evaluations used the copy stream and the
MP4 matched byte for byte. The second evaluation took 414 ms against 458 ms before, with 39 blocks resident
against 40. The full job took longer (156.4 s, including 111.53 s encoding text). These are single runs in
separate processes.

In isolation, the adapter's twelve copies and int8 GEMMs with synthetic inputs at 1,451 rows took 41.1 and
40.9 ms overlapped against 51.7 ms serial in both runs (medians of 12 alternating pairs each). All output
buffers matched. This excludes the rest of the model and competing transfers of base weights.

With the same settings, the fused pi-H3 kernels and compact block layouts gave these CLI timings.
The control used the Rust code from `90ae76b` with the same CUDA library and reproduced the earlier
overlapped MP4 byte for byte. Each row started a separate process, in run order.

| Run | Text encoding | Sampling | Second evaluation | FP4 in second evaluation | Whole job |
|---|---:|---:|---:|---:|---:|
| Fused, first run | 76.02 s | 26.56 s | 516 ms | 273 ms | 123.0 s |
| Fused, warm file cache | 2.76 s | 4.13 s | 318 ms | 211 ms | 11.5 s |
| Control, warm file cache | 2.97 s | 5.29 s | 442 ms | 332 ms | 12.9 s |

Staged block data fell from 10,636 to 10,040 MiB. The warm runs had 41 blocks resident with fusion
and 39 in the control. The first fused run spent 124 ms in quantization on the second evaluation,
against 13 ms on the repeat. The two fused MP4s matched each other. Against the control the lighthouse
and shoreline remained consistent, but details changed (decoded video PSNR 25.24 dB, SSIM 0.912)
and decoded audio differed. The maintainer confirmed the optimized path works in SwarmUI.
No listening test, same-process repeat or ComfyUI comparison for this combination.

A subsequent CLI run with shared scratch buffers, combined Q/K normalization and RoPE, and vectorized
residuals reproduced the fused MP4 byte for byte. The second evaluation took 317 ms with 41 blocks
resident. The full run took 17.8 s including 2.12 s for the DWD head. This gives no clear overall
speedup. In isolation at 1,451 rows, applying the residual gates to three segments took 16–24 µs
against 55–56 µs before (three runs of alternating timings, median of nine batches per run).
This revision hasn't been tested in SwarmUI.

CUDA Graphs were benchmarked on the RTX 5070 with synthetic data for one resident NVFP4 block.
The 36-node graph included activation quantization, the four projections with low-rank corrections,
dense int8 attention, Q/K normalization and RoPE, and residual gates. Replay matched ordinary
execution byte for byte on two inputs at each size. Timings below cover two passes, including
capture, instantiation and destruction for graphs (medians of 21 alternating pairs after warmup).

| Rows | Ordinary launches | CUDA Graph |
|---:|---:|---:|
| 256 | 1.823 ms | 1.767 ms |
| 1,451 | 9.572–9.644 ms | 9.583–9.643 ms |
| 4,097 | 30.495–30.516 ms | 30.529–30.586 ms |

These measurements exclude weight streaming, modulation setup and decoding. They use fixed buffer
addresses across both passes. The engine keeps ordinary launches for pi-H3.

Not done: the audio encoder.

### Sparse attention

SwarmUI's Use Sparse Attention, ComfyUI's Model Sparse Attention node, runs on H3 and HyperFlow H3 Flash with comfy-kitchen's
own Sol-Attn kernels, copied into `csrc/vendor/sage/`. `sol` is the training-free adaptive threshold. `topk`, ComfyUI's `sla`,
keeps a fixed share of key blocks, with the threshold ported from comfy-kitchen to `csrc/sparse_attn.cu`. The node's window,
`min_tokens`, `extra_tokens`, `dense_blocks` and `sink_conditioning` work as in ComfyUI: the text and audio rows stay exact,
and the audio queries run dense. On HyperFlow, `dense_blocks` counts blocks by their index in the checkpoint. VSA is refused
with an error that suggests the other two methods: it needs FastH3's VSA-trained weights. Other model families refuse the
node.

ComfyUI feeds H3's kernel through a chunked producer that quantizes with the previous step's statistics. This engine already
has q, k and v after RoPE, so it uses comfy-kitchen's direct entry, which takes the statistics from the current step.
`tests/sparse_attn_match_comfy.rs` runs both methods, with and without sinks and extra tokens, on inputs from
`tools/sparse_attn_ref.py`. Its output matches comfy-kitchen's `sol_attn` bit for bit, and the top-k thresholds match within
3e-7. Those inputs come out 12 to 16% from dense attention.

On the CLI, 512x512, 22 frames (1,882 tokens), 4 turbo LoRA steps, sparse was forced with `--sparse-min-tokens 0`. Attention
took 53 to 60 ms per step with `sol` and 66 to 74 ms with `sla`, against 90 ms dense. The first step stayed dense, as the
window sets. `sla` kept dense's composition (14.9 dB). `sol` changed the composition (11.2 dB) and showed some blocky texture.
Sequences that short are below the default 12,288 tokens, where both stay dense. The maintainer reports that it works
through SwarmUI, though it hasn't been tested extensively. Its speedup on longer clips, above that threshold, hasn't been
measured, and its output hasn't been compared with ComfyUI's.

### Sol³

Sol³ ([arXiv 2611.32562](https://arxiv.org/abs/2611.32562)) is a training-free sparse attention that builds on Sol-Attn's
block routing. Each pair of 64-row query and key blocks is exact, represented by the key block's mean key and value, or
mixed. In a mixed block, the tokens scoring above the row's mean plus 1.125 sigma are attended exactly and the rest by
the block's mean. A first-order key-value covariance term corrects the represented blocks. `csrc/sol3_attn.cu` ports
the SM120 path of [sol3_attn](https://github.com/FofGofx/sol3) at 21a509a, the commit MagoNodes pins, to CUDA, with its
FastH3 route settings. Every row before the video is its protected prefix: text, audio, keyframes and reference pictures.
Every query attends their keys exactly, and their own queries attend everything densely with the engine's attention,
int8 by default, through the dense hook sol3_attn gives a host (MagoNodes leaves it at PyTorch's bf16 SDPA). So unlike
Sol-Attn here, Sol³ runs with keyframes and reference pictures, though that combination hasn't been tried.

It runs on H3, HyperFlow H3 Flash and pi-H3, from `--sparse sol3` on the CLI or `--sol3` on the server, which applies it
to every H3 generation because SwarmUI has no option for it. Its settings are MagoNodes' `MagoSol3Attention` inputs:
`dense_steps` (default 1) keeps the first steps of the schedule dense, `dense_first_blocks` (default 1) keeps the leading
blocks dense by position, and sequences under `min_tokens` (default 4096) stay dense. The dense steps and blocks use the
engine's usual attention, int8 by default. MagoNodes suggests 2 dense steps and 2 dense blocks for eight-step HyperFlow.

With the engine's int8 attention, the default, the exact tokens are attended in int8 the way SageAttention does it:
keys smoothed by their mean and scaled per token, values per channel, queries per row, probabilities as u8. The routing,
the block representatives and the covariance term stay as upstream computes them. With `--attention flash` the whole
sparse call is bf16, as upstream's is.

`tests/sol3_attn_match.rs` runs it on inputs from `tools/sol3_ref.py`, which records sol3_attn's own Triton kernels
(SwarmUI's Python with `triton-windows` 3.9 added). At 16,420 tokens with a 100-row prefix and at 4,000 tokens with
none, every block class and every selected token matches, the cuts are within 2.3e-7, and the bf16 outputs differ by
6e-7 on average and one bf16 step at worst (0.01% relative RMS). The int8 outputs are 0.19 to 0.20% RMS from upstream's. Upstream uses 128-row exact chunks below 16,385 tokens and 64 above; this port always
uses 64, which the 4,000-token case covers.

On the CLI, pi-H3's 4-step DWD adapter at 768x512, seed 7, Sol³ at its defaults (step 1 dense, then three sparse):

| Clip | Tokens | Attention | Attention per sparse step | Sparse step | Whole run |
|---|---|---|---|---|---|
| 362 frames | 42,313 | int8 dense | 13.5 s | 21.8 s | 102.0 s |
| | | Sol³, bf16 exact part (`--attention flash`) | 10.7 s | 18.8 s | 92.4 s |
| | | Sol³, int8 exact part (default) | 8.2 s | 16.4 s | 85.0 s |

The dense first step and the prefix rows of the bf16 row used int8 attention too, so only the sparse calls differ
between the two Sol³ rows.

At 124 frames (14,641 tokens), measured in Nsight, a Sol³ call took about 24 ms with the int8 exact part and 29.8 ms with
bf16, prefix rows included, against 31 ms for int8 dense; the gain grows with length. The route kept 15 to 19% of the
keys exact per query block there, about half of them from exact blocks, with about 48% of the block pairs pure.

The 362-frame Sol³ clips show the same scene as dense, but the framing moved: the lighthouse sits further right and the
cliff is wider. They are 27.6 dB (int8) and 27.7 dB (bf16) luma PSNR from dense, and 36.4 dB from each other, so the
shift comes from Sol³'s approximation, not from int8. Neither shows blocky texture; only the frames at 60 and 300 were
looked at. It works in SwarmUI with `--sol3`, per the maintainer. Nothing longer or wider was tried, and
HyperFlow and plain H3 with the turbo LoRA weren't run with it.

### Spark

Spark-H3 ([arXiv 2611.24256](https://arxiv.org/abs/2611.24256), [code](https://github.com/zechengtang/Spark-H3)) is a
training-free block-sparse attention for H3 on comfy-kitchen's Sol-Attn kernels. Each head's video rows are reordered so
that rows with similar keys share a 64-row block (the reblock), the video's key blocks are routed top-k by their int8
centroid scores, and each query attends the blocks it didn't route through one summary each: the block's keys and values
weighted by their softmax against the mean video query, and the block's log-mass. Queries use the keys' order. Every row
before the video (text, keyframes, reference pictures and videos, audio) and the video's last partial block are exact
for every query and attend everything, as Spark's "target-video" scope keeps them.

The kernels are Spark-H3's patch to comfy-kitchen 0.2.39 (`comfyui/patches/comfy-kitchen-spark-v0.2.39.patch` at
916ee61), applied to the vendored Sol-Attn files in `csrc/vendor/sage/`, with two changes: the video may follow the
prefix rows instead of coming first, and the summaries read keys and values with the engine's fused QKV row stride.
`csrc/spark_attn.cu` ports the reblock from Spark-H3's PyTorch reference to CUDA, on the ComfyUI node's defaults:
"q_reuse_k", fanout 16 in powers of two, 32 midpoint landmarks, cosine, two centre updates, parent order. The keys are
projected by the Cholesky factor of the queries' second moment, sampled once per 64 rows along the video's 3-D Hilbert
order with a 1e-3 ridge. The video's rows past a multiple of 64 with the largest projected norm stay outside the tree. The
reblock's scratch lives in the attention's workspace, a few heads at a time when it doesn't fit.

It runs on H3, HyperFlow H3 Flash and pi-H3, from `--sparse spark` on the CLI or `--spark` on the server, which applies it
to every H3 generation. Its settings are the node's: `keep` (`--sparse-keep` or `--spark-keep`, default 20%) is its
`topk_ratio`, `warmup` (`--spark-warmup`, default 20%) its `warmup_ratio` of the schedule's steps, rounded up, and
sequences under 12,288 tokens stay dense. The dense steps use the engine's usual attention, int8 by default. The node's
fixed `topk_blocks` mode, its `block` tail granularity, `dense_layers`, the bf16 anchor and "joint-video" scope (reference
videos in the sparse set) aren't offered; reference videos stay exact.

The reblock matches Spark-H3's own reference. `tools/spark_reblock_ref.py` runs Spark-H3's reblock on the same keys and
queries as the engine's `spark_reblock_dump` test. Given the engine's features, Spark-H3's PyTorch reference tree
(`recursive_landmark_tree_v2_reference`) gives the engine's order exactly. This held for every head at 5,760 rows and at
4,255 rows, where 31 rows fall outside the tree. Spark-H3's production path (`optimized_means`) can differ from its own
reference by rounding. On some heads 75 to 96% of rows land in the same place, and 84 to 99.6% in the same block. The
engine's features and Cholesky factor are one bf16 or f32 step from Spark-H3's on a few percent of values. Spark-H3's
Hilbert samples match exactly. With the patch applied, `--sparse sol` and `sla` still match comfy-kitchen's
`sol_attn` in `tests/sparse_attn_match_comfy.rs`.

On the CLI, pi-H3 1.5's 4-step DWD adapter at 768x512, seed 7, `--sparse spark` at its defaults: step 1 dense, then
three sparse steps.

| Clip | Tokens | Attention | Attention per sparse step | Sparse step | Sampling |
|---|---|---|---|---|---|
| 124 frames | 14,647 | int8 dense | 1.75 s | 4.75 s | 19.2 s of steps |
| | | Spark | 1.18 s | 4.13 s | 17.3 s of steps |
| 362 frames | 42,319 | int8 dense | 14.0 s | 22.6 s | 94.6 s |
| | | Spark | 6.4 s | 14.7 s | 70.9 s |

At 124 frames, a sparse call took about 23 ms against 35 ms for int8 dense, measured in Nsight. Of that, the reblock is
7.3 ms (56 heads, 14,208 video rows), the Sol exact kernel 11.3 ms, and the routing, quantization and summaries about
4 ms. The reblock runs on every layer of every sparse step, as in Spark-H3. Its share falls as clips get longer, because
it grows with the rows and attention grows with their square.

The Spark clips are 33.1 dB (124 frames) and 32.9 dB (362 frames) luma PSNR from dense. They keep dense's framing and
composition. Sol³ moved the framing at 362 frames and was 27.6 dB. The water's spray is slightly softer. In the
362-frame clip a lit window in the keeper's house goes dark. Only frames 20, 60 and 110, and 60 and 300, were looked at.
Neither shows blocky texture.

The maintainer reports that `--spark` works in SwarmUI, with a modest gain; the numbers above are from the CLI. Untested: plain
H3 and HyperFlow, reference videos and keyframes with it, and the ablation flags.

### Context windows

SwarmUI's Video Context Window (Video Context Length and Overlap) sends ComfyUI's `MiniMaxH3ContextWindows` node, which
`src/h3window.rs` follows. Each model evaluation runs on overlapping stretches of the clip, and their denoised outputs are
blended. Lengths in frames become latents as the node converts them, so with an overlap of at most 5 latents below the
length, every window starts on one of the model's 5-latent chunks. Each window takes the audio latents of the same pixel
frames, a window's rope positions start at its own first latent, and FreeNoise shuffles the initial noise from a CPU
generator seeded with the sampler's seed, video and audio apart. All four fuse methods are there. SwarmUI uses `pyramid`. A
clip no longer than one window samples as it would without the node. Other families refuse it.

The windows, the audio split and FreeNoise were checked against ComfyUI's own functions (`cargo test --lib h3window`). On
the CLI, 384x384, 260 frames (77 latents), the turbo LoRA's 4 steps and windows of 124 and 39 frames, against
`tools/h3_ref.py --context-windows 124,39` on the same noise, the first fused evaluation is within 4.6% on video, close to
the 3.4% without windows, and the error is flat across the clip, with no rise where
windows meet. Decoded with ComfyUI's VAE, the two clips have the same composition at 16.6 dB. Both break up into blocks and
streaks in the later windows, so that comes from context windows at 4 steps, not from this port. Through SwarmUI with the
same settings, sampling took 18.4 s for the 4 steps, against ComfyUI's 41.4 s on its warm second run. Other sizes,
lengths, step counts and fuse methods weren't tried, and the audio wasn't judged by ear.

With a pi-H3 DWD adapter, each window's evaluation at the last step keeps its DWD features, and they're blended over the
clip with the video's own fuse weights, as `h3window::Blend` blends the denoised latents. The pixel head then decodes the
blended features of the whole clip in one pass. This is this engine's own addition, not a port of ComfyUI's code, so
there's nothing to compare it with. The features come out of a modulated LayerNorm, so averaging them where windows
overlap is an approximation; `cargo test --lib h3window` checks that they get the video's weights.

Through the CLI at 384x384, 260 frames, the 2-step adapter and windows of 124 and 39 frames (three windows of 37 latents,
12 overlapping), sampling took 9.3 s and the head decoded the 260 frames in 2.2 s. The clip holds together across
the windows, and nothing jumps where they meet: the change from frame to frame has no spike at the windows' edges.
Fast birds smear into translucent smudges inside the overlaps, but also in the stretch only the last window covers, so
this one clip doesn't show whether the blend adds ghosting. The VAE decode of the same final latent is badly
artifacted, at 18.4 dB from the head's frames all along the clip, which is why a DWD run never falls back to the VAE.
Working in SwarmUI itself, through its usual VAE Decode; other sizes, lengths, the 4-step adapter and other fuse methods weren't tried. The head holds
the whole clip's activations at once, so a long or large clip may not fit in VRAM.

### RIFLEx

RIFLEx (Zhao et al., arXiv 2502.15894) is for clips longer than the model was trained on. H3's RoPE has 16 frequencies,
10000^(-j/16), shared by its three axes, and a time step is 5/3 of a video frame. The longest clip the model takes, 345
frames, spans 575 steps, nearest to frequency 8's period of 628, so 8 is the default, as in tela. RIFLEx slows that one
frequency on the time axis to 0.9 * 2π over the clip's span, and only ever slows it: below about 339 frames nothing
changes, and at 345 frames it is 1.7% slower. Keyframes, references and context windows take the same table, so a
context window, which is shorter than 339 frames, is left alone.

It is `--riflex [K]` on the CLI, and the `MiniMaxH3RIFLEx` node (`ModelPatch::MiniMaxH3Riflex`) on the server, which the
comfy-rust extension's RIFLEx Frequency setting adds after the sigma shift. Other families refuse it. Neither ComfyUI nor
SwarmUI has RIFLEx, so there is nothing to compare with. `cargo test --lib riflex` checks the frequencies. The maintainer reports that it works in SwarmUI; how much it changes a long clip hasn't been measured.

### HyperFlow H3 Flash

[HyperFlow H3 Flash](https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash) is a community few-step H3, which
ComfyUI doesn't run without its custom nodes. It runs from ComfyUI-HyperFlow-Flash's single files, put in
`Stable-diffusion/`: `ref2va_int8_convrot_comfyui/` (reference to video) or `fl2va_int8_convrot_comfyui/` (text, first
and last frames to video) in that repository. Each is picked by the `hyperflow` entry in its metadata, and loads as H3
with H3's own text encoder and decoders. The diffusers folders (`fl2va_int8_convrot/`, `ref2va_int8_convrot/`) are
refused. Reference pictures go through H3's own path ([Reference pictures and keyframes](#reference-pictures-and-keyframes)):
`--image` on the CLI, `<Picture n>` in the prompt, or SwarmUI's references.

```bash
target/release/diffusion.exe --h3 --dit "$MODELS_ROOT/Stable-diffusion/minimax_h3_ref2va_hyperflow_flash_14b-int8_convrot.safetensors" --width 512 --height 512 --frames 22 --steps 6 --scheduler hyperflow --image fox.png -p "<Picture 1> trots slowly through the snowy forest at sunset, no people" -o clip.mp4
```

What differs from H3, all read from the file as it is:

* Some blocks are dropped (9 in `ref2va`; 6, 21 and 22 in `fl2va`) and the rest renumbered, so block indices, such as
  sparse attention's `dense_blocks`, count as ComfyUI counts them.
* Each linear is either ComfyUI's `int8_tensorwise` ConvRot (W8A8 behind the same 256-wide Hadamard, q, k and v
  joined) or a low-rank bf16 pair run as two GEMMs, with q, k and v apart and already padded to multiples of 64. q, k
  and v share one down GEMM. Every SwiGLU input is already in ComfyUI's `[gate; value]` order.
* The token refiner and the video head are bf16 and float32, not int8.
* Each AdaLN reads `temb(t, r) = emb_t(t) + gate (emb_r(r) - emb_t(t))`, where `r` is where the step ends: the
  schedule's next sigma, found as HyperFlow's ComfyUI node finds it. Audio's `r` follows its own shift, as its `t`
  does. As in ComfyUI's model, `temb` is rounded to bf16 before the SiLU. The gate (0.25) and the 6-step schedule are
  tensors (`hyperflow_gate`, `hyperflow_sigmas`); the stored schedule matches the `hyperflow` scheduler's within 1e-4.
* Keyframe and reference rows run at `max(t, 0.999)`, as on H3, with `r = t`. HyperFlow's node looks the endpoint up
  by time among the targets' and finds none for them.

The `hyperflow` scheduler is its 4, 6 or 8-step grid, shifted by the model's video shift (12, or SwarmUI's Sigma Shift).
The server lists it on `SwarmKSampler`, so SwarmUI offers it; other models refuse it. Other schedulers run too, with `r`
taken from their own next sigma, as in the ComfyUI node; only the grid is what the model was distilled on. Samplers:
`euler`, which it was distilled with, and `res_multistep` (SwarmUI's default) with its `cfg_pp` form. Each evaluates
once per step at the schedule's sigma and lands on the next, so the endpoint `r` is where the step really ends.
On the `ref2va` fox clip timed below, `res_multistep` kept the same fox, scene and motion as `euler`, but left bright white
blown-out patches around the legs and tail that `euler` doesn't, so `euler` stays the better choice. Refused: other
samplers, since ancestral, SDE and midpoint steps evaluate or land elsewhere, and LoRAs, since its layers no longer
match H3's.

The comfy-rust SwarmUI extension registers the files as MiniMax H3 models. SwarmUI's own check needs block 49 and
misses them.

`ref2va`, on this machine, 512x512, 22 frames, 6 steps, one 512x512 reference picture of a fox in a snowy forest: 0.53 s
per evaluation warm, and 5.4 s for the first, which reads the blocks. The clip kept the fox and the scene, and the fox
stood and walked. Reading the files cold, the vision tower took 29 s to pack and the text encoder 32 s. The maintainer
reports it works through SwarmUI. Not compared with ComfyUI's HyperFlow node, nothing larger tried, audio not listened to.
Reference videos and audio take H3's path but weren't tried on HyperFlow. Keyframes on HyperFlow are no longer refused, but weren't tried.

`fl2va`'s single file has the same tensor names and format as `ref2va`'s, and differs only in its dropped blocks and
per-block ranks, but it hasn't been run. Its diffusers folder used to run here, before the single files: at 512x512,
22 frames, 6 steps, a clean, coherent clip at 0.49 s per evaluation warm, with the int8 GEMMs about 215 ms, the
low-rank pairs about 100 ms and attention about 90 ms.

### pi-H3

[pi-H3](https://huggingface.co/Lakonik/pi-H3) is LakonLab's pi-Flow distillation of H3, shipped as adapters for H3's
own checkpoint. The int8 ConvRot DWD adapters, `pi_h3_2step_dwd_adapter_int8_convrot.safetensors` and
`pi_h3_4step_dwd_adapter_int8_convrot.safetensors`, run here; the full-precision files, which use diffusers names, are
refused. pi-H3 1.5's, `pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors` and
`pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors`, have the same tensors (names, shapes and types) and metadata as
1.0's and load the same way, but take their own schedule, `piflow_1_5`. Only the 2-step 1.5 adapter has been run here. Put one in
`Lora/` and load it like a LoRA on `minimax_h3_fl2va_pruned_w6a8` or `minimax-h3-fl2va-nvfp4` (from
[sfumato-ai/MiniMax-H3-NVFP4](https://huggingface.co/sfumato-ai/MiniMax-H3-NVFP4)): `--lora` on the CLI, a LoRA in SwarmUI, or
`LoraLoaderModelOnly` or ComfyUI-piFlow's `Load LakonLab Adapter` in a workflow. A file is read as a LakonLab adapter by
its `policy_config` metadata or its `dwd_` tensors, and the whole file applies, as `Load LakonLab Adapter` applies it:

* LoRA pairs on blocks 0 to 45, at the given strength.
* Replacements of blocks 46 to 49's linears, every block's AdaLN and the final layer. The NVFP4 base runs
  the replacement linears as int8 ConvRot. The w6a8 base requantizes them to w6 as ComfyUI's set patch does.
  The video head runs in float32.
* The DWD pixel head: at the last step the DiT's video features go through a LayerNorm and an 8-layer windowed ViT
  (int8 ConvRot, as in ComfyUI-piFlow) that writes the frames directly, so the video VAE never runs. Audio still decodes
  through the audio VAE.

Run it with `euler`, the `piflow` scheduler (`piflow_1_5` with a 1.5 adapter), the adapter's steps (2 or 4) and CFG 1:

```bash
target/release/diffusion.exe --h3 --dit "$MODELS_ROOT/Stable-diffusion/minimax_h3_fl2va_pruned_w6a8.safetensors" --lora "$MODELS_ROOT/Lora/pi_h3_2step_dwd_adapter_int8_convrot.safetensors" --sampler euler --scheduler piflow --steps 2 --cfg 1 --width 512 --height 384 --frames 22 -p "a stone lighthouse on a sea cliff at dawn, waves crashing on the rocks, no people" -o clip.mp4
```

`piflow` is ComfyUI-piFlow's `pi-Flow Scheduler` as its pi-H3 1.0 workflows set it: raw times from `max_raw_t` (0.93
for 2 steps, 0.96 otherwise) down to 0, the last step 0.6 times as long, then H3's shift. `piflow_1_5` is the same
scheduler as the 1.5 workflows set it, `max_raw_t` 1.0 and the last step 0.5 times as long at any step count. Both give
exactly ComfyUI-piFlow's sigmas at 2 and 4 steps, with its float32 `linspace` matched. The engine can't tell a 1.5 adapter from a 1.0 one, so choose the
scheduler that matches the file. In SwarmUI both are listed on `SwarmKSampler` with `hyperflow`; ComfyUI's KSampler
doesn't list them, as there.

On the server the head's frames travel with the sampled video latent, so SwarmUI's own workflow needs nothing
special: its `VAEDecode` or `VAEDecodeTiled` of that latent returns them (tiling has nothing left to split), as
ComfyUI-piFlow's `DWD Decode` does. A latent changed after sampling, by a latent node, has no frames and decodes through
the VAE.

Context windows blend the windows' DWD features before the head, see [Context windows](#context-windows). A DWD run
never falls back to the VAE: sampling fails if no evaluation at the last step kept features. Refused with a DWD adapter: more than one LakonLab adapter at
once, regional prompts (more than one
positive entry), HyperFlow, MiniMax-H3-Image, and CFG other than 1 or a sampler that reads the negative prompt, since
the head decodes the positive evaluation alone and its frames would ignore the guidance. The pixel head is checked
(layers, shapes, int8 ConvRot format, feature width) when the adapter applies, not after sampling, and an adapter with
a pixel head but no `dwd_norm_out` is refused. ComfyUI's `SamplerCustomAdvanced` graph, ComfyUI-piFlow's own
example, isn't supported on the native engine, so use `SwarmKSampler`.

Against ComfyUI-piFlow on SwarmUI's ComfyUI (`tools/pih3_ref.py`), seed 42, the lighthouse prompt above:

| | 512x512, 5 frames | 512x384, 22 frames |
|---|---|---|
| Frames, CLI against ComfyUI | 28.1 dB | 28.7 dB |
| DWD head alone, fed ComfyUI's features | about 60 dB, largest error 0.011 | 59.5 dB |
| Frames, `comfy-server` over HTTP against ComfyUI | 26.2 to 26.6 dB | not run |

The 22-frame figure was measured again after the text encoder's short-prompt path (see [MiniMax H3](#minimax-h3)): it was
28.0 dB before, and the two versions' frames are 26 dB apart, with the same picture. The other figures are from before.
Patched weights match ComfyUI's to bf16 rounding. The first evaluation is 9.8% from ComfyUI's on video, more than plain
H3's, and block by block the gap grows steadily with no single block standing out, so it reads as rounding through 50
blocks rather than a mapping error. The server's frames are about 28 dB from the CLI's with the same picture, and two
server runs are bit-identical; what differs between the two paths wasn't tracked down.

Clips made from a keyframe come out darker than it. The 4-step adapter at 512x384, 22 frames, with a generated frame as its
first frame: the clip's first frame was 5 (red), 7 (green) and 7 (blue) levels of 255 below it, and a chain of four such clips
lost 14, 22 and 21. At 768x512, with a reference video too, it was 5 to 6, 7 to 9 and 5 to 10. The base model without the
adapter (12 `euler` steps, CFG 1, the video VAE) was 1, 2 and 3 below the same keyframe, and the VAE alone, encoding 22 frames
and decoding them, loses 1. So most of it comes with the adapter or its pixel head; whether ComfyUI-piFlow does the same hasn't
been compared. The Long Video extension corrects it.

Timings on this machine at 512x384, 22 frames, warm: the CLI makes clip after clip with `-n` and `--prompt-file`, and
these are the clips after the first, against the earlier build run the same way:

| Stage | Here | Before |
|---|---|---|
| Two evaluations | 0.79 to 1.07 s | 0.81 to 0.98 s |
| DWD head | 0.06 to 0.09 s | 0.14 to 0.17 s |
| Audio decode | 0.06 to 0.08 s | 0.09 to 0.13 s |
| Encoding a new prompt | 0.55 to 0.58 s | 0.87 to 1.0 s |
| Baking the adapter, file cached | 5.2 s | 9.4 s |

The evaluations' spread is the card's: the same work ran 60% slower in some clips than others, through both builds.
The maintainer confirmed this build in SwarmUI itself.
ComfyUI's sampling took 15.08 s. Earlier, through the server at 512x512, 5 frames: 0.72 s sampling, and the head took
2.0 s on its first run and 0.05 s after. Cold, baking the adapter took 25 to 51 s. The table is the 2-step adapter's; the
4-step one has the same layout and loads through the same path, but hasn't been compared with ComfyUI. Both work in
SwarmUI itself. Not tried: the adapters without DWD, anything larger than 512x512 or longer than 22 frames. Audio not
judged by ear.

The head alone, timed warm with `examples/dwd_bench.rs` on synthetic features (no DiT loaded). The first step was
vectorized row gathers, one batched call for the global rows, and a pinned, multithreaded download of the frames. The
second, timed against the first in alternating runs, was window attention without gathers or scatters, its queries'
norm and rope inside the quantizer, a rope kernel with wide loads, rope tables laid out on the GPU, and a download that
writes the frames past the CPU's cache:

| Clip | Originally | First step | Second step |
|---|---|---|---|
| 512x384, 22 frames | 58 ms | 48 to 52 ms | 44 to 47 ms |
| 384x384, 260 frames | 480 ms | 406 to 413 ms | 355 to 361 ms |
| 1280x704, 124 frames | 1.47 s | 1.21 s | 1.06 to 1.08 s |

The frames are the same bytes before and after both. After the second, so were whole clips through the CLI at 512x384,
22 frames: three of the 2-step adapter's, one of the 4-step adapter's, and one of plain H3's through the video VAE, which
shares the rope kernel. That kernel takes about 10 ms of a pi-H3 evaluation there, from 14. At 1280x704, the int8 GEMMs
take about 0.6 s, near the card's rate, the bf16 feature expansion 43 ms, and the SwiGLU's quantizer about 70 ms, which
its ConvRot rotation bounds: neither smaller chunks of rows nor smaller batches of windows made it faster. The maintainer
confirmed both steps, and the CFG refusal and the early head check, in SwarmUI itself; the speedups weren't timed there.

## MiniMax-H3-Image

[MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) is text to image on H3's transformer without its
audio stream, step-distilled to 6 steps. It runs from `--h3-image` on the CLI, or from `comfy-server` with ComfyUI's
`MiniMaxH3ImageConditioning` node. It accepts ComfyUI's int8 ConvRot and NVFP4 releases, with H3's NVFP4 text
encoder and the image model's own VAE. The CLI defaults to int8. For the smaller checkpoint, pass
`--dit` with the path to `minimax_h3_image_pruned_nvfp4.safetensors`.

```bash
target/release/diffusion.exe --h3-image --width 2048 --height 2048 -p "a stone lighthouse on a sea cliff at dawn, waves crashing on the rocks below, soft golden light, no people" -o image.png
```

`--steps` defaults to the model's 6 there, with `euler`, `simple` and CFG 1, as the release asks. It reuses H3's code:

* Int8 ConvRot blocks run like HyperFlow's int8 linears. NVFP4 blocks stay packed in RAM and across PCIe.
  The engine expands groups of output columns to bf16. Activations stay in bf16. On the 2060,
  `--fp16-shortcuts` decodes large products directly to scaled fp16 with the same intermediate bf16
  rounding. The image checkpoint needs no FP4 tensor cores. The separate NVFP4 video release uses a different tiled fallback.
* The token refiner is plain bf16 and goes
  through HyperFlow's bf16 refiner path. The packing, rope and modulation are H3's, with no audio rows.
* The output head is a bank of 6 PDD heads, each distilled for one interval of the sigma grid in the file's metadata. A
  step takes the dt-weighted mean of the heads its interval spans, as ComfyUI's `_pdd_head` does. That head is combined
  on the host and cached while the interval stays the same.
* The model's sampling walks that grid (`ModelSampling::Grid`, ComfyUI's `MiniMaxH3ImageModelSampling`), so the stock
  schedulers at 6 steps land on it.
* The VAE decoder is H3's ViT decoder at half the width (1024, 16 heads, 24 layers), with fp16 weights run as bf16, one
  frame per latent, and rope over height and width. It decodes in H3's 256px tiles, with exact attention, as ComfyUI does
  for this unquantized decoder. The file has no latent statistics, so ComfyUI's constants are used.

### RTX 2060, NVFP4 image checkpoint

On Linux with 6 GB of VRAM, 24 GB of RAM and NVMe, the ComfyUI NVFP4 checkpoint ran through the CLI
at 1024x1024, six steps, CFG 1, seed 42, 22 text tokens, `--threads 1 --fp16-shortcuts`. The encoder
streamed through staging buffers. The denoiser kept 16 of 50 blocks in VRAM on the final run.
After the first evaluation, the rest could be copied from pinned RAM during computation.

| CLI run | Sampling | Evaluations 2 to 6, mean | Whole run |
|---|---:|---:|---:|
| Initial NVFP4 implementation, decoded through bf16 | 26.89 s | 3.82 s | 38.6 s |
| Direct scaled fp16 decode and reuse of staged blocks | 19.60 s | 2.46 s | 30.9 s |

Both produced byte-identical PNGs. The first evaluation took 7.77 and 7.33 s respectively.

At 512x512 with the same prompt, seed and six steps, sampling with shortcuts disabled took 31.09 s
and 45.5 s overall. With `--fp16-shortcuts` those times were 14.00 s and 27.4 s. Evaluations 2 to 6
averaged 3.36 s and 0.98 s respectively. Changing the precision changed pixel values (31.07 dB PSNR
between the two images). The composition was similar.

These are individual runs, with file caching and other activity on the machine uncontrolled.

**Single-image edit.** The same 2060 edited a 1024x1024 lighthouse picture at its original size with
`--image`, six steps, CFG 1, seed 42 and `--threads 1 --fp16-shortcuts`. The prompt asked for broad red
and white stripes on the tower. Both builds added the stripes and kept the layout of the scene.
Both also changed the contrast and left some blocky texture in the sky.

| CLI run | Prompt including vision | Sampling | Evaluations 2 to 6, mean | Whole run |
|---|---:|---:|---:|---:|
| Before | 30.52 s | 51.22 s | 7.24 s | 87.6 s |
| After | 23.68 s | 45.52 s | 6.60 s | 75.8 s |
| Before with `--dump` | 30.91 s | 47.65 s | 7.16 s | 85.1 s |
| After with `--dump` | 19.19 s | 50.39 s | 6.68 s | 76.9 s |

The 1066-token prompt includes 1024 vision tokens. With the shortcut enabled, the encoder now decodes
NVFP4 weights directly into scaled fp16 tiles, avoiding a 500 MiB f32 weight buffer. Long packed
products use 128-aligned tiles and reuse converted input rows when they fit. In the runs with dumps,
the language encoder alone took 20.61 s before and 8.39 s after. First-step waits for streamed
weights varied from 4.51 to 10.30 s between those runs. Each row is a separate process with
uncontrolled file caching. Both final runs produced the same PNG. Host RAM was tight during
the final run without dumps. System swap use rose from 1.8 to 3.9 GiB during the run on the
24 GB machine, and the desktop may stall while the model streams.

The vision embeddings and reference latent matched exactly. Relative L2 differences were 0.0235%
for the encoder's hidden states and 2.46% for the first denoised prediction. The PNGs were 43.26 dB
apart (0.70 mean absolute difference per channel out of 255). These comparisons are against the earlier
build with the same flag. NVFP4 edits haven't been checked with shortcuts disabled, against ComfyUI,
with multiple references or in SwarmUI.

**Pinned RAM limit.** Repeating the same edit without dumps with `--max-pinned-ram 4096` produced
a byte-identical PNG to the optimised run. Backend pin reservations peaked at 4087.95 MiB.
Evaluations 2 to 6 averaged 6.78 s and sampling took 42.10 s. The full run took 96.1 s, including
31.58 s encoding the reference in the VAE, against 1.48 s for that stage in the earlier uncapped run.
The reason for the delay is unclear. Linux recorded 62,708 pages written to swap (245 MiB) across
the system during the capped run. This counts all processes and differs from the change in swap
occupancy reported above. The cap leaves more RAM reclaimable but does not rule out paging.

### Int8 ConvRot

Compared with ComfyUI on the same noise at 1024x1024 (`tools/h3_image_ref.py`), the context is within 8.6e-4, the first
evaluation within 2.5%, the final latent within 4.6%, and the images are 30.6 dB apart with the same composition.

Warm, on this machine's 12 GB card, which holds 23 of the 50 blocks and streams the rest:

| Size | Here | ComfyUI |
|---|---|---|
| 1024x1024, per step | 0.35 s | 0.68 s |
| 2048x2048, per step | 1.07 s | 1.34 s |
| 2048x2048, VAE decode | 0.55 s of tiles, 3.2 s with the first read of its weights | 0.93 s |

Streamed blocks are held in pinned RAM after their first read, and lie between resident ones, so their copies overlap compute; at 1024 that took the step from 0.86 s to 0.35 s, with the same image byte for byte. The VAE decodes 32 tiles at a time with FlashAttention-2 (54.5 dB from the earlier one-tile decode). The first two evaluations still wait for the blocks' first read. Through `comfy-server` over HTTP, a
warm 2048x2048 graph took 10.6 s in all and a 1024x1024 one 6.1 s.

**Text encoding.** The encoder's layers stay page-locked in the file's mapping after their first read and are streamed
from there for each prompt, so the diffusion model keeps its VRAM
([details](TECHNICAL_OVERVIEW.md#comfyui-memory-management)). From the CLI with `--prompt-file`, a prompt change took
about 1.0 s to encode (0.8 s of it the layers' own work, for about 20 tokens), where it took 53 to 355 s when each
prompt read the layers from the file again. The first prompt of a new process took 2.2 s with the file in Windows' cache,
against 50 to 240 s, and 2.5 to 4 minutes from this machine's drive when it wasn't. The images were the same byte for byte. These
were measured with three readers at normal I/O priority; the single low-priority reader used now wasn't timed.

**Edits.** `MiniMaxH3ImageConditioning`'s pictures, and `--image` on the CLI, are shown to the text encoder as
`Picture i: ` at a 1024 short edge and, with the VAE, packed as reference rows at a short edge between 1024 and 2048, as
described under [reference pictures](#reference-pictures-and-keyframes). With pictures, the node's width and height of
0 take the first picture's VAE size. Edits were tried through SwarmUI's graph (below) and found working, but not compared with
ComfyUI. `tools/h3_image_ref.py --image` dumps ComfyUI's reference latents (`ref0`, ...) to compare with `--dump`.

With one 1024x1024 picture the prompt is 1048 tokens and took 7.2 to 7.5 s to encode. The encoder is causal, so a
prompt of 256 tokens or more leaves its keys, values and final states in RAM (about 410 KB a token, up to 1 GB), and the
next prompt that starts with the same tokens and pictures, followed only by text, runs just its own tokens against
them ([`h3te::Prefix`](../src/h3te.rs)). That path is written but untested: it has not run to completion, so its
speed and its output are unknown.

Refused with an error: LoRAs, init images, noise masks, `<break>`, context windows and sparse attention. The bf16 and
w4a8 releases are refused too.

In SwarmUI the model has its own class, MiniMax H3 Image. SwarmUI loads H3's text encoder and the image VAE with their
own loaders, makes the latent with `SwarmEmptyMiniMaxH3ImageLatent`, and passes Prompt Images through
`SwarmMiniMaxH3ImageCollectReferences` to `SwarmTextEncodeAdvanced`, labelled `Picture i: ` and sized as
`MiniMaxH3ImageConditioning` sizes them. Set Steps to 6 and CFG Scale to 1. Batch Size above 1 is refused; use Images
instead. Through `comfy-server` over HTTP, that graph made a 1024x1024 picture in 6.0 s warm, and an edit of it from one
Prompt Image in 45 s, 37 s of it encoding the prompt with the picture on its first run. Both were checked by eye, not compared with ComfyUI,
and not yet run from SwarmUI itself.

Only `euler` and `simple`, and only 1024x1024 and 2048x2048, were compared with ComfyUI.

## Pixal3D

Pixal3D turns one cut-out photo into a vertex-coloured mesh: `--pixal3d object.png` on the CLI, or the
[Pixal3D extension's](../swarm%20backend/pixal3d-extension/README.md) tab in SwarmUI, through the `Pixal3DImageTo3D` node.
It follows Comfy-Org's example workflow node for node: `ImageCropToMask` (pad 1.1), `Pixal3DConditioning` (DINOv3 at 512
and 1024, three NAF maps), the structure, shape and refine samplers with their CFG Override, Rescale CFG and shift
patches, the texture sampler, the shape and texture decodes and `PaintMesh`. The example's background removal and MoGe
field-of-view estimate aren't part of it: the image's alpha is the mask, and the field of view is a parameter (49.13 by
default).

```bash
target/release/diffusion.exe --pixal3d teapot.png --resolution 1536 -o teapot.glb
```

Warm files, on this machine, with the example's steps:

| Resolution | Tokens in the refine stage | Refine | Texture | Whole mesh |
|---|---|---|---|---|
| 1024 | 10,851 | 13.1 s | 7.2 s | 40 s |
| 1536 | 26,000 to 28,500 | 56 to 67 s | 30 to 36 s | 110 to 128 s |

ComfyUI wasn't timed. On 12 GB it needs `comfy_aimdo`: without it, the same workflow ran out of VRAM.

Compared stage by stage with ComfyUI on its own inputs (`tools/pixal3d_ref.py` dumps them, `--pixal3d-check` compares):

| Stage | Difference |
|---|---|
| `ImageCropToMask` composite | identical |
| DINOv3 tokens (float32) | 1.6e-4 relative |
| NAF maps (float16) | 3e-4 relative |
| Projected features | 1.6e-3 relative |
| First evaluation of each sub-model, cond and uncond | 0.6 to 1.2% relative with int8 attention, 0.6 to 1.0% with `--attention flash`; cosine 0.9999 or better |
| Structure decode | the same voxels |
| Shape decode | 99.99% of the final voxels shared; on those, vertices within 6e-6 and colours within 7e-4 relative |

The float16 decoders flip a few subdivision logits that sit at zero (2 voxels in 25,706 at the upsample), so the final
voxel sets differ slightly. ComfyUI varies more than that between its own runs: its structure stage gave 2206 and then
2200 voxels from the same seed, depending on how it batched CFG.

The full mesh at 1536 has about 16 million triangles. Vertex clustering simplifies it to `--max-faces` (700,000 by
default, the number the example decimates to; 0 keeps everything). Like ComfyUI's GLB it has no normals and a
double-sided material: the dual grid doesn't say which side of a face is inside, and windings are made consistent only
where the mesh is manifold. Self-attention is int8 by default, as on the other families: an evaluation over 25,706 tokens took 1.20 s against 2.59 s with bf16 FlashAttention-2 (`--attention flash`). The cross-attention to the five image tokens stays bf16. The mesh timings above are from before this change, and weren't measured again (the DINOv3 file wasn't installed). The engine refuses the
multi-view checkpoint, and uses only the first image of a batch.

Not done: multi-view, the field-of-view estimate, UV unwrapping and texture baking, and the bf16 checkpoint.

### Background removal (BiRefNet)

An opaque image is cut out first, as the example workflow's `RemoveBackground` does: `--pixal3d` runs BiRefNet when
the PNG has no transparency, and comfy-server has the stock `LoadBackgroundRemovalModel` and `RemoveBackground` nodes.
The model is Comfy-Org's `birefnet.safetensors` in `background_removal/` (float16 weights; the only architecture
ComfyUI's loader knows, and the only one this engine accepts). Its Swin-L backbone runs on the image at 1024 and at 512,
and a decoder of deformable convolutions makes the mask, which is resized back to the image's size.

```bash
target/release/diffusion.exe --remove-background teapot.png -o teapot_cut.png
```

Everything runs in float32 with the weights widened and every BatchNorm folded into the convolution before it. On the
teapot (1024x1024) the model takes 0.86 s to load and 0.46 s to run, and a workflow of the two nodes took 1.5 to 2.0 s
through the server, image decoding and saving included. Against ComfyUI, which ran the float16 weights, on that image and on a 1280x960
copy (so the resizes before and after are checked too):

| Stage | Difference |
|---|---|
| Input after the resize and rounding to 8 bits | 6e-8 relative at 1024, 7e-6 at 1280x960 |
| Backbone outputs, each of the 8 | 9e-4 to 5e-3 relative, cosine 0.99998 or better |
| Squeeze block | 7e-4 relative at 1024, 1.3e-3 at 1280x960 |
| Mask logits | 4.7e-3 to 4.9e-3 relative |
| Final mask | at most 1.7e-3 (1024) and 1.8e-3 (1280x960) from ComfyUI's, 1e-6 to 2e-6 on average |

The differences are the size of float16 rounding in ComfyUI. The image is always resized to 1024x1024, so a mask of an
image with another aspect ratio comes from a squashed copy, as in ComfyUI. Not tested: other BiRefNet variants, and
SwarmUI's own Remove Background parameter, which sends `SwarmRemBg` (rembg's U2-Net) and is still refused.

## TripoSplat and Idol

Idol, Comfy-Org's fine-tune of TripoSplat, turns one cut-out photo into a 3D gaussian splat: `--triposplat object.png`
on the CLI, or the [Pixal3D extension's](../swarm%20backend/pixal3d-extension/README.md) tab in SwarmUI (Model: Idol),
through the `TripoSplatImageToSplat` node. It follows Comfy-Org's Idol workflow: `TripoSplatPreprocessImage` (erode 1,
1024), `TripoSplatConditioning` (DINOv3 ViT-H/16+ and the Flux 2 VAE), a `KSampler` over the nested latent (8192 shape
tokens and a camera token) with `dpmpp_2m`, `simple`, 20 steps and CFG 3, and `VAEDecodeTripoSplat` with 262144
gaussians. The splat is saved as `SaveGaussianSplat` writes a `.ply`. The workflow's live preview, its splat-to-mesh
and video branches, and the separate decode seed aren't part of it: the decode takes the sampler's seed.

```bash
target/release/diffusion.exe --triposplat teapot.png --vae VAE/flux2-vae.safetensors -o teapot.ply
```

Warm files, on this machine, the teapot at the example's settings: the whole splat in 14.3 to 14.6 s, of which sampling
is 11.3 to 11.6 s (40 model evaluations over 12,294 tokens). Through comfy-server's node over HTTP it took 15.6 s, and
16.6 s for an opaque image cut out by BiRefNet first. ComfyUI ran the same workflow at 111 s/step in the headless
reference script (`tools/triposplat_ref.py`, with comfy_aimdo on 12 GB); that isn't a tuned ComfyUI timing.

Compared stage by stage with ComfyUI on its own inputs (`--triposplat-check` against the script's dump):

| Stage | Difference |
|---|---|
| `TripoSplatPreprocessImage` | identical |
| DINOv3 ViT-H tokens (float32) | 1.8e-6 relative |
| Flux 2 VAE latent | 1.1e-2 relative, cosine 0.99994 |
| First evaluation, uncond | 0.4% relative, cosine 0.99999 (the dump holds no cond evaluation) |
| Sampled latent after 20 steps at CFG 3 | 9% relative, cosine 0.996 |
| Gaussian decoder features, on ComfyUI's points | 2.6% relative, cosine 0.9997 |
| Gaussians assembled from ComfyUI's features | identical positions and colours; scales and opacities within 1e-4; rotations the same up to sign |

The model and decoder run in float16 like ComfyUI's, with int8 attention (there is no float16 or head-dim-64 FlashAttention
build here to compare it with). Small differences grow over the 20 CFG steps, but the splats from the same seed look
the same as ComfyUI's in the tab's viewer: shape, lid, spout, handle and glaze highlights. The octree's point sampling
follows torch's CPU generator, and the token anchors torch's scrambled Sobol sequence, bit for bit.

Not tested: TripoSplat's own checkpoint (only Idol was run), other image sizes than 1024, and running through SwarmUI.

## SeedVR2

ByteDance's one-step restoration model, run as SwarmUI's SeedVR stage does: SwarmUI sends `SeedVR2Preprocess` (pad to
multiples of 16), `VAEEncode` with SeedVR2's VAE, `SeedVR2Conditioning`, one `euler` step at CFG 1, `VAEDecode` and
`SeedVR2PostProcessing` (colour matched to the picture, CIELAB by default). The DiT is [`src/seedvr.rs`](../src/seedvr.rs):
32 MM-DiT blocks with a fixed text prompt stored in the checkpoint, attending in windows of about 400 tokens that
alternate with half-shifted ones. On one frame the causal video VAE is a 2D VAE with each conv's temporal taps summed
([`src/seedvr_vae.rs`](../src/seedvr_vae.rs)); a clip runs through it a frame at a time, see [Clips](#clips). The pre-
and post-processing nodes run in the server. SeedVR2 is held
beside the loaded family, so the model that made the picture stays loaded (its weights only move to RAM for room).

Files: `diffusion_models/SeedVR2/seedvr2_3b_int8_convrot.safetensors` and `VAE/SeedVR2/seedvr2_ema_vae_fp16.safetensors`
(the path SwarmUI downloads its SeedVR2 VAE to), from [Comfy-Org/SeedVR2](https://huggingface.co/Comfy-Org/SeedVR2).

Warm, on this machine, a 512 picture upscaled to the size shown, against ComfyUI running the same nodes headless
(`tools/seedvr_ref.py`):

| Size | VAE encode | DiT (one evaluation) | VAE decode | ComfyUI sampling | ComfyUI decode |
|---|---|---|---|---|---|
| 1024x1024 | 134 ms | 145 ms | 203 ms | 235 ms | 276 ms |
| 2048x2048 | 705 ms | 568 ms | 1119 ms | 855 ms | 2631 ms (tiled) |

The 1024 decode was timed on its own with a synthetic latent, after GroupNorm was sped up: 235 ms before on the
same benchmark, with the same bytes. The other cells, and the whole job below, weren't timed again.

The whole 1024 job through `comfy-server` over HTTP, image loading and two PNG saves included, took 0.79 s warm; the
colour correction is 136 ms of it, on the CPU. ComfyUI's encode wasn't timed.

Compared with ComfyUI on its own inputs (`--seedvr-check` against the script's dump), at 1024:

| Stage | Difference |
|---|---|
| VAE latent | 1.4% relative, cosine 0.99990 |
| ComfyUI's latent through our decoder | 63 dB from ComfyUI's decode |
| Block 0 / block 9 image tokens | 0.5% / 1.0% relative |
| Denoised latent after 32 blocks | 7.7% relative, cosine 0.997 |
| Decoded picture | 44.5 dB from ComfyUI's (int8 and flash attention here are 44.1 dB apart) |
| Final picture through `comfy-server`, colour correction included | 44.3 dB from ComfyUI's (the input changes by 27 dB) |

At 2048 the denoised latent is again at cosine 0.997, and the decoded picture 40.2 dB from ComfyUI's, which tiles its
decode at this size on 12 GB (its own latent through our untiled decoder: 41.4 dB).

The VAE tiles itself when a picture doesn't fit, as ComfyUI's does: square tiles overlapping by a quarter, blended with
cosine ramps, sized by ComfyUI's `preferred_decode_tile` (256 to 768 pixels) from the free VRAM plus the weights the
memory management can move to RAM. When to tile is decided by this engine's own estimate, about half of ComfyUI's, so
pictures it tiles can stay whole here (2048x2048 does on 12 GB; ComfyUI tiles it). Decoding ComfyUI's 2048 latent in
ComfyUI's 768 pixel tiles comes out 62.6 dB from ComfyUI's tiled decode. ComfyUI tiles its encode only after running out
of memory, in 256 pixel tiles; here the encode tiles like the decode. A tiled encode decodes back 38.0 dB from the
picture at 2048, against 39.3 dB for a whole one: the encoder's attention spans the picture, so any tiling changes it.
`SEEDVR_VAE_TILE=<latent pixels>` forces a tile size, 0 none.

`--max-side` doesn't bound SeedVR2: its VAE tiles and its DiT attends in windows, so memory grows linearly with the
picture. Through `comfy-server`, a 1024 picture restored at 4096x4096 took 15.7 s warm: encode 3.5 s and decode 6.3 s in
768 pixel tiles, the DiT 2.3 s. 3328x4864 took 17.8 s cold, the same stages at 3.5, 2.4 and 6.4 s. A 2560x1440
restore, untiled, took 3.0 s. ComfyUI wasn't timed at these sizes. Above 2900 squared the DiT runs its MLP in chunks of
32768 rows. Nothing larger than 4096x4096 was tried.

On an RTX 2060 (6 GB, Linux), through `comfy-server` with the VAE in 768 pixel tiles it chose itself: a 768 picture
restored at 1536x1536 took 5.4 s warm (encode 1.3 s, DiT 1.3 s, decode 2.3 s) and at 3072x3072 22.3 s (5.8, 5.1 and
9.6 s), and 9 frames at 384x256 3.0 s. The same seed gives the same picture again. Convolutions hold an fp16 copy of
their input below sm_80, which the estimate counts there, and a tile that still runs out of VRAM is halved, down to 256
pixels.

The maintainer has run it through SwarmUI, up to 3328x4864.

### Clips

A batch of frames is one clip, as in ComfyUI: `SeedVR2Preprocess` pads it to 4n + 1 frames, the VAE makes n + 1 latent
frames (`[1, 16, n + 1, H/8, W/8]`), the DiT samples them together with windows over time as well as space, and the
decoder makes the 4n + 1 frames back. `SeedVR2PostProcessing` drops the padding frames. The VAE runs a frame at a time:
each causal conv keeps its last two input frames and sees them in front of the new one, which gives the same sums as
ComfyUI's pass over the whole clip. Those kept frames cost about 8 KB per output pixel in the decoder and 4 KB in the
encoder, so a clip tiles at a smaller size than a picture; tiles are square, the largest that fit.

Against ComfyUI on its own inputs (`tools/seedvr_ref.py --frames N`, then `--seedvr-check`), a scenery pan, warm:

| Clip | VAE encode | DiT (one evaluation) | VAE decode | ComfyUI sampling | Decoded frames from ComfyUI's |
|---|---|---|---|---|---|
| 9 frames, 384x256 | 186 ms | 47 ms | 452 ms | not warm | 48.3 to 53.1 dB |
| 17 frames, 768x432 | 1227 ms | 252 ms | 2850 ms | 372 ms | 50.8 to 52.1 dB |

At 17 frames the VAE latent is at cosine 0.99996 and ComfyUI's latent through this decoder 60.5 dB from ComfyUI's
decode; the denoised latent is at cosine 0.9994, and flash attention lands as far from ComfyUI as int8. ComfyUI's decode
of the 17 frames took 18.8 s in the script's single run, which wasn't a warm comparison. The 9-frame clip through
`comfy-server` over HTTP with SwarmUI's node chain (frames joined by `ImageBatch`, CIELAB colour correction) came out
45.7 to 49.7 dB from ComfyUI's final frames. Tiled clip decodes of ComfyUI's latent: 50.97 dB from its untiled decode in
256 pixel tiles, 38.7 dB in 128 pixel ones. Clips work in SwarmUI itself. The numbers here weren't measured beyond 17
frames or 768x432.

SeedVR Split Latent samples a clip in chunks of latent frames, as ComfyUI's `SeedVR2TemporalChunk` and
`SeedVR2TemporalMerge` do: the chunks overlap by Temporal Video Overlap, each is conditioned and sampled with the same
seed, and the overlaps are crossfaded back with a Hann window over their middle third. The server runs the conditioning
and sampler once per chunk, as ComfyUI does for list outputs. SwarmUI always sends `auto`, which ComfyUI sizes with a
law fitted to its own memory use (8.5 GB held back, so on 12 GB it picks one latent frame a chunk); here `auto` takes the
most latent frames one evaluation fits by this engine's estimate, so the chunks, and the frames, can differ from
ComfyUI's on the same card. `manual` chunks are ComfyUI's. The 17-frame clip at 768x432 in `manual` chunks of 13 frames
overlapping by 3 latent frames (two chunks of 4) came out 46.1 to 49.8 dB from ComfyUI's chunked run through
`comfy-server` over HTTP. Split Latent works in SwarmUI itself, which sends `auto`; the estimate wasn't measured at the
edge of VRAM.

### What SeedVR2 is missing here

Each of these is refused with an error SwarmUI shows, unless marked untested:

| SwarmUI setting | Through ComfyUI | Here |
|---|---|---|
| Variation Seed, or a noise mask, on a clip | apply | **Refused** on clips; pictures take them as before |
| SeedVR Model: 7B, 7B sharp, the 3B's fp16, fp8, mxfp8 and nvfp4 files | all run | **Refused**: only the 3B int8 ConvRot file runs |
| SeedVR Upscale Method `model-*` (ESRGAN and the like) | `ImageUpscaleWithModel` | **Refused**: the engine runs no upscale models yet, for any family |
| SeedVR Upscale Method `pidmodel-*` | a pixel decoder | **Refused** |
| SeedVR Upscale Method `latent-*` | `LatentUpscaleBy` | Should work (latent upscale works on the image models); **untested** with SeedVR |
| VAE Tile Size (`VAEDecodeTiled`, `VAEEncodeTiled`) | tiles at that size | The same, 54 dB from ComfyUI's at 512 and 256; without it the VAE tiles by itself when it has to |
| LoRAs that patch the SeedVR model | apply | **Refused** |
| LoRAs for another model (SwarmUI puts unconfined LoRAs on the SeedVR loader too) | keys skipped, no effect | Skipped with a log warning; works in SwarmUI with a MOSS Image LoRA on the base stage |
| SeedVR2 as the Refiner Model | runs the same stage | **Untested** (same code path) |
| SeedVR CFG above 1 | the model's stored negative prompt | **Untested** |
| Colour correction wavelet, AdaIN, none | GPU | Implemented on the CPU; only CIELAB compared with ComfyUI, the others have unit tests |
| Live previews | none for SeedVR2's latents | none either |

The `pixel-*` upscale methods resize with the Rust `image` crate's filters, not PIL's, so SeedVR's input differs a
little from ComfyUI's when SwarmUI upscales before it. The encoder's stride 2 convolutions run as stride 1 convolutions
whose odd samples are kept, which wastes about a tenth of the encode.

## RelayVSR

Comfy-Org's video super-resolution, x2 or x4, run as its example workflow does. The
[RelayVSR extension](../swarm%20backend/relayvsr-extension/README.md) adds it to SwarmUI as a stage after the
generation. It sends five nodes:

1. `UNETLoader` loads the keyframe model.
2. `RelayVSRConditioning` takes the finished frames.
3. `KSampler` runs one `euler` step at CFG 1 with the `simple` scheduler.
4. `VAELoader` loads the Flash decoder.
5. `VSRDecode` decodes with it.

**Status:** compared with ComfyUI through the CLI on the real x2 and x4 files (see [Against ComfyUI](#against-comfyui)).
Run through `comfy-server` over HTTP with the extension's nodes. A single frame (832x1216 x2) took 354 ms to sample and
266 ms to decode. 17 frames at 640x360 took 371 and 425 ms. Tested through SwarmUI by the maintainer.

The model runs in two networks, both in [`src/relayvsr.rs`](../src/relayvsr.rs).

**The keyframe model** is Wan 2.2 TI2V 5B, int8 ConvRot, with the low-quality frames projected in beside its patch
embedding.

* It samples every 15th frame and the last, each keyframe one latent frame. The latent is 1/16 of the upscaled size.
* Self-attention is local: a 22x40 window of the keyframe's own tokens and of the three keyframes before it.
* Keyframes go through in chunks of about 32768 tokens, with each block's keys and values of the last three kept as
  int8 for the next chunk.
* Cross-attention reads a prompt stored in the checkpoint, so its keys and values are computed once at load.
* It is held beside the loaded family, as SeedVR2 is.

**The Flash decoder** (`VSRDecode`) runs in fp16 and rebuilds every frame.

* It reads the two keyframe latents around the frame, the previous frame and the low-quality frame itself.
* Its output is added to a bicubic upscale of the frame. `detail` scales the part it adds.

Files, from [Comfy-Org/RelayVSR](https://huggingface.co/Comfy-Org/RelayVSR):

* `diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors` or `relayvsr_x4_int8_convrot.safetensors`
* `VAE/relayvsr_flash_vae_x2_fp32.safetensors` or `relayvsr_flash_vae_x4_fp32.safetensors`

The factor comes from the files: the model's low-quality projection, and the decoder's `config` metadata.

### Against ComfyUI

To compare:

1. Run `tools/relayvsr_ref.py` on a scenery picture. It dumps ComfyUI's stages.
2. Run `diffusion --relayvsr-check <dump> --dit <model> --vae <decoder>`. It runs the keyframe model and the decoder on
   ComfyUI's own inputs, reports the differences, and saves our last frame as `ours_last.png` beside the dump.

On this card, ComfyUI runs the int8 keyframe model in **fp16**. With a quantized file it computes in the model's first
supported dtype, whatever the flags say. This engine runs it in bf16. `relayvsr_ref.py --dtype bf16` makes ComfyUI
compute in bf16, which measures that difference on its own.

Measured on an RTX 5070 with a scenery pan, a snowy forest. Each clip is 17 frames, so 3 keyframes in one chunk:

| | x2, 632x360 to 1264x720 | x4, 316x180 to 1264x720 |
|---|---|---|
| Flash decoder on ComfyUI's latent, frames from ComfyUI's | 69.6 dB, worst frame 62.2 dB | 72.4 dB, worst frame 64.5 dB |
| `lq_proj_in` output | 0.24% relative (vs ComfyUI bf16) | 0.44% (vs fp16) |
| After block 0 | 0.40% (vs bf16) | 0.41% (vs fp16) |
| Denoised latent | 3.5% vs fp16 (cos 0.99938); 3.2% vs bf16 | 3.6% vs fp16 (cos 0.99935) |
| End to end, final frames | 50.2 dB vs fp16; 51.2 dB vs bf16 | 48.1 dB vs fp16 |
| **ComfyUI fp16 vs ComfyUI bf16** | block 0 0.35%, latent 3.2%, frames 50.5 dB | not measured |

Our port sits as far from ComfyUI as ComfyUI's own fp16 and bf16 runs sit from each other. The error grows smoothly
through the blocks, with no step at any one of them, and our frames look the same as ComfyUI's. With flash
cross-attention (`RELAYVSR_FLASH=1`), the latent is 2.8% from ComfyUI bf16 and the frames are 52.2 dB. ComfyUI is
deterministic from run to run.

**The int8 key cache:** a 632-frame x4 clip at 316x180 has 44 keyframes, which go through in chunks of 35 and 9. The
first chunk's keyframes are 3.0% to 4.1% from ComfyUI fp16. The second chunk reads the cache and is 3.5% to 4.2%, with
no jump where it starts. The whole latent is 3.3% from ComfyUI.

Times, warm, from the check, against ComfyUI's warm `KSampler` and `VSRDecode` calls:

| | This engine | ComfyUI |
|---|---|---|
| x2, 3 keyframes at 632x360 | keyframes 231 to 264 ms | 289 ms |
| x2, decode of 17 frames at 1264x720 | 429 to 475 ms | 451 to 735 ms |
| x4, 3 keyframes at 316x180 | 296 ms | 248 ms |
| x4, decode of 17 frames | 418 ms | 445 ms |
| x4, 44 keyframes (632 frames) | 4.46 s | not measured warm |

These are single runs, not averages, so read them as rough. Other checks:

* The window attention kernel matches an eager CPU reference: `cargo test --release -- --ignored window_attention`.
* Keyframe choice, latent sizes and chunk sizes match ComfyUI's formulas in unit tests.
* The server's node chain runs on the mock engine.

### What RelayVSR refuses here

Each of these is refused with an error SwarmUI shows:

| Setting | Why |
|---|---|
| LoRAs on the keyframe model | Not ported |
| CFG other than 1 | The model takes no prompt, so a negative has nothing to differ by |
| Variation Seed, a noise mask, other conditioning on the entry | Not part of the workflow |
| Files other than the int8 ConvRot keyframe models | Not ported |
| `VAEDecode` of a RelayVSR latent, or `VAEEncode` with the Flash decoder | The decoder needs the low-quality frames, so only `VSRDecode` decodes |

The key cache stays in VRAM. At 1080p to 4K x2 it is about 4.5 GB (estimated, not measured).

## Steppe

TensorForger's latent upscalers and translators, with their AyVAE, ported from the PyTorch code of
[ComfyUI-Steppe](https://github.com/tensorforger/ComfyUI-Steppe) 2.1.0 (MIT). The server has the pack's nodes, and the
[Steppe extension](../swarm%20backend/steppe-extension/README.md) adds them to SwarmUI as a stage.

* **AyVAE** ([`src/ayvae.rs`](../src/ayvae.rs)) encodes a picture, with its opacity, to 48 channels at 1/8 of its size. It
  has three decoders: high, medium and low. Sides are cropped to a multiple of 8 around the centre.
* **Upscalers** ([`src/steppe.rs`](../src/steppe.rs)) double a latent's sides per pass. `repeats` runs more passes.
* **Translators**, in the same file, turn another VAE's latent into AyVAE's, or MiniMax-H3-Image's into FLUX.2's.

**Status:** works in SwarmUI on an RTX 2060, per the maintainer. The measurements below are from the CLI and from
`comfy-server` over HTTP, with the node chains the extension is written to send. Not run on an RTX 5070 or any other card.

| Released file | Run here |
|---|---|
| `ayvae_2d`, the 20M and 500M one-step AyVAE upscalers, the Wan 2.1 and SD 1.5 translators | Yes, compared with PyTorch |
| The FLUX.2 upscalers, the multi-step base models, and the other translators | No. Their networks match PyTorch on small models with random weights |
| The Wan 2.1 and MiniMax H3 video upscalers | Refused |

### Against PyTorch

`tools/steppe_ref.py` dumps the pack's own code, and `diffusion --steppe-check` compares with it. Relative error on an RTX
2060, against PyTorch in bf16. The last column is how far PyTorch's bf16 is from its own f32, on the same input:

| | This engine | PyTorch, bf16 against f32 |
|---|---|---|
| AyVAE encode | 0.86% | 1.9% |
| AyVAE decode: high, medium, low | 0.09%, 0.15%, 0.12% | not listed |
| 20M upscaler | 2.0% | 2.0% |
| 500M upscaler | 1.6% | 1.7% |
| Wan 2.1 translator | 0.7% to 0.8% | 0.9% |
| SD 1.5 translator | 0.9% to 1.0% | 1.1% |
| SD 1.5 translator, on SD 1.5's first denoised latent | 1.1% to 1.2% | 1.4% |

The upscalers and the other translator rows used noise with the latent space's statistics. The random-weight models were
0.4% to 1.5% off, also about PyTorch's own gap.

### Pictures

On a 1024x1024 scenery picture, against the picture itself:

| | PSNR |
|---|---|
| AyVAE encode and decode | 44.8 dB |
| Upscaled 2x with 500M, then reduced to the original size | 42.5 dB |
| Upscaled 2x with 20M, medium decoder, then reduced | 40.0 dB |
| Qwen-Image VAE encode, Wan 2.1 translator, AyVAE decode | 35.8 dB (that VAE's own round trip: 41.2 dB) |
| SD 1.5 VAE encode, SD 1.5 translator, AyVAE decode | 28.5 dB (that VAE's own round trip: 29.0 dB) |

A translated generation isn't a copy of its own decode. An SD 1.5 picture was 21.7 dB from it before any upscale, the same
scene with small differences in detail and colour. That finished latent wasn't put through PyTorch.

### Times

Single runs on an RTX 2060 (6 GB), model already loaded:

| | Time |
|---|---|
| 500M, 1024x1024 to 2048x2048 | 14.6 s |
| 500M, 768x512 to 1536x1024 | 5.4 s |
| 20M, 1024x1024 to 2048x2048 | 0.9 s |
| 20M, 768x768 to 3072x3072 in two passes | 0.4 and 1.8 s |
| Wan 2.1 translator, 768x512 | 0.25 s |
| AyVAE encode, 1024x1024 | 0.3 s |
| AyVAE decode, 2048x2048 | 3.2 s high, 0.9 s medium |
| AyVAE decode, 3072x3072 | 7.7 s high |

`--fp16-shortcuts` speeds the upscalers up on an RTX 20-series. The same picture and seed with 500M is 59.1 dB from the one
without it, and 20M's 4x is 55.8 dB:

| | `--no-fp16-shortcuts` | `--fp16-shortcuts` |
|---|---|---|
| 500M, 1024x1024 to 2048x2048 | 14.6 s | 4.2 to 4.6 s |
| 500M, 768x512 to 1536x1024 | 5.4 s | 1.8 s |
| 20M, 1024x1024 to 2048x2048 | 0.9 s | 0.6 s |

ComfyUI-Steppe's own times weren't measured, nor was peak memory.

### What Steppe refuses here

| Setting | Why |
|---|---|
| The Wan 2.1 and MiniMax H3 video upscalers | Not ported |
| `float32` | It runs in bf16, or as close as the card's kernels allow |
| A latent of another VAE than the model's | It would give noise |
| `VAEDecode` of an AyVAE latent, or AyVAE in `VAELoader` | AyVAE has its own nodes |

Nothing is downloaded: the loaders list only the files in the models folder. `compile` and `preview` change nothing.

## RTX Video Super Resolution

NVIDIA's video super resolution, the `VideoSuperRes` effect of its Video Effects SDK, as the `nvidia-vfx` Python package
(`nvvfx`) and ComfyUI's `RTXVideoSuperResolution` node run it. The network is compiled into `nvngx_vsr.dll`, so there
are no weights to port: [`src/nvvfx.rs`](../src/nvvfx.rs) loads NVIDIA's libraries at run time and drives the SDK's C
API. They are NVIDIA's files under NVIDIA's license; nothing in this repository links against them or ships them.

**Files.** Put `nvngx_vsr.dll` in an `upscale_models` folder (for example `upscale_models/nvidia-vfx/`) with these from
the same release beside it: `cudart64_12.dll`, `NVCVImage.dll`, `nvngxruntime.dll`, `NVVideoEffects.dll` and
`nvVFXVideoSuperRes.dll`, 63 MB with the model. They are in the `nvvfx/libs` folder of the `nvidia-vfx` wheel
(`pip install nvidia-vfx --extra-index-url https://pypi.nvidia.com`; PyPI itself holds only a stub). The wheel's
other libraries (NPP, TrueHDR, frame generation) aren't needed. Hard links from an installed copy save the space. The
NGX core comes from the NVIDIA driver. A process loads the runtime once, from the first folder it's used from. Only
`nvidia-vfx` 0.2.0.0 (VFX SDK 1.3.0) was tested.

**How it's reached.** `upscale_models/` lists `nvngx_vsr.dll` alongside the other upscale models, but not the runtime
files beside it. So it shows in SwarmUI's upscale model lists:

* `RTXVideoSuperResolution`, the node the RTXVSRExtension sends, with the same inputs: `scale` (1 to 4), `quality`
  (`LOW` to `ULTRA`) and `deblur` (`OFF` or `LOW` to `ULTRA`). As in that node, a deblur pass runs first at the image's
  size, and the output is `int(side * scale)` rounded to a multiple of 8 (half to even). It uses the first
  `nvngx_vsr.dll` among the upscale models.
* `UpscaleModelLoader` + `ImageUpscaleWithModel` (Refiner Upscale Method `model-...nvngx_vsr.dll`): 4x at `ULTRA`, the
  usual ESRGAN factor, so SwarmUI's resize to the target size afterwards only shrinks.
* The CLI's `--super-res`, which also takes the SDK's other modes: `denoise-*`, `highbitrate-*`, `streaming-*` and
  `bicubic`.

Frames are upscaled one by one, and the effect keeps no state between them. RGB only: images with alpha are refused
(SwarmUI splits the alpha off around model upscalers). The SDK refuses to downscale.

**Parity.** Byte-identical to `nvvfx` and to the node's own code, every value, with `tools/nvidia_vsr_ref.py`: through
the CLI (2x `ULTRA`, 2x `LOW`, `DEBLUR_HIGH` and 1.37x `MEDIUM`), and through comfy-server with the native engine over
HTTP (2x `ULTRA` after `HIGH` deblur, 1.37x `LOW`, a batch of two, and `ImageUpscaleWithModel` at 4x).

**Speed.** Loading the effect takes 0.6 to 0.9 s; the server keeps the last one while its mode and sizes repeat. A
512x768 frame then takes 7 to 10 ms to 1024x1536 through the CLI, including the copies to and from the GPU, and
1024x1536 to 4096x6144 takes 20 ms. The effect used 90 to 150 MB of VRAM at 512x768 to 2x, and 714 MB at 1024x1536 to
4x. If it can't load or run, the server unloads the image models and tries once more.

It works in SwarmUI, tested by the maintainer. Not tested: videos, other `nvidia-vfx` releases, and GPUs other than an
RTX 5070.

## Nemotron-Labs-Image

[nvidia/Nemotron-Labs-Image-30B-A3B](https://huggingface.co/nvidia/Nemotron-Labs-Image-30B-A3B) isn't diffusion. A
Nemotron-H language model (Mamba-2, attention and mixture-of-experts layers) writes a size header, then the image as rows
of visual tokens, one per 16x16 patch, and the model's own ViT decoder turns them into pixels. ComfyUI has no port, so
this one follows the model's `modeling_nemotron_h.py` and its tokenizer repository's decoder. It runs from the CLI
(`--nemotron`) and through the server's `NemotronImageGenerate` node, which the
[Nemotron extension](../swarm%20backend/nemotron-extension/README.md) sends from SwarmUI; it works in SwarmUI, per the
maintainer. [Technical overview](TECHNICAL_OVERVIEW.md#nemotron-labs-image) has the design.

The original is 130 GB of f32 shards. `tools/nemotron_image_convert.py` downloads one shard at a time into RAM and writes
one 24 GB file: the routed experts as nvfp4, the other matrices as bf16, norms, Mamba-2 vectors and the router f32, the
decoder f32 as shipped, and the tokenizer. The nvfp4 experts are 8.6% RMS from the originals, relative.

The prompt is the model card's chat template, `Generate a {W}x{H} image.` and the prompt; the ids match the `tokenizers`
library's. Decoding is constrained to the grid: after the header only visual tokens are allowed within a row, then
`<|vis_row|>` or `<|img_end|>` where the grid needs them. The header the model writes must match the size asked for, or
the request is refused: at 512x512 it wrote `height=1024 width=1024`. The card's sizes are 1024x1024, 1184x880,
1248x832 and 880x1184; only 1024x1024 was run.

Measured here, 1024x1024, temperature 0.9, after a warm load:

| | One image | Two together |
|---|---|---|
| Load | 6.7 s | 6.7 s |
| Prompt (77 tokens) | 0.7 s | 0.7 s |
| 4174 tokens | 90.9 s, 21.8 ms/token | 130.6 s, 31.3 ms/step |
| Experts read from VRAM | 82.4% (580 GB copied) | 82.8% (1125 GB copied) |
| Decoder | 431 ms | 804 ms |
| Total | 98.8 s | 138.9 s |

625 of the 2,944 experts fit in VRAM; the rest are copied from pinned RAM when chosen, which is most of the time per
token. A seed gives the same image alone or in a batch, and through `comfy-server` over HTTP the same pixels as the CLI.

Against the model's own code, `tools/nemotron_image_ref.py` runs the reference blocks in f32 on the same converted
weights: over the prompt and the first 40 generated tokens the logits are 1e-7 to 9e-6 apart, relative, with the same
likeliest token and the same top 10 every step. So that check doesn't cover the nvfp4 error itself. The decoder hasn't
been compared with the reference code; its images are clean.

Refused: LoRAs, reference and init images, other text encoders or VAEs, samplers, `--steer`, batches above 8, sizes that
aren't multiples of 16, and any file but the converter's. Not tested: sizes other than 1024x1024, temperature 0, and
batches above 2.

## Beers-CPT

[ernie-research/Beers-CPT](https://huggingface.co/ernie-research/Beers-CPT) works in SwarmUI, per the maintainer, but isn't worth using: its pictures are weak, and 1024x1024 edits can come out wrong. It
runs from the CLI (`--beers`) and through the server's `BeersImageGenerate` node, which the
[Beers extension](../swarm%20backend/beers-extension/README.md) sends from SwarmUI. ComfyUI has no port, so this one follows
the model's own `modeling_cheers_v2.py`. [Technical overview](TECHNICAL_OVERVIEW.md#beers-cpt) has the design.

One checkpoint holds a Qwen3-VL 4B language model, its vision tower and three diffusion heads, and draws in pixels. The
release's two bf16 shards are read in place from their folder and quantized to int8 ConvRot as they load (6 s). Text to
image is the model's chat turn with a fixed instruction, "Generate an image based on the following description: ", where
the model's code picks one of its training prefixes at random. An edit puts the pictures before the text, each resized as
the model's image processor does under the transformers 4.57 its requirements pin: that version ignores the
processor config's sizes and keeps a picture between 3136 and 1003520 pixels, so a 1024x1024 picture goes in at 992x992.

Against the model's own code (`tools/beers_ref.py`, bf16): token ids, positions, the schedule and the edit pictures' pixels
match exactly. The rest is as far off as int8 rounding: `beers_ref.py --fake-int8` simulates the engine's int8 matrices in
the model's own code, and lands about as far from bf16 as the engine does.

| 8 steps, 512x512 | Engine against bf16 | Simulated int8 against bf16 |
|---|---|---|
| Vision tower, first step | 3.7% | 3.8% |
| Language model, first step | 11.2% | 12.8% |
| Clean prediction, first step | 3.5% | 5.2% |
| Picture | 25.1 dB | 26.3 dB |
| Edit picture (CFG 6) | 13.0 dB | 15.9 dB |

At 1024x1024 the first step of an edit is 14.6% off in the language model (simulated int8 12.9%), but the 75-step edit
tried here came out as a black-and-white woodcut, where the model's own code made a clean picture. Whether int8 rounding
grown over 75 steps at CFG 6 does that wasn't settled. Edits at 512x512 and text to image at 1024x1024 looked as they should.

Measured on an RTX 5070, 1024x1024, warm, 75 steps: text to image 17.8 s (two evaluations a step), an edit 26 to 28 s
(three). Load and quantization take about 7 s.

Refused: LoRAs, other text encoders, VAEs and samplers, sizes that aren't multiples of 32, a CFG or image CFG below 1,
and pictures more than 200 times as long as they are wide. Not tested: 2048x2048 (the model card's default size),
batches above 1, and edits with more than one picture.

## DreamLite2

[ByteDance/DreamLite2](https://huggingface.co/ByteDance/DreamLite2) runs from the CLI (`--dreamlite2`) and through the
server's `DreamLite2Generate` node, which the [DreamLite2 extension](../swarm%20backend/dreamlite2-extension/README.md)
sends from SwarmUI. ComfyUI has no port, so this one follows the model's own `dreamlite2` package.
[Technical overview](TECHNICAL_OVERVIEW.md#dreamlite2) has the design.

It is a 0.39B rectified flow transformer that makes pictures from text, edits one, or combines several. Base takes 20
steps with guidance; Mobile is distilled to 4 steps without it. Both share a Qwen3.5 0.8B text encoder and TAEF2, a tiny
autoencoder. The release's files are read as they are, renamed:

| In the release | In SwarmUI's `Models/` |
|---|---|
| `DreamLite2-mobile/transformer/diffusion_pytorch_model.safetensors` | `diffusion_models/DreamLite2/dreamlite2_mobile.safetensors` (774 MB) |
| `DreamLite2-base/transformer/diffusion_pytorch_model.safetensors` | `diffusion_models/DreamLite2/dreamlite2_base.safetensors` (1.55 GB) |
| `DreamLite2-mobile/text_encoder/model.safetensors` | `text_encoders/qwen3.5_0.8b.safetensors` (1.75 GB) |
| `DreamLite2-mobile/vae/diffusion_pytorch_model.safetensors` | `VAE/DreamLite2/taef2.safetensors` (11 MB) |

The weights are under CC BY-NC 4.0, which doesn't allow commercial use.

### Times on the RTX 2060

Requests to the native server at 1024x1024 with the model warm and a prompt it had already read, PNG saving included. The
fp16 column is the default on this card; f32 is `--no-fp16-shortcuts` and what every newer GPU runs. The f32 column was
measured before the depthwise convolution was tiled, which has since taken 8 to 27% off its denoising with the same bytes:

| | fp16 | f32 |
|---|---|---|
| Mobile, text to image, 4 steps | 0.59 s | 1.4 s |
| Mobile, edit of one picture, 4 steps | 1.0 s | 2.5 s |
| Base, text to image, 20 steps, CFG 7.5 | 4.1 s | 9.4 s |
| Base, edit of one picture, 20 steps, CFG 4, image CFG 1.5 | 10.6 s | 25.6 s |
| Base, the same edit with image CFG 1 | 7.2 s | 17.3 s |

In fp16 the matrix products of the transformer and the autoencoder, the softmax attention over the picture and the
autoencoder's convolutions multiply on the tensor cores. Their sums, the norms, the linear attention, the
cross-attention and the text encoder stay f32.

Loading takes 1 to 3 s. In fp16 the whole GPU showed at most 3.6 GB in use at 1024x1024, with 0.5 GB
of that the desktop's, and 4.7 GB at 2048x2048 (4.4 GB and 4.8 GB in f32). When less is free, the text encoder and then the transformer leave VRAM for RAM
between stages: in fp16 two 1280x768 pictures then took 2.2 s, with the same bytes. That was forced with
`--reserve-vram`, not run on a smaller card.

### Against the model's own code

`tools/dreamlite2_ref.py` runs ByteDance's code and `--dreamlite2-ref` compares. The dumps are in f32, on the same GPU:

| | First prediction, relative error: f32 | fp16 | Picture, PSNR: f32 | fp16 |
|---|---|---|---|---|
| Mobile, text to image, 1024x1024 | 5.6e-5 | 1.6e-3 | 73.8 dB | 61.5 dB |
| Base, text to image with CFG, 768x1024 | 4.8e-6 | 3.8e-4 | 76.5 dB | 59.7 dB |
| Mobile, edit, 1024x1024 | 9.0e-6 | 3.0e-3 | 83.7 dB | 61.0 dB |
| Base, edit with both guidances, 1024x1024 | 3.7e-6 | 2.2e-3 | 80.2 dB | 58.7 dB |
| Mobile, composition of two pictures | 8.6e-6 | not measured | 90.5 dB | not measured |

ByteDance's pipeline itself runs in bf16. Its own bf16 and f32 first predictions differ by 4.5e-2 on the first of these
prompts, so in fp16 too this engine is far closer to the f32 model than the published pipeline is. The timestep isn't rounded to bf16
here as it is there.

The same request gives the same bytes every time in either precision. The CLI and the server were compared in f32.

Base follows edits more fully than Mobile: asked for a snowy night, Base put snow on the rocks and in the air, and Mobile
mostly turned the scene to night. Mobile at 20 steps instead of 4 made a similar picture, no better.

Not tested: more than two pictures, and GPUs other than the RTX 2060.

Refused: LoRAs, samplers, schedules and shifts other than the model's, sizes that aren't multiples of 32, and guidance
below 1.

## WeGen2

[GrayShine/WeGen2](https://huggingface.co/GrayShine/WeGen2) (WeChatCV) runs from the CLI (`--wegen2`) and through the
server's `WeGen2ImageGenerate` node, which the [WeGen2 extension](../swarm%20backend/wegen2-extension/README.md) sends from
SwarmUI. ComfyUI has no port, so this one follows the model's own `wegen2` package.
[Technical overview](TECHNICAL_OVERVIEW.md#wegen2) has the design.

It is a 61B mixture-of-experts transformer (about 7B active a token) that draws 32x32-pixel tokens with no VAE, and edits
or combines reference pictures. The release is 123 GB of bf16; `tools/wegen2_convert.py` downloads it a few shards at a
time into RAM and writes one 39.6 GB file, with the 24 576 routed expert matrices in nvfp4 (each 16-value block's scale
chosen for the least squared error: 8.6% relative RMS error on every one, within 0.05% of each other) and the rest bf16.
The engine runs the attention and shared experts in bf16, and attention with flash unless `--attention int8` is given:
WeGen2 is the one family that doesn't default to int8 attention, because its edits amplify int8's rounding (below).
**`--lossy`** (Lossy in the SwarmUI backend's settings)
quantizes them to int8 ConvRot as the file loads, which is about 5% faster but moves edits a long way from the model's
own output (below).

The model's own pipeline rewrites every prompt with a separate Qwen3-VL-30B-A3B before the model sees it. The engine
doesn't: the prompt goes in as written. A plain one-sentence prompt made a clean picture here.

Measured on an RTX 5070 (12 GB) with 64 GB of RAM, warm:

| | Time |
|---|---|
| Load, first time after writing the file, with `--lossy` (int8 quantization 22 s, page-locking 33 GB of experts and uploading 18 layers' generation experts) | 46 s |
| Load, file in the OS cache (10 layers' generation experts uploaded) | 9.1 s |
| 1024x1024, 50 schedule points (49 steps), CFG 4 | 37.1 s |
| The same with `--attention int8` | 35.9 s, 0.715 s/step |
| `--attention int8`, CFG 1 (one branch) | 0.59 s/step |
| `--attention int8`, an edit of one 1024x1024 picture at 1024x1024, CFG 4 | 0.70 s/step |
| `--lossy`: 1024x1024, CFG 4 | 34.1 s, 0.68 s/step |
| `--lossy`: CFG 1 | 0.54 s/step |
| `--lossy`: the edit | 34.2 s, after a 1.9 s prompt |

Over a few steps flash took 0.718 s a step to int8's 0.715; the whole images differ by more, 37.1 s to 35.9 s, which is
within this GPU's clock noise.

The bf16 attention and shared experts take 5.5 GB of VRAM where int8 takes 2.9 GB, so 10 of the 48 layers' generation
experts stay in VRAM instead of 18, and a step copies 13 GB over PCIe instead of 10. The profile below is of
`--lossy`'s int8 weights.

Per 1024x1024 step at CFG 4, profiled with Nsight Systems before the markers' experts were fetched ahead: the routed
experts' two fused GEMMs take about 0.42 s (about
22 TFLOP, the rate cuBLAS reached on the same work), the rest of the kernels about 0.13 s, and the GPU waits for the
rest. 18 of the 48 layers' generation experts stay in VRAM; each step copies the other 30 (10 GB) over PCIe on their
own stream, about 0.4 s at 25 GB/s, overlapping the work. The two marker tokens copy about 1,400 single understanding
experts a step (3.7 GB) through a cache too small to keep them. Those copies ran on the compute stream, so the GPU
waited for them; now the markers are routed before the picture's MoE and their copies run on the cache's own stream
during it, which took a step from 0.745 s to 0.68 s (0.566 s to 0.537 s at CFG 1) with the same output, byte for byte.
Before the fused GEMMs, each expert was decoded to bf16 and multiplied by cuBLAS on its own, with the host grouping the
rows: 1.56 s a step and 79 s an image, of which decoding was about 0.3 s a step.

Compared with the model's own code by `tools/wegen2_ref.py`, which runs the `wegen2` package on the converted file's
weights (the bf16 model doesn't fit here), at 512x512:

* Text to image, first step: the velocities are 1.2% (with the prompt) and 0.8% (without) off, and one Euler step
  gives 37.1 dB (with `--lossy`: 1.1%, 0.8% and 35.2 dB).
* An edit with image CFG 1.5, first step: the branches without the text and without the picture are 1.9% and 1.4% off.
  The branch with both amplifies rounding in the picture's deep-layer keys and values:

  | Engine | Branch with text and picture | One Euler step |
  |---|---|---|
  | `--lossy` (int8 weights), int8 attention | 25.5% off | 10.6 dB |
  | bf16 weights, `--attention int8` | 18.6% off | 14.8 dB |
  | bf16 weights, flash attention (the default) | 6.9% off | 27.9 dB |

  The package's own matrices rounded as `--lossy` rounds them (`--fake-int8`) move that branch 10.8%; its own math
  attention instead of flash moves it 1.5%.
* The same edit after all 49 steps, with `--lossy`: both make the cabin at night with lit windows, the same fine speckle
  and reflections, but the package's has no mountain behind it; 12.9 dB. In bf16 it wasn't run to the end.

Not tried: compositions of several pictures, image guidance above 1, batches, and
sizes other than 512x512 and 1024x1024.

Refused: LoRAs, negative prompts (the unconditional branch is the pictures without the text), samplers, schedules and
shifts other than the model's, sizes that aren't multiples of 32, guidance below 1, and image guidance above 1 without
pictures or text guidance.

## Text generation

The Qwen3-VL text encoders of Krea 2 (4B) and Qwen Image 2.1 (8B) and MOSS Image's Qwen3.5 9B are whole language models
in int8, and [`src/textgen.rs`](../src/textgen.rs) and [`src/qwen35gen.rs`](../src/qwen35gen.rs) write text with them:
prompt expansion, or any chat turn. It runs from the CLI
(`--generate-text`) and through the server's
[`/v1/chat/completions`](../swarm%20backend/README.md#text-generation). The files are the ones the image models use, and
a text encoder that is already loaded isn't read again. The other text encoders don't write text: H3's 32B stops at its
50th layer, without the final norm and head, and Ling and Qwen3 0.6B aren't ported for it.

Qwen3.5 answers without thinking first unless asked: its template opens the reply with an empty thinking block, as ComfyUI's
does. With thinking on (`--thinking`, or `enable_thinking` on the server) it opens an unfinished one, and the reply's text is
what follows the block's end. The thinking counts towards the longest reply, 6144 tokens there by default, and a reply cut
off inside it is empty. Expanding three short prompts, most replies took 1100 to 3100 tokens in all, 17 to 50 s, and some
went on past 4096. Other sampling settings, the model card's presence penalty of 1.5 among them, didn't make them shorter. Its
draft head, which ComfyUI guesses several tokens ahead with, isn't used. Beside Krea 2 or another family it is held next to
that family's own text encoder, so going back and forth reads neither again; with MOSS Image it is that family's encoder.

Measured on an RTX 5070, warm, at temperature 0, replies of 131 to 154 tokens:

| | 4B | 8B |
|---|---|---|
| Prompt, 147 tokens, weights in VRAM | 0.16 s | 0.28 s |
| Prompt, 149 tokens, with the weights going to VRAM | 0.26 s | 0.40 s |
| Per token | 7.8 to 8.4 ms | 13.6 to 14.3 ms |

Qwen3.5 9B, replies of 107 to 172 tokens: 0.3 s for a 153-token prompt with the weights in VRAM and 0.4 s with them going
there, and 15.1 to 15.7 ms a token. The 8B took 14.8 to 15.8 ms in the same session. Its 6.9 GB of layers and 1 GB head were
all in VRAM. Its longer prompts:

| Prompt tokens | Prompt | Per token |
|---|---|---|
| 520 | 1.1 s | 15.5 ms |
| 1024 | 1.4 s | 15.7 ms |
| 2034 | 3.2 s | 15.8 ms |
| 4111 | 7.7 s | 16.8 ms |
| 5947 | 13.3 s | 16.7 ms |

Longer conversations, on the 4B. The whole conversation is read again for each reply:

| Prompt tokens | Prompt | Per token |
|---|---|---|
| 540 | 0.37 s | 8.5 ms |
| 1065 | 0.65 s | 9.0 ms |
| 2115 | 1.29 s | 9.9 ms |
| 4215 | 2.75 s | 11.5 ms |
| 7365 | 5.50 s | 14.0 ms |

Where the encoder doesn't fit in VRAM whole, its layers stream: a token took 65 ms with 17 of the 4B's 35 in VRAM, and
100 ms with 19 of the 9B's 32.

**Drafting.** With every layer in VRAM, Qwen3-VL drafts up to three tokens after each one by looking up the conversation's
last tokens earlier in it, and checks them in the same pass (`--drafts`, 3 by default; the server always drafts 3). It
changes only the speed: greedy replies are the same text, and sampled ones are drawn from the same distribution with other
random numbers. It pays where replies repeat what came before, as Ideogram 4.6's magic prompt caption repeats its brief.
On the 8B with that LoRA, warm, at temperature 0.7, top-k 20 and top-p 0.8, two seeds each:

| Reply | Prompt tokens | Without drafts | With 3 | Tokens a pass |
|---|---|---|---|---|
| Magic prompt caption | 744 | 13.8 to 14.0 ms a token | 9.1 to 9.3 ms | 1.74 to 1.77 |
| Magic prompt brief | 270 | 13.4 to 13.5 ms | 12.5 to 12.6 ms | 1.15 |

A greedy caption of 489 tokens went from 14.0 to 9.3 ms a token, the same text. A short chat reply ("hi", 100 tokens),
with almost nothing to draft from, took 13.6 ms a token. A pass of four rows took 14.7 ms on a short prompt against 13.0
for one row (Nsight Systems medians), and under 1 ms more at 1,400 positions. Sending each projection's first weights to L2
before the grid barriers took the one-row pass from 13.3 to 13.0 ms. Qwen3.5 doesn't draft.

With Krea 2 loaded beside it, a 91-token reply through the server took 1.0 s in all. The next 1024x1024, 8-step image took
5.0 s, against 4.9 s without a reply before it, and was the same byte for byte; so were Anima's, and Krea 2's with a text
encoder LoRA and under `--legacy-offload`. LoRAs on the text encoder are taken off for a reply and baked again by the next
image that has them; that was run with a made-up LoRA. A request can instead bring its own text encoder LoRAs and
pictures, as Ideogram 4.6's magic prompt does (see [Ideogram 4.6](#ideogram-46)): the LoRAs are baked for the reply, and
any module of theirs the engine can't put in the encoder's layers refuses the request; the pictures go through the vision
tower and in front of the last user turn, as ComfyUI's Qwen3-VL template puts them. Qwen3.5 refuses both. The LoRAs have
run, with Ideogram's magic prompt LoRA through `comfy-server`; the pictures haven't.

Against ComfyUI, `tools/textgen_ref.py` feeds its `BaseGenerate.generate` the same tokens. In f32, with the weights
dequantized, the first 16 steps' scores are within 3.9e-6 relative on the 4B and 4.2e-6 on the 8B, and ComfyUI's likeliest
token is this engine's at all 160 steps of the 4B's reply and 132 of the 8B's, the end included. ComfyUI's Generate Text node runs the
weights in int8 matmuls and bf16 instead: the 4B's scores there are 2 to 3% from these, and its likeliest token differs at
6 of the 154 steps.

Qwen3.5 9B's first 16 steps are within 3.4e-6 relative of ComfyUI's in f32, and the likeliest token is the same at all 160
steps. A 22-token reply agrees at every step and in where it ends, and a 60-token one after 5947 tokens at every step, within
5.7e-5. ComfyUI's one-token kernels for this model take bf16 alone, so the f32 comparison runs the prompt and the reply in one
pass. ComfyUI's own generation, in bf16, has the same likeliest token at 158 of the 160 steps, with scores 1 to 2% from these.
The prompt tokens are ComfyUI's.

Through the server, Krea 2's, Anima's and MOSS Image's images before and after the 9B's replies were the same byte for byte, and
its reply was the same beside each. Beside MOSS Image a token took 19 to 21 ms.

Sampling filters tokens as ComfyUI's `sample_token` does, with its node's defaults. The random draw is this engine's own,
so a seed repeats here but doesn't give ComfyUI's text.

Refused: pictures in the conversation, prompt and reply past 8192 tokens together, and files that aren't a whole Qwen3-VL
4B or 8B, or Qwen3.5 9B, in int8 with int8 embeddings and head. Not timed: the 8B next to a loaded diffusion model. Not tried:
fine-tunes of these models, and the 9B in SwarmUI.

## TIPO

TIPO v2.1 ([KBlueLeaf/TIPO-v2.1-1B-A200M](https://huggingface.co/KBlueLeaf/TIPO-v2.1-1B-A200M)) is a small
mixture-of-experts language model that expands an image prompt's booru tags, and writes a caption after them.
[`src/tipo.rs`](../src/tipo.rs) runs it from its fp16 `model.safetensors`, with the `tokenizer.json` from the same repository
beside it, in a folder of the text encoder folder (such as `clip/TIPO-v2.1-1B-A200M/`). It runs from the CLI (`--tipo`) and
through the server's [`POST /tipo`](../swarm%20backend/README.md#tipo), which the Expand Prompt extension's button uses
when TIPO is its model. It is a completion model, not a chat one, so `/v1/chat/completions` refuses it.

The prompt is in the format of the KohakUwULLM renderer that trained it, which KGen (TIPO's runner in ComfyUI and the WebUIs)
also builds:

```
quality: masterpiece, newest
rating: safe
aspect ratio: 0.7
target: <|long|> <|tag_to_long|>
tag: no humans, scenery, lighthouse, coast,
```

* `quality` and `rating` are the prompt's own tags of TIPO v2.1's vocabulary (`worst quality` to `masterpiece`, the eras
  `old` to `newest`; `safe`, `sensitive`, `nsfw`, `explicit`), and are left out when it has none. `aspect ratio` is the
  image's width over height.
* The task is `tag_to_long` with a caption, or `short_to_tag_to_long` when the prompt has sentences, which go on a
  `short:` line; without a caption, none, or `short_to_tag`.
* The tags keep their order, with person counts (`1girl`, `2boys`, `multiple girls`) first, as v2.1 was trained.
  Underscores in tags of four characters or more read as spaces, and `\(` as `(`.
* The tag line is left open after a comma. Without the comma the model sometimes went on with the last tag's word, as in
  "mountain" into "mountainous horizon".

The model writes until `<|eos|>`, or until the last section asked for has ended. New tags that repeat the prompt's are
dropped, and brackets in them come out escaped (`\(`), as SwarmUI's prompt needs them. The expanded prompt is the
prompt's tags as written, the new tags, then the caption (or the prompt's own sentences, without one).

A line or sentence is read as caption text when a piece of it between commas has five words or more, or when it ends a
sentence and its pieces average three words or more or it opens with a capital letter and two words. Short lowercase pieces
at its start stay tags, as in `scenery, A cabin in the snow.`

KGen does more, which this doesn't: it runs up to three passes and retries one until the tag count reaches the length's
target, shuffles the new tags, drops tags on a ban list, and sorts artists, characters and copyrights onto their own lines
with a tag database. Here those stay on the tag line, and there is one pass.

Sampling is KGen's TIPO node's: temperature 0.5, top-k 80, top-p 0.95, min-p 0.05, and a repetition penalty of 1.17 that
counts the prompt's tokens too, as transformers does. The filters run in ComfyUI's order, min-p before top-p, where
transformers runs top-p first.

The model's weights are read into VRAM for each request and let go after it. Measured on an RTX 5070, warm: prompts of 33 to
40 tokens in 0.05 s, then 1.65 to 1.70 ms a token. Through the server, a request with a caption wrote 119 to 158 tokens in
1.25 to 1.30 s, about 1 s of it reading the 2 GB of weights into VRAM.

Against the model's own code (`tools/tipo_ref.py`, its `modeling_kohaku.py` under transformers 5.15), on two prompts of 40
and 55 tokens: in f32, every position's scores within 2.0e-6 relative and the same likeliest token at all of them. The
model's own fp16 run is within 2.2% and also has the same likeliest token at every position. Under transformers 5, the
model's RoPE frequencies, a buffer the checkpoint doesn't hold, load uninitialized, so `tools/tipo_ref.py` computes them
again; without that, its scores past the first position are wrong.

Not tried: images next to a TIPO request (whether they stay byte-identical), the button in SwarmUI, TIPO v2 and earlier
versions, and the GGUF files. Refused: other checkpoints, and prompt and reply past TIPO's 4096-token context.
