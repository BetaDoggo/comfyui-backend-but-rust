# Refrain for SwarmUI

A SwarmUI extension for [Refrain](https://huggingface.co/0ppxnhximxr/Refrain), on **comfy-rust** or **ComfyUI**. Refrain
is an Anima model that runs some of its blocks more than once, with SnapRef's reference pictures built in: characters, art
styles, or two different characters in one image.

SwarmUI doesn't know the file on its own. The extension registers it as an Anima model, so the text encoder, VAE, LoRAs,
sampler and everything else work as for Anima, and adds a **Refrain** parameter group. It sends the same workflow to both
backends.

## Install

1. Copy this folder into `SwarmUI/src/Extensions/`, then restart SwarmUI. It rebuilds with the extension.

   SwarmUI names each compiled extension after its folder's git commit and reuses it. So after changing the C# of an
   extension that isn't its own git repository, delete `SwarmUI/src/bin/extensions/SwarmExtensionrefrain-extension`
   before restarting.
2. Put `Refrain-BF16.safetensors` (5.8 GB) in `Stable-Diffusion/`. Mind the model's license, which is non-commercial.
3. For comfy-rust, use one built with the native engine from this version or later. It quantizes the model to int8 in RAM
   as it loads.
4. For ComfyUI, install the author's nodes: copy `ComfyUI/custom_nodes/Refrain` from
   [ArcAnima/Refrain](https://github.com/ArcAnima/Refrain) into ComfyUI's `custom_nodes` folder. They hold the model's
   code, under their own non-commercial license, so they aren't included here. Tested with commit `4f3444b`. Their
   `models/refrain` folder isn't needed.

If SwarmUI read the file before the extension was installed, it keeps the class it was given then. Fix that by setting
its architecture to **Anima Refrain** in the model's metadata editor, or by resetting its metadata.

## Use

Pick the model and generate. SwarmUI's defaults for Anima apply, so set what Refrain's author suggests yourself: the
**Euler** sampler, the **Simple** scheduler, **28** steps and CFG Scale **4.5**.

Images in the prompt box are its reference pictures, up to eight. Any size works: each is shrunk to 1 megapixel. With no
image there, it generates from the prompt alone, whatever the picture settings below say.

| Parameter | What it does |
|---|---|
| Refrain Passes | 1, 2 or 3: how often the repeating blocks run. More is slower. 2 is the default |
| Refrain Mode | *Character & Style*, *Character* (style from your prompt), *Style* (character from your prompt), or *Mix* |
| Refrain Mix Roles | In Mix, each picture's role in order: `char`, `cs` or `style`. Pictures past the end are style |
| Refrain Two Characters | The two character pictures are two different people. In Mix, style pictures can join them |
| Refrain Layout | With Two Characters: the side of the first picture's character. *Free* leaves it to the prompt |
| Refrain Divider, Refrain Layout Scope | Advanced: where the sides meet, and whether every block keeps them apart |
| Refrain Strength, Refrain Style Strength | How much the pictures count. In Mix, the character pictures and the style pictures apart |
| Refrain Fidelity | Below 1 the prompt is followed more freely, and each step is slower |

On any other model the group is ignored, so it can stay set while you switch models. On a Refrain model SnapRef's group is
ignored, as Refrain reads the pictures itself.

On a Refrain model with images in the prompt box, what can't work is refused with an error: a layout without two
characters, and two characters with more or fewer than two character pictures. LoRAs for Anima-2.9B (40 blocks) are refused by the backend, since Refrain has 28.

The parameters apply to the base model. A Refrain model picked as the refiner runs with 2 passes and no pictures.

## On ComfyUI

The author's nodes keep the whole model on the GPU in bf16, and their low-memory modes need a Hopper GPU. The loader in
`comfy_node`, which SwarmUI adds to the ComfyUI it starts, runs the author's code with these differences:

* It takes the model from SwarmUI's folders, and checks its format but not its SHA-256.
* On a GPU without bf16 (RTX 20 and older), projections and attention run in fp16, with the attention ComfyUI was told to
  use. On an RTX 2060, a large projection takes 13 ms this way rather than 76.
* On a GPU with less than 12 GB, as many blocks as fit stay on the GPU and the rest are copied from RAM as they run. The
  pictures' keys and values stay in RAM. After sampling, everything leaves the GPU to make room for the VAE.

On an RTX 2060 with `--use-ck-attention`, CFG 4.5 and 2 passes:

| | Time per step | Peak VRAM in use |
|---|---|---|
| 768x768, text only | 1.9 s | 5.1 GB |
| 768x768, one picture | 2.2 s | 5.0 GB |
| 768x768, two characters with a side each | 2.4 s | 5.3 GB |

A 1024x1024 image with one picture peaked at 4.7 GB. With one 768x768 picture, the process held about 7 GB of
RAM besides the model file's own pages. comfy-rust is faster on this card: see [Models](../../docs/MODELS.md#refrain).

A LoRA made for Anima-2.9B (40 blocks) isn't refused here, as it is on comfy-rust: ComfyUI applies it by block number, to
the wrong blocks. Don't use one.

## Status

* It works in SwarmUI on the ComfyUI backend, on an RTX 2060.
* The workflow it sends, with SwarmUI's own nodes, gave nearly the same picture of two characters on comfy-rust and on
  ComfyUI, on an RTX 2060. Text only at the same seed was 27.6 dB apart.
* On ComfyUI, text only, Character & Style, Mix with Fidelity below 1, and two characters with a layout ran. GPUs with
  bf16 or 12 GB and more, which take the author's own path, are untried, as is the FP8 file.
* [Models](../../docs/MODELS.md#refrain) has comfy-rust's timings, and how it compares with the author's own code.
