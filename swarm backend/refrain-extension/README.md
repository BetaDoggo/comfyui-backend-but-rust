# Refrain for SwarmUI

A SwarmUI extension for [Refrain](https://huggingface.co/0ppxnhximxr/Refrain), on **comfy-rust** or **ComfyUI**. Refrain
is an Anima model that runs some of its blocks more than once, with SnapRef's reference pictures built in: characters, art
styles, or two different characters in one image.

SwarmUI doesn't know the file on its own. The extension registers it as an Anima model, so the text encoder, VAE, LoRAs,
sampler and everything else work as for Anima, and adds a **Refrain** parameter group. It sends the same workflow to both
backends.

## Install

1. Copy this folder into `SwarmUI/src/Extensions/`, then restart SwarmUI. It rebuilds with the extension.

   After updating it, delete `SwarmUI/src/bin/extensions/SwarmExtensionrefrain-extension` before restarting.
2. Put `Refrain-BF16.safetensors` (5.8 GB) in `Stable-Diffusion/`. Mind the model's license, which is non-commercial.
3. For ComfyUI, install the author's nodes: copy `ComfyUI/custom_nodes/Refrain` from
   [ArcAnima/Refrain](https://github.com/ArcAnima/Refrain) into ComfyUI's `custom_nodes` folder. They are
   under a non-commercial license of their own. Use commit `4f3444b`. Their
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

This extension's loader runs the author's nodes on cards without bf16 or with less than 12 GB, by streaming blocks from
RAM. On an RTX 2060, a 768x768 step takes 1.9 s with text only and 2.2 s with one picture. comfy-rust is
[faster](../../docs/MODELS.md#refrain).

A LoRA made for Anima-2.9B (40 blocks) isn't refused here, and lands on the wrong blocks. Don't use one.
