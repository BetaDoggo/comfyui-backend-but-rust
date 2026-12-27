# Steppe for SwarmUI

A SwarmUI extension that adds a **Steppe** parameter group. When it's on, the finished picture is upscaled 2x, 4x or 8x
in latent space with TensorForger's [Steppe](https://github.com/tensorforger/ComfyUI-Steppe) models.

It emits ComfyUI-Steppe's own nodes, so it runs on either backend:

* **comfy-rust** (this repository's engine), which has the nodes built in.
* **ComfyUI**, with the ComfyUI-Steppe node pack. The group shows an install button when the pack is missing.

## Install

1. Copy this folder into `SwarmUI/src/Extensions/`, then restart SwarmUI. It rebuilds with the extension.

   SwarmUI names each compiled extension after its folder's git commit and reuses it. So after changing the C# of an
   extension that isn't its own git repository, delete `SwarmUI/src/bin/extensions/SwarmExtensionsteppe-extension`
   before restarting.
2. On ComfyUI, install the node pack with the group's button. Released models that are missing download when they are
   first used.
3. On comfy-rust, download the files yourself, from [TensorForger on Hugging Face](https://huggingface.co/TensorForger):

| Folder in your models folder | File | Needed for |
|---|---|---|
| `VAE/` | `ayvae_2d.safetensors` | Every `steppe_ayvae` upscaler |
| `latent_upscale_models/` | `steppe_ayvae_recursive_500M_1step.safetensors`, or the faster `steppe_ayvae_recursive_20M_1step.safetensors` | Upscaling a picture of any model |
| `latent_translate_models/` | `steppe_wan_2_1_to_ayvae_2d_100M_1step.safetensors`, `steppe_sd_1_5_to_ayvae_2d_100M_1step.safetensors`, and others | Optional: skips decoding and encoding the picture |

Keep the released file names: the extension tells from them which VAE a file is for.

## Use

* **Steppe Upscaler** is the model.
* **Steppe Scale** is 2x, 4x or 8x. Each doubling is another pass over the last one's result.
* **Steppe Detail** goes from 0 (soft) to 1 (sharp). -1 lets the model decide.

Advanced:

* **Steppe Translator**: **Automatic** translates the generation's latent when a translator for its VAE is installed, and
  otherwise encodes the decoded picture. **None** always encodes the picture.
* **Steppe Decoder**: which of AyVAE's decoders makes the picture. Medium is faster and slightly softer than High. Low is
  only a preview.
* **Steppe Guidance**: 1 is off.
* **Steppe Steps**: for base models only. 0 is the model's own number.

`steppe_ayvae` upscalers take a picture of any model. `steppe_flux_2`, `steppe_wan_2_1` and `steppe_h3_video` upscalers
only take results of a model with that VAE, and decode with the generation's VAE.

The stage runs after SeedVR and RelayVSR. Its seed is the generation's seed plus 11. With Save Intermediate Images on, the
picture before the upscale is saved too.

## Limits

* AyVAE upscalers refuse videos.
* comfy-rust refuses the Wan 2.1 and MiniMax H3 video upscalers. Use ComfyUI for those.
* A translated picture's colours and fine detail can differ a little from the generation's own decode. Set Steppe
  Translator to None to keep closer to it.

## Status

* The stage works in SwarmUI on comfy-rust, as tested by the maintainer on an RTX 2060.
* It has not been run on a ComfyUI with ComfyUI-Steppe.
* comfy-rust's nodes have the same names, inputs, defaults and ranges as ComfyUI-Steppe's. The node chains the extension
  is written to send ran on an RTX 2060 over HTTP, sent by a script. See [Models](../../docs/MODELS.md#steppe).
