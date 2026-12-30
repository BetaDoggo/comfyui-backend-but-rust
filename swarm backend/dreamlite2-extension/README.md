# DreamLite2 for SwarmUI

A SwarmUI extension that generates with ByteDance's [DreamLite2](https://huggingface.co/ByteDance/DreamLite2) on the
**comfy-rust** backend: text to image, and with prompt images an edit or a composition of them. It is a 0.39B model with a
small text encoder and a tiny autoencoder. comfy-rust runs all of it in one node, `DreamLite2Generate`.

When the selected model is DreamLite2, the extension replaces SwarmUI's whole workflow (model loader, prompt encoding,
sampler, VAE decode) with that node and the save. It runs only on comfy-rust: ComfyUI has no node for this model.

## Install

1. Copy this folder into `SwarmUI/src/Extensions/`, then restart SwarmUI. It rebuilds with the extension.

   SwarmUI names each compiled extension after its folder's git commit and reuses it. So after changing the C# of an
   extension that isn't its own git repository, delete `SwarmUI/src/bin/extensions/SwarmExtensiondreamlite2-extension`
   before restarting.
2. Put the release's files in SwarmUI's model folders under these names. Base and Mobile share the last two:

   | In the release | In SwarmUI's `Models/` |
   |---|---|
   | `DreamLite2-mobile/transformer/diffusion_pytorch_model.safetensors` | `diffusion_models/DreamLite2/dreamlite2_mobile.safetensors` (774 MB) |
   | `DreamLite2-base/transformer/diffusion_pytorch_model.safetensors` | `diffusion_models/DreamLite2/dreamlite2_base.safetensors` (1.55 GB) |
   | `DreamLite2-mobile/text_encoder/model.safetensors` | `text_encoders/qwen3.5_0.8b.safetensors` (1.75 GB) |
   | `DreamLite2-mobile/vae/diffusion_pytorch_model.safetensors` | `VAE/DreamLite2/taef2.safetensors` (11 MB) |

   The text encoder and the autoencoder may be in any subfolder, but keep their file names: the extension finds them by
   name. The weights are under CC BY-NC 4.0, which doesn't allow commercial use.
3. Use comfy-rust built with the native engine, and enable its backend.

SwarmUI lists the models as **DreamLite2 Mobile** and **DreamLite2 Base**. The two have the same layers, so the extension
tells them apart by `mobile` or `base` in the file's name, and otherwise by type: bf16 is Mobile, f32 is Base. A file
SwarmUI read before the extension was installed keeps the class it was given then. Fix that by setting its architecture in
the model's metadata editor, or by resetting its metadata.

## Use

| | Mobile | Base |
|---|---|---|
| Steps | 4 | 20 |
| CFG Scale | not used | 7.5, or 4 for an edit |
| DreamLite2 Image CFG | not used | 1.5 |

SwarmUI doesn't set these for you: set **Steps** to 4 for Mobile.

* **Prompt**, and with Base a **Negative Prompt**. The model reads up to 300 tokens with its template; the rest is cut,
  as its own code does.
* **Width** and **Height**, multiples of 32. The model was trained at about 1 megapixel, from 1024x1024 to 512x2048.
* **Seed**, **Images** and **Batch Size**: images made one after another, each with the next seed.
* **Prompt images**, up to 8, in order: one is edited, several are combined ("place the lighthouse from the first image on
  the shore of the second image").
* **DreamLite2 Match Picture Shape**, on by default: an edit takes the trained size nearest the first picture's shape, and
  Width and Height aren't used. Turn it off to use them: the first picture is then stretched to that size.
* **DreamLite2 Image CFG**: a Base edit's guidance by its pictures. 1 drops the pass without the pictures, which takes
  about a third off the time.

Mobile is distilled to run without guidance, so CFG Scale and Image CFG do nothing there, whatever they are set to.
Anything else the model can't honour is refused with an error, not dropped:

* LoRAs and embeddings
* Prompt syntax SwarmUI leaves to the backend, such as `<break>`, `<segment>`, `<region>`, `<object>`, `<alternate>`,
  `<fromto>` and `<base>`/`<refiner>` sections
* A Sampler, Scheduler, Sigma Shift, Sigma Min, Sigma Max or Rho setting
* A negative prompt with Mobile, and a CFG Scale below 1 with Base
* Init images (use prompt images to edit), masks, and more than 8 prompt images
* The refiner and its upscale, ControlNet and variation seeds
* Image to video, Remove Background, SeedVR and RelayVSR, because the workflow ends at the save

The model preload (SwarmUI's load model action) sends `DreamLite2Load`, which loads the model without generating.

## Status

* Works in SwarmUI, per the maintainer, on an RTX 2060.
* The workflows it sends were run over HTTP on comfy-rust's native server on an RTX 2060: text to image, edits, a
  two-picture composition, the preload and a cancel.
* See [Models](../../docs/MODELS.md#dreamlite2) for times and how it compares with the model's own code.
