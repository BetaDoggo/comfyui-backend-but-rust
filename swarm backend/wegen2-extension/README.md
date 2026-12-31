# WeGen2 for SwarmUI

> **Experimental.** WeGen2 isn't a support focus: problems with it may not get fixed, and new features may skip it.

A SwarmUI extension that generates with WeChatCV's [WeGen2](https://huggingface.co/GrayShine/WeGen2) on the
**comfy-rust** backend: text to image, and with prompt images an edit or a composition of them. WeGen2 is a 61B
mixture-of-experts model (about 7B active a token) that draws in pixels with its own sampler, with no VAE or separate
text encoder.

It runs only on comfy-rust: ComfyUI has no node for this model.

## Install

1. Copy this folder into `SwarmUI/src/Extensions/`, then restart SwarmUI. It rebuilds with the extension.

   After updating it, delete `SwarmUI/src/bin/extensions/SwarmExtensionwegen2-extension` before restarting.
2. Put `WeGen2-nvfp4.safetensors` in `diffusion_models/` (or `Stable-Diffusion/`). It is the file
   `tools/wegen2_convert.py` writes from the original BF16 shards, with the routed experts in nvfp4; a converted copy is
   at [HDiffusion/WeGen2-NVFP4](https://huggingface.co/HDiffusion/WeGen2-NVFP4). The original repository states no
   license for the weights.
3. Use comfy-rust built with the native engine. It needs about 40 GB of RAM for the file and a CUDA GPU. A
   1024x1024 image takes about 37 s on an RTX 5070.

The extension recognises the converted file as **WeGen2**. A file SwarmUI read before the extension was installed keeps
the class it was given then. Fix that by setting its architecture to **WeGen2** in the model's metadata editor, or by
resetting its metadata.

## Use

Pick the model and generate. For an edit or a composition, add prompt images in the order the prompt refers to them:
the model resizes each itself (to at most about 1 megapixel, sides multiples of 32), whatever the output size.

The model's authors rewrite every prompt with another model first. comfy-rust doesn't, so write prompts out in detail. The Expand Prompt extension can
help. These settings reach the model:

* **Prompt**. Quote text that must appear in the picture; for an edit, say what changes and what stays.
* **Width** and **Height**, multiples of 32. The model's default is 1024x1024.
* **Seed**, **Images**, and **Batch Size**: images made one after another, each with the next seed.
* **Steps**. The model's default is 49.
* **CFG Scale**: text guidance. The model uses 4, but SwarmUI starts at its own default, so set it. 1 turns guidance
  off and saves about a sixth of the time.
* **WeGen2 Image CFG**, in the WeGen2 group: an edit's guidance by its pictures, 1 (off) by default as in the model's
  own code. Above 1 it adds a third pass to every step.

The sampler, scheduler and schedule are the model's own. These are refused:

* A negative prompt
* LoRAs and embeddings
* `<break>`, `<segment>`, `<region>`, `<object>` and other prompt sections
* A Sampler, Scheduler, Sigma Shift, Sigma Min, Sigma Max or Rho setting, and a CFG Scale below 1
* Init images (use prompt images to edit), masks, and more than 8 prompt images
* The refiner and its upscale, ControlNet and variation seeds
* Image to video, Remove Background, SeedVR and RelayVSR
