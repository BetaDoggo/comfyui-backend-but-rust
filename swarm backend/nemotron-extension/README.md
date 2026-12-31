# Nemotron-Labs-Image for SwarmUI

> **Experimental.** Nemotron-Labs-Image isn't a support focus: problems with it may not get fixed, and new features may skip it.

A SwarmUI extension that generates with NVIDIA's [Nemotron-Labs-Image 30B-A3B](https://huggingface.co/nvidia/Nemotron-Labs-Image-30B-A3B)
on the **comfy-rust** backend.

It runs only on comfy-rust: ComfyUI has no node for this model.

## Install

1. Copy this folder into `SwarmUI/src/Extensions/`, then restart SwarmUI. It rebuilds with the extension.

   After updating it, delete `SwarmUI/src/bin/extensions/SwarmExtensionnemotron-extension` before restarting.
2. Put `Nemotron-Labs-Image-30B-A3B-nvfp4.safetensors` in `diffusion_models/` (or `Stable-Diffusion/`). It is the
   single file `tools/nemotron_image_convert.py` writes; a converted copy is at
   [HDiffusion/Nemotron-Labs-Image-30B-A3B-NVFP4](https://huggingface.co/HDiffusion/Nemotron-Labs-Image-30B-A3B-NVFP4).
   Both are under NVIDIA's non-commercial license.
3. Use comfy-rust built with the native engine. It needs about 17 GB of free RAM for the model's experts.

SwarmUI lists the file as **Nemotron-Labs-Image**. A file SwarmUI read before the extension was installed keeps the class it was given then. Fix
that by setting its architecture to **Nemotron-Labs-Image** in the model's metadata editor, or by resetting its
metadata.

## Use

Pick the model and generate. These settings reach the model:

* **Prompt**.
* **Width** and **Height**, multiples of 16. The model card's sizes are 1024x1024, 1184x880, 1248x832 and 880x1184.
* **Seed**, and **Images**, each with the next seed.
* **Batch Size**, 1 to 8 images sampled together. Two take about 1.4 times as long as one.
* **Nemotron Temperature**, in the Nemotron-Labs-Image group: 0.9 by default, as on the model card. 0 always takes the
  likeliest token.

Steps, CFG, sampler and scheduler don't apply, and are left out. These are refused:

* LoRAs and embeddings
* A negative prompt
* `<break>`, `<segment>`, `<region>`, `<object>` and other prompt sections
* Init images, masks and prompt images
* The refiner and its upscale, ControlNet and variation seeds
* Image to video, Remove Background, SeedVR and RelayVSR

The model chooses its own size, and comfy-rust refuses the image if that isn't the size you asked for. This happens at
512x512. On an RTX 5070 one 1024x1024 image takes about 99 s.
