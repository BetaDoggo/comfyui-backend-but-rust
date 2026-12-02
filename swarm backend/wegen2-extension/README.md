# WeGen2 for SwarmUI

A SwarmUI extension that generates with WeChatCV's [WeGen2](https://huggingface.co/GrayShine/WeGen2) on the
**comfy-rust** backend: text to image, and with prompt images an edit or a composition of them. WeGen2 is a 61B
mixture-of-experts model (about 7B active a token) that draws in pixels with its own sampler, with no VAE or separate
text encoder. comfy-rust runs all of it in one node, `WeGen2ImageGenerate`.

When the selected model is WeGen2, the extension replaces SwarmUI's whole workflow (model loader, prompt encoding,
sampler, VAE decode) with that node and the save. It runs only on comfy-rust: ComfyUI has no node for this model.

## Install

1. Copy this folder into `SwarmUI/src/Extensions/`, then restart SwarmUI. It rebuilds with the extension.

   SwarmUI names each compiled extension after its folder's git commit and reuses it. So after changing the C# of an
   extension that isn't its own git repository, delete `SwarmUI/src/bin/extensions/SwarmExtensionwegen2-extension`
   before restarting.
2. Put `WeGen2-nvfp4.safetensors` in `diffusion_models/` (or `Stable-Diffusion/`). It is the file
   `tools/wegen2_convert.py` writes from the original BF16 shards, with the routed experts in nvfp4; a converted copy is
   at [HDiffusion/WeGen2-NVFP4](https://huggingface.co/HDiffusion/WeGen2-NVFP4). The original repository states no
   license for the weights.
3. Use comfy-rust built with the native engine. It needs about 40 GB of RAM for the file and a CUDA GPU. A
   1024x1024 image takes about 37 s on an RTX 5070. It always
   runs with flash attention, which keeps edits close to the model's own output.

The extension recognises the converted file as **WeGen2**. A file SwarmUI read before the extension was installed keeps
the class it was given then. Fix that by setting its architecture to **WeGen2** in the model's metadata editor, or by
resetting its metadata.

## Use

Pick the model and generate. For an edit or a composition, add prompt images in the order the prompt refers to them:
the model resizes each itself (to at most about 1 megapixel, sides multiples of 32), whatever the output size.

The model's own pipeline first rewrites every prompt with a separate Qwen3-VL-30B-A3B "prompt enhancer". comfy-rust
doesn't run it: the prompt goes to the model as written, so write it out in detail. The Expand Prompt extension can
help. These settings reach the model:

* **Prompt**. Quote text that must appear in the picture; for an edit, say what changes and what stays.
* **Width** and **Height**, multiples of 32. The model's default is 1024x1024.
* **Seed**, **Images**, and **Batch Size**: images made one after another, each with the next seed.
* **Steps**: Euler updates. The model's default is 49 (its own count is 50 schedule points, one more than the updates).
* **CFG Scale**: text guidance. The model uses 4, but SwarmUI starts at its own default, so set it. 1 turns guidance
  off and saves about a sixth of the time.
* **WeGen2 Image CFG**, in the WeGen2 group: an edit's guidance by its pictures, 1 (off) by default as in the model's
  own code. Above 1 it adds a third pass to every step.

The sampler, scheduler and schedule are the model's own. Anything else the model can't honour is refused with an error,
not dropped:

* A negative prompt: the model's unconditional branch is the prompt images without the text
* LoRAs and embeddings
* Prompt syntax SwarmUI leaves to the backend, such as `<break>`, `<segment>`, `<region>`, `<object>`, `<alternate>`,
  `<fromto>` and `<base>`/`<refiner>` sections
* A Sampler, Scheduler, Sigma Shift, Sigma Min, Sigma Max or Rho setting, and a CFG Scale below 1
* Init images (use prompt images to edit), masks, and more than 8 prompt images
* The refiner and its upscale, ControlNet and variation seeds
* Image to video, Remove Background, SeedVR and RelayVSR, because the workflow ends at the save

The model preload (SwarmUI's load model action) sends `WeGen2ImageLoad`, which loads the model without generating.

## Status

* Not yet tested in SwarmUI. The engine itself works from the CLI: text to image and an edit at 1024x1024.
* comfy-rust's `WeGen2ImageGenerate` and `WeGen2ImageLoad` nodes pass with the mock engine, prompt images included.
* The C# compiles against SwarmUI's build.
* See [Models](../../docs/MODELS.md#wegen2) for how it compares with the model's own code.
