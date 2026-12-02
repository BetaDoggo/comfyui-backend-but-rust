# Beers-CPT for SwarmUI

> It works, but isn't worth using: the model's pictures are weak, and 1024x1024 edits can come out as a black-and-white
> woodcut on comfy-rust where the model's own code makes a clean picture.

A SwarmUI extension that generates with ernie-research's [Beers-CPT](https://huggingface.co/ernie-research/Beers-CPT) on
the **comfy-rust** backend: text to image, and with prompt images an edit of them. One checkpoint holds a Qwen3-VL 4B
language model, its vision tower and the diffusion heads, and draws in pixels with its own sampler. comfy-rust runs all
of that in one node, `BeersImageGenerate`.

When the selected model is Beers-CPT, the extension replaces SwarmUI's whole workflow (model loader, prompt encoding,
sampler, VAE decode) with that node and the save. It runs only on comfy-rust: ComfyUI has no node for this model.

## Install

1. Copy this folder into `SwarmUI/src/Extensions/`, then restart SwarmUI. It rebuilds with the extension.

   SwarmUI names each compiled extension after its folder's git commit and reuses it. So after changing the C# of an
   extension that isn't its own git repository, delete `SwarmUI/src/bin/extensions/SwarmExtensionbeers-extension`
   before restarting.
2. Put the model's repository in `Stable-Diffusion/` as a folder, `Stable-Diffusion/Beers-CPT/`, with its two shards
   `model-00001-of-00002.safetensors` and `model-00002-of-00002.safetensors` as released (bf16, 9 GB). The model is
   under the Apache License 2.0.
3. Use comfy-rust built with the native engine.

SwarmUI lists both shards as models, and the extension recognises both as **Beers-CPT**: either one loads the pair. A
shard SwarmUI read before the extension was installed keeps the class it was given then. Fix that by setting its
architecture to **Beers-CPT** in the model's metadata editor, or by resetting its metadata.

## Use

Pick the model and generate. For an edit, add prompt images: the model resizes each itself, as its own image processor
does (to at most about 1 megapixel, sides multiples of 32), whatever the output size. These settings reach the model:

* **Prompt**, and **Negative Prompt**. An empty negative prompt is the model's own unconditional branch, which has no
  prompt at all.
* **Width** and **Height**, multiples of 32. The model card's default is 2048x2048.
* **Seed**, **Images**, and **Batch Size**: images made together, each with the next seed.
* **Steps**. The model's own default is 75.
* **CFG Scale**: text guidance. The model uses 4 for text to image and 6 for edits; 1 turns it off.
* **Sigma Shift**, if you turn it on. Without it, the model's own 3 for text to image and 6 for edits.
* **Beers Image CFG**, in the Beers-CPT group: an edit's guidance by its pictures, 1.25 by default as on the model card.
  1 drops the branch without the pictures, which saves a third of the time.
* **Beers Kappa** (advanced): how much the model's two-end-dense schedule gathers its steps at both ends, 0.35 by default.

The sampler and scheduler are the model's own. Anything else the model can't honour is refused with an error, not
dropped:

* LoRAs and embeddings
* Prompt syntax SwarmUI leaves to the backend, such as `<break>`, `<segment>`, `<region>`, `<object>`, `<alternate>`,
  `<fromto>` and `<base>`/`<refiner>` sections
* A Sampler, Scheduler, Sigma Min, Sigma Max or Rho setting, and a CFG Scale below 1
* Init images (use prompt images to edit), masks, and more than 8 prompt images
* The refiner and its upscale, ControlNet and variation seeds
* Image to video, Remove Background, SeedVR and RelayVSR, because the workflow ends at the save

The model preload (SwarmUI's load model action) sends `BeersImageLoad`, which loads the model without generating.

## Status

* It works in SwarmUI on comfy-rust, as tested by the maintainer, who doesn't find it worth using.
* comfy-rust's `BeersImageGenerate` and `BeersImageLoad` nodes pass with the mock engine, prompt images included.
* See [Models](../../docs/MODELS.md#beers-cpt) for how it compares with the model's own code.
