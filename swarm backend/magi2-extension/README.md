# MAGI-2 for SwarmUI

> **Experimental, and not worth using.** Only one fixed set of the model's experts is kept, and clips come out as a coloured
> haze. Problems with it may not get fixed. The engine refuses it unless it's
> [switched on](../../docs/MODELS.md#magi-2).

A SwarmUI extension that makes video with sound with
[MAGI-2](https://huggingface.co/JonathanColetti/MAGI-2-ComfyUI-Turbo) on the **comfy-rust** backend, from a file that
`tools/magi2_prune.py` cuts down to one set of experts. It doesn't run the whole model: use the authors' ComfyUI nodes for that.

## Install

1. Copy this folder into `SwarmUI/src/Extensions/`, then restart SwarmUI. It rebuilds with the extension.

   After updating it, delete `SwarmUI/src/bin/extensions/SwarmExtensionmagi2-extension` before restarting. If a MAGI-2 file
   was there before the extension could read it and asks for its own workflow, set its date to now (`touch -h` on a link) so
   that SwarmUI looks at it again.
2. Write the model into `Stable-Diffusion/` (or `diffusion_models/`). Only the parts it keeps are fetched:

   ```bash
   python tools/magi2_prune.py magi2_one_set_27b.safetensors
   ```

   For 32 experts a head instead of 8, a 23.8 GB file, see [MAGI-2](../../docs/MODELS.md#magi-2).
3. Add these from [the model's repository](https://huggingface.co/JonathanColetti/MAGI-2-ComfyUI-Turbo), under these names:

   | File | Folder |
   |---|---|
   | `qwen3.5_27b_w4a8_int.safetensors` | `text_encoders/` or `clip/` |
   | `magi2_video_vae.safetensors`, `magi2_audio_vae.safetensors` | `VAE/` |
   | `magi2_dmd2_v3_4-6step_WIP_g0042.safetensors`, the turbo LoRA | `Lora/`, optional |
4. Use comfy-rust built with the native engine. It uses about 12 GB of page-locked RAM, or less with
   `--max-pinned-ram`.

MAGI-2 is under the MAGI Model Community License, for non-commercial use only.

## Use

Pick the model and generate. These settings reach it:

* **Prompt**, **Width** and **Height** (multiples of 16), **Seed** and **Images**.
* **Steps**: 16, or 8 with the turbo LoRA.
* One **LoRA** and its weight.
* **MAGI-2 Frames** and **MAGI-2 FPS** (12.5 or 25), in the MAGI-2 group. Frames are rounded up to a multiple of 4 plus 1, or
  plus 2 at 25 fps.
* **MAGI-2 Video Shift** and **MAGI-2 Audio Shift**, advanced: the two schedules, 7 and 3 by default.
* **Video Format**.

CFG Scale does nothing: the model runs without guidance. These are refused:

* A negative prompt
* Init images, prompt images, masks and image to video
* More than one LoRA, and embeddings
* `<break>`, `<segment>`, `<region>`, `<object>` and other prompt sections
* A Sampler, Scheduler, Sigma Shift, Sigma Min, Sigma Max or Rho setting
* A Batch Size above 1, ControlNet and variation seeds
* The refiner and its upscale, Remove Background, SeedVR and RelayVSR
