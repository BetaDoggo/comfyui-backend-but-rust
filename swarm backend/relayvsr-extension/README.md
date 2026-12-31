# RelayVSR for SwarmUI

A SwarmUI extension that adds a **RelayVSR** parameter group. When it's on, the finished video (or picture) is upscaled
by 2 or 4 with Comfy-Org's [RelayVSR](https://huggingface.co/Comfy-Org/RelayVSR). It runs on **comfy-rust**, with the int8
ConvRot files only, or on a **ComfyUI** new enough to have RelayVSR.

## Install

1. Copy this folder into `SwarmUI/src/Extensions/`, then restart SwarmUI. It rebuilds with the extension.

   After updating it, delete `SwarmUI/src/bin/extensions/SwarmExtensionrelayvsr-extension` before restarting.
2. Download the files of the factor you want from [Comfy-Org/RelayVSR](https://huggingface.co/Comfy-Org/RelayVSR):

| Folder | x2 | x4 |
|---|---|---|
| `diffusion_models/` | `relayvsr_x2_lightx2v_int8_convrot.safetensors` | `relayvsr_x4_int8_convrot.safetensors` |
| `VAE/` | `relayvsr_flash_vae_x2_fp32.safetensors` | `relayvsr_flash_vae_x4_fp32.safetensors` |

   Subfolders are fine.

A file SwarmUI read before the extension was installed keeps the class it was given then. Fix that by
setting its architecture to **RelayVSR** in the model's metadata editor, or by resetting its metadata.

## Use

* **RelayVSR Model** turns the stage on. The file sets the factor.
* **RelayVSR Decoder** is the Flash decoder of the same factor. **Automatic** picks the one whose file name has the
  model's `x2` or `x4`.
* **RelayVSR Detail** scales what the decoder adds to a plain bicubic upscale of each frame. 1 is the model's full
  output, 0 is bicubic.

The stage runs after SeedVR and before the video is trimmed and saved. With Save Intermediate Images on, the frames before the upscale are saved too.
