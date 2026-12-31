# Pixal3D for SwarmUI

A SwarmUI extension that adds a **Pixal3D** tab: drop in a photo of an object, and get a 3D model to orbit in the page
and download. Two models are offered:

* **Pixal3D** makes a vertex-coloured mesh (GLB).
* **Idol** (Comfy-Org's fine-tune of TripoSplat) makes a 3D gaussian splat (PLY).

A photo without a transparent background is cut out first with BiRefNet.

It runs on **comfy-rust**, or on a **ComfyUI self-start backend** new enough to have the Pixal3D and TripoSplat nodes.
Restart that backend after installing.

## Install

1. Copy (or clone) this folder into `SwarmUI/src/Extensions/`, then restart SwarmUI. It rebuilds with the extension.
   After updating it, delete `SwarmUI/src/bin/extensions/SwarmExtensionpixal3d-extension` before restarting.
2. Download the Pixal3D files from [Comfy-Org/Pixal3D](https://huggingface.co/Comfy-Org/Pixal3D) into your model folders:

| Folder | File |
|---|---|
| `diffusion_models/` | `pixal3d_int8_convrot.safetensors` (comfy-rust runs only this one), or `pixal3d_bf16.safetensors` on ComfyUI |
| `clip_vision/` | `dino_v3_L_naf_fp32.safetensors` |
| `VAE/` | `trellis_2_shape_vae_bf16.safetensors`, `trellis_2_texture_vae_bf16.safetensors` |
| `background_removal/` | `birefnet.safetensors` from [Comfy-Org/BiRefNet](https://huggingface.co/Comfy-Org/BiRefNet), only for images without transparency |

For Idol, download these from [Comfy-Org/Idol](https://huggingface.co/Comfy-Org/Idol):

| Folder | File |
|---|---|
| `diffusion_models/` | `idol_fp16.safetensors` |
| `clip_vision/` | `dino_v3_vit_h_bf16.safetensors` |
| `VAE/` | `flux2-vae.safetensors` (the one MOSS Image and Flux 2 use), `idol_decoder_fp16.safetensors` |

TripoSplat's own checkpoint uses the same nodes and slots.

Subfolders are fine; the tab picks the files by name and lists them all under Advanced.

## Use

* Choose a **Model**, then drop an image on the tab, click to choose a file, or paste one with Ctrl+V.
* A **transparent background** is the object's mask. Without one, **Remove background** cuts the object out first.
* Pixal3D:
  * **Field of view** is the photo's horizontal field of view. 49 degrees suits most photos.
  * **Resolution** sets the detail. 1024 takes about 40 s on an RTX 5070 with comfy-rust, and 1536 about 110 s.
  * **Max triangles** simplifies the mesh. 0 keeps it all, about 16 million triangles at 1536.
* Idol: **Gaussians** sets the splat's density. More than 262144 adds no detail.

Models are saved to your output folder under `pixal3d/<date>/`, as `.glb` or `.ply`.

## License

GPL-3.0, like the repository it comes from.
