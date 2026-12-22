# MOSS-TARD for SwarmUI

This extension adds MOSS-TARD to SwarmUI's **Generate** tab and bundles the MIT-licensed
[ComfyUI-MossTard](https://github.com/GumGum10/ComfyUI-MossTard) nodes under `ComfyNodes/SwarmMossTard`.
SwarmUI automatically loads these nodes in a self-starting Python ComfyUI backend. It also supports comfy-rust.
For standalone ComfyUI or a separately managed backend, copy `ComfyNodes/SwarmMossTard` into that backend's
`custom_nodes` directory and restart it. Remove any separate installation of ComfyUI-MossTard from that backend's
custom node search paths to avoid registering duplicate node classes and web routes.

1. Install this directory under SwarmUI's `src/Extensions/moss-tard-extension` and restart SwarmUI.
2. Make a [MOSS-TARD BF16 or INT8 ConvRot checkpoint](https://huggingface.co/lylogummy/MOSS-TARD-v1) available
   in SwarmUI's `Stable-diffusion` folder (ComfyUI's `checkpoints`) or in `diffusion_models`. Use the MOSS Image
   Qwen3.5-9B text encoder in `clip` and the Flux 2 VAE in `VAE`.
3. Select the checkpoint in Generate and enter artist triggers with the scene, for example
   `no humans, scenery, a stone lighthouse on a cliff, (@wlop:0.8), by mika pikazo`.
4. In **MOSS-TARD**, use **Strength** to adjust the engrams and **Mix** to select `concat` or `blend`. For a different
   MOSS Image checkpoint, put the standalone engram file in the backend's `embeddings` directory and enter its filename
   in **MOSS-TARD Engram File**.

The Python backend uses the upstream artist matcher through ComfyUI's stock text encoder. Its SwarmUI route supports
plain positive and negative prompts, artist weights and mixes. It refuses Swarm prompt schedules, image-conditioned text
and scheduled LoRAs. The native backend uses the engine's own matcher. See [native usage](../../docs/USAGE.md#command-line-flags).

MOSS-TARD is by [LyloGummy](https://civitai.com/models/3083491).
