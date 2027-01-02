# Status

What works and what doesn't, by status and priority. One line a feature: its settings and limits are on the
page it links to, [Models](MODELS.md) unless another is named. The [support matrix](MODELS.md#support-matrix) has features
by model family, and [per-GPU support](per-gpu-support.md) has them by GPU.

* **Working:** runs on the real engine.
* **Experimental:** runs on the real engine, but isn't a support focus.
* **Doing:** partly done.
* **Plumbing:** the server accepts it and passes it on, but the engine doesn't run it.
* **Todo:** not started, or refused with an error.

> [!WARNING]
> Testing hasn't been as thorough as it could be. Expect some combinations of model, setting and GPU under **Working**
> to have bugs, and check the output before relying on one.

[COMPATIBILITY.md](../swarm%20backend/docs/COMPATIBILITY.md) answers a different question: whether the server accepts a
parameter. Its "Works" only means the server does, and this page is what counts.

## Working

### Server and engine

| Priority | Feature | Notes |
|---|---|---|
| P0 | ComfyUI's HTTP and websocket protocol, and graph execution | |
| P0 | SwarmUI backend connection and model folder scanning | |
| P1 | [Automatic checkpoint detection on the CLI](USAGE.md#model-family) | |
| P0 | Running beside a real ComfyUI backend | The first job isn't pinned without Exact Backend ID |
| P0 | Start script | [Server README](../swarm%20backend/README.md) |
| P0 | [New and existing SwarmUI installs with self-starting backend](../swarm%20backend/README.md#new-installation-and-updates) | |
| P1 | [Headless setup and optional FFmpeg installation](../swarm%20backend/README.md#unattended-installation-and-updates) | |
| P1 | [Model loader reuse](../swarm%20backend/README.md#freeing-memory) | |
| P1 | [SwarmUI backend updates and executable rollback](../swarm%20backend/README.md#updating-from-swarmui) | |
| P1 | [SwarmUI workflow validation and error suggestions](../swarm%20backend/README.md#compatibility-checks) | Dynamic inputs are checked during execution |
| P0 | [Generation progress, time estimates and cancellation](../swarm%20backend/README.md#progress-and-cancellation) | |
| P1 | [SwarmUI memory and GPU settings](../swarm%20backend/README.md#launcher-settings) | |
| P0 | Low-memory block streaming | |
| P1 | [ComfyUI memory management](TECHNICAL_OVERVIEW.md#comfyui-memory-management) | |
| P1 | Lazy offloading and `--max-pinned-ram` | |
| P1 | [Free VRAM and automatic release on idle or allocation failure](../swarm%20backend/README.md#freeing-memory) | |
| P0 | Fused int8 on Turing | RTX 20-series |
| P1 | [Turing fp16 shortcuts](MODELS.md#fp16-shortcuts-on-an-rtx-20-series) | RTX 20-series |
| P1 | [GPU calibration from SwarmUI or CLI](../swarm%20backend/README.md#gpu-calibration) | |
| P1 | [Text generation](MODELS.md#text-generation) with the Qwen3-VL encoders, Expand Prompt and Text Chat | [Expand Prompt extension](../swarm%20backend/promptexpand-extension/README.md) |
| P1 | Text generation with Qwen3.5 9B | |
| P1 | [TIPO v2.1](MODELS.md#tipo) | |
| P2 | [Comfy Workflow tab](../swarm%20backend/README.md#comfy-workflow-tab) | |

### Sampling and shared features

| Priority | Feature | Notes |
|---|---|---|
| P0 | [Samplers](USAGE.md#samplers) and schedulers | `ltxv-image` is refused |
| P0 | `ab3` sampler | |
| P0 | CFG and negative prompts | |
| P0 | [Batch size](MODELS.md#batches) | |
| P0 | [Init images, refiners and inpainting](MODELS.md#shared-features) | Refused on MiniMax H3 |
| P0 | [LoRAs](USAGE.md#loras) in ComfyUI's formats | [Which models refuse them](USAGE.md#loras) |
| P0 | Text encoder LoRAs | [Which models refuse them](USAGE.md#loras) |
| P1 | [VAE tiling](MODELS.md#shared-features) | |
| P1 | Live previews | Need `--live-previews`. H3 shows its first frame only |
| P1 | Conditioning multipliers, Zero Negative | |
| P2 | Rescale, Renorm, CFG Zero Star and TCFG | Rescale is refused on SD 1.x and SDXL, and all four on MiniMax H3 |
| P2 | Sigma Min, Sigma Max and Rho | |
| P0 | [Latent operations](MODELS.md#shared-features) | Video and audio latents are refused |
| P1 | `<alternate>`, `<fromto>`, `<region>`, `<object>`, timestep ranges | By family: [support matrix](MODELS.md#support-matrix) |
| P1 | `<weight>` on Krea 2 and Qwen Image 2.1, `<break>` on Anima and Qwen Image 2.1 | |
| P1 | Model Attention Backend | |
| P1 | Mask and image nodes | Crop, scale, blur, grow, threshold and composite |
| P1 | Use Inpainting Encode | |

### Image models

| Priority | Feature | Notes |
|---|---|---|
| P0 | [Krea 2](MODELS.md#krea-2) Turbo | |
| P1 | Krea 2: Variation Seed, Sigma Shift, `<break>` | |
| P2 | Krea 2: [prompt images and reference latents](MODELS.md#reference-images) | |
| P0 | [Anima](MODELS.md#anima), with prompt weights, batches, Sigma Shift and CFG | |
| P1 | [ComfyUI's quantized, fp8 and float formats](MODELS.md#file-formats), mixed layer by layer | |
| P0 | [Anima-Gem-2.9B](MODELS.md#anima-gem-29b), and 28-block LoRAs on it | |
| P1 | [SnapRef](MODELS.md#snapref) | |
| P1 | [Refrain](MODELS.md#refrain) | |
| P1 | [MOSS Image](MODELS.md#moss-image) | |
| P1 | MOSS Image: `<weight>` and `<break>` | |
| P1 | [MOSS-TARD](MODELS.md#moss-tard) | |
| P1 | [SnapRef Moss](MODELS.md#snapref-moss) | |
| P1 | [Bounding boxes](../swarm%20backend/yabbe-extension/README.md) (YABBE) | |
| P1 | [Qwen Image 2.1](MODELS.md#qwen-image-21): text to image, edits and LoRAs | |
| P1 | [Ming-Image 0.2 Design](MODELS.md#ming-image) | |
| P1 | [SenseNova U1.6](MODELS.md#sensenova-u16) | |
| P1 | [SD 1.x and SDXL](MODELS.md#sd-1x-and-sdxl) | |
| P1 | [MiniMax-H3-Image](MODELS.md#minimax-h3-image) text to image | |
| P1 | MiniMax-H3-Image edits | |
| P1 | [Ideogram 4.6](MODELS.md#ideogram-46): text to image, edits, Magic Prompt | |
| P1 | [Z-Image](MODELS.md#z-image), Turbo and base | |
| P1 | [FLUX.1 dev and Kontext](MODELS.md#flux1-and-kontext): text to image and edits | |
| P1 | [Chroma](MODELS.md#chroma) | |
| P1 | [FLUX.2 klein](MODELS.md#flux2-klein): text to image and edits | |
| P1 | [FLUX.2 dev](MODELS.md#flux2-dev) | Slow |
| P1 | [Qwen-Image and Qwen-Image-Edit](MODELS.md#qwen-image-and-qwen-image-edit) | |
| P1 | [Stable Diffusion 3.5 Medium](MODELS.md#stable-diffusion-35-medium) | |
| P1 | [FLUX.3 Image klein](MODELS.md#flux3-image-klein): text to image and edits | |
| P3 | Anima [FP4 weights](MODELS.md#fp4-weights-test) (test) | RTX 50-series only. Clearly worse pictures than int8 |
| P3 | Anima [FP4 attention](MODELS.md#fp4-attention-test) (test) | RTX 50-series only |

### Video

| Priority | Feature | Notes |
|---|---|---|
| P1 | [MiniMax H3](MODELS.md#minimax-h3) text to video with audio | `w6a8`, and int8 ConvRot files such as Singularity ref2va v3 |
| P1 | H3 [first and last frames, reference pictures and videos](MODELS.md#reference-pictures-and-keyframes) | |
| P1 | H3 reference video soundtracks | |
| P1 | H3 [Video Context Window](MODELS.md#context-windows) | |
| P1 | H3 single image mode, `<weight>`, Variation Seed | |
| P2 | [NVFP4 H3 checkpoint](MODELS.md#minimax-h3) | |
| P1 | [pi-H3](MODELS.md#pi-h3) 2- and 4-step adapters | |
| P1 | [HyperFlow H3 Flash](MODELS.md#hyperflow-h3-flash) reference to video (`ref2va`) | |
| P3 | H3 [sparse attention](MODELS.md#sparse-attention): Sol-Attn and top-k | VSA is refused |
| P3 | H3 [Sol³](MODELS.md#sol³) | |
| P1 | H3 [Spark](MODELS.md#spark) | |
| P2 | H3 [RIFLEx](MODELS.md#riflex) | |
| P1 | [Long Video tab](../swarm%20backend/longvideo-extension/README.md) | |
| P1 | HyperFlow H3 Flash text to video (`fl2va`) | |
| P1 | H3 `--prune-refs` and `--ref-kv-refresh` | Not byte-identical. See [MiniMax H3](MODELS.md#reference-pictures-and-keyframes) |
| P1 | [LTX 2.5](MODELS.md#ltx-25) distilled: text and a first picture to video with sound | LoRAs, last frames and the latent upscaler are refused |
| P1 | Video and audio output formats | mp4, webm, mov, gif and audio files |

### 3D

| Priority | Feature | Notes |
|---|---|---|
| P1 | [Pixal3D](MODELS.md#pixal3d) and [BiRefNet background removal](MODELS.md#background-removal-birefnet) | |
| P1 | [Idol](MODELS.md#triposplat-and-idol) (TripoSplat) | |
| P1 | [Pixal3D tab](../swarm%20backend/pixal3d-extension/README.md) | |

### Upscaling and restoration

| Priority | Feature | Notes |
|---|---|---|
| P1 | [SeedVR2](MODELS.md#seedvr2) 3B: pictures, clips and Split Latent | |
| P1 | [RelayVSR](MODELS.md#relayvsr) x2 and x4 | |
| P1 | [Steppe](MODELS.md#steppe) latent upscaling and translation | The video upscalers are refused |
| P1 | [ESRGAN](MODELS.md#esrgan) | RGB RRDBNet safetensors only |
| P1 | [RTX Video Super Resolution](MODELS.md#rtx-video-super-resolution) | TrueHDR and frame generation aren't ported |

## Experimental

These models run, but they aren't a support focus: problems with them may not get fixed, and new
features may skip them.

| Model | Notes |
|---|---|
| [Nemotron-Labs-Image](MODELS.md#nemotron-labs-image) | |
| [DreamLite2](MODELS.md#dreamlite2) Base and Mobile | |
| [Beers-CPT](MODELS.md#beers-cpt) | Not worth using |
| [WeGen2](MODELS.md#wegen2) | Needs an RTX 30-series or newer |
| [MAGI-2](MODELS.md#magi-2) cut to one set of experts | Switched off, as it isn't worth using. The whole model is refused |

## Doing

| Priority | Feature | Notes |
|---|---|---|
| P0 | Routing each model to its engine | One engine serves every native family, picked from the checkpoint's keys. Others need a real router |
| P0 | Dynamic VRAM offloading | Krea 2 can run slower after ComfyUI has used the GPU |

## Plumbing

| Priority | Feature | Notes |
|---|---|---|
| P1 | ControlNet One, Two and Three | |
| P1 | `<segment:text>` | Needs a CLIPSeg model |
| P1 | `<segment:yolo-...>` | Needs YOLOv8 inference |
| P1 | EasyCache | Needs step-output reuse in the sampler |
| P2 | Generic `custom_node` route | |
| P2 | Unsampler Prompt | |
| P2 | Seamless Tileable | Needs circular padding in the model and VAE |
| P2 | Style models and CLIP Vision | Need a CLIP Vision encoder |
| P2 | Use Reference Only | |
| P2 | GLIGEN | |
| P2 | IP-Adapter | Generic route only |
| P2 | Remove Background | `SwarmRemBg` uses rembg, which the engine doesn't run |
| P2 | Attention guidance: SAG, PAG and NAG | |
| P2 | FreeU | UNet models only |
| P2 | Video workflow: frames, swap, extend, boomerang, trim, end image | |
| P3 | HyperTile | |
| P3 | ControlNet preprocessors, SAM2, Dynamic Thresholding, TeaCache, RIFE and FILM | Generic route only |

## Todo

| Priority | Feature | Notes |
|---|---|---|
| P1 | LoRA hooks, and `<embed>` in prompts | Refused |
| P2 | GGUF files | Refused |
| P1 | MOSS Image reference images | Need Qwen3.5's vision encoder and reference tokens. The edit LoRA loads but has no image input |
| P1 | Ming-Image edits | Refused |
| P1 | SD 1.x and SDXL: embeddings, other checkpoints | [What is refused](MODELS.md#sd-1x-and-sdxl) |
| P2 | RescaleCFG on SD 1.x and SDXL | Only its flow branch is ported |
| P1 | Anima's and MOSS Image's small output gaps to ComfyUI | bf16 rounding |
| P2 | SeedVR2: 7B models, `pidmodel-*` upscaling | [What is missing](MODELS.md#what-seedvr2-is-missing-here) |
| P2 | Steppe's video upscalers | Refused. They run on ComfyUI through the same extension |
| P2 | Tiled sampling | SwarmUI's Tile Sample and refiner tiling |
| P2 | Stable Diffusion 3.5 Large, Qwen-Image-Layered | Refused |
| P2 | FLUX.1 Fill, Canny, Depth and Redux | Refused |
| P2 | Anima LLLite ControlNet | Needs patch hooks inside the blocks |
| P3 | Wan, older LTX-V, Hunyuan and other video models | Their stock nodes only reach the mock |
| P3 | Text to audio: ACE-Step, YuE and MiniMax Music | |
