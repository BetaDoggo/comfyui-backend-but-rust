# Engine input mapping

What SwarmUI sends for each model, and what it becomes in the engine API. This is the contract, not a status report:
[STATUS](../../docs/STATUS.md) says what the native engine does with it, and [COMPATIBILITY.md](COMPATIBILITY.md) lists
every SwarmUI parameter with the nodes it uses. To add a model, see [ADDING_MODELS.md](ADDING_MODELS.md).

`crates/comfy-server/tests/fixtures/` holds an example graph for most models.

## How the layers fit

```
SwarmUI ──HTTP/WS (ComfyUI API)──▶ comfy-server ──typed requests──▶ Engine
          node graph JSON           validates, walks the graph,      load_*, encode_text, sample,
                                    does the pure-data nodes          vae_decode, ...
```

The server turns every node into one of two things:

* **An engine call**, for loading, encoding, sampling and decoding. These are the methods of the
  [`Engine`](../crates/engine-api/src/engine.rs) trait, each with a request struct from
  [`requests.rs`](../crates/engine-api/src/requests.rs). Methods with a default return "unsupported", which SwarmUI shows
  only when someone uses that feature.
* **Bookkeeping**: LoRAs, sigma shift, reference latents, masks, image resizing. These become data on the handles
  (`ModelHandle.patches`, `CondEntry.meta`), and the engine sees the finished recipe when it samples.

Nodes the server has no version of go through `Engine::custom_node`, if `Engine::supports_custom_node` claims the class.
`refuses_node` and `refuses_option` tell the node editor what to hide.

## Parameters every model shares

| SwarmUI | Node | Engine sees |
|---|---|---|
| Prompts | `CLIPTextEncode`, or `SwarmTextEncodeAdvanced` | `TextEncodeMode::Plain` or `Swarm`, with SwarmUI's prompt syntax parsed |
| Size, Batch Size | An `Empty*Latent*` node | `EmptyLatentRequest` |
| Steps, CFG, seed, sampler, scheduler, Variation Seed, sigma limits | `SwarmKSampler` | `SampleRequest` |
| Init Image, Creativity | `VAEEncode`, `start_at_step` | `vae_encode`, `SampleRequest.start_at_step` |
| Sigma Shift | `ModelSamplingFlux`, `ModelSamplingAuraFlow` or the family's own | A `ModelPatch` for it |
| LoRAs | `LoraLoader`, or `LoraLoaderModelOnly` where SwarmUI doesn't patch the text encoder | `ModelPatch::Lora`, `TextEncoderPatch::Lora` |
| Guidance options (Rescale, Renorm, Zero Star, TCFG, SAG, PAG, NAG, FreeU) | One patch node each | A `ModelPatch` of the same name, in graph order |
| Model Attention Backend | `ModelAttentionBackend` | `ModelPatch::AttentionBackend`, one of `EngineInfo::attention_backends` |
| CLIP Stop At Layer | `CLIPSetLastLayer` | `TextEncoderPatch::StopAtLayer` |
| Nothing: always set on Chroma | `T5TokenizerOptions` | `TextEncoderPatch::T5Length` |
| `<region:>`, `<object:>` | Mask nodes, `ConditioningSetMask` | A `CondEntry` per region with `CondMeta.mask` |
| Mask Image and its options | `SwarmMask*`, `SetLatentNoiseMask` | `Latent.noise_mask` |
| Use Inpainting Encode | `InpaintModelConditioning` | `CondMeta.inpaint` |
| ControlNets | `ControlNetApplyAdvanced` | `CondMeta.controls` |
| Refiner Upscale Method | `ImageUpscaleWithModel`, `LatentUpscaleBy` | `Engine::upscale_image`, `Engine::latent_op` |
| `<segment:>`, Remove Background | `SwarmClipSeg`, `SwarmYoloDetection`, `SwarmRemBg` | `Engine::segment`, `Engine::remove_background` |

* "Images: N" is N separate prompts with consecutive seeds. Only Batch Size raises `batch_size`.
* SwarmUI loads a model for the first time with its own small workflow, which reaches `Engine::warmup`.
* `ModelAttentionBackend` always offers `pytorch attention`, which the server turns into the engine's first backend.

## What each model gets

| Model | Text encoder, `CLIPLoader` type | VAE | Latent node | Sampler, scheduler |
|---|---|---|---|---|
| Krea 2 | `qwen3vl_4b`, `krea2` | Qwen-Image | `EmptySD3LatentImage` | `euler`, `simple` |
| Anima | `qwen_3_600m`, `stable_diffusion` | Qwen-Image | `EmptySD3LatentImage` | `er_sde`, `simple` |
| MOSS Image | `qwen3.5_9b_int8_convrot`, `moss_image` | Flux 2 | `EmptyFlux2LatentImage` | `euler`, `simple` |
| Qwen Image 2.1 | `qwen3vl_8b_int8_convrot`, `qwen_image` | Qwen Image 2.1, RGBA | `EmptyLatentImage` at half size | `euler`, `simple` |
| Ming-Image | `ming_image_0.1_ling_mini_2.0_int8_convrot`, `qwen_image` | Ming-Image, RGBA | `EmptySD3LatentImage` | `euler`, `simple` |
| Ideogram 4.6 | `qwen3vl_8b`, `ideogram4` | Flux 2 | `EmptyFlux2LatentImage` | `euler`, `ideogram4` |
| Z-Image | `qwen_3_4b`, `lumina2` | FLUX.1 | `EmptySD3LatentImage` | `euler`, `simple` |
| FLUX.1, Kontext | `t5xxl` and `clip_l`, `DualCLIPLoader` type `flux` | FLUX.1 | `EmptySD3LatentImage` | `euler`, `simple` |
| Chroma | `t5xxl`, `chroma`, then `T5TokenizerOptions` | FLUX.1 | `EmptySD3LatentImage` | `euler`, `beta` |
| FLUX.2 klein | `qwen_3_4b` or `qwen_3_8b`, `flux2` | Flux 2 | `EmptyFlux2LatentImage` | `euler`, `flux2` |
| FLUX.2 dev | `mistral_3_small_flux2`, `flux2` | Flux 2 | `EmptyFlux2LatentImage` | `euler`, `flux2` |
| FLUX.3 | `qwen3vl_4b`, `flux3` | Flux 2 | `EmptyFlux2LatentImage` | `er_sde`, `simple` |
| MiniMax H3 | `qwen3vl_32b_minimax_h3_nvfp4_awq`, `minimax` | Two: video and audio | `SwarmEmptyMiniMaxH3LatentAV` | `res_multistep`, `simple` |
| SenseNova U1.6 | In the checkpoint | `pixel_space` | `EmptyHiDreamO1LatentImage` | `euler`, `normal` |
| Qwen-Image, Qwen-Image-Edit | `qwen_2.5_vl_7b_fp8_scaled`, `qwen_image` | Qwen-Image | `EmptySD3LatentImage` | `euler`, `simple` |
| SD 3.5 | `TripleCLIPLoader`, or in the checkpoint | SD 3.5, or in the checkpoint | `EmptySD3LatentImage` | `euler`, `normal` |
| SD 1.x, SDXL | In the checkpoint | In the checkpoint | `EmptyLatentImage` | - |

Models come through `UNETLoader`, or `CheckpointLoaderSimple` for any file in `Stable-diffusion/`.

### Krea 2

* Prompts always use `SwarmTextEncodeAdvanced` with `llama_template = "krea2"`.
* `SwarmAttnTokenWeights`, on by default, asks for prompt weights inside attention (`ModelPatch::AttnTokenWeights`).
* Prompt Images arrive as `images` on the text encode. Enable Reference Latents adds a `VAEEncode` and `ReferenceLatent`
  for each, with `FluxKontextMultiReferenceLatentMethod`.

### Anima

* SwarmUI turns `(word:1.2)` into `<weight[1.2]:word>`, and then uses `SwarmTextEncodeAdvanced` instead of
  `CLIPTextEncode`.
* The SwarmUI-SnapRef extension sends `SnapRef` or `SnapRefMixSockets`, the SwarmUI-BrokeAnimaStyleReference extension
  `BrokeAnimaStyleReference`, and the [Refrain extension](../refrain-extension/README.md) `RefrainSwarmLoader`,
  `RefrainImages` and `RefrainPlacement`. The prompt images then don't reach the text encoder.

### MOSS Image

* Prompts arrive with `llama_template = "krea2"`, which only applies when there are pictures. Otherwise the model's own
  template is used.
* SnapRef Moss arrives as `SnapRefMossAdvanced` and `SkipLayerGuidanceDiTSimple`.
* The [MOSS-TARD extension](../moss-tard-extension/README.md) replaces the loader with `MossTardLoader` or
  `SwarmMossTardCheckpointLoader` (`ModelPatch::MossTard`).

### Qwen Image 2.1

* The latent is a placeholder, 4 channels at half the size. In `sample`, call `Latent::conform_empty` to get the real one.
* Prompt Images arrive twice: as `images`, and as a `ReferenceLatent` each, on both prompts. An init image without prompt
  images is also added as a reference.
* Alpha is kept from `vae_decode` to the saved PNG. JPEG previews and videos drop it.

### Ming-Image and Ideogram 4.6

* SwarmUI always asks for Ming-Image's 0.1 text encoder. The comfy-rust extension changes the name for 0.2 models, and the
  engine takes the 0.2 file when it is beside the 0.1 one.
* Ideogram edits send each Prompt Image as a `ReferenceLatent` on the positive prompt, then `Ideogram46Snapback`. The
  comfy-rust extension takes the pictures off the text encodes unless Text Encoded Image is Small or Large.
* Ideogram Magic Prompt adds `LoraLoader` and `Ideogram46MagicPrompt` in front of the positive text encode.
* `ideogram4` on a 4.6 model means the 4.6 schedule.

### FLUX and Z-Image

* `EmptySD3LatentImage`'s zeros become `LatentFormat::Flux1` in `sample`, as its shape is Krea 2's too.
* Flux Guidance Scale is `SwarmTextEncodeAdvanced`'s `guidance`, kept as `CondMeta.guidance`. FLUX.1 dev, Kontext, Chroma and
  FLUX.2 dev take it.
* Prompt Images are a `ReferenceLatent` each on the positive prompt. FLUX.3 gets them on the negative too, and as `images` on
  both text encodes.
* Sigma Shift is `ModelSamplingAuraFlow` on Z-Image and on Chroma, which always gets it, 1 by default, and `ModelSamplingFlux` on the others, with `base_shift` 0.5, or the same
  as `max_shift` on FLUX.3.

### Qwen-Image

* Sigma Shift is `ModelSamplingAuraFlow`, which is always present, 3 by default.
* Edits arrive as `SwarmTextEncodeAdvanced` with unresized pictures and `llama_template = "qwen_image_edit_plus"`, or as
  `TextEncodeQwenImageEdit` or `TextEncodeQwenImageEditPlus`, with a `ReferenceLatent` for each picture.

### Stable Diffusion 3.5

* `ModelSamplingSD3` is always present, 3 by default.
* SD3 TextEncs chooses the loader: `TripleCLIPLoader` for all three, `DualCLIPLoader` with type `sd3` for the CLIPs, `CLIPLoader` with
  type `sd3` for T5. A checkpoint with its own encoders uses those.

### MiniMax H3

* The latent holds video and audio. `LTXVSeparateAVLatent` splits it for `VAEDecodeTiled` and `VAEDecodeAudio`.
* `MiniMaxH3SigmaShift` is always present, with 12 for video and 3 for audio.
* References arrive through `SwarmMiniMaxH3CollectReferences`, as raw pictures, videos and audio with both VAEs
  (`SwarmTextEncode.minimax_refs`). The engine encodes them.
* First and last frames arrive through `SwarmMiniMaxH3AddKeyframes` (`CondMeta.minimax_keyframes`).
* Video Audio Input arrives as an encoded audio latent with `Latent.audio_noise_mask` at 0, which means keep it.
* Trim, Boomerang and `<extend:>`'s joining happen in the server.
* Video Context Window is `MiniMaxH3ContextWindows`, Use Sparse Attention `BlockSparseAttention`, and the comfy-rust
  extension's RIFLEx Frequency `MiniMaxH3RIFLEx`.
* pi-H3's frames travel with the sampled latent, and `Engine::vae_decode` returns them.
* MiniMax-H3-Image uses `SwarmEmptyMiniMaxH3ImageLatent` and `SwarmMiniMaxH3ImageCollectReferences`.

### LTX 2.5

* The text encoder is a `CLIPLoader` of type `ltxv`, and the sound has a VAE of its own, from `SwarmLTXVAudioVAELoader`.
* The latent is `EmptyLTXVLatentVideo` and `LTXVEmptyLatentAudio` joined by `LTXVConcatAVLatent`, and split again for
  `VAEDecodeTiled` and `LTXVAudioVAEDecode`. The tile size is ignored: the decoder needs no tiles.
* `LTXVConditioning` carries the frame rate (`CondMeta.frame_rate`), 25 without it.
* The first picture goes through `LTXVPreprocess` and `LTXVImgToVideoInplace`, which leaves a noise mask of whole frames.
* A last frame (`LTXVAddGuide`), sound to follow (`LTXVReferenceAudio`) and the refiner's latent upscaler (`LTXVLatentUpsampler`)
  are refused.

### SenseNova U1.6

* `SenseNovaSamplingOptions.shift` carries Sigma Shift, 3 when absent.
* Prompt Images arrive through `HiDreamO1ReferenceImages` on both prompts (`CondMeta.reference_images`). The node is sent
  without pictures too, and then changes nothing.

### SD 1.x and SDXL

* SDXL prompts without SwarmUI's syntax use `CLIPTextEncodeSDXL`, with the size conditioning at 1.5 times the image's for
  the positive and 0.8 times for the negative, unless Model Specific Enhancements is off.
* `ModelSamplingDiscrete` comes only when the model's metadata names a prediction type.

## Stages after the picture

| Stage | Nodes, in order |
|---|---|
| SeedVR | `SeedVR2Preprocess`, `VAEEncode`, `SeedVR2Conditioning`, `SwarmKSampler`, `VAEDecode`, `SeedVR2PostProcessing`. Split Latent adds `SeedVR2TemporalChunk` and `SeedVR2TemporalMerge` around the sampler |
| [RelayVSR extension](../relayvsr-extension/README.md) | `UNETLoader`, `RelayVSRConditioning`, `KSampler`, `VAELoader`, `VSRDecode` |
| [Steppe extension](../steppe-extension/README.md) | `SteppeAyVAEEncode` or `SteppeTranslateLatent`, `SteppeUpscaleLatent`, `SteppeAyVAEDecode`, and their loaders |
| [ESRGAN](../../docs/MODELS.md#esrgan) | `UpscaleModelLoader` and `ImageUpscaleWithModel`, then `ImageScale` for the requested refiner size |
| RTX Video Super Resolution | `RTXVideoSuperResolution` from the RTXVSRExtension, or `UpscaleModelLoader` and `ImageUpscaleWithModel` with `nvngx_vsr.dll` |

Seeds are offset so stages differ: SeedVR takes Seed + 9, RelayVSR + 10 and Steppe + 11.

## Models with a node of their own

SwarmUI has no graph for these, so an extension replaces the whole workflow with this server's own node. Each has a second
node that only loads the model.

| Extension | Node | Engine method |
|---|---|---|
| [Nemotron](../nemotron-extension/README.md) | `NemotronImageGenerate`, `NemotronImageLoad` | `nemotron_image` |
| [Beers](../beers-extension/README.md) | `BeersImageGenerate`, `BeersImageLoad` | `beers_image` |
| [WeGen2](../wegen2-extension/README.md) | `WeGen2ImageGenerate`, `WeGen2ImageLoad`. `steps` counts schedule points, one more than Steps | `wegen2_image` |
| [MAGI-2](../magi2-extension/README.md) | `Magi2Generate`, `Magi2Load`. The sound is the second output | `magi2_video` |
| [DreamLite2](../dreamlite2-extension/README.md) | `DreamLite2Generate`, `DreamLite2Load` | `dreamlite2_image` |
| [Pixal3D](../pixal3d-extension/README.md) | `Pixal3DImageTo3D`, `TripoSplatImageToSplat`. No load node | `image_to_3d`, `image_to_splat` |

## What the server sends back

SwarmUI takes its results from the websocket:

1. Progress as JSON. **The frame must begin with the exact bytes `{"type":`**, which is how SwarmUI tells JSON from binary.
2. Previews: `[u32 BE event = 1][u32 BE format = 1][jpeg]`, from `ProgressSink::preview`.
3. The result: a `progress` with `max = 12345` for pictures and audio or `12346` for video, then
   `[u32 event = 1][u32 format][bytes]`. The formats are 1 jpg, 2 png, 3 webp, 4 gif, 5 mp4, 6 webm, 7 mov, 8 mp3, 9 wav,
   10 flac and 11 ogg. `bit_depth=raw` uses event 10 and BMP.
4. `{"type":"executing","data":{"node":null,…}}` at the end, only after the history entry is stored. SwarmUI then reads
   `/history/{id}` for errors.

SwarmUI treats outputs of nodes below 100, except 9, and from 50000 up as intermediate. The real output is node 9.

`comfy_rust_stage` messages say what a node is doing before its steps. SwarmUI ignores them; the Long Video extension shows
them. Return `EngineError::Interrupted` when `progress.interrupted()` turns true.

## Endpoints SwarmUI uses

| Call | When |
|---|---|
| `GET /object_info` | Connecting: model lists, samplers and features. Models are listed again on every call |
| `GET /features` | Health check |
| `GET /ws?clientId=` | Every generation |
| `POST /prompt`, `GET /history/{id}`, `POST /history` | Every generation |
| `POST /queue`, `POST /interrupt` | Cancelling |
| `POST /free` | Free VRAM. `unload_models` drops the models, `free_memory` alone moves them to RAM |
| `POST /upload/image`, `GET /view` | Fallbacks |
| `GET /` | [Comfy Workflow tab](../README.md#comfy-workflow-tab) |

[Text generation](../README.md#text-generation) and [TIPO](../README.md#tipo) have endpoints of their own.

## SwarmUI quirks

* For H3 it sends `VAEDecodeTiled.temporal_size = 9999`, above ComfyUI's own maximum of 4096. This server allows it.
* EasyCache checks TeaCache's mode for its stage limits, so it applies to every stage when TeaCache is off.
* Use Reference Only with several prompt images keeps the second reference instead of the generation.
