# Nodes that could be added

ComfyUI nodes the real engine doesn't run yet, easiest first. "(hidden)" marks nodes the server already has but whose
every use the engine refuses. It covers all the names before it in the row. `/object_info` gives those nodes an
`unsupported` reason, and the node editor leaves them out. They are listed in
[`refused.rs`](../crates/native-engine/src/refused.rs): when you make one work, take it out there. The same file marks
single choices that every model refuses, such as an unused text encoder type or `ModelSamplingDiscrete`'s `lcm`.

The order is an estimate from reading the code, not from trying the work. Within a level, the more useful rows come
first. `*` in a name stands for every node that starts or ends that way. [ADDING_MODELS.md](ADDING_MODELS.md) says how a
node is added.

## 1. Easy: server code only

Done. ComfyUI's value, text, logic, list, image and mask nodes are in the server, in `text.rs`, `lists.rs`, `pixels.rs`
and `colour.rs` under [`nodes`](../crates/comfy-server/src/nodes). [`stock.rs`](../crates/comfy-server/src/nodes/stock.rs)
says how to add one: its `/object_info` entry goes in `stock_nodes.json`, and a case for it in
[`snapshot_simple_nodes.py`](../tools/snapshot_simple_nodes.py), which records ComfyUI's own result for a test to compare
with. [ComfyUI's simple nodes](../README.md#comfyuis-simple-nodes) says where they differ from ComfyUI.

## 2. Fairly easy: existing engine features, ffmpeg, or more server code

| Nodes | What they need |
|---|---|
| `CreateBoundingBoxes`, `DrawBBoxes`, `TextOverlay` | A font, and text drawing that matches ComfyUI's |
| `BuildJsonPromptIdeogram`, `Flux3LayoutPrompt`, `MOSSImageLayoutPrompt` | Prompt text only, but from boxes that only `CreateBoundingBoxes` makes, so that one comes first |
| `ImageCompositor`, `AddLayer`, `LayersFromBoundingBoxes` | Layers with rotation, blend modes and the state of an editor widget. Try them together with the editor |
| `ImageQuantize` | Pillow's own choice of palette (median cut) and its dithering |
| `ResolutionBucket` | Regrouping latents and prompts by size, for training |
| `ModelSamplingSD3` (hidden) | On flow models it is the shift `ModelSamplingAuraFlow` already sets, on another timestep scale |
| `SaveImageAdvanced`, `SaveImageWebsocket`, `SaveAnimatedPNG`, `SaveAnimatedWEBP`, `SaveWEBM`, `SaveVideo`, `CreateVideo`, `LoadVideo`, `SaveAudio`, `SaveAudioMP3`, `SaveAudioOpus`, `LoadAudio`, `PreviewAudio`, `SaveSVGNode` | The server already reads and writes video and audio through ffmpeg for the Swarm nodes |
| `Video Slice`, `VideoTrim`, `VideoCrop`, `VideoTemporalCrop`, `VideoRandomTemporalCrop`, `VideoFrameSample`, `ConcatenateVideo` | Frame operations on decoded clips |
| `EmptyAudio`, `TrimAudioDuration`, `AudioMerge`, `AudioAdjustVolume`, `AudioEqualizer3Band`, `SplitAudioChannels`, `JoinAudioChannels` | Sample maths on the CPU |
| `LatentUpscale`, `LatentCrop`, `LatentFlip`, `LatentRotate`, `LatentSubtract`, `LatentInterpolate`, `LatentBlend`, `LatentComposite`, `LatentCompositeMasked`, `LatentConcat`, `LatentCut`, `LatentCutToBatch`, `BatchLatentsNode`, `GetLatentSize`, `LatentBatchSeedBehavior`, `SaveLatent`, `LoadLatent` | New operations in `latent.rs`, at ComfyUI's scale. Saved latents need converting to and from it |
| `ConditioningSetArea`, `ConditioningSetAreaPercentage`, `ConditioningSetAreaStrength`, `ConditioningSetProperties`, `ConditioningTimestepsRange`, `ConditioningSetDefaultCombine`, `ConditioningSetPropertiesAndCombine`, `PairConditioning*` | Regions already work by mask. ComfyUI crops the latent to an area instead, so matching it exactly takes more |
| `EmptyMiniMaxH3LatentAV`, `MiniMaxH3ImageToVideo`, `MiniMaxH3ReferenceToVideo`, `MiniMaxH3AddGuide`, `PH3ImageConditioning`, `TextEncodeQwenImage21`, `ReferenceMultiLatent` | Stock versions of what H3 and Qwen Image 2.1 already take through Swarm's nodes. Check each one's inputs first |
| `TextGenerate`, `TextGenerateV2` | The engine already writes text for Expand Prompt |
| `LoadLoraModel`, `LoadLoraTextEncoder`, `LoraModelLoader`, `CheckpointLoader` | Other ways into the existing loaders. Check each one's inputs first |
| `CFGNorm` (hidden), `VideoLinearCFGGuidance` (hidden), `APG`, `Mahiro`, `CFGOverride`, `VideoTriangleCFGGuidance`, `Epsilon Scaling`, `TemporalScoreRescaling`, `FreSca` | Maths on the two predictions, beside `RescaleCFG` and `TCFG` in `samplers.rs`. `APG` also remembers earlier steps |

## 3. Moderate: new engine code, no new model

| Nodes | What they need |
|---|---|
| **Custom sampling.** `SamplerCustomAdvanced`, `KSamplerSelect`, `RandomNoise`, `BasicScheduler`, `KarrasScheduler`, `SDTurboScheduler`, `SplitSigmas` (hidden), `SamplerCustom`, `CFGGuider`, `BasicGuider`, `ManualSigmas`, `DisableNoise`, `AddNoise`, `FlipSigmas`, `SplitSigmasDenoise`, `SetFirstSigma`, `ExtendIntermediateSigmas`, `SamplingPercentToSigma`, `ExponentialScheduler`, `PolyexponentialScheduler`, `LaplaceScheduler`, `VPScheduler`, `BetaSamplingScheduler`, `AlignYourStepsScheduler`, `GITSScheduler`, `OptimalStepsScheduler`, `Flux2Scheduler`, `Ideogram4Scheduler`, `LTXVScheduler`, `KandinskyImageSRScheduler` | The samplers already run from a list of sigmas. The engine needs `sample_custom` and `model_sigmas`: a run that takes the list as given, and returns the last denoised prediction too. The schedules are then plain maths. The most useful group here |
| `SamplerEulerAncestral`, `SamplerEulerAncestralCFGPP`, `SamplerEulerCFGpp`, `SamplerDPM*`, `SamplerER_SDE`, `SamplerLCM`, `SamplerLMS`, `SamplerSASolver`, `SamplerSEEDS2` | After custom sampling: the samplers exist, their settings (`eta`, `s_noise`, order) need passing in |
| `DualCFGGuider` (hidden), `DualModelGuider`, `PerpNegGuider`, `PerpNeg` | After custom sampling: a third prediction in each step, or a second model |
| `SwarmUnsampler` (hidden) | Sampling with the schedule reversed |
| `EasyCache` (hidden), `LazyCache`, `QwenImage21Cache` | Reusing step outputs in each family's sampling loop. Saves time on long runs |
| `ConditioningConcat`, `ConditioningAverage` (hidden) | Prompts are encoded when sampling starts, so the engine has to combine the finished embeddings, for each family |
| `TrimVideoLatent`, `NormalizeVideoLatentStart`, `ReplaceVideoLatentFrames` (hidden), `ConditioningSetAreaPercentageVideo` | Frame operations on H3's latents |
| `VAEEncodeAudio`, `SwarmAudioSilentMaskPrefixSuffix` (hidden) | H3's audio encoder already runs for reference audio. It needs to give a latent, and H3 needs noise masks |
| `SaveGLB`, `Save3DAdvanced`, `Load3D`, `Load3DAdvanced`, `Preview3D`, `Preview3DAdvanced`, `Preview*Splat`, `PreviewPointCloud`, `Save*Splat`, `SavePointCloud`, `File3DToSplat`, `SplatToFile3D`, `TransformSplat`, `MergeSplat`, `GetSplatCount`, `MeshToFile3D`, `Get3DComponents`, `GetMeshInfo`, `RotateMesh`, `MergeMeshes`, `WeldVertices`, `MeshSmoothNormals`, `PaintMesh`, `ApplyTextureToMesh`, `MeshTextureToImage`, `CreateCamera*`, `BatchCameras`, `CameraAngle` | Mesh and splat values in the server, which now passes only finished files |
| `StartLoop`, `EndLoop` | The executor runs each part of the graph once per prompt. Loops need it to repeat one |
| `Chat`, `ChatInput`, `OpenModelState`, `SaveModelState` | Text generation exists, but not a conversation's state saved between runs |
| `SaveImageDataSetToFolder`, `SaveImageTextDataSetToFolder`, `Load*DataSetFromFolder`, `Shuffle*Dataset`, `MakeTrainingDataset`, `SaveTrainingDataset`, `LoadTrainingDataset` | File handling, but of little use without training |
| `SaveConditioning`, `ConditioningLoader`, `ConditioningEmpty` | The same finished embeddings as `ConditioningConcat` |

## 4. Hard: a new model or work inside each family

| Nodes | What they need |
|---|---|
| `ImageUpscaleWithModel`, `UpscaleModelLoader` (hidden except on Windows) | ESRGAN-type networks. The easiest new model here, and it helps every image workflow |
| `CreateHookLora`, `SetClipHooks` (hidden), the other `CreateHook*`, `CombineHooks*`, `SetHookKeyframes` | LoRAs are baked into the weights, so one that changes between steps or regions needs baking again, or a second copy |
| `AnimaLLLiteApply`, `ModelPatchLoader`, `QwenImageDiffsynthControlnet` (hidden), `ZImageFunControlnet`, `MOSSImageControl`, `MiniMaxH3FunControlNetApply` | A control network, and a way into that family's blocks, which are fused for speed |
| `ControlNetLoader`, `ControlNetApplyAdvanced`, `SetUnionControlNetType`, `ControlNetInpaintingAliMamaApply` (hidden), `ControlNetApply`, `ControlNetApplySD3`, `DiffControlNetLoader` | SDXL's ControlNets are the likely first target, as the UNet is there. Other families need their own |
| `PerturbedAttentionGuidance`, `SelfAttentionGuidance`, `NAGuidance`, `SwarmReferenceOnly` (hidden), `SkipLayerGuidanceDiT`, `SkipLayerGuidanceSD3` | A changed attention pass in each family's kernels |
| `FreeU`, `FreeU_V2`, `HyperTile`, `SwarmModelTiling`, `SwarmTileableVAE` (hidden), `SeamlessTiling*`, `PatchModelAddDownscale`, `TomePatchModel`, `UNet*AttentionMultiply`, `CLIPAttentionMultiply`, `ScaleROPE`, `HypernetworkLoader` | Only for SD 1.x and SDXL in most cases, inside the UNet |
| `TextEncodeMOSSImageEdit`, `TextEncodeMingImageEdit` | The vision towers those edits read, and reference tokens |
| `CLIPVisionLoader`, `CLIPVisionEncode`, `StyleModelLoader`, `StyleModelApply`, `unCLIPConditioning` (hidden), `unCLIPCheckpointLoader` | A CLIP Vision encoder, then the style model that uses it |
| `InpaintModelConditioning` (hidden), `InstructPixToPixConditioning`, `CLIPTextEncodeSDXLRefiner` | SDXL's inpainting, edit and refiner UNets |
| `GLIGENLoader`, `GLIGENTextBoxApply` (hidden) | Extra attention layers in SD 1.x |
| `SwarmClipSeg`, `SwarmYoloDetection` (hidden) | A detection network each. They bring SwarmUI's `<segment:...>` |
| `SwarmRemBg` (hidden) | rembg's own network. `RemoveBackground` already works |
| `SwarmSam2BBoxFromJson` (hidden), `SAM3_*`, `SAM3DBody_*`, `RTDETR_detect`, `WeVisOneDetect`, `MediaPipe*`, `LoadMediaPipeFaceLandmarker`, `SDPose*`, `BuildPoseFile`, `LoadDA3Model`, `DA3*`, `LoadMoGeModel`, `MoGe*`, `LotusConditioning`, `MarigoldV2PostProcess` | One new vision model each |
| `FrameInterpolationModelLoader`, `FrameInterpolate`, `OpticalFlowLoader`, `VideoDeflicker` | One new video model each |
| `LatentUpscaleModelLoader` (hidden), `MiniMaxH3LatentUpscaleWithModel` | A latent upscale network |
| `ModelMerge*`, `CLIPMerge*` | Weights are quantized and packed when loaded, so merging has to happen before that |
| `RemeshMesh`, `DecimateMesh`, `FillHoles`, `UnwrapMesh`, `Bake*`, `RenderMesh`, `RenderUVAtlas`, `RenderSplat`, `SplatToMesh`, `VoxelToMesh*`, `GLSLShader` | Real geometry or rendering code |
| `ContextWindowsManual` | Windows for families other than H3 |

## 5. Very hard: whole model families

Each needs its own model code, kernels, text encoder and VAE. The nodes themselves are small.

| Nodes | Family |
|---|---|
| `FluxGuidance`, `FluxDisableGuidance`, `FluxKVCache`, `CLIPTextEncodeFlux`, `USOStyleReference`, `UltraTexConditioning` | Flux and Flux 2. The most requested in SwarmUI, and MOSS Image already uses Flux 2's VAE |
| `Wan*`, `wanBlockSwap`, `SCAIL2ColoredMask`, `GenerateTracks`, `Bernini*`, `VOID*` | Wan and models built on it. RelayVSR already runs a Wan 2.2 model |
| `LTX*`, `ModelSamplingLTXV`, `EmptyLTXVLatentVideo`, `TextGenerateLTX2Prompt`, `GetICLoRAParameters` | LTX-V |
| `*Hunyuan*` | Hunyuan image, video and 3D |
| `TextEncodeQwenImageEdit`, `TextEncodeQwenImageEditPlus`, `EmptyQwenImageLayeredLatentImage`, `TextEncodeZImageOmni` | Qwen Image before 2.1, and Z-Image |
| `CLIPTextEncodeSD3`, `TripleCLIPLoader`, `QuadrupleCLIPLoader`, `CLIPTextEncodeHiDream`, `HiDreamO1PatchSeamSmoothing`, `CLIPTextEncodeLumina2`, `CLIPTextEncodePixArtAlpha`, `CLIPTextEncodeKandinsky5`, `Kandinsky5ImageToVideo`, `*Cosmos*`, `EmptyMochiLatentVideo`, `*Chroma*`, `StableCascade_*`, `ModelSamplingStableCascade`, `TextEncodeBooguEdit`, `TextEncodeFibo2`, `TextEncodeJoyImageEdit`, `TextEncodeMageFlowEdit`, `PiDConditioning`, `SUPIRApply`, `PhotoMaker*`, `*ARVideo*` | Other image and video families |
| `ImageOnlyCheckpointLoader` (hidden), `SVD_img2vid_Conditioning`, `SV3D_Conditioning`, `StableZero123_*`, `SD_4XUpscale_Conditioning`, `ModelSamplingContinuous*`, `CLIPTextEncodeControlnet` | Older Stable Diffusion variants |
| `Trellis2*`, `EmptyTrellis2LatentStructure`, `VaeDecode*Trellis*`, `Direct3DV3*`, `Pixal3DConditioning`, `Pixal3DMultiViewConditioning`, `TripoSplat*`, `VAEDecodeTripoSplat` | 3D. Pixal3D and TripoSplat already run whole, through one node each |
| `*AceMusicFlash*`, `*AceStep*`, `*YuE2*`, `*MiniMaxMusic3*`, `ConditioningStableAudio`, `EmptyLatentAudio`, `GetAudioLatentSize`, `AudioEncoder*`, `ReferenceTimbreAudio`, `SheetSage2AudioToABC` | Music and speech |

## Not worth adding

| Nodes | Why |
|---|---|
| Third-party custom nodes in general | They are Python that changes PyTorch models. Each needs its own port |
| `TrainLoraNode`, `SaveLoRA`, `LoraSave`, `LossGraphNode` | The engine only generates, it can't train |
| `ModelSave`, `CheckpointSave`, `CLIPSave`, `VAESave`, `ImageOnlyCheckpointSave` | Nothing can change a model, so there is nothing to save |
| `ModelComputeDtype`, `VAEComputeDtype`, `Select*Device`, `MultiGPU_WorkUnits`, `T5TokenizerOptions`, `DiffusersLoader`, `LoraLoaderBypass*` | PyTorch settings, or loaders for layouts the engine doesn't read |
| `TorchCompileModel`, `DualCLIPLoader` (hidden) | The kernels are compiled already, and no model here takes two text encoder files |
| `ModelNoiseScale` (hidden), `LatentApplyOperation`, `LatentApplyOperationCFG`, `LatentOperation*`, `SamplerLCMUpscale` | Rarely used, or for one model that doesn't run here |
| `SenseNovaInterleaveDecode` | Text and pictures in one answer, which the engine's SenseNova doesn't produce |

`WeGen2*`, `RelayVSRConditioning`, `VSRDecode` and `BlockSparseAttention` already work, and are hidden only on an RTX
20-series or older. `RTXVideoSuperResolution` is hidden on Linux, as NVIDIA's library is for Windows.
