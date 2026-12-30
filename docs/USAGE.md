# Usage

How to run the command line, and how LoRAs and samplers behave. Timings are from one machine: an
RTX 5070 12 GB with PCIe 5.0 and 64 GB of RAM, unless said otherwise. To set up, see the [README](../README.md). For each model, see
[Models](MODELS.md).

## Local diagnostics

Set `PROFILE=1` before starting the CLI or native server to add `[prof]` lines to stderr.
The CLI reports the whole run. The server reports individual native operations, including sampling,
which can include lazy model loading. Times are in milliseconds. Transfer counts cover successful
copies submitted through the Rust CUDA wrappers. Sync time sums CPU time in explicit stream, event
and device waits across threads, so it can exceed elapsed time. The counters include concurrent work.
Device buffer and pinned peaks are process high-water marks for engine-managed allocations.
Linux also reports peak resident memory and disk reads from `/proc/self` when available.
Cached file reads need not reach disk. No extra GPU synchronization is requested for these counters.

## GPU calibration

Run this once with other GPU work stopped. It uses CUDA device 0 and synthetic data, without opening checkpoints.
Choose a new filename each time. On Windows use `target\release\diffusion.exe`.

```bash
target/release/diffusion --benchmark-gpu gpu-profile.json
```

Add these options to a normal generation command or to the native server. Omitting all of them restores the usual
defaults. Restart the server after changing them.

| Option | Effect |
|---|---|
| `--gpu-profile gpu-profile.json` | Use measured INT8 tiles on matching bias-free projections with BF16 output. Leaves precision, attention and weight quantization unchanged. |
| `--auto-attention` | Requires the profile. Choose flash if it takes over 5% less time than INT8 at 2048 tokens, eight heads of width 128. Otherwise choose INT8. This can change pixels and longer sequences may favour another backend. |
| `--auto-fp16-shortcuts` | Requires the profile and sm_75. Enable shortcuts if a 2048-square BF16 product with conversion to scaled FP16 takes over 5% less time than the ordinary path. This changes the whole shortcut setting, including H3 optimizations, and can change pixels. |

For manual control, use the matching explicit option instead of its auto flag. The CLI rejects `--auto-attention`
with explicit attention or sparse attention. The server honours explicit workflow attention choices. See
[server setup](../swarm%20backend/README.md#gpu-calibration). The convolution and pinned upload timings are
diagnostics. They do not adjust VRAM limits or offloading. These microbenchmarks cannot predict time per image.

The profile includes the GPU UUID. Keep it local. The loader checks the GPU identity, compute capability, SM count,
CUDA driver API version and profile version. Rerun after changes to the driver, clocks, power settings or hardware
configuration, even when the identifier stays the same. The benchmark only measures operations already available
through CUDA. It does not modify the GPU or enable unsupported instructions.

## Command line flags

`target/release/diffusion.exe` runs Krea 2 unless you pick another family.
Generation requires positive `--width`, `--height`, `--count`, `--batch` and `--slots` values.
When provided, `--steps` must be positive and `--cfg` and `--shift` must be finite.
H3 video defaults to `output.mp4`. Still images default to `output.png`. The video container must support
H.264 and AAC. H3 checks the individual reference noise tensor dimensions before FreeNoise or sampling.
FFmpeg and FFprobe have a per-process timeout of 1800 seconds. Set `COMFY_FFMPEG_TIMEOUT_SECS` to a
positive number of seconds to change it. Captured media output is limited to 4 GiB per process.
H3 reference video input streams one frame at a time, with a 512 MiB limit per decoded RGB frame.
Reference audio uses the first two channels, duplicating mono. Each reference must fit in 4 GiB
after conversion to stereo 32 kHz float samples. This also applies to `--ref-video-sound`.

The CLI treats MOSS and Qwen Image 2.1 prompts as plain ComfyUI text. Starting a prompt with
`<|im_start|>` supplies your own chat turns. Qwen preserves surrounding whitespace. MOSS trims
ordinary prompts before wrapping them. MOSS, H3 and Ideogram read `\(` and `\)` as literal parentheses.

TIPO refuses `--ref-noise`. A reference noise tensor supplies one image at a time.
For MOSS Image, `--image` requires `--snapref`. Only Anima takes `--init-image`, with `--denoise` above 0 and at most 1.
SD, SDXL and Ming-Image refuse `--image`. SD and SDXL take their text encoder from the checkpoint and refuse `--te`.

Sparse attention applies to H3 video. Select a method with `--sparse` before setting its options.
`--sparse-tau` applies to `sol`. `--sparse-keep` applies to `sla` and `spark` and takes a percentage above 0
through 100. Only `sol` and `sla` take `--sparse-start` (0 to 1) and `--sparse-extra-tokens` (0 to 256 in
steps of 64). The image checkpoint refuses video-only settings, even when selected using `--h3`.
When a run writes more than one diagnostic dump, the CLI adds a zero-based batch number before the extension,
such as `step_0.safetensors`. A single batch keeps the exact `--dump` path, even when it has several images.
Anima SnapRef strengths must be finite and positive, and fidelity must be in the range 0 to 1.
With `--dump`, Anima re-encodes the first prompt so the dump includes intermediate tensors even after a cache hit.

| flag | meaning |
| --- | --- |
| `--width/--height` | multiples of 16 (default 1024×1024) |
| `--steps`, `--shift`, `--seed` | sampler settings; the seed gives the **same noise as ComfyUI's KSampler**. Left out, `--steps` is 8 (12 on Ming-Image and Ideogram 4.6) and `--shift` the family's: 1.15 on Krea 2, 3 on Anima, 5 on MOSS Image, 0.69 on Qwen Image 2.1 and 3.16 on Ming-Image. `--shift` is refused on MiniMax H3, MiniMax-H3-Image, SD 1.x and SDXL, which fix their own sigmas |
| `--sampler`, `--scheduler`, `--cfg`, `--negative` | ComfyUI samplers and schedulers where the model exposes these controls. `--scheduler` defaults to `simple` (`ideogram46` on Ideogram 4.6), `--cfg` to 1 |
| `--image`, `--ref-image`, `--ref-method` | Krea 2 reference images, see [Krea 2 reference images](MODELS.md#reference-images) |
| `--image a.png`, `--prompt-image b.png` | Ideogram 4.6 edits: `--image` gives the pictures to edit, as reference latents, the first being the one edited, and `--prompt-image` pictures for the text encoder's vision tower, before the prompt (both repeatable), as ComfyUI takes them. Ideogram's own pipeline uses `--image` alone: `--prompt-image` stops many edits from taking. See [Ideogram 4.6](MODELS.md#ideogram-46) |
| `--prompt-file f.txt`, `-n N` | Run each non-empty line with the models loaded once, including on Qwen Image 2.1. An empty file is an error. Each prompt starts at `--seed` and advances once per output, wrapping to zero after the largest 64-bit seed. Both MiniMax H3 modes run one output at a time. |
| `--batch N` | sample up to N of a prompt's `-n` images together, through the model at once. Each image keeps its own seed's noise, and the sampler's own noise is one tensor for the batch, as in ComfyUI, so stochastic samplers give other images than with `--batch 1`. Refused on MiniMax H3 |
| `--attention flash` | bf16 FlashAttention-2 like ComfyUI's default (closest numerics, ~15% slower per step); the default is `int8`, comfy-kitchen's SageAttention-style INT8 attention, except on WeGen2, which takes `flash` unless `--attention int8` is given. On SD 1.x and SDXL, `flash` is exact fp16 attention as a GEMM and a softmax, about twice as slow as `int8` |
| `--attention fp4` | Anima only, a test: NVFP4 attention on RTX 50-series FP4 tensor cores, a little faster than `int8` and further from exact attention. Needs a build for CUDA_ARCH 120 or 121 (the default); other models refuse it. See [FP4 attention](MODELS.md#fp4-attention-test) |

On a GPU below sm_80 (RTX 20-series) there is no FlashAttention-2: `flash` is tiled fp16 attention on the tensor
cores of sm_75, and exact fp32 attention on older GPUs. On an RTX 2060 it takes 0.76 s a step against 0.46 s for
`int8` (Anima turbo, 1024x1024).
| `--override-attention` | Ming-Image and Ideogram 4.6: int8 attention on every block, rather than on those its checkpoint marks for it; the others use flash. The other families are int8 throughout already. Not with `--attention`. See [Ming-Image](MODELS.md#ming-image) |
| `--reserve-vram MB` | VRAM left untouched for the desktop (256 MiB by default, 512 with `--legacy-offload`). The reserve must fit a signed byte count |
| `--max-pinned-ram MiB` | Limit page-locked host memory across the process. `4096` allows 4 GiB, `0` disables backend pinning, and omitting the flag keeps automatic behaviour. Uncached weights may need another read from disk. The CLI reports peak pinned allocations. Ordinary RAM, the OS file cache and VRAM are outside this limit, so swapping is still possible. |
| `--slots N` | cast buffers for streamed blocks (default 2, ComfyUI's offload streams); the streaming ring's slots with `--legacy-offload` |
| `--legacy-offload` | plan VRAM residency from estimates, the older offloading, instead of the default [ComfyUI memory management](TECHNICAL_OVERVIEW.md#comfyui-memory-management) |
| `--resident-blocks N` | with `--legacy-offload`: force the number of diffusion blocks kept in VRAM |
| `--threads N` | threads reading the model files as they load (default 6) |
| `--attn-variant N` | the FlashAttention tile shape, `0` (128x64, the default) or `1` (128x32). It only changes the flash paths, such as `--attention flash` |
| `--anima`, `--moss`, `--qwen21`, `--ming`, `--ideogram`, `--h3`, `--h3-image` | pick the model family; the default is Krea 2. `--h3` accepts int8 ConvRot video checkpoints with 256-wide groups. `--h3-image` accepts int8 ConvRot and ComfyUI NVFP4. `--h3` with a MiniMax-H3-Image `--dit` runs it too; see [MiniMax-H3-Image](MODELS.md#minimax-h3-image). Only one family flag, or one of the tools and checks below (`--pixal3d`, `--triposplat`, `--remove-background`, `--super-res` and the `--...-check` flags), is taken at a time: two are refused |
| `--sd`, `--sdxl` | an SD 1.x or SDXL checkpoint, `--dit` (default SD 1.5's or SDXL base 1.0's file), with the CLIP and VAE it carries; `--vae` takes another VAE. `--steps` defaults to 20 and `--cfg` to 7, and `--shift` is refused; set `--width` and `--height` to the model's size, in multiples of 8. See [SD 1.x and SDXL](MODELS.md#sd-1x-and-sdxl) |
| `--nemotron`, `--temperature T` | Nemotron-Labs-Image: text to image from the file `tools/nemotron_image_convert.py` writes (`--dit`, default `diffusion_models/Nemotron-Labs-Image-30B-A3B-nvfp4.safetensors`). Takes `--prompt`, `--prompt-file`, `--seed`, `--width`/`--height` (multiples of 16), `-n`, `--batch` up to 8 and the token temperature (default 0.9, the model card's; 0 takes the likeliest token). See [Nemotron-Labs-Image](MODELS.md#nemotron-labs-image) |
| `--beers`, `--image-cfg X`, `--kappa K` | Beers-CPT: text to image in pixels from the release's folder (`--dit`, default `Stable-diffusion/Beers-CPT`, or either shard), and with `--image` (any size, repeatable) an edit of those pictures. Takes `--prompt`, `--prompt-file`, `--negative` (empty is the model's unconditional branch, with no prompt), `--seed`, `--width`/`--height` (multiples of 32), `--steps` (75), `--cfg` (4, or 6 for an edit), `--shift` (3, or 6 for an edit), `--image-cfg` (an edit's guidance by its pictures, 1.25; 1 skips the branch without them), `--kappa` (the schedule's, 0.35), `-n` and `--batch`. `--beers-ref DUMP` compares the first step's stages and the image with a dump of `tools/beers_ref.py`, taking its settings and noise. See [Beers-CPT](MODELS.md#beers-cpt) |
| `--dreamlite2` | DreamLite2: text to image, and with `--image` (any size, repeatable, in order) an edit or composition of those pictures. `--dit` picks Mobile (the default, `diffusion_models/DreamLite2/dreamlite2_mobile.safetensors`) or Base (`dreamlite2_base.safetensors` beside it); `--te` and `--vae` default to `text_encoders/qwen3.5_0.8b.safetensors` and `VAE/DreamLite2/taef2.safetensors`. Takes `--prompt`, `--prompt-file`, `--negative`, `--seed`, `--width`/`--height` (multiples of 32; the first picture is stretched to them), `--steps`, `--cfg`, `--image-cfg`, `-n` and `--batch`. Mobile defaults to 4 steps without guidance; Base to 20 with `--cfg` 7.5, or 4 for an edit with `--image-cfg` 1.5. `--dreamlite2-ref DUMP` compares the text encoder, the first step, the latent and the image with a dump of `tools/dreamlite2_ref.py`, taking its prompt and settings. See [DreamLite2](MODELS.md#dreamlite2) |
| `--wegen2` | WeGen2: text to image in pixels from the file `tools/wegen2_convert.py` writes (`--dit`, default `diffusion_models/WeGen2-nvfp4.safetensors`), and with `--image` (any size, repeatable, in order) an edit or composition of those pictures. Takes `--prompt` (as written: the model's own prompt enhancer isn't run), `--prompt-file`, `--seed`, `--width`/`--height` (multiples of 32), `--steps` (schedule points, 50: one fewer Euler updates), `--cfg` (text guidance, 4), `--image-cfg` (an edit's guidance by its pictures, 1, off), `-n` and `--batch`. `WEGEN2_DUMP=<dir>` writes the first step's velocities and the last state for `tools/wegen2_ref.py --compare` (whose `--fake-int8` rounds as `--lossy` does); `WEGEN2_PROFILE=1` times each pass. See [WeGen2](MODELS.md#wegen2) |
| `--generate-text` | write text instead of an image: `--prompt` (or each line of `--prompt-file`) rewritten as a detailed image prompt, printed to stdout. `--system "..."` replaces the instruction (empty for none), and `--max-tokens` (512, or 6144 with `--thinking`) limits the reply. `--thinking` has Qwen3.5 think first; the thinking isn't printed. `--te` picks the model, a Qwen3-VL 4B (the default, Krea 2's) or 8B (Qwen Image 2.1's) text encoder, or a Qwen3.5 9B (MOSS Image's). `--lora` applies at its clip strength, to the language model and the vision tower. `--drafts N` (3, 0 to 3) is how many tokens Qwen3-VL drafts after each one from the conversation so far and checks in the same pass; 0 writes one a pass. It changes the speed only, not what replies are drawn from. `--seed` and `-n` apply. See [Text generation](MODELS.md#text-generation) |
| `--temperature` (0.7), `--top-k` (64), `--top-p` (0.95), `--min-p` (0.05), `--repetition-penalty` (1.05), `--presence-penalty` (0) | `--generate-text`: how tokens are drawn, with the defaults of ComfyUI's Generate Text node. `--temperature 0` takes the likeliest token |
| `--tipo`, `--tipo-caption`, `--tipo-length L` | expand `--prompt` (or each line of `--prompt-file`) with TIPO v2.1: its tags, then the new ones, and with `--tipo-caption` a caption, printed to stdout (what the model wrote goes to stderr). `--te` is TIPO's `model.safetensors`, with its `tokenizer.json` beside it. `--tipo-length` is `very_short`, `short`, `long` (the default) or `very_long`. `--width` and `--height` give the aspect ratio the model is told; `--seed`, `-n`, `--max-tokens` (512) and the sampling flags apply, with KGen's defaults: temperature 0.5, top-k 80, top-p 0.95, min-p 0.05, repetition penalty 1.17. `--dump a.safetensors` writes the prompt, its ids and the scores after each, for `tools/tipo_ref.py`, instead. See [TIPO](MODELS.md#tipo) |
| `--clip-layer N` | SD 1.x and SDXL: `CLIPSetLastLayer`'s `stop_at_clip_layer`, `-2` for "clip skip 2" |
| `--style-image a.png`, `--style-adain`, `--style-no-attention`, `--style-strength`, `--style-steps`, `--style-blocks`, `--style-adain-blocks`, `--style-frame`, `--style-shuffle`, `--style-caption`, `--style-megapixels` | Anima: take a picture's art style without training, see [Activation steering](STEERING.md#style-from-a-picture-anima-experimental). Krea 2 takes `--style-image` with `--style-adain`, `--style-steps`, `--style-adain-blocks`, `--style-caption` and `--style-megapixels` |
| `--init-image a.png`, `--denoise` | Anima: img2img from a picture resized to `--width` x `--height` |
| `--concept`, `--concept-null`, `--concept-alpha`, `--concept-steps`, `--concept-blocks` | Anima: steer cross-attention towards a concept prompt, see [Activation steering](STEERING.md) |
| `--steer FILE[:ALPHA[:STEPS[:BLOCKS]]]`, `--steer-record`, `--steer-tokens` | Anima: residual steering vectors and maps, and the recordings they are fitted from, see [Activation steering](STEERING.md) |
| `--steer-alpha`, `--steer-steps`, `--steer-blocks`, `--steer-no-preserve` | Anima: the defaults for the parts a `--steer` leaves out: the strength in multiples of the file's `norm` (1), the steps steered as `a-b` with `b` exclusive (`0-3`), the blocks (every one); and leaving steered tokens at their new norm rather than rescaling them back |
| `--steer-token-blocks`, `--steer-token-steps`, `--steer-token-stride` | Anima, with `--steer-tokens`: the blocks whose tokens are kept (`8,13,18`), the steps (`0-4`), and keeping every Nth image token (33) |
| `--snapref file`, `--image a.png`, `--snapref-mode`, `--snapref-strength`, `--snapref-fidelity`, `--snapref-megapixels`, `--snapref-roles`, `--snapref-style-strength`, `--snapref-two-characters` | Anima: the SnapRef reference adapter with pictures of a character, with `--snapref-mode style` of an art style, or with `--snapref-mode mix` both, each picture in the mode `--snapref-roles` gives it (repeatable `--image`). `--snapref-two-characters` (v3 on): each character picture is a different character, two at most; see [SnapRef](MODELS.md#snapref) |
| `--refrain-passes 1\|2\|3`, `--image a.png`, `--refrain-mode cs\|char\|style\|mix`, `--refrain-roles char,style`, `--refrain-strengths 1,0.6`, `--refrain-fidelity`, `--refrain-two-characters`, `--refrain-layout left\|right\|free`, `--refrain-divider`, `--refrain-all-blocks` | Anima with a Refrain file in `--dit`: how often its repeating blocks run (2 by default), and up to eight pictures of characters or art styles (repeatable `--image`). `--refrain-two-characters` takes two character pictures of two different people, and `--refrain-layout` says which side the first one is on; see [Refrain](MODELS.md#refrain) |
| `--snapref file` with `--moss`, `--image a.png`, `--snapref-strength`, `--snapref-fidelity`, `--snapref-weights 1,0.5`, `--snapref-background auto\|remove\|keep` | MOSS Image: SnapRef Moss with one to four pictures of a character, each read where it is opaque or where isnetis finds the character; see [SnapRef Moss](MODELS.md#snapref-moss) |
| with a v4 adapter: `--snapref-mode cs\|char\|style\|mix`, `--snapref-character-strength`, `--snapref-style-strength`, `--snapref-roles char,style`, `--snapref-two-characters` | MOSS Image: SnapRef Moss v4's modes, as the node's: Character & Style reads the pictures as a character and as a style at once, Mix gives each picture a role, and two characters reads each as a different person; see [SnapRef Moss v4](MODELS.md#snapref-moss-v4). PRE1 has one mode (`--snapref-mode char`) |
| `--image a.png` | Qwen Image 2.1 edits: each image goes to the text encoder and into the sequence as a reference latent (repeatable); the prompt then says what to change, as in `put the boat from picture 2 on the sea in picture 1`. Output is RGBA |
| `--image a.png`, `--ref-video a.mp4`, `--ref-video-sound`, `--ref-audio a.wav`, `--first-frame a.png`, `--last-frame b.png` | MiniMax H3: reference pictures, `<Picture n>` in the prompt, reference videos read by `ffmpeg` at 24 fps from the first video stream with rotation applied, `<Video n>`, and reference audio, `<Audio n>` (all repeatable); `--ref-video-sound` passes the videos' soundtracks, which are numbered before the audio; and keyframes stretched to the clip. MiniMax-H3-Image: pictures to edit or refer to. See [reference pictures](MODELS.md#reference-pictures-and-keyframes) |
| `--qwen21-vae-check ref.safetensors` | Qwen Image 2.1: compare the VAE with `tools/qwen21_ref.py --vae-only` |
| `--ming-vae-check ref.safetensors` | Ming-Image: compare the VAE with `tools/ming_ref.py --vae-only` |
| `--fp4-weights` | Anima only, a test: quantize a bf16 checkpoint's block projections over the image's tokens to NVFP4 as it loads and run them on RTX 50-series FP4 tensor cores, about 19% faster per step than int8 and further from bf16. LoRAs and SnapRef are refused, as is an int8 file. See [FP4 weights](MODELS.md#fp4-weights-test) |
| `--no-quant` | Anima and MOSS Image: run a bf16 checkpoint in bf16, rather than quantizing its blocks to int8 as it loads. SD 1.x and SDXL: keep the UNet's transformer linears in fp16 rather than int8 |
| `--lossy` | Faster paths whose images aren't byte-identical to the default ones: Anima's int8 cross-attention skips the prompt's zero padding, MOSS Image's int8 blocks use a fast SiTU activation, WeGen2's attention and shared experts are quantized to int8 (edits move furthest), and the vision tower that reads prompt pictures (Krea 2, Qwen Image 2.1, MiniMax H3) runs its attention in bf16 flash attention instead of f32. See [MODELS.md](MODELS.md#anima) for what each changes |
| `--fp16-shortcuts` (alias `--fp16-shortcut`) | On by default on Turing (sm_75), off elsewhere. Runs large bf16 products in scaled fp16 with f32 sums. Also speeds up H3-Image edits, runs most of [DreamLite2](MODELS.md#dreamlite2)'s products in fp16 instead of f32, and runs pi-H3's NVFP4 linears in int8. Rounding can change pixels even on int8 checkpoints with bf16 layers. Explicit enablement requires sm_70 through sm_79. See [measurements](MODELS.md#fp16-shortcuts-on-an-rtx-20-series). |
| `--no-fp16-shortcuts` | Disable these shortcuts to reproduce the previous Turing precision setting. Choose at most one of the two flags. This leaves other fp16 operations, including H3's tiled NVFP4 fallback, in place. |
| `--flux2-vae-check ref.safetensors` | MOSS Image: compare the Flux 2 VAE encoder with `tools/flux2_vae_ref.py` |
| `--frames N` | Positive H3 video length, snapped up to the 17k + 5 grid (default 5) |
| `--sparse sol` or `--sparse sla` | H3 block-sparse attention, as ComfyUI's Model Sparse Attention node: Sol-Attn's adaptive threshold (`--sparse-tau`, default 1.3) or SLA-style top-k (`--sparse-keep` percent, default 10). `--sparse-start` (default 0.2), `--sparse-min-tokens` (default 12288) and `--sparse-extra-tokens` (default 256) are the node's start_percent, min_tokens and extra_tokens; see [sparse attention](MODELS.md#sparse-attention) |
| `--prune-refs TAU` | MiniMax H3: leave out a reference video's tokens that change by less than TAU standard deviations of its latent from their last kept copy (the first latent frame stays whole), so still parts are read once. Not byte-identical; untested on real clips. See [MiniMax H3](MODELS.md#minimax-h3) |
| `--h3-compact` | MiniMax H3's NVFP4 video checkpoint on a GPU without native FP4: always share the evaluation's buffers and run the MLP in two parts, which takes less VRAM and a little longer. By default this happens above 16,384 tokens. Refused on other H3 video files, with native FP4, and with flash or sparse attention. With `--dump`, the dumped evaluation keeps separate buffers. See [the RTX 2060's measurements](MODELS.md#pi-h3-in-int8-on-the-rtx-2060) |
| `--no-h3-compact` | Never share those buffers, even for a long clip, which then needs more VRAM. Choose at most one of the two flags |
| `--ref-kv-refresh N` | MiniMax H3: compute the keyframes' and references' rows every N evaluations of each prompt side and reuse their keys and values, kept in page-locked RAM, in between. Not byte-identical; refused with sparse attention; untested on real clips. 0 or 1 is off. See [MiniMax H3](MODELS.md#minimax-h3) |
| `--sparse sol3` | H3 Sol³ sparse attention, as MagoNodes' Sol³ Sparse Attention node. `--sol3-dense-steps` (default 1) and `--sol3-dense-blocks` (default 1) are its dense_steps and dense_first_blocks, and `--sparse-min-tokens` defaults to 4096. Sol-Attn's `--sparse-tau`, `--sparse-keep`, `--sparse-start` and `--sparse-extra-tokens` are refused with it. Its exact tokens use int8 unless `--attention flash` makes the whole call bf16; see [Sol³](MODELS.md#sol³) |
| `--sparse spark` | H3 Spark-H3 sparse attention, as its MiniMax H3 Spark Attention node on the fidelity preset. `--sparse-keep` (default 20) is the percent of the video's key blocks each query block attends exactly, `--spark-warmup` (default 20) the percent of the schedule's steps, rounded up, that stay dense first, and `--sparse-min-tokens` keeps its default of 12288. `--spark-no-reblock` and `--spark-no-reweight` are its ablations. Sol-Attn's `--sparse-tau`, `--sparse-start` and `--sparse-extra-tokens` are refused with it. Works in SwarmUI with the server's `--spark`; see [Spark](MODELS.md#spark) |
| `--context-windows 124,39` | H3: sample in context windows of LENGTH,OVERLAP frames (length at least 22), as SwarmUI's Video Context Window: pyramid blending and FreeNoise; see [context windows](MODELS.md#context-windows) |
| `--riflex [K]` | H3 text-to-video: RIFLEx on the time axis's RoPE frequency K (default 8), slowed so that its period covers the clip over 0.9. Changes nothing below about 339 frames. In SwarmUI it is the comfy-rust extension's RIFLEx Frequency; see [RIFLEx](MODELS.md#riflex) |
| `--lora path[:strength[:clip_strength]]` | repeatable, see [LoRAs](#loras) |
| `--models`, `--dit`, `--te`, `--vae` | model folder, or individual files |
| `--dump f.safetensors`, `--ref-noise ref.safetensors` | parity debugging against `tools/ref_dump.py` |
| `--pixal3d image.png` | Pixal3D: a GLB of the object in the PNG (its alpha is the mask; an opaque image is cut out with BiRefNet first), written to `-o`; see [Pixal3D](MODELS.md#pixal3d) |
| `--remove-background image.png`, `--birefnet model.safetensors` | BiRefNet: the PNG with its background made transparent, written to `-o`; `--birefnet` is also the model `--pixal3d` cuts out with (default `background_removal/birefnet.safetensors`) |
| `--birefnet-check ref.safetensors` | BiRefNet: the stage-by-stage comparison with `tools/birefnet_ref.py` |
| `--moss --dit <MOSS-TARD checkpoint>`, `--moss-tard-table file`, `--moss-tard-strength 0..2.5`, `--moss-tard-blend` | MOSS-TARD: read embedded artist engrams automatically or use a standalone BF16 engram table. Use comma-separated `by artist`, `@artist`, or exact bare names, and `(@artist:0.8)` for weights. The default concatenates the engrams. Explicit names support typo matching. Requests with an artist attention bias need int8 attention. |
| `--skip-layers 22`, `--skip-layers-percent 0 1` | MOSS Image: skip-layer guidance, as ComfyUI's `SkipLayerGuidanceDiTSimple`. The listed blocks are left out of the negative prompt's pass between the two fractions of the schedule; SnapRef Moss was evaluated with `22`. See [SnapRef Moss](MODELS.md#snapref-moss) |
| `--isnetis-check ref.safetensors` | isnetis, SnapRef Moss's background matte: the comparison with ONNX Runtime from `tools/isnetis_ref.py` |
| `--super-res image.png`, `--vsr nvngx_vsr.dll` | NVIDIA RTX Video Super Resolution: the PNG upscaled, written to `-o`. `--vsr` is NVIDIA's model with its runtime beside it (default `upscale_models/nvidia-vfx/nvngx_vsr.dll`); see [RTX Video Super Resolution](MODELS.md#rtx-video-super-resolution) |
| `--vsr-scale`, `--vsr-mode` | RTX Video Super Resolution: the scale, 1 to 4 (default 2), rounded to a multiple of 8 pixels as ComfyUI's node does; and the mode, `low`, `medium`, `high` or `ultra` (default), or any other `nvvfx` quality level such as `highbitrate-ultra`. The `denoise-*` and `deblur-*` modes keep the size |
| `--fov`, `--resolution`, `--max-faces`, `--no-texture`, `--pixal3d-seeds a,b,c,d` | Pixal3D: the photo's field of view, the refine stage's voxel resolution, the triangle limit, a grey mesh, and the four samplers' seeds |
| `--triposplat image.png` | TripoSplat / Idol: a gaussian splat (PLY) of the object in the PNG (its alpha is the mask; an opaque image is cut out with BiRefNet first), written to `-o`; `--dit`, `--clip-vision` and `--vae` pick the flow model, DINOv3 ViT-H and Flux 2 VAE, `--splat-decoder` the octree gaussian decoder; see [TripoSplat and Idol](MODELS.md#triposplat-and-idol) |
| `--splat-steps`, `--splat-cfg`, `--gaussians`, `--decode-seed`, `--triposplat-check ref.safetensors` | TripoSplat: the sampler's steps (20) and CFG (3), the gaussians to decode (262144), the decode's point-sampling seed (default `--seed`), and the stage-by-stage comparison with `tools/triposplat_ref.py` |
| `--relayvsr-check ref.safetensors` | RelayVSR: compare the keyframe model and the Flash decoder with a dump of `tools/relayvsr_ref.py`; `--dit` and `--vae` pick the files (default the x2 model and its decoder) |
| `--steppe-check ref.safetensors` | Steppe: compare with a dump of `tools/steppe_ref.py`. `--vae` is `ayvae_2d.safetensors`, and `--dit` the upscaler or translator; without it only AyVAE is compared |
| `--seedvr-check ref.safetensors` | SeedVR2: the stage-by-stage comparison with `tools/seedvr_ref.py` (a picture, or a clip with its `--frames`); `--dit` and `--vae` pick the files (default `diffusion_models/SeedVR2/seedvr2_3b_int8_convrot.safetensors` and `VAE/SeedVR2/seedvr2_ema_vae_fp16.safetensors`); `SEEDVR_FLASH=1` runs it with flash attention |
| `--clip-vision`, `--texture-vae`, `--pixal3d-check ref.safetensors` | Pixal3D's DINOv3 and texture VAE files (`--dit` and `--vae` are its diffusion model and shape VAE), and the stage-by-stage comparison with `tools/pixal3d_ref.py` |

Set `PROFILE=1` to print the time of each stage per step and per decoded tile. Stages are timed with events on the compute
stream, so the run keeps its overlap and its output.

## LoRAs

For models that support LoRAs, use SwarmUI or repeat `--lora path[:strength[:clip_strength]]` on the CLI.
Adapters apply in the order given. Both strengths must be finite. The model strength defaults to 1 and
the text encoder strength defaults to the model strength. H3 uses the model strength. `--generate-text`
uses the text encoder strength. The CLI checks that the files exist before loading the model.

```bash
target/release/diffusion.exe --moss --lora moss-dmdv1.safetensors --steps 8 --cfg 1 -p "a stone lighthouse on a sea cliff at dawn, no people" -o lighthouse.png
```

They are baked, as ComfyUI does for quantized weights: each patched int8 weight is dequantized to bf16 (float32 in a text
encoder), the patches are added in that dtype, and it is requantized with new row scales and stochastic rounding seeded by the module's name. Sampling
then runs the same int8 kernels, so a LoRA costs no time per step. Only tensors whose patches changed are rewritten, and
removing a LoRA puts the file's bytes back. Prompts are encoded again after a change, because their contexts come out of
the diffusion model.

Compared with ComfyUI under DynamicVRAM, which SwarmUI's `main.py` uses, on the same LoRAs at 1024x1024:

| | Krea 2 (2 LoRAs, 12 GB model) | Anima (Turbo LoRA) | MOSS Image (DMD LoRA) |
|---|---|---|---|
| Bake, files cached | 2.7 to 3.5 s | 0.4 to 0.7 s | 1.2 to 1.7 s |
| ComfyUI's first run minus a later run (includes loading the model) | about 27 s | about 2.4 s | about 12 s |
| Sampling with the LoRA | 615 ms/step | 128 ms/step | 289 ms/step |
| ComfyUI, later runs | 1102 ms/step | 223 ms/step | 309 ms/step |
| Baked weights | identical | identical | identical |
| Image PSNR with LoRA / same settings without | 31.6 dB / not measured | 21.2 / 25.6 dB | 22.3 / 40.3 dB |

"Identical" means every value of the bf16 weight, the row scales and the int8 weight. That was checked on three Krea 2
modules, four Anima modules, and all 168 MOSS Image weights by fingerprint. What still differs is what already differed
without a LoRA. MOSS Image's error in one model step is the same either way (3.2% and 2.8%), and the DMD LoRA's short
path magnifies it, as Turbo trajectories do on Krea 2. Check this with `tools/lora_ref.py` and `tools/lora_cmp.py`.

Like ComfyUI, keys that match nothing in the model are logged and ignored, so a LoRA for another model changes nothing.
On Anima, a LoRA for the 28-block model is moved to the matching blocks of Anima-2.9B, which ComfyUI needs a custom node
for, and one with more blocks than the model has is refused; see [Anima-Gem-2.9B](MODELS.md#anima-gem-29b).

### LoRA formats

Every format in ComfyUI's `comfy.weight_adapter` and `load_lora` reads on Krea 2, Anima and MOSS Image, with all its key styles:

* Plain LoRA in each naming (`lora_up`/`lora_down`, `lora_A`/`lora_B`, the diffusers, Mochi, transformers and `.default` forms), `alpha`, and LoCon mid weights
* DoRA on any adapter, LoHa, LoKr, GLoRA, OFT, BOFT
* `diff`, `diff_b`, `w_norm`, `b_norm` and `set_weight`; when a file patches a weight twice the last wins, as in ComfyUI
* Text encoder patches, with `lora_te_`, `text_encoders.<encoder>.transformer.model.` and `text_encoders.transformer.model.` keys, at their own clip strength
* MOSS Image control adapters, whose extra inputs are zeros because control images aren't supported yet

`tools/lora_formats.py` writes one file with every format on real modules, to compare through `tools/lora_ref.py` and
`tools/lora_cmp.py`. The results against ComfyUI, on Krea 2, Anima and MOSS Image, with the files' values random:

| Format | Patched weights compared with ComfyUI |
|---|---|
| Plain, `alpha`, LoCon mid, LoHa, LoKr, GLoRA, `diff`, `set`, `w_norm` | identical |
| Tucker LoHa | under 1e-8 |
| DoRA | within 2e-4, from the norm's rounding |
| Text encoder patches on Krea 2 and MOSS Image | float weights identical; about 0.0001% of int8 values off by 1 |

Differences to know about:

* **ComfyUI fails on OFT, BOFT and Tucker LoKr here.** On these int8 models its adapters log an error and skip the module, the first two
  because they mix float32 and bf16, the last in `torch.kron`. These apply them instead, so a file using them gives a different image from ComfyUI. OFT and BOFT were
  compared with ComfyUI's adapters run by hand in float32, and agree to 1.6% of the change. Tucker LoKr has no reference result.
* LoHa and LoKr multiply out to a full weight on the host, so a large file bakes slowly: 13 full-size patches on Krea 2 took 73 s, against 11 s for 228 plain ones.
* Anima's text encoder keeps bf16 weights where ComfyUI computes in float32, so patched weights there are rounded to bf16.
* Text encoder LoRAs on the Qwen3-VL encoders (Krea 2's, Qwen Image 2.1's, Ideogram 4.6's) also patch the vision tower, which
  reads Prompt Images, in ComfyUI's `transformer.visual` names; images encoded before the change are encoded again.
* Refused with an error: reshaped patches, which widen a model's inputs; text encoder patches to the vision tower on other
  encoders, `embed_tokens` or norm weights this engine doesn't store as patchable; control images; different LoRAs on the positive and negative text encoders;
  and LoRA hooks. Files for ComfyUI custom nodes, such as SnapRef's `anima_ref_kv`, match no key and change nothing, as in ComfyUI.
  SnapRef files go to `--snapref` instead.
* LakonLab adapters (pi-H3's) load through `--lora` on H3 and apply as a whole, as ComfyUI-piFlow's `Load LakonLab Adapter`
  applies them: LoRA pairs at the given strength, replaced weights and, in a DWD adapter, a pixel head that writes the
  frames in place of the video VAE ([details](MODELS.md#pi-h3)). One per run.

## Samplers

Text generation, TIPO, Nemotron, Beers-CPT, DreamLite2 and WeGen2 refuse `--scheduler`. A one-step `kl_optimal` schedule
starts at the high endpoint and ends at zero. Adaptive DPM stops with an error on a nonfinite estimate, a step
that cannot advance, or repeated rejection.

Every ComfyUI sampler and scheduler runs on the image and video models, plus SwarmUI's `turbo`, `align_your_steps`,
`flux2`, `ideogram4`, `ideogram4turbo` and `ltxv` (`ltxv-image` is refused), and Ideogram 4.6's `ideogram46`, its Sigma Min, Sigma Max and Rho overrides,
and any CFG with a negative prompt, now including Krea 2. One more scheduler, `hyperflow`, is HyperFlow H3 Flash's
4, 6 or 8-step grid and runs on that model only, with `euler` or `res_multistep` ([details](MODELS.md#hyperflow-h3-flash)).
Another, `piflow`, is ComfyUI-piFlow's pi-Flow schedule for H3 with a pi-H3 1.0 adapter, and `piflow_1_5` is the one
for pi-H3 1.5's adapters ([details](MODELS.md#pi-h3)):

```bash
target/release/diffusion.exe --anima --sampler dpmpp_2m_sde_gpu --scheduler karras --steps 12 --cfg 4 --negative "lowres" -p "no humans, scenery, mountain lake"
```

They are ports of ComfyUI's code in f32 ([`src/samplers.rs`](../src/samplers.rs)), running on the host between model evaluations.
Evaluations cost what they did: Anima at 122 ms and Krea 2 at 574 ms at 1024x1024, with the latent's transfers included.
`--sampler ab3` uses an extra evaluation at the midpoint of the first nonzero interval, then integrates
up to three past derivatives on the actual sigma grid. Repeated sigma values cost no evaluation.
The Brownian samplers reimplement `torchsde.BrownianTree` and `numpy.random.SeedSequence`, for the CPU and GPU variants.

`tools/sampler_ref.py` runs ComfyUI's own samplers on an analytic mock model, and `tests/samplers_match_comfy.rs` replays that:

| Check | Result |
|---|---|
| Every scheduler, on flow, Flux and SD's discrete EPS model samplings at several step counts | worst relative error 1.7e-6 |
| Every sampler in several setups on the same three, same sigmas passed to the model in the same order | worst relative error 1.3e-5 (`dpmpp_sde_gpu`), most about 1e-7 |
| Brownian increments at full latent size, CPU and GPU | equal to rounding |

So the gap to ComfyUI on a real model is the gap the model already has. Stochastic and high CFG paths magnify it: on
Anima, `dpmpp_2m_sde_gpu` with `beta` at CFG 4 is 11 dB from ComfyUI, and also 12 dB from this engine under the other
attention backend. `dpmpp_2m_sde` with `karras` is 24 dB.

Differences to know about:

* `dpm_adaptive` picks its steps from the whole batch, as in ComfyUI, unless the batch doesn't fit in VRAM at once: then it
  picks them per part, so such batches can differ.
* `dpm_fast` and `dpm_adaptive` stop at the last non-zero sigma, as in ComfyUI, so they can leave visible noise.
* Combinations ComfyUI runs badly run badly here too: `turbo` and `align_your_steps` use sigmas above 1 on these models.
* The Brownian samplers (`dpmpp_sde`, `dpmpp_2m_sde`, `dpmpp_3m_sde` and their variants) generate their noise on the CPU, even
  the `_gpu` ones. An 8-step Anima image at 1024x1024 took 2.4 s with `dpmpp_2m_sde` and 2.0 s with its `_gpu` variant, against
  1.3 s with `euler`.
