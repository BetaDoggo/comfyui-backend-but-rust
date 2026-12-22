# ComfyUI-MossTard

Self-contained ComfyUI loader & fuzzy artist tokenizer for **[MOSS-TARD v1.0](https://huggingface.co/lylogummy/MOSS-TARD-v1)** (*Transformative Artist Retrieval Diffusion*) — **5,002 Danbooru artist engrams** (`Direct K=4`, pure exact-BF16) embedded directly inside a single `BF16` or native `INT8 ConvRot` checkpoint.

- **Weights & Full Showcase:** [huggingface.co/lylogummy/MOSS-TARD-v1](https://huggingface.co/lylogummy/MOSS-TARD-v1)
- **SD WebUI Forge Neo Extension:** [github.com/GumGum10/sd-forge-mosstard](https://github.com/GumGum10/sd-forge-mosstard)

![MOSS-TARD 5,002 Artist Engrams Showcase](assets/github_sfw_styles.jpg)
![Trigger Syntax Parity](assets/hero_trigger_syntax_parity.jpg)

## Install
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/GumGum10/ComfyUI-MossTard.git
```
Restart ComfyUI (**zero extra pip dependencies**).

Download `MossTard_v1_bf16.safetensors` (`10.33 GB`) and/or `MossTard_v1_int8_convrot.safetensors` (`5.58 GB`, native `comfy-kitchen` — ~2.5× faster, half VRAM) from **[lylogummy/MOSS-TARD-v1](https://huggingface.co/lylogummy/MOSS-TARD-v1)** into `ComfyUI/models/diffusion_models/`.

## Usage
1. Add **`MOSS-TARD Checkpoint Loader (BF16 / INT8)`**, select your checkpoint, and wire in your `Qwen3.5-9B` (`moss_image`) `CLIP`.
2. Wire `(model, clip)` straight into **stock `CLIP Text Encode`** + **`ModelSamplingAuraFlow`** (`shift=3.0–5.0`) + **`KSampler`** (`20–22` steps, `CFG 3.2`, `euler`, `simple`).
3. Use any trigger syntax in your prompt (0% false positives on Danbooru tags):
   - `by <artist>` — `by chen bin`, `(by mika pikazo:0.75)`
   - `@<artist>` — `@wlop`, `(@terada tera:0.8)`
   - Bare / fuzzy — `chen bin`, `torino aqua`, `askzy`, `tianling douhe fangdoye`
   - Mix freely — `by mika pikazo, by wlop` (`concat`) or `(by chen bin:0.65), (@terada tera:0.65)` (`blend`)

Also includes **`MOSS-TARD Prompt Encode`** (live `@` / `by ` web UI autocomplete), **`MOSS-TARD Apply Engrams`**, and `tools/pack_engrams.py` to embed custom engram tables into single-file checkpoints.

## Credits & License
Built for **`MossYume_v02`** / **MOSS-Image**; engram architecture inspired by **Lodestone Rock**. Code is MIT-licensed.
