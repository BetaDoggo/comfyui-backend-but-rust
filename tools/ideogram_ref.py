"""ComfyUI's Ideogram 4.6 with every stage dumped: the text encoder's taps, the DiT's first evaluation, the sampler and the
Flux 2 VAE. Compare with tools/ideogram_cmp.py.

Needs a ComfyUI with Ideogram 4.6 (PR 18322, in SwarmUI's copy since December 2026), run with SwarmUI's Python. Files
default to the int8 ConvRot ones under MODELS_ROOT.

usage: python_embeded/python.exe ideogram_ref.py <out_dir> [--prompt "..."] [--size W H] [--steps N] [--seed N]
           [--image edit.png ...] [--prompt-image p.png ...] [--cfg C] [--negative "..."] [--no-image]
           [--lora file[:strength] ...] [--clip-strength X] [--capture MODULE ...]

--image         pictures to edit, VAE-encoded at their own size (cropped to a multiple of 16) and given with ReferenceLatent
--prompt-image  pictures for the text encoder, tokenized with the prompt as SwarmTextEncodeAdvanced does with SwarmUI's
                prompt images
--cfg           above 1, the negative is --negative with the prompt images and without references, as in SwarmUI's graph
--no-image      stop after the text encoder
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comfy_env  # noqa: E402
COMFY = comfy_env.use_comfy()

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--prompt", default="no humans, scenery, a stone lighthouse on a rocky coast at sunset, calm sea, photograph")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--size", type=int, nargs=2, default=[1024, 1024])
ap.add_argument("--steps", type=int, default=12)
ap.add_argument("--image", action="append", default=[])
ap.add_argument("--prompt-image", action="append", default=[])
ap.add_argument("--cfg", type=float, default=1.0)
ap.add_argument("--negative", default="")
ap.add_argument("--no-image", action="store_true")
comfy_env.lora_options(ap)
ap.add_argument("--dit", default=comfy_env.model("Stable-diffusion", "ideogram_4.6_int8_convrot.safetensors"))
ap.add_argument("--te", default=comfy_env.model("clip", "qwen3vl_8b_int8_convrot.safetensors"))
ap.add_argument("--vae", default=comfy_env.model("VAE", "flux2-vae.safetensors"))
args, _ = ap.parse_known_args()
sys.argv = [sys.argv[0]]

comfy_env.aimdo_start()

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file
import comfy.options
comfy.options.enable_args_parsing()
import comfy.cli_args  # noqa
import comfy.model_management
import comfy.sample
import comfy.sd
import comfy.utils
import node_helpers
from comfy_extras.nodes_ideogram4 import ideogram4_sigmas

comfy_env.aimdo_enable()
os.makedirs(args.out, exist_ok=True)
dump = {}


def put(name, t):
    dump[name] = t.detach().to("cpu", copy=True).contiguous()
    print(f"{name}: {tuple(t.shape)} {t.dtype}")


def finish():
    save_file(dump, os.path.join(args.out, "dump.safetensors"))
    raise SystemExit


clip = comfy.sd.load_clip(ckpt_paths=[args.te], clip_type=comfy.sd.CLIPType.IDEOGRAM4)
print("text encoder", type(clip.cond_stage_model).__name__)
comfy_env.capture_requantized(args.capture, dump)
_, clip = comfy_env.add_loras(None, clip, args)
if args.prompt_image:
    visual = clip.cond_stage_model.qwen3vl_8b.transformer.visual

    def hook(module, name):
        module.register_forward_hook(lambda _m, _in, out: put(name, out) if name not in dump else None)
    hook(visual.patch_embed, "vision_patch")
    hook(visual.blocks[0], "vision_block0")
    hook(visual.merger, "vision_merged")
def picture(p):
    return torch.from_numpy(np.asarray(Image.open(p).convert("RGB")).astype(np.float32) / 255.0)[None]


tokens = clip.tokenize(args.prompt, images=[picture(p) for p in args.prompt_image]) if args.prompt_image else clip.tokenize(args.prompt)
put("ids", torch.tensor([t[0] if isinstance(t[0], int) else 151655 for t in next(iter(tokens.values()))[0]], dtype=torch.int64))
t1 = time.perf_counter()
positive = clip.encode_from_tokens_scheduled(tokens)
print(f"text encode {time.perf_counter() - t1:.2f}s")
cond = positive[0][0][0].float()
# (seq, 4096 * 13), feature h * 13 + tap, back to the stacked taps (13, seq, 4096)
put("cond", cond.reshape(cond.shape[0], 4096, 13).permute(2, 0, 1))
if args.no_image:
    finish()

vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(args.vae))
if args.image:
    refs = []
    for p in args.image:
        px = torch.from_numpy(np.asarray(Image.open(p).convert("RGB")).astype(np.float32) / 255.0)[None]
        h, w = px.shape[1] // 16 * 16, px.shape[2] // 16 * 16
        refs.append(vae.encode(px[:, :h, :w]))
    positive = node_helpers.conditioning_set_values(positive, {"reference_latents": refs}, append=True)

model = comfy.sd.load_diffusion_model(args.dit)
model, _ = comfy_env.add_loras(model, None, args)
dm = model.model.diffusion_model
lf = model.model.latent_format
print("latent format", type(lf).__name__, "dtype", model.model.get_dtype())
if args.image:
    for i, r in enumerate(refs):
        put(f"ref{i}", lf.process_in(r)[0])


def once(name, pre=False):
    def h(_m, inp, out=None):
        if name not in dump:
            put(name, (inp[0] if pre else out)[0])
    return h


dm.layers[0].register_forward_pre_hook(lambda m, inp: once("input", True)(m, inp))
for i in (0, 1, len(dm.layers) - 1):
    dm.layers[i].register_forward_hook(once(f"layer{i}"))
dm.register_forward_hook(once("final"))

w, h = args.size
latent = torch.zeros([1, 128, h // 16, w // 16], device=comfy.model_management.intermediate_device())
noise = comfy.sample.prepare_noise(latent, args.seed)
sigmas = ideogram4_sigmas(args.steps, w, h, 1.25, 2.25, 0.25)
put("sigmas", sigmas)
t1 = time.perf_counter()
negative = positive
if args.cfg > 1:
    pictures = [picture(p) for p in args.prompt_image]
    negative = clip.encode_from_tokens_scheduled(clip.tokenize(args.negative, images=pictures) if pictures else clip.tokenize(args.negative))
samples = comfy.sample.sample_custom(model, noise, args.cfg, comfy.samplers.sampler_object("euler"), sigmas, positive, negative, latent, seed=args.seed)
torch.cuda.synchronize()
print(f"sampling {time.perf_counter() - t1:.2f}s")
# the engine's samples are at the model's scale
put("samples", lf.process_in(samples)[0])
image = vae.decode(samples)
put("image", image)
a = image.detach().float().cpu().reshape(-1, *image.shape[-3:])[0]
Image.fromarray((a.numpy() * 255.).clip(0, 255).astype(np.uint8), "RGB").save(os.path.join(args.out, "image.png"))
finish()
