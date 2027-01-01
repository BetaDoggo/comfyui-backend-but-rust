"""ComfyUI's Ming-Image with every stage dumped: text encoder, DiT, sampler and the RGBA VAE. Compare with
tools/ming_cmp.py.

Run with SwarmUI's ComfyUI and its Python (ref/ComfyUI predates Ming-Image). The prompt is encoded the way SwarmUI's
graph does it, with SwarmTextEncodeAdvanced. Files default to the 0.2 Design ones under MODELS_ROOT.

usage: python_embeded/python.exe ming_ref.py <out_dir> [--prompt "..."] [--size W H] [--steps N] [--seed N]
           [--cond dump.safetensors] [--no-image] [--vae-only] [--lora file[:strength] ...] [--capture MODULE ...]

--cond     sample with the engine's conditioning (cap and direct of its --dump) instead, to compare the DiT alone
--no-image stop after the text encoder
--vae-only encode and decode an image of fixed random pixels instead
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comfy_env  # noqa: E402
COMFY = comfy_env.use_comfy()
sys.path.insert(0, comfy_env.swarm_nodes())

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--prompt", default="no people, a stone lighthouse on a rocky coast at sunset, calm sea, photograph")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--size", type=int, nargs=2, default=[1024, 1024])
ap.add_argument("--steps", type=int, default=12)
ap.add_argument("--cond", default=None)
ap.add_argument("--no-image", action="store_true")
ap.add_argument("--vae-only", action="store_true")
ap.add_argument("--repeat", type=int, default=1)
comfy_env.lora_options(ap)
args, _ = ap.parse_known_args()
sys.argv = [sys.argv[0]]

comfy_env.aimdo_start()

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file
import comfy.options
comfy.options.enable_args_parsing()
import comfy.cli_args  # noqa
import comfy.memory_management
import comfy.model_management
import comfy.model_patcher
import comfy.sample
import comfy.samplers
import comfy.sd
import comfy.utils

comfy_env.aimdo_enable()
DIT = comfy_env.model("diffusion_models", "ming_image_0.2_design_int8_convrot.safetensors")
TE = comfy_env.model("clip", "ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors")
VAE = comfy_env.model("VAE", "MingImage", "ming_image_vae_bf16.safetensors")
os.makedirs(args.out, exist_ok=True)
dump = {}


def put(name, t):
    dump[name] = t.detach().to("cpu", copy=True).contiguous()
    print(f"{name}: {tuple(t.shape)} {t.dtype}")


def once(name):
    def h(_m, _in, out):
        if name not in dump:
            put(name, out[0] if isinstance(out, tuple) else out)
    return h


def save_image(t, path):
    a = t.detach().float().cpu().reshape(-1, *t.shape[-3:])[0]
    # truncated like ComfyUI's SaveImage
    Image.fromarray((a.numpy() * 255.).clip(0, 255).astype(np.uint8), "RGBA").save(path)


def finish():
    save_file(dump, os.path.join(args.out, "dump.safetensors"))
    raise SystemExit


vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(VAE))
print("vae dtype", vae.vae_dtype, "channels", vae.latent_channels, "out", vae.output_channels, "pad", vae.pad_channel_value)
if args.vae_only:
    g = torch.Generator().manual_seed(1)
    # smooth, so that the encoder sees something like a picture
    px = torch.nn.functional.interpolate(torch.rand([1, 4, 12, 16], generator=g), scale_factor=32, mode="bicubic").clamp(0, 1)
    put("vae_pixels", px.movedim(1, -1))
    put("vae_latent", vae.encode(px.movedim(1, -1)))
    back = vae.decode(dump["vae_latent"])
    put("vae_back", back)
    save_image(back, os.path.join(args.out, "vae.png"))
    finish()

if args.cond:
    d = load_file(args.cond)
    positive = [[d["cap"][None], {"direct_context": d["direct"][None]}]]
else:
    from SwarmComfyCommon.SwarmText import SwarmTextEncodeAdvanced
    clip = comfy.sd.load_clip(ckpt_paths=[TE], clip_type=comfy.sd.CLIPType.QWEN_IMAGE)
    # the model itself by the keys of its parts, whatever wraps it
    te = next(m for m in clip.cond_stage_model.modules() if hasattr(m, "connector") and hasattr(m, "thinker"))
    for i, layer in enumerate(te.thinker.layers):
        layer.register_forward_hook(once(f"layer{i}"))
    te.thinker.norm.register_forward_hook(once("final_norm"))
    last = []
    encode = clip.encode_from_tokens_scheduled

    def encode_from_tokens_scheduled(tokens, *a, **k):
        last.append(tokens)
        return encode(tokens, *a, **k)

    clip.encode_from_tokens_scheduled = encode_from_tokens_scheduled
    w, h = args.size
    t1 = time.perf_counter()
    positive = SwarmTextEncodeAdvanced().encode(clip, args.steps, args.prompt, w, h, w, h)[0]
    print(f"text encode {time.perf_counter() - t1:.2f}s")
    put("ids", torch.tensor([t[0] if isinstance(t[0], (int, float)) else -1 for t in next(iter(last[0].values()))[0]], dtype=torch.int64))
    put("cap", positive[0][0][0])
    print("extras", {k: tuple(v.shape) if torch.is_tensor(v) else v for k, v in positive[0][1].items()})
    put("direct", positive[0][1]["direct_context"][0])
    if args.no_image:
        finish()

comfy_env.capture_requantized(args.capture, dump)
model = comfy.sd.load_diffusion_model(DIT)
model, _ = comfy_env.add_loras(model, None, args)
dm = model.model.diffusion_model
ms = model.get_model_object("model_sampling")
print("model sampling", type(ms).__name__, "shift", getattr(ms, "shift", None), "dtype", model.model.get_dtype())
for name, module in [("x_embedder", dm.x_embedder), ("noise_refiner", dm.noise_refiner[-1]), ("context", dm.context_refiner[-1]), ("final", dm.final_layer)]:
    module.register_forward_hook(once(f"dit_{name}"))
for i in (0, 15, len(dm.layers) - 1):
    dm.layers[i].register_forward_hook(once(f"dit_layer{i}"))
dm.noise_refiner[0].adaLN_modulation.register_forward_hook(once("dit_mods"))

w, h = args.size
latent = torch.zeros([1, 16, h // 8, w // 8], device=comfy.model_management.intermediate_device())
latent = comfy.sample.fix_empty_latent_channels(model, latent)
print("latent", tuple(latent.shape))
noise = comfy.sample.prepare_noise(latent, args.seed)
steps = {}


def callback(step, denoised, x, total):
    steps[step] = denoised


for run in range(args.repeat):
    t1 = time.perf_counter()
    samples = comfy.sample.sample(model, noise, args.steps, 1.0, "euler", "simple", positive, positive, latent, seed=args.seed, callback=callback)
    torch.cuda.synchronize()
    print(f"run {run}: {time.perf_counter() - t1:.2f}s ({(time.perf_counter() - t1) / args.steps:.3f} s/step)")
put("sigmas", comfy.samplers.calculate_sigmas(ms, "simple", args.steps))
put("denoised0", steps[0].reshape(16, h // 8, w // 8))
put("samples", samples.reshape(16, h // 8, w // 8) * model.model.latent_format.scale_factor)
t1 = time.perf_counter()
image = vae.decode(samples)
print(f"decode {time.perf_counter() - t1:.2f}s")
put("image", image)
save_image(image, os.path.join(args.out, "image.png"))
finish()
