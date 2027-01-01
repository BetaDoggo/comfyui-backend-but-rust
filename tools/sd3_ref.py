"""ComfyUI's Stable Diffusion 3.5 Medium or 3 Medium with its prompt and first model evaluation dumped. Compare with a --dump of
the CLI (--sd3) on the same arguments with tools/flux_cmp.py.

The diffusion model runs in bf16, as this engine's does, whatever ComfyUI would pick for the GPU.

usage: python sd3_ref.py <out_dir> --dit model.safetensors [--te clip_g.safetensors --te clip_l.safetensors --te t5xxl.safetensors]
           [--vae vae.safetensors] [--prompt "..."] [--negative "..."] [--size W H] [--steps N] [--seed N] [--shift S] [--cfg C]
           [--scheduler simple|sgm_uniform|normal|beta] [--full]
           [--lora file[:strength] ...] [--clip-strength X] [--capture MODULE ...]

--te     one to three of the text encoders, in any order; the default is what the checkpoint holds
--vae    the default is the checkpoint's own
--full   sample every step with Euler and save image.png, instead of stopping after the first evaluation
--lora   on both models, as LoraLoader puts it; --capture saves a module's patched weight for tools/lora_cmp.py
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comfy_env  # noqa: E402
COMFY = comfy_env.use_comfy()

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--dit", required=True)
ap.add_argument("--te", action="append", default=[])
ap.add_argument("--vae")
ap.add_argument("--prompt", default="no humans, scenery, a stone lighthouse on a rocky coast at sunset, calm sea, photograph")
ap.add_argument("--negative", default="")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--size", type=int, nargs=2, default=[1024, 1024])
ap.add_argument("--steps", type=int, default=40)
ap.add_argument("--scheduler", default="simple", choices=["simple", "sgm_uniform", "normal", "beta"])
ap.add_argument("--shift", type=float, default=3.0)
ap.add_argument("--cfg", type=float, default=4.5)
ap.add_argument("--full", action="store_true")
comfy_env.lora_options(ap)
args, _ = ap.parse_known_args()
sys.argv = [sys.argv[0], "--bf16-unet"]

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
import comfy.samplers
import comfy.sd
import comfy.utils

comfy_env.aimdo_enable()
os.makedirs(args.out, exist_ok=True)
dump = {}


def put(name, t):
    dump[name] = t.detach().to("cpu", copy=True).contiguous()
    print(f"{name}: {tuple(t.shape)} {t.dtype}")


class Stop(Exception):
    pass


model, clip, vae = comfy.sd.load_checkpoint_guess_config(args.dit, output_vae=args.vae is None, output_clip=not args.te)[:3]
if args.te:
    clip = comfy.sd.load_clip(ckpt_paths=args.te, clip_type=comfy.sd.CLIPType.SD3)
if args.vae:
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(args.vae))
if clip is None:
    sys.exit("the checkpoint holds no text encoder: give them with --te")
print("text encoder", type(clip.cond_stage_model).__name__)
comfy_env.capture_requantized(args.capture, dump)
model, clip = comfy_env.add_loras(model, clip, args)
positive = clip.encode_from_tokens_scheduled(clip.tokenize(args.prompt))
put("cond", positive[0][0][0].float())
put("pooled", positive[0][1]["pooled_output"][0].float())
negative = clip.encode_from_tokens_scheduled(clip.tokenize(args.negative)) if args.cfg != 1.0 else positive

lf = model.model.latent_format
print("model", type(model.model).__name__, "latent", type(lf).__name__, "dtype", model.model.get_dtype())
sampling = model.get_model_object("model_sampling")
sampling.set_parameters(shift=args.shift, multiplier=1000)

w, h = args.size
latent = torch.zeros([1, lf.latent_channels, h // 8, w // 8], device=comfy.model_management.intermediate_device())
noise = comfy.sample.prepare_noise(latent, args.seed)
sigmas = comfy.samplers.calculate_sigmas(sampling, args.scheduler, args.steps)
put("sigmas", sigmas)


def callback(step, x0, x, total):
    if step == 0:
        put("denoised0", x0)
        if not args.full:
            raise Stop


try:
    samples = comfy.sample.sample_custom(model, noise, args.cfg, comfy.samplers.sampler_object("euler"), sigmas, positive, negative, latent, callback=callback,
        seed=args.seed)
    put("samples", lf.process_in(samples)[0])
    if vae:
        image = vae.decode(samples).detach().float().cpu()
        image = image.reshape(-1, *image.shape[-3:])[0].numpy()
        Image.fromarray((image * 255.).clip(0, 255).astype(np.uint8), "RGB").save(os.path.join(args.out, "image.png"))
except Stop:
    pass
save_file(dump, os.path.join(args.out, "dump.safetensors"))
