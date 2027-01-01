"""ComfyUI's Z-Image, FLUX.1 (Kontext, schnell), Chroma, FLUX.2 or FLUX.3 with its prompt and first model evaluation dumped.
Compare with a --dump of the CLI on the same arguments with tools/flux_cmp.py.

The models run in bf16, as this engine does, whatever ComfyUI would pick for the GPU.

usage: python flux_ref.py <out_dir> --dit model.safetensors --te encoder.safetensors [--te clip_l.safetensors]
           --type flux|chroma|flux2|flux3|lumina2 --vae vae.safetensors [--prompt "..."] [--size W H] [--steps N] [--seed N]
           [--scheduler simple|beta|flux2] [--shift S] [--guidance G] [--cfg C] [--negative "..."] [--image edit.png ...]
           [--prompt-image p.png ...] [--full] [--lora file[:strength] ...] [--clip-strength X] [--capture MODULE ...]

--shift  Z-Image's, or FLUX's own; the default is the model's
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
ap.add_argument("--te", action="append", required=True)
ap.add_argument("--type", required=True, choices=["flux", "chroma", "flux2", "flux3", "lumina2"])
ap.add_argument("--vae")
ap.add_argument("--prompt", default="no humans, scenery, a stone lighthouse on a rocky coast at sunset, calm sea, photograph")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--size", type=int, nargs=2, default=[1024, 1024])
ap.add_argument("--steps", type=int, default=4)
ap.add_argument("--scheduler", default="simple", choices=["simple", "beta", "flux2"])
ap.add_argument("--shift", type=float)
ap.add_argument("--guidance", type=float)
ap.add_argument("--cfg", type=float, default=1.0)
ap.add_argument("--negative", default="")
ap.add_argument("--image", action="append", default=[])
ap.add_argument("--prompt-image", action="append", default=[])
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
import node_helpers

comfy_env.aimdo_enable()
os.makedirs(args.out, exist_ok=True)
dump = {}


def put(name, t):
    dump[name] = t.detach().to("cpu", copy=True).contiguous()
    print(f"{name}: {tuple(t.shape)} {t.dtype}")


def picture(p):
    return torch.from_numpy(np.asarray(Image.open(p).convert("RGB")).astype(np.float32) / 255.0)[None]


class Stop(Exception):
    pass


clip = comfy.sd.load_clip(ckpt_paths=args.te, clip_type=getattr(comfy.sd.CLIPType, args.type.upper()))
print("text encoder", type(clip.cond_stage_model).__name__)
comfy_env.capture_requantized(args.capture, dump)
_, clip = comfy_env.add_loras(None, clip, args)
pictures = [picture(p) for p in args.prompt_image]
tokens = clip.tokenize(args.prompt, images=pictures) if pictures else clip.tokenize(args.prompt)
positive = clip.encode_from_tokens_scheduled(tokens)
cond = positive[0][0][0].float()
if args.type == "flux2":
    # as model_base.Flux2.extra_conds gives it to the model: zeros before a prompt of fewer than 512 rows, FLUX.2 dev's
    cond = torch.nn.functional.pad(cond, (0, 0, max(0, 512 - cond.shape[0]), 0))
put("cond", cond)
if args.type == "flux":
    put("pooled", positive[0][1]["pooled_output"][0].float())
negative = clip.encode_from_tokens_scheduled(clip.tokenize(args.negative)) if args.cfg != 1.0 else positive
if args.guidance is not None:
    positive = node_helpers.conditioning_set_values(positive, {"guidance": args.guidance})

model = comfy.sd.load_diffusion_model(args.dit)
model, _ = comfy_env.add_loras(model, None, args)
if args.type == "flux3":
    # FLUX.3 embeds its times in the compute dtype, and ComfyUI computes in fp32 on a GPU without bf16 (RTX 20-series)
    model.set_model_compute_dtype(torch.bfloat16)
lf = model.model.latent_format
ch, scale = lf.latent_channels, lf.spacial_downscale_ratio
print("model", type(model.model).__name__, "latent", type(lf).__name__, ch, "dtype", model.model.get_dtype())
vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(args.vae)) if args.vae else None
if args.image:
    refs = [vae.encode(picture(p)) for p in args.image]
    positive = node_helpers.conditioning_set_values(positive, {"reference_latents": refs}, append=True)
    for i, r in enumerate(refs):
        put(f"ref{i}", lf.process_in(r)[0])
if args.shift is not None:
    sampling = model.get_model_object("model_sampling")
    sampling.set_parameters(shift=args.shift)

w, h = args.size
latent = torch.zeros([1, ch, h // scale, w // scale], device=comfy.model_management.intermediate_device())
noise = comfy.sample.prepare_noise(latent, args.seed)
if args.scheduler == "flux2":
    from comfy_extras.nodes_flux import get_schedule
    sigmas = get_schedule(args.steps, round(w * h / 256))
    sigmas = sigmas if torch.is_tensor(sigmas) else torch.tensor(sigmas)
else:
    sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), args.scheduler, args.steps)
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
