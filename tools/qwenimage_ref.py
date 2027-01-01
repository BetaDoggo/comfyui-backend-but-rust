"""ComfyUI's Qwen-Image or Qwen-Image-Edit with its prompt and first model evaluation dumped. Compare with a --dump of the
CLI's --qwen-image on the same arguments with tools/flux_cmp.py.

The prompts go through ComfyUI's own TextEncodeQwenImageEditPlus when there is an --image, as the CLI prepares them, and
through CLIPTextEncode's path without. The diffusion model runs in bf16, as this engine does, whatever ComfyUI would pick for the GPU.

usage: python qwenimage_ref.py <out_dir> --dit model.safetensors --te encoder.safetensors [--vae vae.safetensors]
           [--prompt "..."] [--negative "..."] [--size W H] [--steps N] [--seed N] [--scheduler simple] [--shift S | --flow-shift S]
           [--cfg C] [--image edit.png ...] [--first-edit] [--full] [--no-blocks] [--lora file[:strength] ...] [--capture MODULE ...]

--shift       ModelSamplingFlux's; the default is the model's own 1.15
--flow-shift  ModelSamplingAuraFlow's, which SwarmUI sets to 3. The CLI's --shift 1.0986 (ln 3) has the same curve
--first-edit  the first Edit model's TextEncodeQwenImageEdit in place of the Plus node, on one --image. The CLI doesn't do this
--full        sample every step with Euler and save image.png, instead of stopping after the first evaluation
--no-blocks   leave out the sequence after blocks 0, 29 and 59, which is only dumped at --cfg 1
--lora        on the diffusion model, as LoraLoaderModelOnly puts it; --capture saves a module's patched weight for tools/lora_cmp.py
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
ap.add_argument("--te", required=True)
ap.add_argument("--vae")
ap.add_argument("--prompt", default="no humans, scenery, a stone lighthouse on a rocky coast at sunset, calm sea, photograph")
ap.add_argument("--negative", default="")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--size", type=int, nargs=2, default=[1024, 1024])
ap.add_argument("--steps", type=int, default=4)
ap.add_argument("--scheduler", default="simple")
ap.add_argument("--shift", type=float)
ap.add_argument("--flow-shift", type=float)
ap.add_argument("--cfg", type=float, default=1.0)
ap.add_argument("--image", action="append", default=[])
ap.add_argument("--first-edit", action="store_true")
ap.add_argument("--full", action="store_true")
ap.add_argument("--no-blocks", action="store_true")
comfy_env.lora_options(ap)
args, _ = ap.parse_known_args()
if args.image and not args.vae:
    sys.exit("--image needs --vae")
if len(args.image) > (1 if args.first_edit else 3) or args.first_edit and not args.image:
    sys.exit("the edit nodes take up to three --image, the first Edit model's one")
if args.shift is not None and args.flow_shift is not None:
    sys.exit("give one of --shift and --flow-shift")
# with CFG, ComfyUI can evaluate the negative prompt in the same batch, in either order
hooked = args.cfg == 1.0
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
from comfy_extras.nodes_model_advanced import ModelSamplingAuraFlow
from comfy_extras.nodes_qwen import TextEncodeQwenImageEdit, TextEncodeQwenImageEditPlus

os.makedirs(args.out, exist_ok=True)
dump = {}


def put(name, t):
    dump[name] = t.detach().to("cpu", copy=True).contiguous()
    print(f"{name}: {tuple(t.shape)} {t.dtype}", flush=True)


def picture(p):
    return torch.from_numpy(np.asarray(Image.open(p).convert("RGB")).astype(np.float32) / 255.0)[None]


class Stop(Exception):
    pass


clip = comfy.sd.load_clip(ckpt_paths=[args.te], clip_type=comfy.sd.CLIPType.QWEN_IMAGE)
print("text encoder", type(clip.cond_stage_model).__name__)
comfy_env.capture_requantized(args.capture, dump)
vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(args.vae)) if args.vae else None
pictures = [picture(p) for p in args.image]


@torch.no_grad()
def encode(text):
    if args.first_edit:
        return TextEncodeQwenImageEdit.execute(clip, text, vae, *pictures).args[0]
    if pictures:
        return TextEncodeQwenImageEditPlus.execute(clip, text, vae, *pictures).args[0]
    return clip.encode_from_tokens_scheduled(clip.tokenize(text))


positive = encode(args.prompt)
put("cond", positive[0][0][0].float())
negative = encode(args.negative) if args.cfg != 1.0 else positive

model = comfy.sd.load_diffusion_model(args.dit)
model, _ = comfy_env.add_loras(model, None, args)
lf = model.model.latent_format
net = model.model.diffusion_model
print("model", type(model.model).__name__, "latent", type(lf).__name__, "dtype", model.model.get_dtype(), "references", net.default_ref_method)
for i, r in enumerate(positive[0][1].get("reference_latents", [])):
    put(f"ref{i}", lf.process_in(r).float().reshape(lf.latent_channels, *r.shape[-2:]))
if args.flow_shift is not None:
    model = ModelSamplingAuraFlow().patch_aura(model, args.flow_shift)[0]
elif args.shift is not None:
    model.get_model_object("model_sampling").set_parameters(shift=args.shift)

w, h = args.size
latent = torch.zeros([1, lf.latent_channels, 1, h // 8, w // 8], device=comfy.model_management.intermediate_device())
noise = comfy.sample.prepare_noise(latent, args.seed)
sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), args.scheduler, args.steps)
put("sigmas", sigmas)


# the sequence as the engine has it, [text, image, references], of the first evaluation's positive side
def keep(name, txt, img):
    if hooked and name not in dump and not args.no_blocks:
        put(name, torch.cat([txt[:1], img[:1]], dim=1).to(torch.bfloat16).flatten())


embedded = {}
net.img_in.register_forward_hook(lambda m, a, out: embedded.update(img=out))
net.txt_in.register_forward_hook(lambda m, a, out: keep("dit_input", out, embedded.pop("img")))
for at in (0, 29, 59):
    net.transformer_blocks[at].register_forward_hook(lambda m, a, out, at=at: keep(f"dit_block{at}", out[0], out[1]))
area = (h // 16) * (w // 16)


def final(m, a, out):
    if hooked and "dit_final" not in dump:
        put("dit_final", out[:1, :area].to(torch.bfloat16).flatten())


net.proj_out.register_forward_hook(final)


def sides(a):
    if "positive0" not in dump:
        put("positive0", a["cond_denoised"].float())
        if args.cfg != 1.0:
            put("negative0", a["uncond_denoised"].float())
    return a["denoised"]


model.set_model_sampler_post_cfg_function(sides)


def callback(step, x0, x, total):
    if step == 0:
        put("denoised0", x0)
        if not args.full:
            raise Stop


try:
    samples = comfy.sample.sample_custom(model, noise, args.cfg, comfy.samplers.sampler_object("euler"), sigmas, positive, negative, latent, callback=callback,
        seed=args.seed)
    put("samples", lf.process_in(samples).float().reshape(lf.latent_channels, *samples.shape[-2:]))
    if vae:
        image = vae.decode(samples).detach().float().cpu()
        image = image.reshape(-1, *image.shape[-3:])[0].numpy()
        Image.fromarray((image * 255.).clip(0, 255).astype(np.uint8), "RGB").save(os.path.join(args.out, "image.png"))
except Stop:
    pass
save_file(dump, os.path.join(args.out, "dump.safetensors"))
