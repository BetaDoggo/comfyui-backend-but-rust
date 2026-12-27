"""Steppe's own PyTorch code on a picture or a latent, dumped for `diffusion --steppe-check`.

Needs PyTorch, safetensors and Pillow, and a checkout of https://github.com/tensorforger/ComfyUI-Steppe (--steppe, or the
STEPPE_DIR environment variable); no ComfyUI. Everything runs in bf16, as its nodes do, and in f32 to show how far bf16
itself moves the result (--no-f32 skips that).

usage: python steppe_ref.py <out.safetensors> vae --image a.png [--size W H] [--alpha]
       python steppe_ref.py <out.safetensors> run --model steppe_x.safetensors [--latent dump.safetensors] [--size W H]
       python steppe_ref.py <out.safetensors> synthetic --kind KIND --save model.safetensors [--size W H]

`vae` dumps AyVAE's latent of the picture and every decoder's picture of that; --alpha adds an opacity ramp. `run` puts a
latent through an upscaler or translator with a few settings: the `latent` in --latent, else noise with the latent space's
statistics, --size cells large. `synthetic` writes a small model with random weights in the released files' format and runs
it: the networks whose released files are too large to keep (KINDS below). Use scenery pictures with no people. Check with
`diffusion --steppe-check <out> --vae ayvae_2d.safetensors [--dit model.safetensors]`.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comfy_env  # noqa: E402

# name: (target space, source space, kind)
KINDS = {
    "ay_flow": ("ayvae_v1", None, "flow"), "flux2_flow": ("flux_2", None, "flow"), "flux2_single": ("flux_2", None, "single_step"),
    "h3_flux2_single": ("flux_2", "h3_image", "single_step"), "h3_flux2_flow": ("flux_2", "h3_image", "flow"),
    **{f"{s}_ay": ("ayvae_v1", s, "flow") for s in ("sdxl", "flux_1", "sd_3_5", "flux_2", "ming_image", "qwen_image_2_1", "kvae_2d_3_0", "dinac3_96", "h3_image")},
}

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("mode", choices=["vae", "run", "synthetic"])
ap.add_argument("--steppe", default=os.environ.get("STEPPE_DIR"))
ap.add_argument("--image")
ap.add_argument("--size", type=int, nargs=2)
ap.add_argument("--alpha", action="store_true")
ap.add_argument("--vae", help="ayvae_2d.safetensors; MODELS_ROOT/VAE's by default")
ap.add_argument("--model")
ap.add_argument("--latent")
ap.add_argument("--kind", choices=KINDS)
ap.add_argument("--save")
ap.add_argument("--no-f32", action="store_true")
ap.add_argument("--device", default="cuda")
args = ap.parse_args()
if not args.steppe:
    sys.exit("set STEPPE_DIR or pass --steppe: a checkout of ComfyUI-Steppe")
sys.path.insert(0, args.steppe)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402
from steppe.ay_transformer import SteppeAyTransformer  # noqa: E402
from steppe.ayvae import load_ayvae  # noqa: E402
from steppe.latent_spaces import get_latent_space  # noqa: E402
from steppe.model import load_upscaler_file, parse_model_info, read_metadata  # noqa: E402
from steppe.sampling import UpscaleSettings  # noqa: E402
from steppe.translation import TranslateSettings, load_translator_file  # noqa: E402

torch.set_grad_enabled(False)
conv2d = torch.nn.functional.conv2d


def rounded_conv2d(x, w, b=None, stride=1, padding=0, dilation=1, groups=1):
    """cuDNN on an RTX 20-series refuses some depthwise convolutions, bf16 ones among them: those run without it, and bf16
    ones in f32, rounded once, which is what bf16 means."""
    dtype = torch.bfloat16 if torch.is_autocast_enabled("cuda") else x.dtype
    with torch.backends.cudnn.flags(enabled=groups == 1), torch.autocast("cuda", enabled=False):
        return conv2d(x.float(), w.float(), None if b is None else b.float(), stride, padding, dilation, groups).to(dtype)


if args.device == "cuda" and torch.cuda.get_device_capability() < (8, 0):
    torch.nn.functional.conv2d = rounded_conv2d
VAE = args.vae or comfy_env.model("VAE", "ayvae_2d.safetensors")
DTYPES = [("", torch.bfloat16)] + ([] if args.no_f32 else [(".f32", torch.float32)])
dump, meta = {}, {}


def picture():
    from PIL import Image
    im = Image.open(args.image).convert("RGB")
    if args.size:
        im = im.resize(args.size, Image.LANCZOS)
    im = im.crop((0, 0, im.width // 8 * 8, im.height // 8 * 8))
    return torch.from_numpy(np.asarray(im).astype(np.float32) / 255.0)


def vae():
    image = picture()
    h, w, _ = image.shape
    if args.alpha:
        # opaque on the left, a soft disc cut out, and a ramp down to nothing on the right
        y, x = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(0, 1, w), indexing="ij")
        ramp = ((1.1 - x) * 4).clamp(0, 1) * (((x - 0.4) ** 2 + (y / 3) ** 2).sqrt() * 20 - 3).clamp(0, 1)
        image = torch.cat((image, ramp[..., None]), -1)
    dump["image"] = image
    px = image.permute(2, 0, 1)[None]
    latent = None
    for suffix, dtype in DTYPES:
        codec = load_ayvae(VAE, args.device, dtype)
        z = codec.encode(px[:, :3], px[:, 3:] if args.alpha else None).cpu()
        dump["latent" + suffix] = z[0]
        latent = z if latent is None else latent
        for effort in ("low", "medium", "high"):
            for alpha in (False, True) if args.alpha else (False,):
                out = codec.decode_image(latent, effort, alpha, output_device="cpu")
                dump[effort + (".alpha" if alpha else "") + suffix] = out[0].contiguous()
        del codec
        torch.cuda.empty_cache()


def noise_latent(space, w, h):
    """Smooth noise with the statistics the space's latents have, two of them."""
    s = get_latent_space(space)
    z = torch.randn(2, s.channels, h, w, generator=torch.Generator().manual_seed(7))
    z = (z + torch.nn.functional.avg_pool2d(z, 3, 1, 1) * 2) / 1.2
    return s.denormalize(z[:, :, None])[:, :, 0] if s.patch_size == 1 else z


def run(path, cases):
    info = parse_model_info(path, read_metadata(path))
    source = info.source_latent_space or info.latent_space
    if args.latent:
        x = load_file(args.latent)["latent"].float()
        x = x if x.ndim == 4 else x[None]
    else:
        x = noise_latent(source, *(args.size or (24, 16)))
    if source == "ayvae_v1" and not args.latent:
        x[1, 32:] = 0  # an opaque one
    dump["input"] = x
    for i, case in enumerate(cases):
        meta[f"case{i}"] = json.dumps(case)
    for suffix, dtype in DTYPES:
        if info.is_translator:
            m = load_translator_file(path, dtype, resolve_vae=lambda: VAE)
        else:
            m = load_upscaler_file(path, dtype, resolve_vae=lambda: VAE)
        m.model.to(args.device)
        for i, case in enumerate(cases):
            if info.is_translator:
                out = m.translate(x, TranslateSettings(**case), args.device)
            else:
                out = m.upscale(x, UpscaleSettings(**case), args.device)
            dump[f"output{i}{suffix}"] = out.contiguous().float()
        del m
        torch.cuda.empty_cache()


SINGLE = [{"hff": None, "seed": 1}, {"hff": 0.6, "guidance": 3.0, "seed": 2**33 + 5, "noise_scale": 0.9}]
FLOW = [{"hff": None, "seed": 3}, {"hff": 0.6, "negative_hff": 0.1, "guidance": 2.5, "steps": 3, "shift": 1.7, "seed": 4}]


def synthetic():
    target, source, kind = KINDS[args.kind]
    channels = 48 if target == "ayvae_v1" and source in (None, "ming_image", "qwen_image_2_1") else 32
    std = [0.4 + 0.01 * i for i in range(channels)]
    config = {"width": 128, "depth": 3, "head_dim": 64, "mlp_hidden": 256, "condition_dim": 64, "source_encoder_width": 40,
              "source_encoder_blocks": 2, "residual_std": std}
    metadata = {"steppe.format": "1", "steppe.name": args.kind, "steppe.latent_space": target, "steppe.kind": kind, "steppe.version": "1.0",
                "steppe.model_config": json.dumps(config)}
    if source:
        metadata["steppe.source_latent_space"] = source
    blank = args.save + ".tmp"
    save_file({"x": torch.zeros(1)}, blank, metadata)
    info = parse_model_info(blank, read_metadata(blank))
    os.remove(blank)
    torch.manual_seed(11)
    if target == "ayvae_v1":
        net = SteppeAyTransformer(info)
    elif source:
        from steppe.translation import build_flux_translator
        net = build_flux_translator(info)
    else:
        from steppe.model import build_model
        net = build_model(info)
    state = {}
    for name, v in net.state_dict().items():
        fan = max(1, v[0].numel()) if v.ndim > 1 else 1
        r = torch.randn(v.shape)
        if name.startswith("stats.") or name.startswith("residual_") or name.startswith("linear_base"):
            v = r.abs() * 0.2 + 0.6 if any(k in name for k in ("scale", "std", "residual")) else r * (0.3 / fan**0.5)
            state[name] = v.float().contiguous()
        else:
            v = r / fan**0.5 if v.ndim > 1 else (1 + 0.2 * r if name.endswith("weight") else 0.1 * r)
            state[name] = v.bfloat16().contiguous()
    save_file(state, args.save, metadata)
    run(args.save, SINGLE if kind == "single_step" else FLOW)


if args.mode == "vae":
    vae()
elif args.mode == "run":
    run(args.model, SINGLE if read_metadata(args.model).get("steppe.kind") == "single_step" else FLOW)
else:
    synthetic()
save_file({k: v.contiguous() for k, v in dump.items()}, args.out, {k: v for k, v in meta.items()} or None)
for k, v in dump.items():
    print(k, tuple(v.shape), f"mean {v.mean():.4f} std {v.std():.4f}")
