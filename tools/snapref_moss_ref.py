"""Run ComfyUI's MOSS Image pipeline with the SnapRef Moss node (SnapRefMossAdvanced) headlessly, dumping tensors to
compare with `diffusion --moss --snapref ... --dump`.

usage: python snapref_moss_ref.py <out_dir> <node dir> <adapter.safetensors> <reference.png> [<reference.png> ...]
                                  [--prompt TEXT] [--negative TEXT] [--seed N] [--size W H] [--steps N] [--cfg X]
                                  [--strength X] [--fidelity X] [--weights 1,0.5] [--background auto|remove|keep]
                                  [--mode MODE] [--character-strength X] [--style-strength X] [--mix-roles char,style,char,char]
                                  [--multi-character] [--lowvram]
                                  [--slg 22] [--dit FILE] [--latent ours.safetensors] [--compare ours.safetensors]

Run it with SwarmUI's python_embeded and ComfyUI (0.43 or newer), with SWARM_DIR set to the SwarmUI folder and
MODELS_ROOT to the models folder. <node dir> is the node package, ComfyUI-SnapRef-Moss from the adapter's repository
(or the copy the SwarmUI-SnapRef extension bundles). The pictures go in as Load Image gives them: IMAGE in RGB and
MASK from the PNG's alpha. `--slg` adds SkipLayerGuidanceDiTSimple with these `single_layers` over every step, as the
node's workflows do (`diffusion --skip-layers`). `--dit` defaults to MOSS Image Base in bf16, the model the adapter was trained on.

With a v4 adapter, `--mode` is the node's (Character & Style, Character, Style, Mix; default Character, as upstream's
examples), with `--character-strength`, `--style-strength`, `--mix-roles` and `--multi-character` as the extension sends
them. `--lowvram` or `--novram` starts ComfyUI with that flag, for a card the model doesn't fit on; the node then
streams too.

Dumps each picture's latent (`ref_latent`, `ref_latent_1`, ...) and kept tokens (`ref_keep...`), the reference keys
and values of blocks 0, 10, 20, 30 and the last before any turn (`ref_kv_block0` .., `ref_kv_last`, [rows, 2, F]), the
character read's and then `ref_kv_2_...` the style read's, each picture's kept tokens as the character read has them
(`ref_keep...`), the
positive's first and last block outputs on the first evaluation (`block0`, `block41`, [tokens, F]), the samples and the
image. `--latent` takes the pictures' latents from this engine's dump instead of ComfyUI's VAE encode, which
separates the VAE from the read. `--compare` prints the relative error of each dumped tensor against this engine's.
"""
import argparse
import importlib.util
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("node")
ap.add_argument("adapter")
ap.add_argument("reference", nargs="+")
ap.add_argument("--prompt", default="no humans, robot, standing in a flower field, blue sky, full body, looking at viewer")
ap.add_argument("--negative", default="blurry, low quality")
ap.add_argument("--seed", type=int, default=3)
ap.add_argument("--size", type=int, nargs=2, default=[1024, 1024])
ap.add_argument("--steps", type=int, default=20)
ap.add_argument("--cfg", type=float, default=4.0)
ap.add_argument("--strength", type=float, default=1.0)
ap.add_argument("--fidelity", type=float, default=1.0)
ap.add_argument("--weights", default="")
ap.add_argument("--background", default="auto")
ap.add_argument("--mode", help="SnapRef Moss v4: Auto, Character, Style, Character & Style or Mix")
ap.add_argument("--character-strength", type=float)
ap.add_argument("--style-strength", type=float)
ap.add_argument("--mix-roles")
ap.add_argument("--multi-character", action="store_true")
ap.add_argument("--lowvram", action="store_true")
ap.add_argument("--novram", action="store_true")
ap.add_argument("--slg", default="", help="SkipLayerGuidanceDiTSimple's single_layers, e.g. 22")
ap.add_argument("--dit")
ap.add_argument("--latent", help="a --dump of this engine: use its reference latents instead of ComfyUI's VAE encode")
ap.add_argument("--compare", help="a --dump of this engine to compare with")
args, _ = ap.parse_known_args()
sys.argv = [sys.argv[0], *(["--novram"] if args.novram else []), *(["--lowvram"] if args.lowvram else [])]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comfy_env  # noqa: E402
comfy_env.use_comfy()

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file
import comfy.options
comfy.options.enable_args_parsing()
import comfy.cli_args  # noqa
import comfy.model_management
import comfy.sample
import comfy.samplers
import comfy.sd
import comfy.utils
import folder_paths

root = comfy_env.models_root()
DIT = args.dit or os.path.join(root, "diffusion_models", "moss_image_base_bf16.safetensors")
TE = os.path.join(root, "clip", "qwen3.5_9b_int8_convrot.safetensors")
VAE = os.path.join(root, "VAE", "flux2-vae.safetensors")
folder_paths.add_model_folder_path("snapref_moss", os.path.dirname(os.path.abspath(args.adapter)))

name = "snapref_moss_node"
spec = importlib.util.spec_from_file_location(name, os.path.join(args.node, "__init__.py"), submodule_search_locations=[args.node])
pkg = importlib.util.module_from_spec(spec)
sys.modules[name] = pkg
spec.loader.exec_module(pkg)
nodes = sys.modules[name + ".nodes"]
RT = sys.modules[name + ".core.runtime"]

os.makedirs(args.out, exist_ok=True)
dump = {}


def put(key, t):
    dump[key] = t.detach().to("cpu").contiguous().clone()


clip = comfy.sd.load_clip(ckpt_paths=[TE], clip_type=comfy.sd.CLIPType.MOSS_IMAGE)
cond = clip.encode_from_tokens_scheduled(clip.tokenize(args.prompt))
neg = clip.encode_from_tokens_scheduled(clip.tokenize(args.negative))
model = comfy.sd.load_diffusion_model(DIT)
ms = model.get_model_object("model_sampling")
vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(VAE))
dm = model.model.diffusion_model

# each picture's latent and kept tokens, the engine's latents swapped in with --latent
ours = load_file(args.latent) if args.latent else None
prepare = nodes._prepare
prepared = {"seen": {}}       # each picture once, however many reads take it (v4's Character & Style prepares it twice)


def recorded_prepare(*a, **kw):
    ref = prepare(*a, **kw)
    pic = a[3]
    if id(pic) not in prepared["seen"]:
        prepared["seen"][id(pic)] = len(prepared["seen"])
    i = prepared["seen"][id(pic)]
    suffix = "" if i == 0 else f"_{i}"
    if ours is not None:
        ref.latent = ours["ref_latent" + suffix].reshape(ref.latent.shape).to(ref.latent)
    put("ref_latent" + suffix, ref.latent)
    if ref.keep is not None and "ref_keep" + suffix not in dump:
        put("ref_keep" + suffix, ref.keep.to(torch.int64))
    return ref



nodes._prepare = recorded_prepare


# the keys and values as encoded (they are turned in place later)
encode = RT.Reader.encode


encodes = {"n": 0}


def recorded_encode(self, *a, **kw):
    cache = encode(self, *a, **kw)
    # the character read's keys, then the style read's (`ref_kv_2_...`), as `diffusion --dump` names them
    suffix = "" if encodes["n"] == 0 else f"_{encodes['n'] + 1}"
    encodes["n"] += 1
    kv = cache.kv[0]           # (layers, 2, R, D)
    for b in (0, 10, 20, 30):
        if b < kv.shape[0] - 1:
            put(f"ref_kv{suffix}_block{b}", kv[b].transpose(0, 1))
    put(f"ref_kv{suffix}_last", kv[-1].transpose(0, 1))
    return cache



RT.Reader.encode = recorded_encode



def load_picture(path):
    """Load Image's IMAGE and MASK"""
    im = Image.open(path)
    rgb = torch.from_numpy(np.asarray(im.convert("RGB")).astype(np.float32) / 255.0)[None]
    if "A" in im.getbands():
        mask = 1.0 - torch.from_numpy(np.asarray(im.getchannel("A")).astype(np.float32) / 255.0)[None]
    else:
        mask = torch.zeros((1, 64, 64), dtype=torch.float32)
    return rgb, mask


weights = [float(w) for w in args.weights.split(",") if w.strip()] if args.weights else []
kw = {}
for name, value in [("mode", args.mode), ("character_strength", args.character_strength), ("style_strength", args.style_strength),
                    ("mix_roles", args.mix_roles), ("multi_character", True if args.multi_character else None)]:
    if value is not None:
        kw[name] = value
for i, p in enumerate(args.reference):
    rgb, mask = load_picture(p)
    kw["image_1" if i == 0 else f"image_{i + 1}"] = rgb
    kw[f"mask_{i + 1}"] = mask
    kw[f"weight_{i + 1}"] = weights[i] if i < len(weights) else 1.0
image_1 = kw.pop("image_1")
(patched,) = nodes.SnapRefMossAdvanced().apply(model, vae, os.path.basename(args.adapter), image_1, args.strength, args.fidelity,
                                               args.background, **kw)
if args.slg:
    from comfy_extras.nodes_slg import SkipLayerGuidanceDiTSimple
    out = SkipLayerGuidanceDiTSimple.execute(patched, 0.0, 1.0, "", args.slg)
    (patched,) = out.result if hasattr(out, "result") else out

# the positive's blocks on the first evaluation
calls = {"n": 0, "cu": None, "inside": False}


def block_hook(key):
    def h(mod, inp, out):
        # the generation's blocks, not the reader encoding the pictures through the same layers
        if calls["inside"] and calls["n"] == 0 and key not in dump:
            cu = list(calls["cu"] or [0])
            per = out.shape[0] // len(cu)
            put(key, out[cu.index(0) * per])
    return h


dm.layers[0].register_forward_hook(block_hook("block0"))
dm.layers[len(dm.layers) - 1].register_forward_hook(block_hook("block41"))
orig = dm._forward


def counted(x, timestep, context, transformer_options={}, **k):
    calls["cu"] = transformer_options.get("cond_or_uncond")
    calls["inside"] = True
    try:
        out = orig(x, timestep, context, transformer_options, **k)
    finally:
        calls["inside"] = False
    calls["n"] += 1
    return out


dm._forward = counted

w, h = args.size
latent = torch.zeros([1, 128, h // 16, w // 16])
latent = comfy.sample.fix_empty_latent_channels(patched, latent)
noise = comfy.sample.prepare_noise(latent, args.seed)
t0 = time.perf_counter()
samples = comfy.sample.sample(patched, noise, args.steps, args.cfg, "euler", "simple", cond, neg, latent, denoise=1.0, seed=args.seed)
torch.cuda.synchronize()
print(f"sample time {time.perf_counter() - t0:.3f}s")
put("samples", samples)
image = vae.decode(samples)
put("image", image)
save_file(dump, os.path.join(args.out, "ref.safetensors"))
arr = (image.detach()[0].reshape(-1, *image.shape[-3:])[0].clamp(0, 1).float().cpu().numpy() * 255).round().astype(np.uint8)
Image.fromarray(arr).save(os.path.join(args.out, "ref.png"))
print("saved", {k: list(v.shape) for k, v in dump.items()})

if args.compare:
    eng = load_file(args.compare)
    for key, ref in dump.items():
        if key not in eng or key == "image":
            continue
        a, b = ref.float().flatten(), eng[key].float().flatten()
        if a.numel() != b.numel():
            print(f"{key:16} SIZE {a.numel()} vs {b.numel()}")
            continue
        if key.startswith("ref_keep"):
            print(f"{key:16} {'same' if a.equal(b) else 'DIFFERENT'}")
            continue
        print(f"{key:16} rel err {((a - b).norm() / a.norm().clamp_min(1e-12)).item():.3e}")
