"""Check the engine's Refrain model against its ComfyUI node's own block code, visit by visit.

usage: python refrain_ref.py <ours.safetensors> <refrain node dir> <Refrain-BF16.safetensors>
                             [--passes N] [--mode none|cs|char|style|mix|duo] [--roles cs,char_duo,...] [--strengths 1,1]
                             [--fidelity X] [--placement left|right] [--divider X] [--all-blocks]

`ours` is a `diffusion --anima --dit Refrain... --dump` file, whose settings the arguments repeat: `--mode` and `--roles`
as the node's `route` gives them (`duo` with `duo`, `char_duo` and `style` roles for two characters; characters before
styles). <refrain node dir> is the node's package folder. The node's `engine.encode`, `engine.attend` and
`engine.compute` run on the dump's prompt contexts, picture latents and first noisy latent, in bf16, with each block's
weights in VRAM only while it runs. Prints each visit's relative error for both prompts. It reads one evaluation, so run
the engine with `--steps 1`; a small image keeps the dump small.

It needs a CUDA PyTorch, safetensors and Pillow, but no ComfyUI: only the node's block code runs, and what it imports
from ComfyUI is stubbed.
"""
import argparse
import math
import os
import sys
import types

ap = argparse.ArgumentParser()
ap.add_argument("ours")
ap.add_argument("node")
ap.add_argument("checkpoint")
ap.add_argument("--passes", type=int, default=2)
ap.add_argument("--mode", default="none")
ap.add_argument("--roles", default="")
ap.add_argument("--strengths", default="")
ap.add_argument("--fidelity", type=float, default=1.0)
ap.add_argument("--placement", choices=["left", "right"])
ap.add_argument("--divider", type=float, default=0.5)
ap.add_argument("--all-blocks", action="store_true")
args = ap.parse_args()

import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

# the node's modules without its __init__, which registers its nodes and server routes; nothing here calls into comfy
for name, attrs in {"comfy": {}, "comfy.patcher_extension": {"WrappersMP": types.SimpleNamespace()}}.items():
    sys.modules[name] = types.ModuleType(name)
    vars(sys.modules[name]).update(attrs)
package = types.ModuleType("refrain_node")
package.__path__ = [os.path.abspath(args.node)]
sys.modules["refrain_node"] = package
from refrain_node import engine, schedule, student  # noqa: E402

dev = torch.device("cuda")
ours = load_file(args.ours)
route = "duo" if args.mode == "duo" else "main"
backbone, weights = {}, {}
with safe_open(args.checkpoint, "pt") as f:
    for key in f.keys():
        if key.startswith("shared.net."):
            backbone[key[len("shared.net."):]] = f.get_tensor(key)
        elif key.startswith(route + "."):
            weights[key[len(route) + 1:]] = f.get_tensor(key)


class Part:
    """What Student reads of a module: its parameters by name."""

    def __init__(self, prefix):
        self.weights = {k[len(prefix):]: v for k, v in backbone.items() if k.startswith(prefix)}

    def named_parameters(self):
        return self.weights.items()


class Model:
    blocks = [Part(f"blocks.{i}.") for i in schedule.KEPT]
    x_embedder, t_embedder, final_layer = Part("x_embedder."), Part("t_embedder."), Part("final_layer.")
    t_embedding_norm = Part("t_embedding_norm.")

    def preprocess_text_embeds(self, cross, ids, weights):
        return cross  # the dump's context is already through the text adapter


class OnDemand(list):
    """The blocks, each moved to the GPU when it runs."""
    at, on = None, None

    def __getitem__(self, i):
        if self.at != i:
            self.on = {k: v.to(dev) for k, v in super().__getitem__(i).items()}
            self.at = i
        return self.on


core = student.Student(Model(), weights, route, args.passes, torch.device("cpu"))
core.blocks = OnDemand(core.blocks)
for name in ("shared", "adapter", "repeat", "base_lora", "codes"):
    setattr(core, name, {k: v.to(dev) for k, v in getattr(core, name).items()})
core.frequencies = core.frequencies.to(dev)

x = ours["first_x"][None, :, None].to(dev)
ts = ours["first_sigma"].to(dev)
context = {side: ours[f"ctx_{side}"][None].to(dev) for side in ("positive", "negative", "blank") if f"ctx_{side}" in ours}
roles = [r for r in args.roles.split(",") if r]
strengths = [float(s) for s in args.strengths.split(",") if s] or [1.0] * len(roles)
refs = [(ours[f"ref_latent_{i}"][None, :, None], role, w) for i, (role, w) in enumerate(zip(roles, strengths, strict=True))]
placement = args.placement and (args.placement == "right", args.divider, "All blocks" if args.all_blocks else "Middle blocks")

step, outputs = core._one_block, []


def one_block(*a, **kw):
    y, kv = step(*a, **kw)
    outputs.append(y)
    return y, kv


def compare(name, a, b):
    a, b = a.float().flatten().cpu(), b.float().flatten().cpu()
    return float((a - b).norm() / a.norm())


with torch.inference_mode():
    data = engine.encode(core, Model(), x, refs, (context["blank"], {}), args.mode) if refs else None
    tokens = x.shape[-1] * x.shape[-2] // 4
    core._one_block = one_block
    for side, prefix in (("positive", "block"), ("negative", "neg_block")):
        if side not in context or prefix + "0" not in ours:
            continue
        bank, bias = data, 0.0
        if side == "negative":
            # fidelity 1: the negative reads no picture
            bank, bias = (data, math.log(max(1 - args.fidelity, 1e-6))) if args.fidelity < 1 else (None, 0.0)
        outputs.clear()
        engine.compute(core, args.mode, x, ts, context[side], engine.attend(bank, bias, tokens, dev), None, placement or None)
        errors = [compare(i, y, ours[f"{prefix}{i}"]) for i, y in enumerate(outputs)]
        if f"{prefix}{len(errors)}" in ours:
            sys.exit(f"the dump has more visits than {len(errors)}: another --passes?")
        shown = " ".join(f"{i}:{e:.4f}" for i, e in enumerate(errors) if i % 6 == 0 or i == len(errors) - 1)
        print(f"{side:8} {len(errors)} visits, relative error by visit {shown}, largest {max(errors):.4f}", flush=True)
