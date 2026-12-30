"""Compare a diffusion --anima --dump file with tools/anima_ref.py output.

usage: python anima_cmp.py <ref.safetensors> <ours.safetensors>
"""
import os
import sys

import torch
from safetensors.torch import load_file

ref = load_file(sys.argv[1])
ours = load_file(sys.argv[2]) if len(sys.argv) > 2 else {}


def stats(name, a, b):
    a, b = a.float().flatten(), b.float().flatten()
    if a.numel() != b.numel():
        print(f"{name:22} SIZE {a.numel()} vs {b.numel()}")
        return
    if not (a.isfinite().all() and b.isfinite().all()):
        raise ValueError(f"{name}: non-finite tensor")
    err = (a - b).norm() / a.norm().clamp_min(1e-12)
    print(f"{name:22} rel err {err:.3e}  max {(a - b).abs().max():.3e}  ref rms {a.pow(2).mean().sqrt():.3e}")


if ours:
    for key in ("qwen_ids", "t5_ids"):
        same = ref[key].equal(ours[key])
        print(f"{key:22} {'same' if same else 'DIFFERENT'} ({ref[key].numel()} / {ours[key].numel()})")
        if not same:
            print("  ref ", ref[key].tolist()[:40])
            print("  ours", ours[key].tolist()[:40])
    pairs = [("cond", "cond"), ("dit_in_ctx", "dit_in_ctx"), ("x_embedder_out", "x_embedder_out"),
             ("block0_out", "block0"), ("final_out", "final_tokens")]
    if "last_block_index" in ref:
        pairs.append(("blocklast_out", f"block{ref['last_block_index'].item()}"))
    for r, o in pairs:
        if r in ref and o in ours:
            stats(r, ref[r], ours[o])
        else:
            print(f"{r:22} skipped (missing {r if r not in ref else o})")
    if "samples" in ours:
        # ComfyUI returns raw VAE latents. Rust dumps the sampler's normalized latent.
        if "samples_model" in ref:
            samples = ref["samples_model"]
        else:
            # Older dumps have only the raw latent.
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import comfy_env
            comfy_env.use_comfy("ref")
            from comfy.latent_formats import Wan21
            raw = ref["samples"]
            samples = Wan21().process_in(raw.unsqueeze(2) if raw.ndim == 4 else raw)
        stats("samples_model", samples, ours["samples"])
print({k: list(v.shape) for k, v in ref.items() if k.startswith("step")}, ref["sigmas"].tolist())
