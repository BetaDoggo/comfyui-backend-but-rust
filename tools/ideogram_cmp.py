"""Compare a dump of the engine (`diffusion --ideogram --dump ours.safetensors`) with one of tools/ideogram_ref.py, stage
by stage.

usage: python ideogram_cmp.py ours.safetensors <ref_dir>/dump.safetensors [ours.png ref.png]
"""
import sys

import numpy as np
import torch
from safetensors.torch import load_file

ours, ref = load_file(sys.argv[1]), load_file(sys.argv[2])
F = 4608


def row(name, a, b):
    a, b = a.double().flatten(), b.double().flatten()
    if a.numel() != b.numel():
        print(f"{name:10} {a.numel()} values against {b.numel()}")
        return
    rel = float((a - b).norm() / b.norm().clamp(min=1e-12))
    cos = float(torch.nn.functional.cosine_similarity(a, b, dim=0))
    print(f"{name:10} relative error {rel:.5f}  cosine {cos:.6f}")


for k in sorted(ref):
    if k.startswith("vision") and k in ours:
        row(k, ours[k], ref[k])
a, b = ours["ids"].tolist(), ref["ids"].tolist()
print("tokens", "equal" if a == b else f"differ: {a} / {b}", len(a))
if "cond" in ours:
    for t in range(13):
        row(f"tap{t}", ours["cond"][t], ref["cond"][t])
# the engine's sequences are [text, references, image] rows of F, as ComfyUI's
for k in ["input", "layer0", "layer1", "layer33"]:
    if k in ours and k in ref:
        row(k, ours[k].reshape(-1, F), ref[k].reshape(-1, F))
if "final" in ours and "final" in ref:
    # the engine's [tokens][128] prediction, ComfyUI's [128][h][w]
    row("final", ours["final"].float().reshape(-1, 128), ref["final"].float().reshape(128, -1).T)
if "samples" in ref:
    row("samples", ours["samples"], ref["samples"])
if len(sys.argv) > 4:
    from PIL import Image
    a, b = (np.asarray(Image.open(p).convert("RGB")).astype(np.float64) for p in sys.argv[3:5])
    mse = ((a - b) ** 2).mean()
    print(f"PSNR {'inf' if mse == 0 else round(float(10 * np.log10(255 ** 2 / mse)), 2)}")
