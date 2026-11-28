"""Compare a dump of the engine (`diffusion --ming --dump ours.safetensors`) with one of tools/ming_ref.py, stage by stage.

usage: python ming_cmp.py ours.safetensors <ref_dir>/dump.safetensors [ours.png ref.png]
"""
import sys

import numpy as np
import torch
from safetensors.torch import load_file

ours, ref = load_file(sys.argv[1]), load_file(sys.argv[2])


def row(name, a, b):
    a, b = a.double().flatten(), b.double().flatten()
    if a.numel() != b.numel():
        print(f"{name:16} {a.numel()} values against {b.numel()}")
        return
    rel = float((a - b).norm() / b.norm().clamp(min=1e-12))
    cos = float(torch.nn.functional.cosine_similarity(a, b, dim=0))
    print(f"{name:16} relative error {rel:.5f}  cosine {cos:.6f}")


if "ids" in ref:
    a, b = ours["ids"].tolist(), ref["ids"].tolist()
    print("tokens", "equal" if a == b else f"differ: {a} / {b}", len(a))
for i in range(20):
    k = f"layer{i}"
    if k in ours and k in ref:
        # ComfyUI also runs the tokens after the query tokens
        a, b = ours[k].reshape(-1, 2048), ref[k].reshape(-1, 2048)
        row(k, a, b[:len(a)])
for k in ["cap", "direct"]:
    if k in ours and k in ref:
        row(k, ours[k], ref[k])
if "direct" in ours and "dit_context" in ref:
    row("context", ours["context"], ref["dit_context"])
if "dit_mods" in ref and "dit_mods" in ours:
    # chunks are scale, gate, scale, gate; the engine's gates are after their tanh
    a, b = ours["dit_mods"].float().reshape(4, -1), ref["dit_mods"].float().reshape(4, -1)
    b = torch.stack([b[0], b[1].tanh(), b[2], b[3].tanh()])
    row("dit_mods", a, b)
for k in ["dit_x_embedder", "dit_noise_refiner", *[f"dit_layer{i}" for i in range(30)]]:
    if k in ours and k in ref:
        row(k, ours[k], ref[k])
if "dit_final" in ours and "dit_final" in ref:
    a, b = ours["dit_final"].reshape(-1, 64), ref["dit_final"].reshape(-1, 64)
    row("dit_final", a, b[-len(a):])
if "samples" in ref:
    row("samples", ours["samples"], ref["samples"])
if len(sys.argv) > 4:
    from PIL import Image
    a, b = (np.asarray(Image.open(p).convert("RGBA")).astype(np.float64) for p in sys.argv[3:5])
    for name, s in [("rgb", slice(0, 3)), ("alpha", slice(3, 4))]:
        mse = ((a[..., s] - b[..., s]) ** 2).mean()
        print(f"{name} PSNR {'inf' if mse == 0 else round(float(10 * np.log10(255 ** 2 / mse)), 2)}")
