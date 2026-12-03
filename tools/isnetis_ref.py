"""SnapRef Moss's background matte, isnetis on ONNX Runtime as the node runs it, dumped for `diffusion --isnetis-check`.

usage: python isnetis_ref.py <out.safetensors> <node dir> <picture.png> [--model isnetis.onnx]

Run it with SwarmUI's python_embeded (it has onnxruntime and OpenCV), with MODELS_ROOT set to the models folder.
<node dir> is the node package, ComfyUI-SnapRef-Moss from the adapter's repository (or the copy the SwarmUI-SnapRef
extension bundles). The picture is fitted as the node fits a reference (at most 0.5 megapixels, sides multiples of 16),
then the node's `isnetis_mask` runs on it. Dumps the fitted picture (`image`, [h, w, 3] in 0 to 255), the model's
1024 x 1024 input and output (`input`, [1024, 1024, 3]; `output`, [1024, 1024]) and the mask (`mask`, [h, w]).
`--model` defaults to background_removal/isnetis.onnx in the models folder.
"""
import argparse
import importlib.util
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comfy_env  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("node")
ap.add_argument("picture")
ap.add_argument("--model")
args = ap.parse_args()
os.environ["SNAPREF_MOSS_ISNETIS"] = args.model or comfy_env.model("background_removal", "isnetis.onnx")

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(args.node, "core", name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


IM, matting = load("imaging"), load("matting")
ref, _ = IM.fit_ref(Image.open(args.picture).convert("RGB"))

# the session's input and output, as isnetis_mask feeds and crops them
session = matting._get_session()
run = session.run
seen = {}


def recorded(outputs, feeds):
    out = run(outputs, feeds)
    seen["input"] = np.transpose(next(iter(feeds.values()))[0], (1, 2, 0))
    seen["output"] = out[0][0, 0]
    return out


session.run = recorded
mask = matting.isnetis_mask(ref)
t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))  # noqa: E731
save_file({"image": t(np.asarray(ref)), "input": t(seen["input"]), "output": t(seen["output"]), "mask": t(mask)}, args.out)
keep = np.flatnonzero(IM.token_mask_from_pixels(mask, IM.MASK_THRESHOLD))
print(f"{ref.size[0]}x{ref.size[1]}, kept tokens {len(keep)}/{(ref.size[0] // 16) * (ref.size[1] // 16)}, saved {args.out}")
