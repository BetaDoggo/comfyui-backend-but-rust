"""Record small weights in every format ComfyUI reads, and what comfy_kitchen dequantizes them to, for src/formats/tests.rs.

    python tools/formats_ref.py

Needs torch, safetensors and a comfy_kitchen with the W3A8 to W6A8 formats, such as SwarmUI's ComfyUI has. Writes
tests/formats_golden.bin, a safetensors file: a layer per format named as ComfyUI's files name them, `{layer}.want` in float32 beside
each, one layer configured by the header's metadata, and a `scaled_fp8` part in the names that ComfyUI's older files use.
"""
import dataclasses
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comfy_env
import torch
from comfy_kitchen.tensor import base
import comfy_kitchen.tensor  # noqa: F401, registers the layouts
from golden_source import source
from safetensors.torch import save_file

torch.manual_seed(1)
out = {}


def weights(rows, cols):
    # rows of different sizes, and a few large values as real weights have
    w = torch.randn(rows, cols) * 0.02 * torch.linspace(0.3, 3, rows)[:, None]
    w[:, ::37] *= 5
    return w


def put(name, config, want, **tensors):
    out.update({f"{name}.{k}": v.detach().cpu().contiguous().clone() for k, v in tensors.items() if v is not None})
    if config:
        out[f"{name}.comfy_quant"] = torch.tensor(list(json.dumps(config).encode()), dtype=torch.uint8)
    out[f"{name}.want"] = want.detach().float().cpu().contiguous().clone()


def layout(name):
    return base.get_layout_class(name)


for groups in (0, 16, 64, 256):
    for per_row in (False, True):
        cls = layout("TensorWiseINT8Layout")
        q, p = cls.quantize(weights(4, 256), per_channel=per_row or groups > 0, is_weight=True, convrot=groups > 0, convrot_groupsize=groups or 256)
        if groups and not per_row:
            # comfy_kitchen only writes a scale per row with ConvRot, but reads one for them all
            p = dataclasses.replace(p, scale=p.scale.mean())
        config = {"format": "int8_tensorwise"}
        if groups:
            config.update(convrot=True, convrot_groupsize=groups)
        put(f"int8_{groups}_{'rows' if per_row else 'one'}", config, cls.dequantize(q, p), weight=q, weight_scale=p.scale)

cls = layout("TensorCoreConvRotW4A4Layout")
q, p = cls.quantize(weights(4, 256))
put("w4a4", {"format": "convrot_w4a4", "convrot_groupsize": p.convrot_groupsize}, cls.dequantize(q, p), weight=q, weight_scale=p.scale)

cls = layout("AsymW4A8Int8Layout")
for bits in (3, 4, 5, 6):
    q, p = cls.quantize(weights(4, 256), bits=bits)
    put(f"w{bits}a8", {"format": "asym_w4a8_int8" if bits == 4 else f"w{bits}a8_int8", "group_size": p.group_size,
        "convrot_groupsize": p.convrot_groupsize}, cls.dequantize(q, p), weight=q, weight_s_rel=p.scale, weight_s_channel=p.s_channel,
        weight_codebook=p.codebook)

# more than 128 rows, which their block scales are tiled by
cls = layout("TensorCoreNVFP4Layout")
q, p = cls.quantize(weights(130, 256), scale="recalculate")
put("nvfp4", {"format": "nvfp4"}, cls.dequantize(q, p), weight=q, weight_scale=p.block_scale, weight_scale_2=p.scale)
cls = layout("TensorCoreMXFP8Layout")
q, p = cls.quantize(weights(130, 256))
put("mxfp8", {"format": "mxfp8"}, cls.dequantize(q, p), weight=q, weight_scale=p.scale)

for name, dtype in (("float8_e4m3fn", torch.float8_e4m3fn), ("float8_e5m2", torch.float8_e5m2)):
    w = weights(4, 256)
    scale = w.abs().max() / torch.finfo(dtype).max
    q = (w / scale).to(dtype)
    put(name, {"format": name}, q.float() * scale, weight=q, weight_scale=scale)
    q = w.to(dtype)
    put(f"{name}_plain", None, q.float(), weight=q)

# configured by the metadata, which leaves the prefix out
cls = layout("TensorWiseINT8Layout")
q, p = cls.quantize(weights(4, 256), per_channel=True, is_weight=True, convrot=True, convrot_groupsize=64)
put("model.diffusion_model.listed", None, cls.dequantize(q, p), weight=q, weight_scale=p.scale)
metadata = {"_quantization_metadata": json.dumps({"layers": {"listed": {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 64}}}),
    "source": json.dumps(source(packages=["comfy_kitchen"]))}

w = weights(4, 256)
scale = w.abs().max() / 448
q = (w / scale).to(torch.float8_e4m3fn)
put("old.scaled", None, q.float() * scale, weight=q, scale_weight=scale)
out["old.scaled_fp8"] = torch.zeros(0, dtype=torch.float8_e4m3fn)

path = os.path.join(comfy_env.REPO, "tests", "formats_golden.bin")
save_file(out, path, metadata)
print(path, os.path.getsize(path), "bytes")
