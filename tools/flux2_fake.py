"""FLUX.2 dev with random weights and few blocks, to compare this engine with ComfyUI where the real 18 GB and 12 GB files
don't fit: every layer has its real width, format and name, so a wrong shape, order, tap, position or scale shows as it
would on the real files. The pictures are noise. Both files are for tools/flux_ref.py and the CLI; compare their dumps
with tools/flux_cmp.py.

usage: python flux2_fake.py <out_dir> --tekken tekken.json [--double N] [--single N]

dit.safetensors       the blocks in int4 ConvRot (convrot_w4a4), the rest in bf16: about 2.5 GB with one block of each kind
encoder.safetensors   the 30 layers of the pruned Mistral Small 3 in int8 ConvRot. Only one layer before each of the three
                      states that are read has values; the others are zeros, which pass their input on, and holes on disk:
                      18 GB long, 3 GB on a drive whose filesystem keeps holes

--tekken  Mistral's tokenizer, the `tekken_model` tensor of a real encoder file or Mistral's own tekken.json
"""
import argparse
import json
import os
import struct

import numpy as np

CONFIG = {name: np.frombuffer(json.dumps({"format": name, "convrot": True, "convrot_groupsize": 256}).encode(), np.uint8)
          for name in ("convrot_w4a4", "int8_tensorwise")}
rng = np.random.default_rng(1)


class File:
    """Tensors are described first and made as they are written, one at a time. One without a maker is a hole."""

    def __init__(self):
        self.tensors = []

    def add(self, name, dtype, shape, make):
        self.tensors.append((name, dtype, shape, make))

    def write(self, path):
        size = {"BF16": 2, "F32": 4, "I8": 1, "U8": 1}
        header, at = {}, 0
        for name, dtype, shape, _ in self.tensors:
            n = size[dtype] * int(np.prod(shape))
            header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [at, at + n]}
            at += n
        text = json.dumps(header).encode()
        text += b" " * (-len(text) % 8)
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", len(text)) + text)
            f.truncate(8 + len(text) + at)
            for name, _, _, make in self.tensors:
                if make:
                    f.seek(8 + len(text) + header[name]["data_offsets"][0])
                    for part in make():
                        f.write(part.tobytes())
        print(f"{path}: {os.path.getsize(path) / 1e9:.1f} GB long, {os.stat(path).st_blocks * 512 / 1e9:.1f} GB on disk")

    def floats(self, name, shape, std, mean=0.0):
        """bf16 normals, in parts of at most 64 MB."""
        n, step = int(np.prod(shape)), 1 << 25
        # a bf16 is the upper half of an f32
        self.add(name, "BF16", shape, lambda: ((rng.standard_normal(min(step, n - i), np.float32) * std + mean).astype("<f4").view("<u2")[1::2]
                                               for i in range(0, n, step)))

    def quantized(self, name, n, k, form, gain=1.0, empty=False):
        """An n x k weight whose rows have a norm of about `gain`, in a ConvRot format."""
        packed = form == "convrot_w4a4"
        cols, top = (k // 2, 7) if packed else (k, 127)

        def codes():
            for i in range(0, n, 1024):
                v = rng.integers(-top, top, (min(1024, n - i), k), np.int8, endpoint=True)
                yield ((v[:, ::2] & 15) | (v[:, 1::2] << 4)).astype(np.int8) if packed else v

        std = (top * (top + 1) / 3) ** 0.5
        self.add(name + ".weight", "I8", (n, cols), None if empty else codes)
        self.add(name + ".weight_scale", "F32", (n,) if packed else (n, 1), lambda: [(rng.uniform(0.5, 1.5, n) * gain / (std * k**0.5)).astype("<f4")])
        self.add(name + ".comfy_quant", "U8", CONFIG[form].shape, lambda: [CONFIG[form]])


def dit(double, single):
    f, d = File(), 6144

    def linear(name, n, k, gain=1.0):
        f.floats(name + ".weight", (n, k), gain / k**0.5)

    def norms(name):
        for x in ("query_norm", "key_norm"):
            f.floats(f"{name}.{x}.scale", (128,), 0.2, 1.0)

    for i in range(double):
        for x in ("img", "txt"):
            p = f"double_blocks.{i}.{x}_"
            for name, n, k in (("attn.qkv", 3 * d, d), ("mlp.0", 6 * d, d), ("mlp.2", d, 3 * d)):
                f.quantized(p + name, n, k, "convrot_w4a4")
            linear(p + "attn.proj", d, d)
            norms(p + "attn.norm")
    for i in range(single):
        p = f"single_blocks.{i}."
        f.quantized(p + "linear1", 9 * d, d, "convrot_w4a4")
        f.quantized(p + "linear2", d, 4 * d, "convrot_w4a4")
        norms(p + "norm")
    for name, n in (("double_stream_modulation_img", 6), ("double_stream_modulation_txt", 6), ("single_stream_modulation", 3)):
        linear(name + ".lin", n * d, d)
    linear("img_in", d, 128)
    # the encoder's states are large and alike
    linear("txt_in", d, 15360, 0.3)
    for name in ("time_in", "guidance_in"):
        linear(name + ".in_layer", d, 256)
        linear(name + ".out_layer", d, d)
    linear("final_layer.adaLN_modulation.1", 2 * d, d)
    linear("final_layer.linear", 128, d)
    return f


def encoder(tekken):
    f, d, ff = File(), 5120, 32768
    f.floats("model.embed_tokens.weight", (131072, d), 1.0)
    for i in range(30):
        p, empty = f"model.layers.{i}.", i not in (0, 10, 20)
        for name, n, k in (("self_attn.q_proj", 4096, d), ("self_attn.k_proj", 1024, d), ("self_attn.v_proj", 1024, d), ("self_attn.o_proj", d, 4096),
                           ("mlp.gate_proj", ff, d), ("mlp.up_proj", ff, d), ("mlp.down_proj", d, ff)):
            f.quantized(p + name, n, k, "int8_tensorwise", empty=empty)
        for x in ("input_layernorm", "post_attention_layernorm"):
            f.floats(f"{p}{x}.weight", (d,), 0.2, 1.0)
    f.add("tekken_model", "U8", (len(tekken),), lambda: [np.frombuffer(tekken, np.uint8)])
    return f


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--tekken", required=True)
    ap.add_argument("--double", type=int, default=1)
    ap.add_argument("--single", type=int, default=1)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    with open(args.tekken, "rb") as t:
        text = t.read()
    json.loads(text)
    dit(args.double, args.single).write(os.path.join(args.out, "dit.safetensors"))
    encoder(text).write(os.path.join(args.out, "encoder.safetensors"))
