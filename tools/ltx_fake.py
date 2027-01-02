"""LTX 2.5's files with random weights, to compare this engine with ComfyUI without the real ones: every tensor has its real
name, size and format, and the transformer and text encoder have few layers with values, so a wrong shape, order, scale or
position shows as it would on the real files. The videos are noise.

usage: python ltx_fake.py <out_dir> [--dit header] [--te header] [--vae header] [--audio-vae header] [--blocks 0,7]

header    the real file, or a JSON of its header
--blocks  the transformer's blocks to keep, numbered from 0 again. The others are left out

The text encoder's layers 0, 5 and 30 have values. The others are zeros, which pass their input on, and holes on disk, as the
embeddings of most tokens are: 11 GB long, 4 GB on a drive whose filesystem keeps holes. Compare with tools/ltx_ref.py.
"""
import argparse
import json
import math
import os
import re
import struct

import numpy as np

rng = np.random.default_rng(1)
POOL = rng.standard_normal((1 << 22) + 3, np.float32)
TE_LAYERS = (0, 5, 30)
TOKENS = 4096


def header(path):
    with open(path, "rb") as f:
        n = f.read(8)
        if n[:1] == b"{":
            f.seek(0)
            return json.load(f)
        return json.loads(f.read(struct.unpack("<Q", n)[0]))


def bf16(v):
    return v.astype("<f4").view("<u2")[1::2]


def normals(n, std, mean=0.0):
    """n normals in bf16, a few million at a time from a pool that starts elsewhere each time."""
    while n > 0:
        at = int(rng.integers(0, len(POOL) // 2))
        part = POOL[at:at + n]
        yield bf16(part * std + mean)
        n -= len(part)


def tokenizer():
    """A small one of Gemma's kind: letters, and bytes for the rest."""
    vocab = {t: i for i, t in enumerate(["<pad>", "<eos>", "<bos>", "<unk>"])}
    for t in [f"<0x{b:02X}>" for b in range(256)] + ["\u2581"] + [chr(c) for c in range(33, 127)] + ["th", "the", "\u2581a", "\u2581the"]:
        vocab[t] = len(vocab)
    added = [{"id": vocab[t], "content": t, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}
             for t in ("<pad>", "<eos>", "<bos>", "<unk>")]
    return json.dumps({"version": "1.0", "truncation": None, "padding": None, "added_tokens": added,
                       "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"}, "pre_tokenizer": None, "post_processor": None, "decoder": None,
                       "model": {"type": "BPE", "dropout": None, "unk_token": "<unk>", "continuing_subword_prefix": None, "end_of_word_suffix": None, "fuse_unk": True,
                                 "byte_fallback": True, "ignore_merges": False, "vocab": vocab, "merges": [["t", "h"], ["th", "e"], ["\u2581", "a"], ["\u2581", "the"]]}}).encode()


def values(name, dtype, shape, whole):
    """The parts of a tensor, or None for zeros. `whole`: the sizes of every tensor."""
    n = int(np.prod(shape))
    layer = re.match(r"model\.layers\.(\d+)\.", name)
    if name.endswith("comfy_quant"):
        return [np.frombuffer(b'{"format": "nvfp4"}', np.uint8)]
    if name == "tokenizer_json":
        return [np.frombuffer(tokenizer(), np.uint8)]
    if layer and int(layer[1]) not in TE_LAYERS and not re.search(r"norm\.weight$|layer_scalar$", name):
        return None
    if dtype == "F8_E4M3":
        # 0.5 to 1.5
        return [rng.integers(0x30, 0x3D, n, np.uint8)]
    if dtype == "U8":
        return None if name.startswith("hf_asset") else [rng.integers(0, 256, n, np.uint8)]
    if name.endswith("weight_scale_2"):
        k = whole[name[:-8]][1] * 2
        # a random code is 2.9 on average, and its block's scale 1
        return [np.array([1 / (2.93 * math.sqrt(k))], "<f4")]
    std, mean = 0.02, 0.0
    if re.search(r"norm\.weight$|layer_scalar$|std-of-means$|ln\d\.weight$", name):
        std, mean = 0.1, 1.0
        if re.search(r"self_attn\.[qk]_norm", name):
            # Gemma doesn't divide its scores, so these do, or a rounding would change what a token looks at
            std, mean = 0.03, 0.25
    elif name.endswith("embed_tokens.weight"):
        return normals(TOKENS * shape[1], 1 / math.sqrt(shape[1]))
    elif re.search(r"scale_shift_table|embedding$|registers$|alpha$|beta$|mean-of-means$", name):
        std = 0.3
    elif name.endswith("filter"):
        t = np.arange(n) - (n - 1) / 2
        v = np.sinc(t / 2) * np.hanning(n + 2)[1:-1]
        return [bf16((v / v.sum() * (2 if "upsample" in name else 1)).astype(np.float32))]
    elif name.endswith("mel_basis"):
        return [bf16(np.abs(POOL[:n]) * 0.02)]
    elif name.endswith("_basis"):
        rows, _, size = shape
        k, t = np.arange(rows // 2)[:, None], np.arange(size)[None]
        a = 2 * np.pi * k * t / size
        return [bf16((np.concatenate([np.cos(a), -np.sin(a)]) * np.hanning(size)).astype(np.float32).ravel())]
    elif len(shape) > 1:
        fan = shape[0] * shape[2] if ".ups." in name else n // shape[0]
        # the layers that make the times' scales and shifts keep them small, and a waveform stays inside -1 to 1
        std = (0.3 if "adaln" in name and name.endswith("single.linear.weight") else 0.001 if "conv_post" in name else 0.2 if "resblocks" in name else 1.0) / math.sqrt(fan)
    if dtype == "F32":
        return [(POOL[:n] * std + mean).astype("<f4")]
    return normals(n, std, mean)


def write(h, path, blocks=None):
    meta, tensors = h.pop("__metadata__", {}), []
    for name, v in h.items():
        b = re.search(r"transformer_blocks\.(\d+)\.", name)
        new = name
        if blocks is not None and b:
            if int(b[1]) not in blocks:
                continue
            new = name.replace(b[0], f"transformer_blocks.{blocks.index(int(b[1]))}.")
        tensors.append((new, v["dtype"], [len(tokenizer())] if name == "tokenizer_json" else v["shape"]))
    if blocks is not None:
        config = json.loads(meta["config"])
        config["transformer"]["num_layers"] = len(blocks)
        meta["config"] = json.dumps(config)
    size = {"BF16": 2, "F32": 4, "U8": 1, "F8_E4M3": 1}
    out, at = {"__metadata__": meta}, 0
    for name, dtype, shape in tensors:
        n = size[dtype] * int(np.prod(shape))
        out[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + n]}
        at += n
    text = json.dumps(out).encode()
    text += b" " * (-len(text) % 8)
    whole = {name: shape for name, _, shape in tensors}
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text)
        f.truncate(8 + len(text) + at)
        for name, dtype, shape in tensors:
            parts = values(name, dtype, shape, whole)
            if parts is not None:
                f.seek(8 + len(text) + out[name]["data_offsets"][0])
                for p in parts:
                    f.write(p.tobytes())
    print(f"{path}: {os.path.getsize(path) / 1e9:.1f} GB long, {os.stat(path).st_blocks * 512 / 1e9:.1f} GB on disk")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    for x in ("dit", "te", "vae", "audio-vae"):
        ap.add_argument("--" + x)
    ap.add_argument("--blocks", default="0,7")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for key, name in (("vae", "vae"), ("audio_vae", "audio_vae"), ("dit", "dit"), ("te", "te")):
        given = getattr(args, key)
        if given:
            write(header(given), os.path.join(args.out, name + ".safetensors"), [int(b) for b in args.blocks.split(",")] if key == "dit" else None)
