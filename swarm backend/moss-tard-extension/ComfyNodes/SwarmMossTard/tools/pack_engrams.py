"""CLI utility to embed a MOSS-Image Engram table + JSON vocabulary directly into any
MOSS-Image / MossYume BF16 or INT8 ConvRot `.safetensors` checkpoint.

Preserves 100% of existing checkpoint tensors and header metadata (including `int8_convrot`
metadata for native `comfy-kitchen` execution), while embedding `moss_engrams.weight` and
`vocab_json` so `ComfyUI-MossTard` and `sd-forge-mosstard` load everything from one file.

Example:
    python tools/pack_engrams.py \
        --base MossYume_v02_int8_convrot.safetensors \
        --engrams MossTard_v1_engrams_only_bf16.safetensors \
        --vocab MossTard_v1_artists.json \
        --output MossTard_v1_int8_convrot.safetensors \
        --variant int8_convrot
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

DEFAULT_ENGRAM_KEY = "moss_engrams.weight"


def compute_vocab_sha256(artists: list[str], version: int = 1) -> str:
    payload = json.dumps(
        {"version": int(version), "artists": artists},
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def pack_checkpoint(
    base_path: Path,
    engram_path: Path,
    vocab_path: Path | None,
    output_path: Path,
    variant_label: str = "bf16",
    base_model_name: str = "MossYume_v02",
    engram_key: str = DEFAULT_ENGRAM_KEY,
) -> None:
    t0 = time.time()

    with safe_open(str(engram_path), framework="pt", device="cpu") as f:
        engram_meta = dict(f.metadata() or {})
        src_key = next((k for k in ("weight", engram_key, "engrams.weight") if k in f.keys()), None)
        if src_key is None:
            raise KeyError(f"Could not locate engram weight tensor in {engram_path} (keys={list(f.keys())})")
        engram_w = f.get_tensor(src_key).to(torch.bfloat16).clone().contiguous()

    if engram_w.ndim == 2:
        engram_w = engram_w.unsqueeze(1)
    if engram_w.ndim != 3:
        raise ValueError(f"Expected engram tensor shape [N, K, D], got {tuple(engram_w.shape)}")
    if not torch.isfinite(engram_w).all():
        raise ValueError("Engram weight tensor contains NaN or Inf values!")

    if vocab_path is not None:
        vocab_obj = json.loads(vocab_path.read_text(encoding="utf-8"))
    elif "vocab_json" in engram_meta:
        vocab_obj = json.loads(engram_meta["vocab_json"])
    else:
        raise ValueError("Provide --vocab JSON or an engram table with embedded `vocab_json` metadata.")

    artists = list(vocab_obj["artists"])
    if len(artists) != int(engram_w.shape[0]):
        raise ValueError(f"Vocab length ({len(artists)}) != engram rows ({engram_w.shape[0]})")

    vocab_obj["sha256"] = compute_vocab_sha256(artists, version=int(vocab_obj.get("version", 1)))
    vocab_json_str = json.dumps(vocab_obj, ensure_ascii=False, separators=(",", ":"))

    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(base_path), framework="pt", device="cpu") as f:
        base_meta = dict(f.metadata() or {})
        for k in f.keys():
            if k == engram_key:
                continue
            tensors[k] = f.get_tensor(k)

    tensors[engram_key] = engram_w

    meta = dict(base_meta)
    meta.update(
        {
            "mosstard.name": "MOSS-TARD (Transformative Artist Retrieval Diffusion)",
            "mosstard.version": "1.0",
            "mosstard.variant": variant_label,
            "mosstard.base_model": base_model_name,
            "mosstard.engram_key": engram_key,
            "engram.tensor_key": engram_key,
            "engram.version": str(int(vocab_obj.get("version", 1))),
            "engram.num_artists": str(len(artists)),
            "engram.tokens_per_artist": str(int(engram_w.shape[1])),
            "engram.dim": str(int(engram_w.shape[2])),
            "engram.vocab_sha256": str(vocab_obj["sha256"]),
            "tokens_per_artist": str(int(engram_w.shape[1])),
            "vocab_json": vocab_json_str,
        }
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".safetensors.tmp")
    save_file(tensors, str(tmp_path), metadata=meta)
    os.replace(tmp_path, output_path)

    # Read-back verification
    with safe_open(str(output_path), framework="pt", device="cpu") as f:
        m2 = dict(f.metadata() or {})
        w2 = f.get_tensor(engram_key)
        v2 = json.loads(m2["vocab_json"])
        assert tuple(w2.shape) == tuple(engram_w.shape) and w2.dtype == torch.bfloat16
        assert len(v2["artists"]) == len(artists)
        if "int8_convrot" in base_meta:
            assert m2.get("int8_convrot") == base_meta["int8_convrot"], "Lost int8_convrot metadata!"

    print(
        f"Packed {output_path} ({output_path.stat().st_size / 1e9:.3f} GB) | "
        f"keys={len(tensors)} | engram={tuple(engram_w.shape)} bf16 | {time.time() - t0:.1f}s"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Embed a MOSS engram table into a single-file MOSS-TARD checkpoint.")
    p.add_argument("--base", type=Path, required=True, help="Base MossYume / MOSS-Image .safetensors checkpoint")
    p.add_argument("--engrams", type=Path, required=True, help="Standalone engram table .safetensors")
    p.add_argument("--vocab", type=Path, default=None, help="Optional vocab JSON (falls back to embedded metadata)")
    p.add_argument("--output", type=Path, required=True, help="Output single-file MOSS-TARD .safetensors path")
    p.add_argument("--variant", type=str, default="bf16", help="Variant tag (e.g. bf16, int8_convrot)")
    p.add_argument("--base-model", type=str, default="MossYume_v02", help="Base model attribution string")
    args = p.parse_args()
    pack_checkpoint(args.base, args.engrams, args.vocab, args.output, args.variant, args.base_model)


if __name__ == "__main__":
    main()
