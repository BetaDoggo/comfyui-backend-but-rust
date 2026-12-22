"""Self-contained MOSS-TARD Engram Table Loader & Conditioning Injector.

Reads 5,002-artist Direct K=4 engram tables directly from:
  1. Embedded single-file checkpoints (`MossTard_v1_bf16.safetensors` / `MossTard_v1_int8_convrot.safetensors`)
     via tensor `moss_engrams.weight` + header `vocab_json` (~100ms, zero double-load of the 10 GB DiT!).
  2. Standalone `.safetensors` tables (`MossTard_v1_engrams_only_bf16.safetensors`, Lodestone `weight` tables)
  3. Optional external `<stem>.json` / `<stem>_artists.json` sidecar override if placed next to the model.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from .fuzzy_tokenizer import FuzzyEngramIndex, ResolvedEngram

log = logging.getLogger("MOSS-TARD")

EMBEDDED_ENGRAM_KEY = "moss_engrams.weight"


def compute_vocab_sha256(artists: list[str], version: int = 1) -> str:
    payload = json.dumps(
        {"version": int(version), "artists": artists},
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def weight_to_bias(weight: float, mapping: str = "linear") -> float:
    w = float(weight)
    if abs(w - 1.0) <= 1e-6:
        return 0.0
    if mapping == "log":
        return math.log(max(w, 1e-4))
    return 2.0 * (w - 1.0)


def prompt_length_bias(valid_tokens: int, ref_tokens: int = 0, length_comp: float = 0.0, max_bonus: float = 0.85) -> float:
    """Log-scaled attention-logit compensation so 100+ token prompts don't dilute K=4 engrams.

    Returns 0.0 for prompts <= ref_tokens (default 64) and caps smoothly at `max_bonus` (+0.85).
    """
    if length_comp <= 0.0:
        return 0.0
    ref = float(ref_tokens if ref_tokens > 0 else 64)
    ratio = max(float(valid_tokens) / max(ref, 1.0), 1.0)
    return min(float(max_bonus), float(length_comp) * math.log(ratio))


def has_embedded_engrams(path: str | Path) -> bool:
    p = Path(path)
    if not p.is_file() or p.suffix.lower() != ".safetensors":
        return False
    try:
        with safe_open(str(p), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            return EMBEDDED_ENGRAM_KEY in keys or ("weight" in keys and len(keys) <= 2)
    except Exception:
        return False


@dataclass
class LoadedEngramTable:
    path: str
    weight: torch.Tensor       # [N, K, D] fp32 on CPU
    tokens_per_entry: int
    dim: int
    index: FuzzyEngramIndex
    metadata: dict[str, str]
    embedded: bool = False


class _EngramCache:
    """Thread-safe mtime+size keyed cache for embedded & standalone MOSS-TARD tables."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._indices: dict[tuple[str, int, int], FuzzyEngramIndex] = {}
        self._tables: dict[tuple[str, int, int], LoadedEngramTable] = {}

    def _file_key(self, path: Path) -> tuple[str, int, int]:
        real = os.path.realpath(str(path))
        st = os.stat(real)
        return (real, st.st_mtime_ns, st.st_size)

    def _load_vocab_raw(self, emb_path: Path, meta: dict[str, str]) -> tuple[list[str], dict[str, int], str]:
        raw_obj: Any = None
        # Prefer embedded header vocab_json for single-file checkpoints; allow explicit `<stem>_artists.json` override
        sidecars = (
            emb_path.parent / f"{emb_path.stem}_artists.json",
            emb_path.with_suffix(".json"),
        )
        for sidecar in sidecars:
            if sidecar.is_file():
                try:
                    cand = json.loads(sidecar.read_text(encoding="utf-8"))
                    if isinstance(cand, list) or (isinstance(cand, dict) and ("artists" in cand or "tags" in cand)):
                        raw_obj = cand
                        break
                except Exception:
                    pass
        if raw_obj is None and meta.get("vocab_json"):
            raw_obj = json.loads(meta["vocab_json"])
        if raw_obj is None:
            aj = emb_path.parent / "artists.json"
            if aj.is_file():
                raw_obj = json.loads(aj.read_text(encoding="utf-8"))
        if raw_obj is None:
            raise FileNotFoundError(f"No embedded vocab_json or sidecar JSON found for {emb_path.name}")

        version = 1
        if isinstance(raw_obj, list):
            names = [str(x) for x in raw_obj]
            counts: dict[str, int] = {}
            exp_sha = ""
        elif isinstance(raw_obj, dict) and isinstance(raw_obj.get("artists") or raw_obj.get("tags"), list):
            version = int(raw_obj.get("version", 1))
            names = [str(x) for x in (raw_obj.get("artists") or raw_obj.get("tags"))]
            rc = raw_obj.get("counts") or {}
            if isinstance(rc, dict):
                counts = {str(k): int(v) for k, v in rc.items()}
            elif isinstance(rc, list) and len(rc) == len(names):
                counts = {n: int(c) for n, c in zip(names, rc)}
            else:
                counts = {}
            exp_sha = str(raw_obj.get("sha256") or "")
        else:
            raise ValueError(f"Unsupported engram vocab JSON schema for {emb_path.name}")

        sha = compute_vocab_sha256(names, version=version)
        if exp_sha and exp_sha != sha:
            log.warning("vocab sha256 mismatch in %s (expected %s, got %s)", emb_path.name, exp_sha[:10], sha[:10])
        return names, counts, sha

    def get_index_only(self, emb_path: str | Path) -> FuzzyEngramIndex:
        p = Path(emb_path)
        key = self._file_key(p)
        with self._lock:
            hit = self._indices.get(key)
            if hit is not None:
                return hit
        with safe_open(key[0], framework="pt", device="cpu") as f:
            meta = dict(f.metadata() or {})
        names, counts, sha = self._load_vocab_raw(Path(key[0]), meta)
        idx = FuzzyEngramIndex(names=names, counts=counts, sha256=sha, source_path=key[0])
        with self._lock:
            for k in [k for k in self._indices if k[0] == key[0]]:
                del self._indices[k]
            self._indices[key] = idx
        return idx

    def get_table(self, emb_path: str | Path) -> LoadedEngramTable:
        p = Path(emb_path)
        key = self._file_key(p)
        with self._lock:
            hit = self._tables.get(key)
            if hit is not None:
                return hit
        with safe_open(key[0], framework="pt", device="cpu") as f:
            meta = dict(f.metadata() or {})
            keys = set(f.keys())
            preferred_key = meta.get("engram.tensor_key") or EMBEDDED_ENGRAM_KEY
            if preferred_key in keys:
                tkey = preferred_key
                is_embedded = len(keys) > 2
            elif EMBEDDED_ENGRAM_KEY in keys:
                tkey = EMBEDDED_ENGRAM_KEY
                is_embedded = len(keys) > 2
            elif "weight" in keys:
                tkey = "weight"
                is_embedded = False
            elif "engram.weight" in keys:
                tkey = "engram.weight"
                is_embedded = False
            else:
                raise KeyError(f"No engram tensor (`{EMBEDDED_ENGRAM_KEY}` or `weight`) found in {p.name}")
            # Clone out of mmap so Windows releases the file handle immediately
            tensor = f.get_tensor(tkey).float().clone().contiguous()

        names, counts, sha = self._load_vocab_raw(Path(key[0]), meta)
        if tensor.ndim == 2:
            k_meta = int(meta.get("tokens_per_artist") or meta.get("engram.tokens_per_artist") or "1")
            if k_meta > 1 and tensor.shape[0] == len(names) * k_meta:
                tensor = tensor.view(len(names), k_meta, tensor.shape[1])
            else:
                tensor = tensor.unsqueeze(1)
        elif tensor.ndim != 3:
            raise ValueError(f"Expected 2D [N, D] or 3D [N, K, D] engram tensor, got {tuple(tensor.shape)}")

        if tensor.shape[0] != len(names):
            raise ValueError(f"Row mismatch in {p.name}: tensor has {tensor.shape[0]}, vocab has {len(names)}")

        idx = self.get_index_only(Path(key[0]))
        loaded = LoadedEngramTable(
            path=key[0],
            weight=tensor,
            tokens_per_entry=int(tensor.shape[1]),
            dim=int(tensor.shape[2]),
            index=idx,
            metadata=meta,
            embedded=is_embedded,
        )
        with self._lock:
            for k in [k for k in self._tables if k[0] == key[0]]:
                del self._tables[k]
            self._tables[key] = loaded
        return loaded


ENGRAM_CACHE = _EngramCache()


def build_engram_prefix(
    table: LoadedEngramTable,
    resolved: list[ResolvedEngram],
    *,
    mode: str = "concat",
    strength: float = 1.0,
    bias_mapping: str = "linear",
    extra_bias: float = 0.0,
    scale_vectors_by_weight: bool = False,
) -> tuple[torch.Tensor | None, list[float]]:
    """Build `(prefix [M_tok, D] fp32, biases [M_tok])` for single or mixed artists.

    Modes:
      - `concat`: preserves every matched artist's K=4 tokens (`[M*K, D]`) with per-artist bias.
      - `blend`:  norm-preserving weighted interpolation across multiple artists into `[K, D]`.
    """
    if not resolved or strength <= 0.0:
        return None, []

    ids = torch.tensor([r.index for r in resolved], dtype=torch.long)
    vecs = table.weight.index_select(0, ids)  # [M, K, D]
    M, K, D = vecs.shape
    weights = [float(r.weight) for r in resolved]

    if mode == "blend" and M > 1:
        w = torch.tensor(weights, dtype=torch.float32).view(M, 1, 1)
        w_sum = w.sum().clamp_min(1e-8)
        mixed = (vecs * w).sum(dim=0) / w_sum  # [K, D]
        norms = vecs.norm(dim=-1, keepdim=True)  # [M, K, 1]
        target_norm = (norms * w).sum(dim=0) / w_sum  # [K, 1]
        mixed = mixed * (target_norm / mixed.norm(dim=-1, keepdim=True).clamp_min(1e-6))
        if scale_vectors_by_weight and abs(strength - 1.0) > 1e-4:
            mixed = mixed * float(strength)
        b = weight_to_bias(strength, mapping=bias_mapping) + float(extra_bias)
        return mixed, [b] * K

    if mode == "blend":
        v0 = vecs[0]
        if scale_vectors_by_weight and abs(weights[0] * strength - 1.0) > 1e-4:
            v0 = v0 * float(weights[0] * strength)
        b = weight_to_bias(weights[0] * strength, mapping=bias_mapping) + float(extra_bias)
        return v0, [b] * K

    if mode != "concat":
        raise ValueError(f"Unsupported mix_mode {mode!r}; expected 'concat' or 'blend'")

    if scale_vectors_by_weight:
        scaled = [vecs[i] * float(weights[i] * strength) for i in range(M)]
        flat = torch.cat(scaled, dim=0)
    else:
        flat = vecs.reshape(M * K, D)

    biases: list[float] = []
    for w_i in weights:
        b = weight_to_bias(w_i * strength, mapping=bias_mapping) + float(extra_bias)
        biases.extend([b] * K)
    return flat, biases


def apply_engrams_to_conditioning(
    conditioning: list[list[Any]],
    table: LoadedEngramTable,
    resolved: list[ResolvedEngram],
    *,
    mode: str = "concat",
    strength: float = 1.0,
    bias_mapping: str = "linear",
    length_comp: float = 0.0,
    ref_tokens: int = 0,
) -> list[list[Any]]:
    """Prepend MOSS-TARD engram tokens to ComfyUI MOSS-Image conditioning without mutating inputs."""
    if not resolved or strength <= 0.0:
        return conditioning

    out: list[list[Any]] = []
    for entry in conditioning:
        cond_tensor = entry[0]
        cond_dict = entry[1].copy()
        if cond_tensor.ndim != 3:
            raise ValueError(f"Expected [B, L, D] conditioning tensor, got {tuple(cond_tensor.shape)}")

        batch, seq_len, dim_in = cond_tensor.shape
        mask = cond_dict.get("attention_mask")
        valid_len = int(mask[0].bool().sum().item()) if (mask is not None and mask.ndim >= 2) else int(seq_len)
        len_bias = prompt_length_bias(valid_len, ref_tokens=ref_tokens, length_comp=length_comp)

        prefix_cpu, prefix_biases = build_engram_prefix(
            table,
            resolved,
            mode=mode,
            strength=strength,
            bias_mapping=bias_mapping,
            extra_bias=len_bias,
        )
        if prefix_cpu is None or prefix_cpu.shape[0] == 0:
            out.append([cond_tensor, cond_dict])
            continue
        if prefix_cpu.shape[-1] != dim_in:
            raise ValueError(f"Engram dim {prefix_cpu.shape[-1]} != conditioning dim {dim_in}")

        num_prefix = int(prefix_cpu.shape[0])
        prefix = prefix_cpu.to(device=cond_tensor.device, dtype=cond_tensor.dtype).unsqueeze(0).expand(batch, -1, -1)
        new_cond = torch.cat([prefix, cond_tensor], dim=1)

        if mask is not None:
            pref_mask = torch.ones((mask.shape[0], num_prefix), device=mask.device, dtype=mask.dtype)
            cond_dict["attention_mask"] = torch.cat([pref_mask, mask], dim=1)

        need_bias = any(abs(b) > 1e-6 for b in prefix_biases)
        old_bias = cond_dict.get("context_attention_bias")
        if old_bias is not None or need_bias:
            pref_b = torch.tensor(prefix_biases, device=cond_tensor.device, dtype=torch.float32).unsqueeze(0).expand(batch, -1)
            if old_bias is not None:
                old_b = old_bias.to(device=cond_tensor.device, dtype=torch.float32)
                if old_b.shape[0] == 1 and batch > 1:
                    old_b = old_b.expand(batch, -1)
                cond_dict["context_attention_bias"] = torch.cat([pref_b, old_b], dim=1)
            else:
                tail_b = torch.zeros((batch, seq_len), device=cond_tensor.device, dtype=torch.float32)
                cond_dict["context_attention_bias"] = torch.cat([pref_b, tail_b], dim=1)

        out.append([new_cond, cond_dict])
    return out
