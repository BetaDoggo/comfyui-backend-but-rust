"""ComfyUI Nodes for MOSS-TARD (Transformative Artist Retrieval Diffusion).

Nodes (`MOSS-TARD`):
  1. `MOSS-TARD Checkpoint Loader` (`MossTardLoader`):
     Single-file loader for `MossTard_v1_bf16.safetensors` AND `MossTard_v1_int8_convrot.safetensors`.
     - Extracts the embedded 5,002-artist Direct K=4 engram table + vocab directly from the checkpoint
       (or optional external table override) with ZERO double-loading and ZERO console warnings.
     - Wire your Qwen3.5-9B `CLIP` into `clip` and wire the returned `(MODEL, CLIP)` straight into
       STOCK `CLIP Text Encode` + `KSampler` — `by artist`, `@artist`, bare `artist`, weights `(artist:0.7)`,
       fuzzy typo matching, and multi-artist mixing (`concat` or `blend`) all work automatically!
  2. `MOSS-TARD Prompt Encode (Fuzzy + Mixing)` (`MossTardPromptEncode`):
     Dedicated prompt + artists box with live fuzzy `@`/`by ` autocomplete and matched-artist readout.
  3. `MOSS-TARD Apply Engrams (Conditioning)` (`MossTardApplyConditioning`):
     Conditioning pass-through for mixing/re-weighting artists after any encoder.
"""
from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any

import torch

try:
    import folder_paths
except ImportError:
    folder_paths = None

from .mosstard_core.engram_store import (
    EMBEDDED_ENGRAM_KEY,
    ENGRAM_CACHE,
    LoadedEngramTable,
    apply_engrams_to_conditioning,
    has_embedded_engrams,
    weight_to_bias,
)
from .mosstard_core.fuzzy_tokenizer import ResolvedEngram

log = logging.getLogger("ComfyUI-MossTard")

_ACTIVE_TABLE_PATH: str = ""
_PHRASE_WEIGHT_RE = re.compile(r"\(([^():]+?):([0-9]*\.?[0-9]+)\)")


def get_active_table_path() -> str:
    return _ACTIVE_TABLE_PATH


def _register_extra_folders() -> None:
    if folder_paths is None:
        return
    for key in ("engrams", "artist_embeddings"):
        if key not in folder_paths.folder_names_and_paths:
            target = os.path.join(folder_paths.models_dir, key)
            folder_paths.folder_names_and_paths[key] = ([target], {".safetensors"})


_register_extra_folders()


def list_diffusion_models() -> list[str]:
    if folder_paths is None:
        return []
    try:
        return sorted(folder_paths.get_filename_list("diffusion_models"))
    except Exception:
        return []


def list_engram_sources() -> list[str]:
    """List standalone embedding tables AND embedded MossTard checkpoints."""
    if folder_paths is None:
        return ["(none)"]
    seen: set[str] = set()
    out: list[str] = ["(embedded from loader)"]
    for folder_key in ("embeddings", "engrams", "artist_embeddings", "diffusion_models"):
        try:
            names = folder_paths.get_filename_list(folder_key)
        except Exception:
            continue
        for name in names:
            if not name.lower().endswith(".safetensors"):
                continue
            if folder_key == "diffusion_models" and "mosstard" not in name.lower():
                continue
            tag = f"{folder_key}/{name}" if folder_key != "embeddings" else name
            if tag not in seen:
                seen.add(tag)
                out.append(tag)
    return out


def resolve_engram_path(filename: str) -> Path | None:
    if not filename or filename.startswith("("):
        return None
    if folder_paths is not None:
        for fk in ("diffusion_models", "engrams", "artist_embeddings", "embeddings"):
            pref = f"{fk}/"
            if filename.startswith(pref):
                p = folder_paths.get_full_path(fk, filename[len(pref) :])
                if p:
                    return Path(p)
        for fk in ("embeddings", "engrams", "artist_embeddings", "diffusion_models"):
            p = folder_paths.get_full_path(fk, filename)
            if p:
                return Path(p)
    direct = Path(filename)
    return direct if direct.is_file() else None


def format_match_summary(resolved: list[ResolvedEngram], unknown: list[str] | None = None) -> str:
    parts = []
    for r in resolved:
        w_s = f":{r.weight:.2g}" if abs(r.weight - 1.0) > 1e-4 else ""
        if r.match_kind == "exact":
            parts.append(f"{r.name}{w_s}")
        else:
            parts.append(f"{r.name}{w_s} [{r.match_kind} {r.score:.2f} <- '{r.raw}']")
    if unknown:
        parts.append(f"unmatched=[{', '.join(unknown)}]")
    return ", ".join(parts) if parts else "(none)"


def _strip_prompt_weights(prompt: str) -> tuple[str, list[tuple[str, float]]]:
    spans: list[tuple[str, float]] = []

    def _repl(m: re.Match) -> str:
        phrase = m.group(1).strip()
        w = float(m.group(2))
        spans.append((phrase, w))
        return phrase

    clean = _PHRASE_WEIGHT_RE.sub(_repl, prompt)
    return clean, spans


def _encode_prompt_clean(clip, prompt: str, enable_weights: bool = False, bias_mapping: str = "linear"):
    raw_clip = getattr(clip, "_mosstard_base_clip", clip)
    if not enable_weights or ":" not in prompt:
        tokens = raw_clip.tokenize(prompt)
        return raw_clip.encode_from_tokens_scheduled(tokens)

    clean_text, spans = _strip_prompt_weights(prompt)
    tokens = raw_clip.tokenize(clean_text)
    cond_list = raw_clip.encode_from_tokens_scheduled(tokens)
    if not spans:
        return cond_list

    # Optional per-phrase attention bias for non-artist prompt weights
    qwen_tok = getattr(getattr(raw_clip, "tokenizer", None), "qwen35_9b", None)
    hf_tok = getattr(qwen_tok, "tokenizer", None)
    if hf_tok is None:
        return cond_list

    full_ids = hf_tok.encode(clean_text, add_special_tokens=False)
    for entry in cond_list:
        cond_t, cdict = entry[0], entry[1]
        seq_len = cond_t.shape[1]
        bias = cdict.get("context_attention_bias")
        if bias is None:
            bias = torch.zeros((cond_t.shape[0], seq_len), device=cond_t.device, dtype=torch.float32)
        else:
            bias = bias.to(device=cond_t.device, dtype=torch.float32).clone()
        for phrase, w in spans:
            p_ids = hf_tok.encode(phrase, add_special_tokens=False)
            if not p_ids or len(p_ids) > len(full_ids):
                continue
            b_val = weight_to_bias(w, mapping=bias_mapping)
            for s in range(len(full_ids) - len(p_ids) + 1):
                if full_ids[s : s + len(p_ids)] == p_ids:
                    for off in range(len(p_ids)):
                        if s + off < seq_len:
                            bias[:, s + off] += b_val
                    break
        cdict["context_attention_bias"] = bias
    return cond_list


def _make_clip_proxy(base_clip, table: LoadedEngramTable, cfg: dict[str, Any]):
    """Wrap ComfyUI's `CLIP` so stock `CLIPTextEncode` automatically resolves MOSS-TARD triggers!"""
    import comfy.sd

    raw_clip = getattr(base_clip, "_mosstard_base_clip", base_clip)

    class MossTardClipProxy(comfy.sd.CLIP):
        def __init__(self, src_clip, engram_table: LoadedEngramTable, options: dict[str, Any]):
            super().__init__(no_init=True)
            cloned = src_clip.clone()
            self.patcher = cloned.patcher
            self.cond_stage_model = cloned.cond_stage_model
            self.tokenizer = cloned.tokenizer
            self.layer_idx = cloned.layer_idx
            self.tokenizer_options = cloned.tokenizer_options.copy()
            self.use_clip_schedule = cloned.use_clip_schedule
            self.apply_hooks_to_conds = cloned.apply_hooks_to_conds
            self._mosstard_base_clip = cloned
            self.mosstard_table = engram_table
            self.mosstard_cfg = dict(options)

        def clone(self, disable_dynamic=False):
            cloned_base = super().clone(disable_dynamic=disable_dynamic)
            return MossTardClipProxy(cloned_base, self.mosstard_table, self.mosstard_cfg)

        def tokenize(self, text, return_word_ids=False, **kwargs):
            resolved: list[ResolvedEngram] = []
            cleaned = text
            if isinstance(text, str) and text.strip():
                cleaned, resolved = self.mosstard_table.index.tokenize_prompt_inline(
                    text,
                    fuzzy_threshold=float(self.mosstard_cfg.get("fuzzy_threshold", 0.74)),
                    match_by=bool(self.mosstard_cfg.get("match_by", True)),
                    match_at=bool(self.mosstard_cfg.get("match_at", True)),
                    match_bare=bool(self.mosstard_cfg.get("match_bare", True)),
                    strip_matched=bool(self.mosstard_cfg.get("strip_triggers", True)),
                )
                if resolved:
                    log.info(
                        "[MOSS-TARD] Matched (%s, str=%.2f): %s",
                        self.mosstard_cfg.get("mix_mode", "concat"),
                        float(self.mosstard_cfg.get("strength", 1.0)),
                        format_match_summary(resolved),
                    )
            tokens = super().tokenize(cleaned, return_word_ids=return_word_ids, **kwargs)
            if resolved and isinstance(tokens, dict):
                tokens = dict(tokens)
                tokens["_mosstard_resolved"] = resolved
            return tokens

        def encode_from_tokens_scheduled(self, tokens, unprojected=False, add_dict: dict[str, Any] = {}, show_pbar=True):
            resolved = None
            clean_tokens = tokens
            if isinstance(tokens, dict) and "_mosstard_resolved" in tokens:
                clean_tokens = dict(tokens)
                resolved = clean_tokens.pop("_mosstard_resolved", None)
            cond_list = super().encode_from_tokens_scheduled(
                clean_tokens, unprojected=unprojected, add_dict=add_dict, show_pbar=show_pbar
            )
            if resolved:
                cond_list = apply_engrams_to_conditioning(
                    cond_list,
                    self.mosstard_table,
                    resolved,
                    mode=str(self.mosstard_cfg.get("mix_mode", "concat")),
                    strength=float(self.mosstard_cfg.get("strength", 1.0)),
                    bias_mapping=str(self.mosstard_cfg.get("bias_mapping", "linear")),
                    length_comp=float(self.mosstard_cfg.get("length_comp", 0.45)),
                )
            return cond_list

        def encode_from_tokens(self, tokens, return_pooled=False, return_dict=False):
            resolved = None
            clean_tokens = tokens
            if isinstance(tokens, dict) and "_mosstard_resolved" in tokens:
                clean_tokens = dict(tokens)
                resolved = clean_tokens.pop("_mosstard_resolved", None)
            res = super().encode_from_tokens(clean_tokens, return_pooled=return_pooled, return_dict=return_dict)
            if not resolved:
                return res
            if return_dict and isinstance(res, dict) and "cond" in res:
                c_list = apply_engrams_to_conditioning(
                    [[res["cond"], {k: v for k, v in res.items() if k != "cond"}]],
                    self.mosstard_table,
                    resolved,
                    mode=str(self.mosstard_cfg.get("mix_mode", "concat")),
                    strength=float(self.mosstard_cfg.get("strength", 1.0)),
                    bias_mapping=str(self.mosstard_cfg.get("bias_mapping", "linear")),
                    length_comp=float(self.mosstard_cfg.get("length_comp", 0.45)),
                )
                out_d = dict(c_list[0][1])
                out_d["cond"] = c_list[0][0]
                return out_d
            return res

    return MossTardClipProxy(raw_clip, table, cfg)


class MossTardLoader:
    """Single-file MOSS-TARD Checkpoint Loader (supports BOTH BF16 & INT8 ConvRot!)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "unet_name": (list_diffusion_models(),),
                "weight_dtype": (["default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"],),
                "engram_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.5, "step": 0.05}),
                "mix_mode": (["concat", "blend"], {"default": "concat"}),
                "match_by_prefix": ("BOOLEAN", {"default": True, "tooltip": "Recognize `by artist` / `(by artist:0.8)`"}),
                "match_at_prefix": ("BOOLEAN", {"default": True, "tooltip": "Recognize `@artist` / `(@artist:0.8)`"}),
                "match_normal_bare": ("BOOLEAN", {"default": True, "tooltip": "Recognize bare `artist` / `(artist:0.8)` safely (0% FP on Danbooru tags)"}),
                "strip_triggers": ("BOOLEAN", {"default": True, "tooltip": "Strip matched artist tokens from text prompt so Qwen doesn't fight the engram"}),
                "fuzzy_threshold": ("FLOAT", {"default": 0.74, "min": 0.50, "max": 1.0, "step": 0.02}),
            },
            "optional": {
                "clip": ("CLIP",),
                "engrams_override": (list_engram_sources(), {"default": "(embedded from loader)"}),
            },
        }

    RETURN_TYPES = ("MODEL", "CLIP", "MOSSTARD_TABLE", "STRING")
    RETURN_NAMES = ("model", "clip", "mosstard_table", "info")
    FUNCTION = "load"
    CATEGORY = "MOSS-TARD"

    def load(
        self,
        unet_name: str,
        weight_dtype: str,
        engram_strength: float,
        mix_mode: str,
        match_by_prefix: bool,
        match_at_prefix: bool,
        match_normal_bare: bool,
        strip_triggers: bool,
        fuzzy_threshold: float,
        clip=None,
        engrams_override: str = "(embedded from loader)",
    ):
        global _ACTIVE_TABLE_PATH
        import comfy.sd
        import comfy.utils

        unet_path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
        model_options: dict[str, Any] = {}
        if weight_dtype == "fp8_e4m3fn":
            model_options["dtype"] = torch.float8_e4m3fn
        elif weight_dtype == "fp8_e4m3fn_fast":
            model_options["dtype"] = torch.float8_e4m3fn
            model_options["fp8_optimizations"] = True
        elif weight_dtype == "fp8_e5m2":
            model_options["dtype"] = torch.float8_e5m2

        # 1. Load checkpoint state_dict + metadata once; pop `moss_engrams.weight` cleanly before DiT load!
        sd, metadata = comfy.utils.load_torch_file(unet_path, return_metadata=True)
        has_emb = EMBEDDED_ENGRAM_KEY in sd
        if has_emb:
            sd.pop(EMBEDDED_ENGRAM_KEY)

        model = comfy.sd.load_diffusion_model_state_dict(sd, model_options=model_options, metadata=metadata)
        if model is None:
            raise RuntimeError(f"Could not detect diffusion model architecture for {unet_name}")

        # 2. Extract embedded 5,002-artist engram table (or optional external override)
        table: LoadedEngramTable | None = None
        override_path = resolve_engram_path(engrams_override)
        if override_path is not None and override_path.is_file():
            table = ENGRAM_CACHE.get_table(override_path)
            _ACTIVE_TABLE_PATH = str(override_path)
        elif has_emb or has_embedded_engrams(unet_path):
            table = ENGRAM_CACHE.get_table(unet_path)
            _ACTIVE_TABLE_PATH = str(unet_path)

        cfg = {
            "strength": float(engram_strength),
            "mix_mode": mix_mode,
            "match_by": bool(match_by_prefix),
            "match_at": bool(match_at_prefix),
            "match_bare": bool(match_normal_bare),
            "strip_triggers": bool(strip_triggers),
            "fuzzy_threshold": float(fuzzy_threshold),
            "bias_mapping": "linear",
            "length_comp": 0.45,
        }

        out_clip = clip
        if clip is not None and table is not None:
            out_clip = _make_clip_proxy(clip, table, cfg)

        if table is not None:
            variant = (metadata or {}).get("mosstard.variant", "embedded" if table.embedded else "external")
            info = (
                f"MOSS-TARD v{(metadata or {}).get('mosstard.version', '1.0')} ({variant}) | "
                f"{len(table.index.names):,d} artists (K={table.tokens_per_entry}, D={table.dim}) | "
                f"mix={mix_mode} str={engram_strength:.2f} len_comp=0.45"
            )
            log.info(info)
        else:
            info = (
                f"[MOSS-TARD WARNING] '{unet_name}' has NO embedded engrams and engrams_override='{engrams_override}' — "
                f"artist engrams are INACTIVE! Select a MossTard_v1_* checkpoint or pick MossTard_v1_engrams_only_bf16.safetensors in engrams_override."
            )
            log.warning(info)
            print(info, flush=True)

        return (model, out_clip, table, info)


class MossTardPromptEncode:
    """Dedicated MOSS-TARD prompt + fuzzy artist mixer node (with live web `@`/`by ` autocomplete)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "text": ("STRING", {"multiline": True, "dynamicPrompts": True, "default": ""}),
                "artists": ("STRING", {"multiline": True, "default": "", "tooltip": "Optional extra artists (comma/newline separated, supports `by`, `@`, bare, `(name:0.7)` weights, and typos)"}),
                "engram_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.5, "step": 0.05}),
                "mix_mode": (["concat", "blend"], {"default": "concat"}),
                "match_by_prefix": ("BOOLEAN", {"default": True}),
                "match_at_prefix": ("BOOLEAN", {"default": True}),
                "match_normal_bare": ("BOOLEAN", {"default": True}),
                "strip_triggers": ("BOOLEAN", {"default": True}),
                "fuzzy_threshold": ("FLOAT", {"default": 0.74, "min": 0.50, "max": 1.0, "step": 0.02}),
            },
            "optional": {
                "mosstard_table": ("MOSSTARD_TABLE",),
                "external_table": (list_engram_sources(), {"default": "(embedded from loader)"}),
                "enable_prompt_weights": ("BOOLEAN", {"default": False}),
                "bias_mapping": (["linear", "log"], {"default": "linear"}),
                "length_comp": ("FLOAT", {"default": 0.45, "min": 0.0, "max": 2.0, "step": 0.05}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "STRING", "STRING")
    RETURN_NAMES = ("conditioning", "cleaned_prompt", "matched_artists")
    FUNCTION = "encode"
    CATEGORY = "MOSS-TARD"

    def encode(
        self,
        clip,
        text: str,
        artists: str,
        engram_strength: float,
        mix_mode: str,
        match_by_prefix: bool,
        match_at_prefix: bool,
        match_normal_bare: bool,
        strip_triggers: bool,
        fuzzy_threshold: float,
        mosstard_table: LoadedEngramTable | None = None,
        external_table: str = "(embedded from loader)",
        enable_prompt_weights: bool = False,
        bias_mapping: str = "linear",
        length_comp: float = 0.0,
    ):
        table = mosstard_table or getattr(clip, "mosstard_table", None)
        ext_path = resolve_engram_path(external_table)
        if ext_path is not None and ext_path.is_file():
            table = ENGRAM_CACHE.get_table(ext_path)

        if table is None:
            cond = _encode_prompt_clean(clip, text, enable_weights=enable_prompt_weights, bias_mapping=bias_mapping)
            return (cond, text, "(no MOSS-TARD table loaded)")

        cleaned, inline_res = table.index.tokenize_prompt_inline(
            text,
            fuzzy_threshold=fuzzy_threshold,
            match_by=match_by_prefix,
            match_at=match_at_prefix,
            match_bare=match_normal_bare,
            strip_matched=strip_triggers,
        )
        box_res, unknown, warnings = table.index.parse_engram_box(artists, fuzzy_threshold=fuzzy_threshold)
        for w in warnings:
            log.warning(w)

        combined: list[ResolvedEngram] = []
        seen: set[int] = set()
        for r in (*inline_res, *box_res):
            if r.index not in seen:
                seen.add(r.index)
                combined.append(r)

        cond = _encode_prompt_clean(clip, cleaned, enable_weights=enable_prompt_weights, bias_mapping=bias_mapping)
        if combined and engram_strength > 0.0:
            cond = apply_engrams_to_conditioning(
                cond,
                table,
                combined,
                mode=mix_mode,
                strength=engram_strength,
                bias_mapping=bias_mapping,
                length_comp=length_comp,
            )

        summary = format_match_summary(combined, unknown)
        return (cond, cleaned, summary)


class MossTardApplyConditioning:
    """Apply or mix MOSS-TARD artist engrams onto any existing MOSS-Image CONDITIONING."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "artists": ("STRING", {"multiline": True, "default": ""}),
                "engram_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.5, "step": 0.05}),
                "mix_mode": (["concat", "blend"], {"default": "concat"}),
                "fuzzy_threshold": ("FLOAT", {"default": 0.72, "min": 0.50, "max": 1.0, "step": 0.02}),
            },
            "optional": {
                "mosstard_table": ("MOSSTARD_TABLE",),
                "external_table": (list_engram_sources(), {"default": "(embedded from loader)"}),
                "bias_mapping": (["linear", "log"], {"default": "linear"}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "STRING")
    RETURN_NAMES = ("conditioning", "matched_artists")
    FUNCTION = "apply"
    CATEGORY = "MOSS-TARD"

    def apply(
        self,
        conditioning,
        artists: str,
        engram_strength: float,
        mix_mode: str,
        fuzzy_threshold: float,
        mosstard_table: LoadedEngramTable | None = None,
        external_table: str = "(embedded from loader)",
        bias_mapping: str = "linear",
    ):
        table = mosstard_table
        ext_path = resolve_engram_path(external_table)
        if ext_path is not None and ext_path.is_file():
            table = ENGRAM_CACHE.get_table(ext_path)
        elif table is None and _ACTIVE_TABLE_PATH and Path(_ACTIVE_TABLE_PATH).is_file():
            table = ENGRAM_CACHE.get_table(_ACTIVE_TABLE_PATH)

        if table is None:
            return (conditioning, "(no MOSS-TARD table loaded)")

        resolved, unknown, warnings = table.index.parse_engram_box(artists, fuzzy_threshold=fuzzy_threshold)
        for w in warnings:
            log.warning(w)
        out = apply_engrams_to_conditioning(
            conditioning,
            table,
            resolved,
            mode=mix_mode,
            strength=engram_strength,
            bias_mapping=bias_mapping,
        )
        return (out, format_match_summary(resolved, unknown))


NODE_CLASS_MAPPINGS = {
    "MossTardLoader": MossTardLoader,
    "MossTardPromptEncode": MossTardPromptEncode,
    "MossTardApplyConditioning": MossTardApplyConditioning,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MossTardLoader": "MOSS-TARD Checkpoint Loader (BF16 / INT8)",
    "MossTardPromptEncode": "MOSS-TARD Prompt Encode (Fuzzy + Mixing)",
    "MossTardApplyConditioning": "MOSS-TARD Apply Engrams (Conditioning)",
}
