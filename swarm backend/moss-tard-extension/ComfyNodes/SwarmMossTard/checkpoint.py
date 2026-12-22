# SPDX-License-Identifier: GPL-3.0-only
"""Use the upstream MOSS-TARD CLIP wrapper with models in ComfyUI's checkpoints folder."""

import comfy.sd
import comfy.utils
import folder_paths
import torch

from . import nodes as upstream


class SwarmMossTardCheckpointLoader:
    @classmethod
    def INPUT_TYPES(cls):
        settings = upstream.MossTardLoader.INPUT_TYPES()
        inputs = dict(settings["required"])
        inputs.pop("unet_name", None)
        inputs["ckpt_name"] = (folder_paths.get_filename_list("checkpoints"),)
        inputs["clip"] = ("CLIP",)
        return {
            "required": inputs,
            "optional": {key: spec for key, spec in settings["optional"].items() if key != "clip"},
        }

    RETURN_TYPES = ("MODEL", "CLIP")
    RETURN_NAMES = ("model", "clip")
    FUNCTION = "load"
    CATEGORY = "MOSS-TARD"

    def load(self, ckpt_name, weight_dtype, engram_strength, mix_mode, match_by_prefix,
             match_at_prefix, match_normal_bare, strip_triggers, fuzzy_threshold, clip,
             engrams_override="(embedded from loader)"):
        path = folder_paths.get_full_path_or_raise("checkpoints", ckpt_name)

        opts = {}
        if weight_dtype != "default":
            opts["dtype"] = {
                "fp8_e4m3fn": torch.float8_e4m3fn,
                "fp8_e4m3fn_fast": torch.float8_e4m3fn,
                "fp8_e5m2": torch.float8_e5m2,
            }[weight_dtype]
            if weight_dtype == "fp8_e4m3fn_fast":
                opts["fp8_optimizations"] = True
        weights, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
        weights.pop(upstream.EMBEDDED_ENGRAM_KEY, None)
        model = comfy.sd.load_diffusion_model_state_dict(weights, model_options=opts, metadata=metadata)
        if model is None:
            raise RuntimeError(f"Could not load MOSS Image weights from {ckpt_name}")

        if engrams_override == "(embedded from loader)":
            table_path = path
        else:
            table_path = folder_paths.get_full_path_or_raise("embeddings", engrams_override)
        table = upstream.ENGRAM_CACHE.get_table(table_path)
        clip = upstream._make_clip_proxy(clip, table, {
            "strength": engram_strength,
            "mix_mode": mix_mode,
            "match_by": match_by_prefix,
            "match_at": match_at_prefix,
            "match_bare": match_normal_bare,
            "strip_triggers": strip_triggers,
            "fuzzy_threshold": fuzzy_threshold,
            "bias_mapping": "linear",
            "length_comp": 0.45,
        })
        return model, clip


NODE_CLASS_MAPPINGS = {"SwarmMossTardCheckpointLoader": SwarmMossTardCheckpointLoader}
NODE_DISPLAY_NAME_MAPPINGS = {"SwarmMossTardCheckpointLoader": "MOSS-TARD Loader (Checkpoints Folder)"}
