"""Loads Refrain in ComfyUI for SwarmUI's workflow, on top of the author's nodes (https://github.com/ArcAnima/Refrain).

The author's nodes hold the model's code and must be installed: nothing of theirs is copied here. Their loader wants the
file in models/refrain under a fixed name, loads its own text encoder and VAE, and keeps every weight on the GPU in bf16.
This one takes any file ComfyUI lists, leaves the text encoder and VAE to the workflow, and adds:

  * on a GPU without bf16 (RTX 20 and older), projections and attention in fp16. The residual stays bf16, as it was;
  * on a GPU with less than 12 GB, the weights in RAM: as many blocks as fit stay on the GPU while sampling, the rest are
    copied when they run. The pictures' keys and values wait in RAM too (the author's own "Minimum VRAM"), and everything
    leaves the GPU after sampling, so the VAE has the room;
  * LoRAs for Anima, through ComfyUI's patches.

Its RefrainImages and RefrainPlacement nodes then work on the model as on their own.
License: GPL-3.0.
"""

import importlib
import logging
import sys
import threading

import torch
import torch.nn.functional as functional

import comfy.model_management as mm
import comfy.sd
import comfy.utils
import folder_paths
from comfy.patcher_extension import WrappersMP

LOG = logging.getLogger("refrain")
STREAM_BELOW = 12 * 1024**3
ROOM_KEY = "refrain.swarm"
_reading = threading.Lock()


def author():
    """The author's modules, wherever ComfyUI loaded them from."""
    import nodes

    studio = nodes.NODE_CLASS_MAPPINGS.get("RefrainStudio")
    if studio is None:
        raise RuntimeError("Refrain's own ComfyUI nodes aren't installed. Copy custom_nodes/Refrain from https://github.com/ArcAnima/Refrain into ComfyUI's custom_nodes folder and restart it.")
    package = sys.modules[studio.__module__].__package__
    try:
        return {name: importlib.import_module("." + name, package) for name in ("codec", "core", "engine", "memory", "native", "placement", "schedule", "student", "studio")}
    except ImportError as e:
        raise RuntimeError(f"This version of Refrain's ComfyUI nodes is laid out differently from the one supported here: {e}") from e


def precision_of(path):
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as f:
        schema = ((f.metadata() or {}).get("schema") or "").split("-")
    if schema[-3:-1] != ["refrain", "v1"] or schema[-1] not in ("bf16", "fp8"):
        raise ValueError(f"{path} isn't a Refrain checkpoint.")
    return schema[-1].upper()


class _File:
    """While open, the author's reader takes the chosen file rather than models/refrain/Refrain-*.safetensors."""

    def __init__(self, codec, path):
        self.codec, self.path = codec, path

    def __enter__(self):
        _reading.acquire()
        self.before = self.codec.checkpoint_file
        self.codec.checkpoint_file = lambda precision: self.path

    def __exit__(self, *_):
        self.codec.checkpoint_file = self.before
        _reading.release()


class _HalfFunctional:
    """torch.nn.functional for a GPU that only emulates bf16: matrix products and attention run in fp16, attention through
    the one ComfyUI was told to use. Their inputs are normalized, so they stay in fp16's range. The rest is unchanged."""

    def __getattr__(self, name):
        return getattr(functional, name)

    @staticmethod
    def linear(x, weight, bias=None):
        if x.dtype != torch.bfloat16:
            return functional.linear(x, weight, bias)
        return functional.linear(x.half(), weight.half(), None if bias is None else bias.half()).to(torch.bfloat16)

    @staticmethod
    def scaled_dot_product_attention(q, k, v, attn_mask=None):
        from comfy.ldm.modules import attention

        mask = None if attn_mask is None else attn_mask.half()
        out = attention.optimized_attention(q.half(), k.half(), v.half(), q.shape[1], mask=mask, skip_reshape=True, skip_output_reshape=True)
        return out.to(q.dtype)


def patched(module, name, weight, device, dtype):
    """The weight with ComfyUI's LoRA patches, where ComfyUI left them to be applied when the layer runs."""
    patches = [p for p in (getattr(module, name + "_lowvram_function", None), *(getattr(module, name + "_function", None) or ())) if p is not None]
    if not patches:
        return weight.to(dtype)
    weight = weight.to(device, torch.float32)
    for p in patches:
        weight = p(weight)
    return weight.to(dtype)


class Blocks:
    """The blocks' weights by index, as the author's code reads them: kept on the GPU, or copied there when asked for."""

    def __init__(self, blocks, key, device, dtype):
        self.device, self.resident, self.fixed, self.host, self.layout = device, {}, {}, {}, {}
        self.locked = []
        size = sum(p.numel() for p in blocks.parameters()) * dtype.itemsize
        pin = mm.get_free_memory(torch.device("cpu")) > size + 4 * 1024**3
        for i, block in enumerate(blocks):
            found = [(key(f"{path}.{name}" if path else name), module, name, p.detach()) for path, module in block.named_modules() for name, p in module.named_parameters(recurse=False)]
            large = [p for *_, p in found if p.numel() > 65536]
            if all(p.device == device for p in large):
                # ComfyUI has put this block on the GPU itself, patches included
                self.fixed[i] = {k: patched(m, n, p, device, p.dtype).to(device) for k, m, n, p in found}
                continue
            flat = torch.empty(sum(p.numel() for *_, p in found), dtype=dtype)
            at, self.layout[i] = 0, []
            for k, m, n, p in found:
                flat[at : at + p.numel()].copy_(patched(m, n, p, device, dtype).flatten())
                self.layout[i].append((k, at, p.numel(), p.shape))
                at += p.numel()
            # not pin_memory=True: PyTorch rounds those buffers up to a power of two, 7 GB for these 4
            if pin and mm.pin_memory(flat):
                self.locked.append(flat)
            self.host[i] = flat
        self.block_bytes = max((f.nbytes for f in self.host.values()), default=0)

    def upload(self, i):
        flat = self.host[i].to(self.device, non_blocking=True)
        return {k: flat[at : at + n].view(shape) for k, at, n, shape in self.layout[i]}

    def keep(self, room):
        """Puts as many blocks as fit in `room` bytes on the GPU, spread out so that copies don't bunch up."""
        waiting = list(self.host)
        count = max(0, min(len(waiting), int(room // self.block_bytes))) if waiting else 0
        # the last block copied stays alive until the next one is there, so leave room for two unless all of them fit
        if count < len(waiting):
            count = max(0, count - 2)
        for j in range(count):
            i = waiting[j * len(waiting) // count]
            self.resident[i] = self.upload(i)
        return count, len(waiting)

    def release(self):
        self.resident.clear()

    def close(self):
        """Lets go of the RAM. Page-locked memory must be unlocked before it is freed."""
        self.release()
        if self.locked:
            torch.cuda.synchronize(self.device)
        while self.locked:
            mm.unpin_memory(self.locked.pop())
        self.host.clear()

    def __del__(self):
        self.close()

    def __getitem__(self, i):
        found = self.fixed.get(i) or self.resident.get(i)
        return found if found is not None else self.upload(i)


class _NoBlock:
    def named_parameters(self):
        return ()


class _Outside:
    """The backbone without its blocks' weights, for the author's Student to take the rest from."""

    def __init__(self, dm):
        self.dm, self.blocks = dm, [_NoBlock() for _ in dm.blocks]

    def __getattr__(self, name):
        return getattr(self.dm, name)


def streaming_package(a, base, precision, loops, read, dtype):
    """The author's Package, with its weights in RAM between runs and as much of them on the GPU as fits during one."""

    class Streaming(a["engine"].Package):
        room = 0
        blocks = None  # both routes run the same ones

        def path(self, dm, mode, device):
            ident = (id(dm), device, str(getattr(self.base.model, "current_weight_patches_uuid", None)))
            if ident != self.identity:
                self.discard(paths=True)
                if self.blocks is not None:
                    self.blocks.close()
                self.blocks = None
                self.identity = ident
            key = "duo" if mode == "duo" else "main"
            core = self.paths.get(key)
            if core is None:
                self.paths.clear()
                if self.blocks is None:
                    self.blocks = Blocks(dm.blocks, a["core"]._key, device, dtype)
                self.blocks.release()
                core = a["student"].Student(_Outside(dm), self.load(key), key, self.depth, device, compact=True)
                core.blocks, core.parked = self.blocks, None
                self.paths[key] = core
            self.wake(core, device)
            return core

        def groups(self, core):
            return [d for d in (core.shared, core.adapter, core.repeat, core.base_lora)]

        def wake(self, core, device):
            if core.parked is not None:
                for group, host in zip(self.groups(core), core.parked):
                    group.update({k: t.to(device, non_blocking=True) for k, t in host.items()})
            if core.blocks.resident:
                return
            mm.soft_empty_cache()
            kept, total = core.blocks.keep(mm.get_free_memory(device) - self.room)
            if kept < total:
                LOG.info("Refrain: %d of %d blocks stay on the GPU, the others are copied from RAM as they run", kept, total)

        def sleep(self):
            for core in self.paths.values():
                core.blocks.release()
                if core.parked is None:
                    core.parked = [{k: t.to("cpu") for k, t in group.items() if t.is_cuda} for group in self.groups(core)]
                for group, host in zip(self.groups(core), core.parked):
                    group.update(host)
                core.rotations.clear()
            self.plans.clear()
            torch.cuda.empty_cache()

    package = Streaming(precision, loops, "Eager", read)
    package.base, package.policy = base, a["memory"].MINIMUM
    return package


def with_room(model, package):
    """Clears the GPU before sampling, and leaves it clear for the VAE afterwards."""

    def sample(executor, noise, *args, **kwargs):
        device = model.load_device
        mm.free_memory(1e30, device)
        tokens = noise.shape[0] * noise.shape[-1] * noise.shape[-2] // 4
        # two CFG rows of 1 megapixel are 8192 tokens
        package.room = int(0.75 * 1024**3 + 2 * tokens * 90 * 1024)
        try:
            return executor(noise, *args, **kwargs)
        finally:
            package.sleep()

    model.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, ROOM_KEY, sample)
    return model


class RefrainSwarmLoader:
    CATEGORY = "Refrain"
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load"
    DESCRIPTION = "Loads a Refrain checkpoint from the usual model folders, for the author's Refrain nodes, and streams it from RAM on a small GPU."

    FOLDERS = ("checkpoints", "diffusion_models")

    @classmethod
    def INPUT_TYPES(cls):
        names = sorted({n for folder in cls.FOLDERS for n in folder_paths.get_filename_list(folder)})
        return {"required": {
            "ckpt_name": (names,),
            "passes": ("INT", {"default": 2, "min": 1, "max": 3, "tooltip": "1, 2 or 3 passes are 28, 40 or 52 block runs per step."}),
        }}

    def load(self, ckpt_name, passes):
        path = next((p for p in (folder_paths.get_full_path(folder, ckpt_name) for folder in self.FOLDERS) if p), None)
        if path is None:
            raise FileNotFoundError(f"Model {ckpt_name} not found.")
        a, precision, device = author(), precision_of(path), mm.get_torch_device()
        cuda = device.type == "cuda"
        half = cuda and not torch.cuda.is_bf16_supported(including_emulation=False)
        if half:
            a["student"].F = a["placement"].F = _HalfFunctional()

        def read(part, **kw):
            with _File(a["codec"], path):
                return a["codec"].read(precision, part, **kw)

        if cuda and mm.get_total_memory(device) < STREAM_BELOW:
            package = streaming_package(a, self.backbone(a, read), precision, passes, read, torch.float16 if half else torch.bfloat16)
            return (with_room(a["engine"].attach(package.base, package), package),)
        native = a["native"]
        engine = native.resolve(precision, "Auto", device)
        with _File(a["codec"], path):
            base = a["studio"].backbone(precision, device if engine in (native.NATIVE, native.TURBO) else None)
        package = a["engine"].Package(precision, passes, engine, read)
        package.base = base
        return (a["engine"].attach(base, package),)

    @staticmethod
    def backbone(a, read):
        """The 28 blocks as ComfyUI's Anima, left to its memory management. The file numbers them as Anima-2.9B's 40."""
        kept, state = a["schedule"].KEPT, {}
        for key, value in read("shared").items():
            key = key.removeprefix("net.")
            if key.startswith("blocks."):
                _, i, rest = key.split(".", 2)
                key = f"blocks.{kept.index(int(i))}.{rest}"
            state[key] = value
        model = comfy.sd.load_diffusion_model_state_dict(state)
        if model is None or len(model.get_model_object("diffusion_model").blocks) != 28:
            raise RuntimeError("This ComfyUI doesn't recognise Refrain's backbone. Update ComfyUI.")
        return model


NODE_CLASS_MAPPINGS = {"RefrainSwarmLoader": RefrainSwarmLoader}
NODE_DISPLAY_NAME_MAPPINGS = {"RefrainSwarmLoader": "Refrain · Load for SwarmUI"}
