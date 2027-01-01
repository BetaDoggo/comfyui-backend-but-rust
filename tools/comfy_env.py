"""Where the reference scripts find ComfyUI, SwarmUI and the models, and the setup ComfyUI's dynamic memory path needs.
Every script in tools/ that runs ComfyUI starts with:

    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import comfy_env
    COMFY = comfy_env.use_comfy()        # SwarmUI's ComfyUI; use_comfy("ref") for ref/ComfyUI

The first line is needed because SwarmUI's python_embeded, and `python -I`, don't put the script's folder on sys.path.

Environment variables (docs/TESTING.md#environment-variables):
    SWARM_DIR    the SwarmUI folder, whose dlbackend/comfy/ComfyUI most scripts run
    COMFY_DIR    another ComfyUI checkout, in place of either; for a ComfyUI newer than SwarmUI's
    MODELS_ROOT  the models folder, in SwarmUI's layout
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _need(var, what):
    return os.environ.get(var) or sys.exit(f"set {var} to {what}")


def swarm_dir(given=None):
    """The SwarmUI folder: `given` (a script's own argument), else SWARM_DIR."""
    return given or _need("SWARM_DIR", "the SwarmUI folder")


def comfy_dir(which="swarm", swarm=None):
    """COMFY_DIR if set, else SwarmUI's ComfyUI (`which="swarm"`, in `swarm` or SWARM_DIR) or ref/ComfyUI (`"ref"`)."""
    if os.environ.get("COMFY_DIR"):
        return os.path.abspath(os.environ["COMFY_DIR"])
    if which == "ref":
        return os.path.join(REPO, "ref", "ComfyUI")
    return os.path.join(swarm_dir(swarm), "dlbackend", "comfy", "ComfyUI")


def use_comfy(which="swarm", swarm=None, chdir=False):
    """Put that ComfyUI first on sys.path, and with `chdir` make it the working folder. Returns its path."""
    path = comfy_dir(which, swarm)
    if not os.path.isdir(os.path.join(path, "comfy")):
        sys.exit(f"no ComfyUI at {path}")
    sys.path.insert(0, path)
    if chdir:
        os.chdir(path)
    return path


def swarm_nodes(*sub, swarm=None):
    """A folder of SwarmUI's own ComfyUI nodes, src/BuiltinExtensions/ComfyUIBackend/ExtraNodes[/sub...]."""
    return os.path.join(swarm_dir(swarm), "src", "BuiltinExtensions", "ComfyUIBackend", "ExtraNodes", *sub)


def models_root():
    return _need("MODELS_ROOT", "the models folder")


def model(*parts):
    """A file in the models folder, such as model("clip", "qwen3vl_4b.safetensors")."""
    return os.path.join(models_root(), *parts)


def aimdo_start():
    """Before torch is imported: start comfy_aimdo, which ComfyUI's dynamic model patcher needs. Without it and
    `aimdo_enable`, a headless script silently takes ComfyUI's legacy path, whose LoRA seed key differs."""
    import comfy_aimdo.control
    comfy_aimdo.control.init()


def aimdo_enable():
    """After comfy.cli_args, comfy.model_management and comfy.model_patcher are imported: register the devices and
    make ModelPatcherDynamic the patcher, as ComfyUI's own startup does."""
    import comfy_aimdo.control
    import comfy.cli_args
    import comfy.memory_management
    import comfy.model_management
    devices = comfy.model_management.get_all_torch_devices()
    headroom = int(comfy.cli_args.args.vram_headroom * 1024 ** 3)
    assert comfy_aimdo.control.init_devices((d.index, headroom) for d in devices)
    comfy.memory_management.aimdo_enabled = True
    # the flag is set before comfy.model_patcher is first imported, as in ComfyUI's startup
    import comfy.model_patcher
    comfy.model_patcher.CoreModelPatcher = comfy.model_patcher.ModelPatcherDynamic


def lora_options(ap):
    """Give a reference script's parser --lora, --capture and --clip-strength, for add_loras and capture_requantized."""
    ap.add_argument("--lora", action="append", default=[], help="a LoRA file, path or path:strength (repeatable)")
    ap.add_argument("--clip-strength", type=float, help="the LoRAs' strength on the text encoder, in place of their own")
    ap.add_argument("--capture", action="append", default=[], help="a module to save as ComfyUI requantizes it, for tools/lora_cmp.py (repeatable)")


def add_loras(model, clip, args):
    """The model and clip, either of them None, with --lora's files, as the LoraLoader node adds them."""
    import comfy.sd
    import comfy.utils
    for given in args.lora:
        path, colon, strength = given.rpartition(":")
        try:
            strength = float(strength)
        except ValueError:
            colon = ""
        if not colon:
            path, strength = given, 1.0
        on_clip = strength if args.clip_strength is None else args.clip_strength
        model, clip = comfy.sd.load_lora_for_models(model, clip, comfy.utils.load_torch_file(path, safe_load=True), strength, on_clip)
    for name, patcher in (("model", model), ("text encoder", clip and clip.patcher)):
        if args.lora and patcher is not None:
            print(f"{name}: {len(patcher.patches)} patched weights")
    return model, clip


def capture_requantized(modules, dump):
    """Put each of `modules` in `dump` as ComfyUI requantizes it with its patches: <module>.float, .q and .scale."""
    import comfy.quant_ops
    import comfy.utils
    seeds = {comfy.utils.string_to_seed(m): m for m in modules}
    requantize = comfy.quant_ops.QuantizedTensor.requantize_from_float

    def capture(self, tensor, **kw):
        y = requantize(self, tensor, **kw)
        m = seeds.get(kw.get("stochastic_rounding"))
        if m is not None and f"{m}.q" not in dump:
            dump[f"{m}.float"] = tensor.detach().cpu().float()
            dump[f"{m}.q"] = y._qdata.detach().cpu().clone()
            dump[f"{m}.scale"] = y._params.scale.detach().cpu().clone()
        return y

    if modules:
        comfy.quant_ops.QuantizedTensor.requantize_from_float = capture
