"""WeGen2 run by its own code (WeChatCV/WeGen2's `wegen2` package) on the weights of the converted file, to check the
engine against it.

The model is 123 GB in bf16, so this runs it from the file tools/wegen2_convert.py writes: each layer's big matrices
(experts, attention, shared experts) are decoded to bf16 on the GPU as the layer runs and dropped after; the routed
experts are the file's nvfp4 values, decoded as the engine decodes them (e2m1 * e4m3 * scale_2, rounded to bf16), and
everything else is the file's bf16. The difference from the engine is then its own arithmetic: int8 attention (unless
it runs with --attention flash), int8 ConvRot matrices with --lossy, and its kernels' rounding.

The prompt enhancer (a separate Qwen3-VL-30B-A3B the package runs first) is left out, as the engine leaves it out: the
prompt goes to the model as given.

usage: python tools/wegen2_ref.py <out_dir> --code <WeGen2 checkout> [--model file] [--prompt "..."] [--size W H]
           [--seed N] [--steps N] [--cfg X] [--image-cfg X] [--image picture.png ...] [--fake-int8]
           [--compare <engine dump dir>]

Writes v0_0.f32 and v0_1.f32 (the first step's velocity of the conditional branch and of the one without text, f32
[tokens][32][32][3]), final.f32 (the last state, the same layout) and image.png. --compare reads the same files that
WEGEN2_DUMP=<dir> makes the engine write, and prints their differences. Run with SwarmUI's python_embeded (torch,
safetensors and tokenizers); --steps 2 runs one Euler step.

--fake-int8 rounds the matrices the engine quantizes with --lossy (every attention projection and shared expert) as it
does: rotated in groups of 256, int8 weights with row scales, int8 activations with token scales. That tells the
engine's rounding apart from a difference in what it computes.
"""
import argparse
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comfy_env  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--code", required=True, help="a checkout of github.com/WeChatCV/WeGen2")
ap.add_argument("--model", default=None, help="default <MODELS_ROOT>/diffusion_models/WeGen2-nvfp4.safetensors")
ap.add_argument("--prompt", default="no humans, scenery, a red wooden cabin beside a quiet mountain lake, pine forest, morning light")
ap.add_argument("--size", type=int, nargs=2, default=[512, 512], metavar=("W", "H"))
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--steps", type=int, default=50)
ap.add_argument("--cfg", type=float, default=4.0)
ap.add_argument("--image-cfg", type=float, default=1.0)
ap.add_argument("--image", nargs="*", default=[], help="reference pictures, in order")
ap.add_argument("--fake-int8", action="store_true", help="the rounding of the matrices the engine quantizes with --lossy")
ap.add_argument("--compare", default=None, help="an engine dump (WEGEN2_DUMP) to compare with")
args = ap.parse_args()

sys.path.insert(0, os.path.join(os.path.abspath(args.code), "src"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from safetensors import safe_open  # noqa: E402
from wegen2.config import SamplingConfig, WeGen2Config  # noqa: E402
from wegen2.model import WeGen2  # noqa: E402
from wegen2.pipeline import WeGen2Pipeline  # noqa: E402
from wegen2.processing import tensor_image  # noqa: E402
from wegen2.tokenization import Tokenizer  # noqa: E402

path = args.model or comfy_env.model("diffusion_models", "WeGen2-nvfp4.safetensors")
os.makedirs(args.out, exist_ok=True)
dev = torch.device("cuda")
f = safe_open(path, framework="pt", device="cpu")
meta = f.metadata()
cfg_json = meta["config"]
with tempfile.TemporaryDirectory() as tmp:
    open(os.path.join(tmp, "config.json"), "w", encoding="utf-8").write(cfg_json)
    open(os.path.join(tmp, "tokenizer.json"), "wb").write(f.get_tensor("tokenizer.json").numpy().tobytes())
    config = WeGen2Config.from_json(os.path.join(tmp, "config.json"))
    tokenizer = Tokenizer(tmp)

with torch.device("meta"):
    model = WeGen2(config)
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], device=dev)
LAYER = "language_model.model.layers."
BIG = (".experts.", ".self_attn.q_proj", ".self_attn.k_proj", ".self_attn.v_proj", ".self_attn.o_proj", ".shared_experts.")


def decode(name):
    """A tensor of the model's state dict from the file, bf16 on the GPU; experts decoded from nvfp4."""
    if name.endswith(("experts.gate_up_proj", "experts.down_proj")):
        q = f.get_tensor(name).to(dev)
        sc = f.get_tensor(name + "_scale").to(dev).float()
        s2 = f.get_tensor(name + "_scale_2").to(dev)
        e, n, half = q.shape
        out = torch.empty(e, n, half * 2, dtype=torch.bfloat16, device=dev)
        for a in range(0, e, 8):
            b = a + 8
            vals = torch.stack([E2M1[(q[a:b] & 15).int()], E2M1[(q[a:b] >> 4).int()]], -1).reshape(b - a, n, half * 2)
            scale = sc[a:b] * s2[a:b, None, None]
            out[a:b] = (vals.view(b - a, n, -1, 16) * scale[..., None]).reshape(b - a, n, half * 2).to(torch.bfloat16)
        return out
    return f.get_tensor(name).to(dev, torch.bfloat16)


def put(name, tensor):
    module, param = name.rsplit(".", 1)
    setattr(model.get_submodule(module), param, torch.nn.Parameter(tensor, requires_grad=False))


state = list(model.state_dict().keys())
big = {n for n in state if n.startswith(LAYER) and any(b in n for b in BIG)}
for n in state:
    if n not in big and n != "language_model.lm_head.weight":
        put(n, decode(n))
# the big matrices of a module come in as it runs and leave when the next layer's do
held = {}


module_names = {id(m): n for n, m in model.named_modules()}


def materialize(kind):
    def hook(module, _inputs):
        prefix = module_names[id(module)] + "."
        old = held.get(kind)
        if old is not None and old[0] == prefix:
            return
        if old is not None:
            for n in old[1]:
                put(n, torch.empty(0, device="meta"))
        names = [n for n in big if n.startswith(prefix)]
        for n in names:
            put(n, decode(n))
        held[kind] = (prefix, names)
    return hook


for layer in model.language_model.model.layers:
    layer.self_attn.register_forward_pre_hook(materialize("attn"))
    layer.mlp_und.register_forward_pre_hook(materialize("und"))
    layer.mlp_gen.register_forward_pre_hook(materialize("gen"))

if args.fake_int8:
    rot = {}

    def rotate(t):
        if t.device not in rot:
            h = torch.ones(1, 1)
            while h.shape[0] < 256:
                h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)])
            rot[t.device] = (h / 16.0).to(t.device)
        return (t.float().reshape(*t.shape[:-1], t.shape[-1] // 256, 256) @ rot[t.device]).reshape(t.shape)

    def to_int8(t):
        s = t.abs().amax(-1, keepdim=True).clamp(min=1e-12) / 127.0
        return (t / s).round().clamp(-127, 127), s

    def fake(mod):
        def forward(x):
            w, sw = to_int8(rotate(mod.weight))
            q, sx = to_int8(rotate(x))
            return ((q @ w.T) * sx * sw.T).to(x.dtype)
        mod.forward = forward

    hits = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and m.bias is None
            and (".self_attn." in n or ".shared_experts." in n)]
    for n in hits:
        fake(model.get_submodule(n))
    print(f"fake int8 on {len(hits)} matrices")
model.eval()

pipe = WeGen2Pipeline(model, tokenizer)
images = [Image.open(p) for p in args.image]
first = {}
inner = model.predict_velocity


def recording(noisy, timestep, height, width, context):
    v = inner(noisy, timestep, height, width, context)
    if len(first) < 3 and timestep.item() == 1.0:
        first[len(first)] = v.float().cpu()
    return v


model.predict_velocity = recording
session = pipe.session()
context, without_text, text_context, has_images = session._prepare(args.prompt, images)
sampling = SamplingConfig(steps=args.steps, text_guidance=args.cfg, image_guidance=args.image_cfg, seed=args.seed,
                          guidance_rescale="text_channel" if has_images else "global")
final = {}
orig_tensor_image = tensor_image


def keep_state(pixels):
    final["pixels"] = pixels
    return orig_tensor_image(pixels)


import wegen2.pipeline as wp  # noqa: E402

wp.tensor_image = keep_state
img = pipe._generate(context, without_text, text_context, tuple(args.size), sampling, True)
img.save(os.path.join(args.out, "image.png"))
w, h = args.size
th, tw = h // 32, w // 32
px = final["pixels"].squeeze(0).float().cpu()  # [3, H, W]
tokens = px.reshape(3, th, 32, tw, 32).permute(1, 3, 2, 4, 0).reshape(th * tw, 3072)
tokens.numpy().astype(np.float32).tofile(os.path.join(args.out, "final.f32"))
for j, v in first.items():
    v.numpy().astype(np.float32).tofile(os.path.join(args.out, f"v0_{j}.f32"))
print(f"wrote {args.out}")

if args.compare:
    for name in ["v0_0.f32", "v0_1.f32", "final.f32"]:
        a = os.path.join(args.compare, name)
        b = os.path.join(args.out, name)
        if not (os.path.exists(a) and os.path.exists(b)):
            print(f"{name}: missing")
            continue
        x, y = np.fromfile(a, np.float32), np.fromfile(b, np.float32)
        rel = np.sqrt(((x - y) ** 2).sum() / max((y ** 2).sum(), 1e-30))
        print(f"{name}: relative error {rel:.4e}, largest difference {np.abs(x - y).max():.4e}")
    e = np.fromfile(os.path.join(args.compare, "final.f32"), np.float32).reshape(-1, 3072)
    r = tokens.numpy()
    q = lambda t: np.floor(np.clip(t * 0.5 + 0.5, 0, 1) * 255)  # noqa: E731
    mse = ((q(e) - q(r)) ** 2).mean() / 255.0 ** 2
    print(f"image: {10 * np.log10(1 / max(mse, 1e-12)):.2f} dB PSNR against the model's own code")
