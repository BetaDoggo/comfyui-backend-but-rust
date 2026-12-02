"""Beers-CPT (ernie-research, model type cheers_v2) run by its own code, with what the first step computes dumped.

The model's repository is its own reference: run.py, modeling_cheers_v2.py and the two safetensors shards, read in
place from <models>/Stable-diffusion/Beers-CPT (or --model). It needs transformers 4.57 and torch, as the model's
requirements.txt pins them; SwarmUI's python_embeded has a newer transformers that the model's code doesn't load with.
The model doesn't fit in 12 GB in bf16, so accelerate's device_map="auto" keeps what doesn't fit in RAM.

usage: python tools/beers_ref.py <out_dir> [--prompt "..."] [--negative "..."] [--grid H W] [--steps N] [--shift S]
           [--cfg X] [--kappa K] [--seed N] [--edit picture.png ...] [--image-cfg X] [--instruction "..."] [--fake-int8]

--grid is the model's own height and width argument: pixels / 16, even numbers. The instruction prefix is fixed (the
model's code picks one of its training prefixes at random unless told). Writes ref.safetensors and image.png.

--fake-int8 rounds the matrices the engine quantizes as its int8 path does (rotated in groups of 256, int8 weights with
row scales, int8 activations with token scales), to tell its rounding apart from a difference in what it computes.

The dump: ids and uncond_ids (token ids of both branches; for an edit also img_only_ids), noise (the starting state,
[H*W, 768]), sigmas, then the first evaluation of the conditional branch: t_low, t_high (the two time embeddings),
time_token, vit_merged and vit_patch (the vision tower's merged tokens and patch embedding of the noisy picture),
llm_hidden (the language model's last norm at the picture's tokens), low_out, gated, high_out, post_out and x0, then
uncond_x0 (and img_only_x0) and the step's guided x0 and next state, and finally image ([3, H*16, W*16], 0 to 1). An
edit also writes ref_pixels and ref_grid (the reference pictures as the vision tower takes them) and ref_merged.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comfy_env  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--model", default=None, help="the model's folder; default <MODELS_ROOT>/Stable-diffusion/Beers-CPT")
ap.add_argument("--prompt", default="no humans, scenery, a red wooden cabin beside a quiet mountain lake, pine forest, morning light")
ap.add_argument("--negative", default="")
ap.add_argument("--instruction", default="Generate an image based on the following description: ")
ap.add_argument("--grid", type=int, nargs=2, default=[32, 32], metavar=("H", "W"))
ap.add_argument("--steps", type=int, default=75)
ap.add_argument("--shift", type=float, default=None)
ap.add_argument("--cfg", type=float, default=None)
ap.add_argument("--kappa", type=float, default=0.35)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--edit", default=None, nargs="+", help="reference pictures, in order: edit_image instead of generate_image")
ap.add_argument("--image-cfg", type=float, default=1.25)
ap.add_argument("--vram", default="10GiB", help="accelerate's max_memory for the GPU")
ap.add_argument("--fake-int8", action="store_true", help="the engine's int8 rounding in the matrices it quantizes")
args = ap.parse_args()

import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from transformers import AutoModel  # noqa: E402

folder = args.model or comfy_env.model("Stable-diffusion", "Beers-CPT")
edit = args.edit is not None
shift = args.shift if args.shift is not None else (6.0 if edit else 3.0)
cfg = args.cfg if args.cfg is not None else (6.0 if edit else 4.0)
os.makedirs(args.out, exist_ok=True)

model = AutoModel.from_pretrained(folder, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="auto",
                                  max_memory={0: args.vram, "cpu": "48GiB"})
model.eval()
M = type(model)

if args.fake_int8:
    import re  # noqa: E402
    from scipy.linalg import hadamard  # noqa: E402
    rot = None

    def rotate(t):
        global rot
        if rot is None or rot.device != t.device:
            rot = torch.tensor(hadamard(256) / 16.0, dtype=torch.float32, device=t.device)
        return (t.float().reshape(*t.shape[:-1], t.shape[-1] // 256, 256) @ rot).reshape(t.shape)

    def to_int8(t):
        s = t.abs().amax(-1, keepdim=True).clamp(min=1e-12) / 127.0
        return (t / s).round().clamp(-127, 127), s

    def fake(mod):
        orig = getattr(mod, "_old_forward", mod.forward)

        def f(x, *a, **kw):
            w, sw = to_int8(rotate(mod.weight))
            q, sx = to_int8(rotate(x))
            y = (q @ w.T) * sx * sw.T
            if mod.bias is not None:
                y = y + mod.bias.float()
            return y.to(x.dtype)
        if hasattr(mod, "_old_forward"):
            mod._old_forward = f
        else:
            mod.forward = f
    pat = re.compile(r"(visual\.blocks\.\d+\.(attn\.(qkv|proj)|mlp\.linear_fc[12])|visual\.merger\.linear_fc[12]"
                     r"|language_model\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)"
                     r"|diffusion_head_(low|high|high_post)\.\w+\.\d+\.(attn\.(qkv_proj|o_proj)|mlp\.(gate_up_proj|down_proj)))$")
    hits = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and pat.search(n)]
    for n in hits:
        fake(model.get_submodule(n))
    print(f"fake int8 on {len(hits)} matrices")

dump = {}


def put(name, t):
    if name in dump:
        return
    t = t.detach().to("cpu", copy=True)
    dump[name] = (t.float() if t.is_floating_point() else t.long()).contiguous()
    print(f"{name}: {tuple(t.shape)} {t.dtype}")


# which evaluation is running: "cond", "uncond" or "img_only"; only the first of each is kept
state = {"branch": None, "step": 0, "evals": 0}


def first():
    return state["step"] == 0 and state["branch"] == "cond"


def wrap(cls, name, record):
    orig = getattr(cls, name)

    def f(self, *a, **kw):
        out = orig(self, *a, **kw)
        if first():
            record(out, *a, **kw)
        return out
    setattr(cls, name, f)


wrap(M, "_time_embeddings_forward", lambda out, t: (put("t_low", out[0]), put("t_high", out[1]), put("timestep", t)))
wrap(M, "_time_token_forward", lambda out, t: put("time_token", out) if t.abs().max() > 0 else None)
wrap(M, "_run_vit_for_gen", lambda out, *a: (put("vit_merged", out[0]), put("vit_patch", out[1])))
wrap(M, "_llm_forward_gen", lambda out, emb, pos, ids, attention_mask=None: put("llm_hidden_all", out[0]))
for mod, name in [(model.diffusion_head_low, "low_out"), (model.cheers_hi_gate, "gated"), (model.diffusion_head_high, "high_out"),
                  (model.diffusion_head_high_post, "post_out")]:
    mod.register_forward_hook(lambda m, i, o, name=name: put(name, o) if first() else None)

orig_predict = M._predict_x0
orig_edit = M._predict_x0_edit_simple


def predict(self, input_ids, latents, timesteps, position_ids, image_grid_thw):
    # the plain path is the conditional branch of a generation, or the unconditional branch of either
    branch = "uncond" if state["evals"] % (3 if edit else 2) == (2 if edit else 1) else "cond"
    if edit:
        branch = "uncond"
    state["branch"] = branch
    if state["step"] == 0:
        put(f"{'' if branch == 'cond' else 'uncond_'}ids", input_ids[0])
        put(f"{'' if branch == 'cond' else 'uncond_'}positions", position_ids[:, 0])
    out = orig_predict(self, input_ids, latents, timesteps, position_ids, image_grid_thw)
    if state["step"] == 0:
        put("x0" if branch == "cond" else "uncond_x0", out)
    state["evals"] += 1
    return out


def predict_edit(self, input_ids, prompt_vision_embeds, latents, timesteps, position_ids, gen_grid, meta):
    # the conditional branch has the user turn's text; the picture-only branch starts with the picture
    branch = "cond" if int(input_ids[0, 0]) == 151644 else "img_only"
    state["branch"] = branch
    if state["step"] == 0:
        put("ids" if branch == "cond" else "img_only_ids", input_ids[0])
        put("positions" if branch == "cond" else "img_only_positions", position_ids[:, 0])
        put("ref_merged", prompt_vision_embeds)
    out = orig_edit(self, input_ids, prompt_vision_embeds, latents, timesteps, position_ids, gen_grid, meta)
    if state["step"] == 0:
        put("x0" if branch == "cond" else "img_only_x0", out)
    state["evals"] += 1
    return out


M._predict_x0 = predict
M._predict_x0_edit_simple = predict_edit

orig_loop = M._run_denoising_loop


def loop(self, scheduler, latents, height, width, cond_fn, uncond_fn, do_cfg, do_ssg, cfg_scale, ssg_scale, step_callback, **kw):
    put("noise", latents)
    put("sigmas", scheduler.sigmas)
    orig_step = scheduler.step

    def step(model_output, timestep, sample, predict_x0=False):
        out = orig_step(model_output, timestep, sample, predict_x0=predict_x0)
        if state["step"] == 0:
            put("guided_x0", model_output)
            put("state1", out)
        state["step"] += 1
        return out
    scheduler.step = step
    return orig_loop(self, scheduler, latents, height, width, cond_fn, uncond_fn, do_cfg, do_ssg, cfg_scale, ssg_scale, step_callback, **kw)


M._run_denoising_loop = loop

if edit:
    from PIL import Image
    orig_encode = M._encode_prompt_images_for_edit

    def encode(self, images, device, dtype, vae_roundtrip=False):
        processor = self._build_image_processor()
        inputs = processor(images=[self._normalize_history_image(i) for i in images], return_tensors="pt")
        put("ref_pixels", inputs["pixel_values"])
        put("ref_grid", inputs["image_grid_thw"])
        return orig_encode(self, images, device, dtype, vae_roundtrip)
    M._encode_prompt_images_for_edit = encode
    pictures = [{"type": "image", "image": Image.open(f).convert("RGB")} for f in args.edit]
    image = model.edit_image(pictures + [{"type": "text", "text": args.prompt}],
                             height=args.grid[0], width=args.grid[1], num_steps=args.steps, shift=shift, cfg_scale=cfg,
                             kappa=args.kappa, image_cfg_scale=args.image_cfg, negative_prompt=args.negative, seed=args.seed)
else:
    image = model.generate_image(args.prompt, height=args.grid[0], width=args.grid[1], num_steps=args.steps, shift=shift, cfg_scale=cfg,
                                 kappa=args.kappa, negative_prompt=args.negative, seed=args.seed, instruction_prompt=args.instruction)

# the language model's states at the picture's tokens
ids = dump["ids"]
if "llm_hidden_all" in dump:
    pads = (ids == 151655).nonzero()[:, 0]
    gen = pads[-(args.grid[0] * args.grid[1] // 4):]
    put("llm_hidden", dump.pop("llm_hidden_all")[gen])
put("image", image)
from torchvision.utils import save_image  # noqa: E402
save_image(image, os.path.join(args.out, "image.png"))
dump["settings"] = torch.tensor([args.grid[0], args.grid[1], args.steps, shift, cfg, args.kappa, args.image_cfg if edit else 1.0], dtype=torch.float32)
save_file(dump, os.path.join(args.out, "ref.safetensors"))
print("wrote", os.path.join(args.out, "ref.safetensors"))
