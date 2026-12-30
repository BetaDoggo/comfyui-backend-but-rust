"""DreamLite2's own PyTorch code on a prompt, dumped for `diffusion --dreamlite2-ref`.

Needs a Python with PyTorch, safetensors, Pillow, diffusers 0.36 and transformers 5.16.1 or newer, and a checkout of
https://github.com/bytedance/DreamLite2 (--repo, or the DREAMLITE2_DIR environment variable); no ComfyUI. The files are the
engine's (docs/MODELS.md): the diffusion model, the Qwen3.5 0.8B text encoder and TAEF2. The model's code runs in bf16;
--dtype float32 shows what the rounding moves, and is what an exact comparison needs.

usage: python dreamlite2_ref.py <out.safetensors> --dit dreamlite2_base.safetensors [--te ...] [--vae ...] [--prompt P]
       [--negative N] [--image a.png ...] [--size W H] [--steps N] [--cfg G] [--image-cfg G] [--seed S] [--dtype float32]

Dumps the settings, the noise, each branch's text states, the reference latents, each branch's first prediction and the
final latent, and writes the picture beside it as a PNG. A cfg of 1 runs the prompt's branch alone, as Mobile does. Use
scenery or objects with no people.
"""
import argparse
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comfy_env  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--repo", default=os.environ.get("DREAMLITE2_DIR"))
ap.add_argument("--dit", required=True)
ap.add_argument("--te")
ap.add_argument("--vae")
ap.add_argument("--prompt", default="no humans, scenery, a red lighthouse on a rocky coast at sunset, crashing waves")
ap.add_argument("--negative", default="")
ap.add_argument("--image", nargs="*", default=[])
ap.add_argument("--size", type=int, nargs=2, default=[1024, 1024])
ap.add_argument("--steps", type=int, default=4)
ap.add_argument("--cfg", type=float, default=1.0)
ap.add_argument("--image-cfg", type=float, default=1.5)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
args = ap.parse_args()
if not args.repo:
    sys.exit("set DREAMLITE2_DIR or pass --repo: a checkout of github.com/bytedance/DreamLite2")
sys.path.insert(0, args.repo)

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from dreamlite2.models import load_taef2  # noqa: E402
from dreamlite2.pipelines.dreamlite2 import pipeline_common as pc  # noqa: E402

torch.set_grad_enabled(False)
dtype = getattr(torch, args.dtype)
te = args.te or comfy_env.model("text_encoders", "qwen3.5_0.8b.safetensors")
vae = args.vae or comfy_env.model("VAE", "DreamLite2", "taef2.safetensors")
TOKENIZER = os.path.join(comfy_env.REPO, "assets", "qwen35_tokenizer")
# the released config.json files, which are the same for Base and Mobile
DIT = dict(attention_bias=False, attention_head_dim=32, caption_channels=1024, cross_attention_dim=1152, cross_attention_head_dim=72, down_blocks=3,
           down_ffn_ratio=3, down_kernel_size=7, down_width=384, full_attention_layers_after=2, full_attention_layers_before=2, in_channels=32,
           mlp_ratio=2.5, num_attention_heads=36, num_cross_attention_heads=16, num_layers=16, out_channels=32, qk_norm="rms_norm", ref_t_scale=10,
           rope_axes_dim=[4, 6, 6], rope_theta=10000.0, timestep_scale=1.0, up_blocks=3, use_rope=True)
TEXT = dict(model_type="qwen3_5_text", hidden_size=1024, intermediate_size=3584, num_hidden_layers=24, num_attention_heads=8, num_key_value_heads=2,
            head_dim=256, layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 6, linear_conv_kernel_dim=4, linear_key_head_dim=128,
            linear_num_key_heads=16, linear_num_value_heads=16, linear_value_head_dim=128, rms_norm_eps=1e-6, tie_word_embeddings=True, vocab_size=248320,
            rope_parameters=dict(mrope_interleaved=True, mrope_section=[11, 11, 10], rope_type="default", rope_theta=10000000, partial_rotary_factor=0.25))
VISION = dict(model_type="qwen3_5", depth=12, hidden_size=768, intermediate_size=3072, num_heads=12, num_position_embeddings=2304, out_hidden_size=1024,
              patch_size=16, spatial_merge_size=2, temporal_patch_size=2, in_channels=3, deepstack_visual_indexes=[])

pictures = [Image.open(p).convert("RGB") for p in args.image]
w, h = args.size
dump = {}
cfg_free = args.cfg == 1.0

# the text encoder on the CPU, so the card holds one model at a time
with tempfile.TemporaryDirectory() as d:
    os.symlink(os.path.abspath(te), os.path.join(d, "model.safetensors"))
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump(dict(architectures=["Qwen3_5ForConditionalGeneration"], model_type="qwen3_5", image_token_id=248056, video_token_id=248057,
                       vision_start_token_id=248053, vision_end_token_id=248054, tie_word_embeddings=True, text_config=TEXT, vision_config=VISION), f)
    tok, enc = pc.load_qwen(d, "cpu", dtype, tokenizer_path=TOKENIZER)
if pictures:
    (h, w), buckets = pc.select_image_buckets("edit" if len(pictures) == 1 else "compose", [p.size for p in pictures], height=h, width=w)
    prompts = [args.prompt] if cfg_free else [args.negative, args.negative, args.prompt]
    states, mask = pc.encode_edit_prompts(prompts, tok, enc, "cpu", dtype)
else:
    states, mask = pc.encode_prompts([args.prompt] if cfg_free else [args.negative, args.prompt], tok, enc, "cpu", dtype)
template = pc.QWEN_EDIT_TEXT_ONLY_TEMPLATE if pictures else pc.QWEN_T2I_TEMPLATE
dump["ids"] = tok(template.format(args.prompt), return_tensors="pt")["input_ids"][0].float()
for name, i in [("text", -1), ("negative_text", 0)][: 1 if cfg_free else 2]:
    dump[name] = states[i][: max(1, int(mask[i].sum()))].float()
del enc

dit = pc.load_transformer(args.dit, DIT, "cuda", dtype)
ae = load_taef2(vae).to("cuda", dtype).eval()
steps = []
inner = dit.forward


def forward(*a, **k):
    out = inner(*a, **k)
    steps.append((k["hidden_states"].float().cpu(), k["timestep"].float().cpu(), out[0].float().cpu()))
    return out


dit.forward = forward
decode = pc._decode_latents


def keep_latent(v, latents, dt):
    dump["latent"] = latents[0].float().cpu()
    return decode(v, latents, dt)


pc._decode_latents = keep_latent
common = dict(height=h, width=w, num_steps=args.steps, seed=args.seed, device="cuda", dtype=dtype)
states, mask = states.cuda(), mask.cuda()
if pictures:
    refs = pc.encode_reference_images(pictures, ae, height=h, width=w, device="cuda", dtype=dtype, buckets=buckets)
    for i, r in enumerate(refs):
        dump[f"reference_{i}"] = r.float().cpu()
    images = pc.sample_edit(dit, ae, pc.build_scheduler(), states, mask, refs, text_guidance_scale=args.cfg, image_guidance_scale=args.image_cfg,
                            cfg_free=cfg_free, **common)
else:
    images = pc.sample(dit, ae, pc.build_scheduler(), states[-1:], mask[-1:], None if cfg_free else states[:1], None if cfg_free else mask[:1],
                       guidance_scale=args.cfg, **common)
x, t, out = steps[0]
dump["noise"] = x[0]
dump["timesteps"] = torch.stack([s[1][0] for s in steps])
names = ["prediction"] if cfg_free else ["blank", "pictures", "prediction"] if pictures else ["blank", "prediction"]
for name, o in zip(names, out):
    dump[f"{name}"] = o
dump["settings"] = torch.tensor([w, h, args.steps, 1 if cfg_free else args.cfg, 1 if cfg_free else args.image_cfg, args.seed], dtype=torch.float32)
dump["image"] = torch.from_numpy(__import__("numpy").array(images[0])).float()
save_file({k: v.contiguous().clone() for k, v in dump.items()}, args.out, metadata={"prompt": args.prompt, "negative": args.negative})
images[0].save(os.path.splitext(args.out)[0] + ".png")
print({k: tuple(v.shape) for k, v in dump.items()})
