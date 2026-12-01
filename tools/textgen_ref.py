"""ComfyUI's text generation with a Qwen3-VL or Qwen3.5 text encoder, compared with a dump of --generate-text.

Run with SwarmUI's ComfyUI (python_embeded). First dump the engine's greedy reply:

  diffusion --generate-text -p "..." --temperature 0 --repetition-penalty 1 --max-tokens 100 --dump a.safetensors

then, with the same text encoder file (the 4B unless --te):

  python_embeded/python.exe tools/textgen_ref.py a.safetensors [--te clip/x.safetensors] [--bf16] [--quantized]

It feeds ComfyUI the dump's prompt tokens and, for the scores, the dump's reply tokens, so every step is compared on the
same text. The weights run in f32, as the engine runs them; --bf16 uses the dtype ComfyUI generates in, and --quantized
also its int8 matmuls (`use_quantized_matmul`), which are what its Generate Text node runs.

Qwen3.5 in f32 runs the prompt and the reply in one pass instead, without the recurrent state, because ComfyUI's one-token
kernels for it take bf16 alone.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comfy_env  # noqa: E402

comfy_env.use_comfy()

ap = argparse.ArgumentParser()
ap.add_argument("dump")
ap.add_argument("--te", default=None)
ap.add_argument("--bf16", action="store_true")
ap.add_argument("--quantized", action="store_true")
args = ap.parse_args()
sys.argv = [sys.argv[0]]

import contextlib  # noqa: E402

import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()
import comfy.cli_args  # noqa: E402,F401
import comfy.model_management  # noqa: E402
import comfy.ops  # noqa: E402
import comfy.sd  # noqa: E402

dump = load_file(args.dump)
ids = dump["ids"].tolist()
tokens = dump["tokens"].tolist()
steps = sum(k.startswith("logits.") for k in dump)

te = args.te or comfy_env.model("clip", "qwen3vl_4b.safetensors")
if not os.path.exists(te):
    te = comfy_env.model(*te.split("/"))
clip_type = comfy.sd.CLIPType.KREA2 if "4b" in os.path.basename(te).lower() else comfy.sd.CLIPType.STABLE_DIFFUSION
clip = comfy.sd.load_clip(ckpt_paths=[te], clip_type=clip_type)
stage = clip.cond_stage_model
inner = getattr(stage, stage.clip)
print("text encoder:", type(inner).__name__, "in", type(stage).__name__)

wrapped = {stage.clip_name if hasattr(stage, "clip_name") else "x": [[(t, 1.0) for t in ids]]}
clip.load_model(wrapped)
device = clip.patcher.load_device
stage.reset_clip_options()
stage.set_clip_options({"layer": None})
stage.set_clip_options({"execution_device": device})

qwen35 = "Qwen35" in type(inner).__name__
STOP = (248044, 248046) if qwen35 else (151643, 151645)
captured = []


def forced(logits, *a, **k):
    """Keep the scores, and go on with the dump's token."""
    i = len(captured)
    captured.append(logits[0].float().cpu())
    t = tokens[i] if i < len(tokens) else STOP[1]
    return torch.tensor([[t]], device=logits.device)


inner.transformer.sample_token = forced
if not args.bf16:
    inner.transformer.model.fixed_kv = False  # its attention kernel takes bf16 alone
matmul = comfy.ops.use_quantized_matmul(stage, device) if args.quantized else contextlib.nullcontext()
with torch.no_grad(), comfy.model_management.cuda_device_context(device), matmul:
    embeds, _, _, info = inner.process_tokens([ids], device)
    length = min(len(tokens) + 1, 4096)
    if not qwen35:
        pos, masks, deep = inner.transformer.build_image_inputs(embeds, info)
        inner.transformer.generate(embeds, do_sample=False, max_length=length, position_ids=pos, visual_pos_masks=masks, deepstack_embeds=deep,
                                   execution_dtype=torch.bfloat16 if args.bf16 else torch.float32)
    elif args.bf16:
        inner.transformer.generate(embeds, do_sample=False, max_length=length, mtp=False, execution_dtype=torch.bfloat16)
    else:
        embeds, _, _, _ = inner.process_tokens([ids + tokens], device)
        x = inner.transformer.model.forward(None, embeds=embeds.float(), attention_mask=None)[0]
        captured = [inner.transformer.logits(x[:, :i])[0, -1].float().cpu() for i in range(len(ids), len(ids) + length)]

worst = 0.0
for i in range(steps):
    ours, ref = dump[f"logits.{i}"].float(), captured[i]
    n = min(len(ours), len(ref))
    ours, ref = ours[:n], ref[:n]
    rel = ((ours - ref).norm() / ref.norm()).item()
    worst = max(worst, rel)
    print(f"step {i:2d}: relative {rel:.2e}, greatest difference {(ours - ref).abs().max():.2e}, likeliest {ours.argmax().item()} {ref.argmax().item()}")
agree = sum(captured[i].argmax().item() == t for i, t in enumerate(tokens))
print(f"worst relative difference {worst:.2e}; ComfyUI's likeliest token is the reply's at {agree} of {len(tokens)} steps")
print("ComfyUI ends there too:", len(captured) > len(tokens) and captured[len(tokens)].argmax().item() in STOP)
