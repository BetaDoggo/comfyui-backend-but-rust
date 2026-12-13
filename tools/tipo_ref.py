"""TIPO v2.1's own transformers code (modeling_kohaku.py, in the model's folder) compared with a dump of --tipo.

TIPO has no ComfyUI implementation, so the reference is the model's: run with any Python that has torch, transformers
and tokenizers, such as SwarmUI's python_embeded. First dump the engine's scores for a prompt:

  diffusion --tipo --te clip/TIPO-v2.1-1B-A200M/model.safetensors -p "..." [--tipo-caption] --dump a.safetensors

then, with the folder that holds that file, its tokenizer.json, config.json and the two *_kohaku.py files:

  python_embeded/python.exe tools/tipo_ref.py a.safetensors [--model clip/TIPO-v2.1-1B-A200M] [--fp16]

It checks that the tokenizers library gives the dump's ids for the dump's prompt text. Then the ids run through the
reference in one pass, in f32 as the engine runs them, or with --fp16 in the model's own dtype, as transformers runs it,
and it prints, for every position, how far the scores are apart and whether the likeliest token is the same.

Loading the model with trust_remote_code runs modeling_kohaku.py: read it first.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comfy_env  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("dump")
ap.add_argument("--model", default=None, help="the model's folder, relative to MODELS_ROOT or absolute [clip/TIPO-v2.1-1B-A200M]")
ap.add_argument("--fp16", action="store_true")
args = ap.parse_args()

import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

folder = args.model or "clip/TIPO-v2.1-1B-A200M"
if not os.path.isabs(folder):
    folder = comfy_env.model(*folder.split("/"))

dump = load_file(args.dump)
ids = dump["ids"].long()
ours = dump["logits"].float()

from tokenizers import Tokenizer  # noqa: E402

text = bytes(dump["prompt"].tolist()).decode("utf-8")
print(text)
want = Tokenizer.from_file(os.path.join(folder, "tokenizer.json")).encode(text).ids
print("tokenizer:", "same ids" if want == ids.tolist() else f"DIFFERENT: {want} vs {ids.tolist()}")

dtype = torch.float16 if args.fp16 else torch.float32
model = AutoModelForCausalLM.from_pretrained(folder, trust_remote_code=True, dtype=dtype, local_files_only=True)
# transformers 5 builds the model on the meta device, so KohakuRotary's inv_freq, a buffer the checkpoint doesn't hold,
# is left as whatever memory it got: computed again here as its __init__ does
rotary = model.model.rotary_emb
cfg = model.config
rotary.inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.int64).float() / cfg.head_dim))
model = model.cuda().eval()
with torch.no_grad():
    ref = model(input_ids=ids[None].cuda(), use_cache=False).logits[0].float().cpu()

assert ref.shape == ours.shape, (ref.shape, ours.shape)
worst_rel = 0.0
agree = 0
for pos in range(len(ids)):
    a, b = ours[pos], ref[pos]
    diff = (a - b).abs().max().item()
    rel = diff / b.abs().max().item()
    worst_rel = max(worst_rel, rel)
    same = a.argmax().item() == b.argmax().item()
    agree += same
    pa, pb = a.softmax(-1), b.softmax(-1)
    tv = 0.5 * (pa - pb).abs().sum().item()
    print(f"{pos:4d} id {ids[pos].item():6d}  max|d| {diff:.2e}  rel {rel:.2e}  prob distance {tv:.2e}  {'same' if same else 'OTHER'} next token")
print(f"{agree} of {len(ids)} positions pick the same likeliest token; worst relative difference {worst_rel:.2e}")
