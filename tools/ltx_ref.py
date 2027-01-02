"""ComfyUI's LTX 2.5, a part at a time: the prompt's features, the prompt as the model reads it and one evaluation, and both
VAEs. examples/ltx_check.rs runs this engine on the same inputs and compares.

ComfyUI computes in fp32 here, but for the text encoder, so that the difference is this engine's rounding. With --dtype
bfloat16 its transformer rounds as it does in use, which shows how much of a difference rounding alone makes.

usage: python ltx_ref.py <out_dir> [--dit file] [--te file] [--vae file] [--audio-vae file] [--prompt "..."] [--dtype bfloat16]

With the transformer and the prompt's features, from --te now or before, it also samples the distilled model's 8 steps, from
noise and with a first frame that is kept.

Writes dit.ref.safetensors, te.ref.safetensors, sample.ref.safetensors, vae.ref.safetensors and audio_vae.ref.safetensors
for the files given. They can be the random ones of tools/ltx_fake.py.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comfy_env  # noqa: E402
comfy_env.use_comfy()

ap = argparse.ArgumentParser()
ap.add_argument("out")
for x in ("dit", "te", "vae", "audio-vae"):
    ap.add_argument("--" + x)
ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"], help="what the transformer computes in")
ap.add_argument("--prompt", default="no humans, scenery, the waves roll onto a rocky coast at sunset while gulls call over the sea")
args = ap.parse_args()
sys.argv = [sys.argv[0], "--fp32-vae", "--disable-pinned-memory"]

comfy_env.aimdo_start()

import torch
from safetensors.torch import save_file
import comfy.options
comfy.options.enable_args_parsing()
import comfy.cli_args  # noqa
import comfy.model_management as mm
import comfy.nested_tensor
import comfy.sample
import comfy.samplers
import comfy.sd
import comfy.utils

comfy_env.aimdo_enable()
torch.set_grad_enabled(False)
os.makedirs(args.out, exist_ok=True)
gen = torch.Generator().manual_seed(1)
dev = mm.get_torch_device()


def normal(*shape):
    return torch.randn(shape, generator=gen)


def save(name, **tensors):
    tensors = {k: v.detach().float().cpu().contiguous().clone() for k, v in tensors.items()}
    for k, v in tensors.items():
        print(f"{name} {k}: {tuple(v.shape)}, rms {v.square().mean().sqrt():.4g}, finite {bool(v.isfinite().all())}")
    save_file(tensors, os.path.join(args.out, name + ".ref.safetensors"))


def load_vae(path):
    sd, meta = comfy.utils.load_torch_file(path, return_metadata=True)
    return comfy.sd.VAE(sd=sd, metadata=meta)


if args.vae:
    vae = load_vae(args.vae)
    mm.load_models_gpu([vae.patcher])
    print("video VAE", type(vae.first_stage_model).__name__, vae.vae_dtype)
    z = normal(1, 128, 3, 4, 6)
    pixels = torch.nn.functional.interpolate(torch.rand(1, 3, 3, 4, 6, generator=gen), (17, 128, 192), mode="trilinear")
    out = vae.first_stage_model.decode(z.to(dev, vae.vae_dtype))
    back = vae.first_stage_model.encode((pixels * 2 - 1).to(dev, vae.vae_dtype))
    save("vae", latent=z[0], frames=((out[0].float() + 1) / 2).clamp(0, 1).permute(1, 2, 3, 0), pixels=pixels[0].permute(1, 2, 3, 0), encoded=back[0])
    del vae
if args.audio_vae:
    vae = load_vae(args.audio_vae)
    mm.load_models_gpu([vae.patcher])
    print("audio VAE", type(vae.first_stage_model).__name__, vae.vae_dtype)
    z = normal(1, 8, 26, 16)
    save("audio_vae", latent=z[0], sound=vae.first_stage_model.decode(z.to(dev, vae.vae_dtype))[0])
    del vae
mm.unload_all_models()
if args.te:
    clip = comfy.sd.load_clip(ckpt_paths=[args.te], clip_type=comfy.sd.CLIPType.LTXV)
    print("text encoder", type(clip.cond_stage_model).__name__)
    tokens = clip.tokenize(args.prompt)
    seen = []
    clip.cond_stage_model.text_embedding_projection.register_forward_pre_hook(lambda _, a: seen.append(a[0].float().cpu()))
    ids = [t[0] for t in tokens["gemma4"][0]]
    cond, extra = clip.encode_from_tokens_scheduled(tokens)[0][:2]
    print("options", {k: v for k, v in extra.items() if not torch.is_tensor(v)})
    save("te", ids=torch.tensor([i for i in ids if i != 0]), features=cond[0], states=seen[0][0], prompt=torch.tensor(list(args.prompt.encode())))
    del clip
    mm.unload_all_models()
if args.dit:
    patcher = comfy.sd.load_diffusion_model(args.dit)
    patcher.set_model_compute_dtype(getattr(torch, args.dtype))
    mm.load_models_gpu([patcher])
    base, model = patcher.model, patcher.model.diffusion_model
    print("model", type(base).__name__, "dtype", base.get_dtype())
    fps, sigma = 24.0, 0.725
    features = normal(40, 6144)
    context = model.preprocess_text_embeds(features[None].to(dev), unprocessed=True)
    video, audio = normal(1, 128, 3, 4, 6), normal(1, 8, 18, 16)
    dtype = getattr(torch, args.dtype)
    context = context.to(dtype)
    x = [video.to(dev, dtype), audio.to(dev, dtype)]
    time = torch.tensor([sigma], device=dev)
    plain = model(x, time, context, None, fps, {})
    # the first frame is kept but for a tenth, and the sound but for half
    frames = torch.tensor([0.1, 1.0, 1.0], device=dev)[None, None, :, None, None].expand(1, 1, 3, 4, 6)
    times = base.process_timestep(time, None, denoise_mask=frames, audio_denoise_mask=torch.full((1, 1, 18, 16), 0.5, device=dev))
    masked = model(x, times, context, None, fps, {}, denoise_mask=frames)
    save("dit", features=features, context=context[0], video=video[0], audio=audio[0], plain_video=plain[0][0], plain_audio=plain[1][0], masked_video=masked[0][0],
         masked_audio=masked[1][0])
    mm.unload_all_models()
    te = os.path.join(args.out, "te.ref.safetensors")
    if os.path.exists(te):
        te = comfy.utils.load_torch_file(te)
        cond = [[te["features"][None], {"pooled_output": None, "unprocessed_ltxav_embeds": True, "frame_rate": fps}]]
        sigmas = torch.tensor([1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0])
        nested = comfy.nested_tensor.NestedTensor
        empty = nested((torch.zeros_like(video), torch.zeros_like(audio)))
        noise = comfy.sample.prepare_noise(empty, 5)
        first = video.clone()
        first[:, :, 1:] = 0
        mask = torch.ones(1, 1, 3, 4, 6)
        mask[:, :, 0] = 0
        out = {"first": first[0, :, :1], "prompt": te["prompt"]}
        for name, sampler, latent, masks in (("euler", "euler", empty, None), ("euler_ancestral", "euler_ancestral", empty, None),
                                             ("kept", "euler", nested((first, torch.zeros_like(audio))), nested((mask, torch.ones_like(audio[:, :1]))))):
            x = comfy.sample.sample_custom(patcher, noise, 1.0, comfy.samplers.sampler_object(sampler), sigmas, cond, cond, latent, noise_mask=masks, seed=5)
            out[name] = torch.cat([v.flatten() for v in x.unbind()])
        save("sample", **out)
