"""Exercise one disposable backend. The default mock run needs no model files."""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from contextlib import contextmanager, nullcontext

import bench


def graph(args, dit, lora=None):
    def node(kind, **inputs):
        return dict(class_type=kind, inputs=inputs)

    model, clip = ["4", 0], ["1", 0]
    workflow = {
        "1": node("CLIPLoader", clip_name=args.te, type="stable_diffusion", device="default"),
        "2": node("UNETLoader", unet_name=dit, weight_dtype="default"),
        "3": node("VAELoader", vae_name=args.vae),
        "4": node("ModelSamplingAuraFlow", model=["2", 0], shift=3.0),
        "5": node("EmptySD3LatentImage", width=512, height=512, batch_size=1),
    }
    if lora:
        workflow["6"] = node("LoraLoader", model=model, clip=clip, lora_name=lora,
                             strength_model=0.8, strength_clip=0.8)
        model, clip = ["6", 0], ["6", 1]
    workflow.update({
        "7": node("CLIPTextEncode", clip=clip, text=bench.PROMPT),
        "8": node("CLIPTextEncode", clip=clip, text="people, humans, portrait"),
        "9": node("KSampler", model=model, positive=["7", 0], negative=["8", 0],
                  latent_image=["5", 0], seed=777, steps=6, cfg=1.0,
                  sampler_name="er_sde", scheduler="simple", denoise=1.0),
        "10": node("VAEDecode", samples=["9", 0], vae=["3", 0]),
        "11": node("SaveImage", images=["10", 0], filename_prefix="lighthouse"),
    })
    return workflow


@contextmanager
def backend(args, directory):
    if args.native:
        root = bench.models_root(args.models_root)
        if not root.is_dir():
            raise ValueError("provide --models-root or MODELS_ROOT")
    else:
        root = directory / "synthetic"
        args.dit, args.te, args.vae = "anima-preview.bin", "qwen_3_600m.bin", "qwen_image_vae.bin"
        args.lora, args.alternate = "style.bin", "anima-other.bin"
        for folder, name in [("diffusion_models", args.dit), ("diffusion_models", args.alternate),
                             ("text_encoders", args.te), ("vae", args.vae), ("loras", args.lora)]:
            (root / folder).mkdir(parents=True, exist_ok=True)
            (root / folder / name).touch()
    cmd = [str(args.server.resolve()), "--engine", "native" if args.native else "mock",
           "--listen", "127.0.0.1", "--port", "0", "--models-root", str(root),
           "--mock-step-ms", "30", "--output-dir", "output"]
    log = directory / "backend.log"
    with log.open("wb") as out:
        proc = subprocess.Popen(cmd, cwd=directory, stdout=out, stderr=out,
                                env=dict(os.environ, RUST_LOG="info", PROFILE="1"))
        try:
            deadline = time.monotonic() + 120
            while proc.poll() is None and time.monotonic() < deadline:
                match = re.search(rb"listening on http://127\.0\.0\.1:(\d+)", log.read_bytes())
                if match:
                    yield int(match[1])
                    return
                time.sleep(0.1)
            raise RuntimeError(log.read_text(errors="replace")[-1500:] or "backend failed to start")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def api(port, path, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        conn.request("POST" if body is not None else "GET", "/" + path,
                     json.dumps(body) if body is not None else None, {"Content-Type": "application/json"})
        response = conn.getresponse()
        raw = response.read()
        if response.status != 200:
            raise RuntimeError(f"{path} returned {response.status}: {raw[:1000]!r}")
        return json.loads(raw or b"null")
    finally:
        conn.close()


def run(args, directory, port):
    def job(label, dit, lora=None, interrupt=False):
        start = time.monotonic()
        pid = api(port, "prompt", {"prompt": graph(args, dit, lora)})["prompt_id"]
        sent = False
        while time.monotonic() - start < args.timeout:
            entry = api(port, "history/" + pid).get(pid)
            if entry:
                break
            if interrupt and not sent and any(r[1] == pid for r in api(port, "queue")["queue_running"]):
                api(port, "interrupt", {"prompt_id": pid})
                sent = True
            time.sleep(0.02 if interrupt else 0.15)
        else:
            raise TimeoutError(label)
        status = entry["status"]
        if interrupt:
            if not sent or not any(k == "execution_interrupted" for k, _ in status["messages"]):
                raise RuntimeError(f"{label} did not interrupt: {status}")
            print("interrupt acknowledged")
            return
        if not status["completed"]:
            raise RuntimeError(f"{label} failed: {status}")
        image = entry["outputs"]["11"]["images"][0]
        path = directory / "output" / image["subfolder"] / image["filename"]
        data = path.read_bytes()
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise RuntimeError(f"{label} missing PNG")
        digest = hashlib.sha256(data).hexdigest()
        print(f"{label} {time.monotonic() - start:.2f}s {digest}")
        return digest

    initial = job("cold", args.dit)

    def compare(label):
        if job(label, args.dit) != initial:
            raise RuntimeError(f"{label} changed the fixed-seed PNG")

    if args.reference and hashlib.sha256(args.reference.read_bytes()).hexdigest() != initial:
        raise RuntimeError("reference PNG differs")
    compare("warm")
    if args.lora:
        adapted = job("LoRA", args.dit, args.lora)
        if args.native and adapted == initial:
            raise RuntimeError("LoRA had no visible effect")
        compare("after LoRA removal")
    if args.alternate:
        job("alternate checkpoint", args.alternate)
        compare("after model switch")
    if args.interrupt or not args.native:
        job("interrupt", args.dit, interrupt=True)
        compare("after interrupt")
    api(port, "free", {"unload_models": True, "free_memory": True})
    compare("after unload")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, default=bench.CLI.with_name("comfy-server" + bench.CLI.suffix))
    parser.add_argument("--native", action="store_true", help="use real Anima files and a GPU")
    parser.add_argument("--models-root", type=Path)
    for flag in ("dit", "te", "vae", "lora", "alternate"):
        parser.add_argument("--" + flag, help="relative catalog name")
    parser.add_argument("--interrupt", action="store_true")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--reference", type=Path, help="compare exact PNG bytes")
    args = parser.parse_args()
    if args.native and not all((args.dit, args.te, args.vae)):
        parser.error("--native needs --dit, --te and --vae")
    with tempfile.TemporaryDirectory(prefix="comfy-regression-") as tmp:
        directory = Path(tmp)
        telemetry = directory / "gpu.csv"
        with bench.monitor(telemetry) if args.native else nullcontext():
            with backend(args, directory) as port:
                run(args, directory, port)
        if args.native:
            print("GPU telemetry", bench.gpu_stats(telemetry))


if __name__ == "__main__":
    main()
