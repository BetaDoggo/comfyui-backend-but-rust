"""Compare a fresh upstream ComfyUI and the native server over the same local HTTP API.

    python tools/compare_backends.py setup
    python tools/compare_backends.py check --profile prof/my-gpu.json
    python tools/compare_backends.py run --profile prof/my-gpu.json
See docs/TESTING.md for usage, and docs/SPEED.md for the workloads, timing boundaries and results.
"""
import argparse
import hashlib
import json
import os
import platform
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench
import comfy_env

ROOT = Path(comfy_env.REPO)
INSTALL = ROOT / "ref" / "compare"
REV = "b1236404b5548be324833da7504bf4152eface82"
UPSTREAM = "https://github.com/Comfy-Org/ComfyUI.git"
SERVER = ROOT / "target" / "release" / ("comfy-server.exe" if os.name == "nt" else "comfy-server")
CASES = {
    "anima": bench.CASES["anima"],
    "anima-int8": bench.CASES["anima"],
    "krea": bench.Case("krea", 1024, 8, "euler", "simple", 6144, "krea2_turbo_int8_convrot",
                       "qwen3vl_4b", "qwen_image_vae"),
    "ideogram": bench.CASES["ideogram"],
    "moss": bench.CASES["moss"],
}
# ComfyUI runs Anima's bf16 file in 16 bits, but Rust quantizes it to int8. Here ComfyUI gets an int8 file of the same
# model. Rust can't load that one, as it leaves some of the blocks' projections in bf16.
COMFY_DIT = {"anima-int8": "anima-turbo-v1.2-int8convrot"}
CLIP = {"anima": "stable_diffusion", "anima-int8": "stable_diffusion", "krea": "krea2", "ideogram": "ideogram4", "moss": "moss_image"}
ROLES = {"dit": "diffusion_models", "te": "text_encoders", "vae": "vae"}
COLORS = ("white", "blue", "red", "gold", "green", "black", "pink", "silver", "orange", "yellow", "teal", "purple")
FLAGS = ["--disable-all-custom-nodes", "--offline", "--disable-assets", "--use-ck-attention", "--fast"]


def python_in(folder):
    return folder / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def output(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def setup(folder):
    """Create an independent install, never change an existing checkout or model folder."""
    folder.mkdir(parents=True, exist_ok=False)
    repo = folder / "ComfyUI"
    py = python_in(folder)
    subprocess.run(["git", "init", repo], check=True)
    subprocess.run(["git", "-C", repo, "fetch", "--depth=1", UPSTREAM, REV], check=True)
    subprocess.run(["git", "-C", repo, "checkout", "--detach", "FETCH_HEAD"], check=True)
    subprocess.run([sys.executable, "-m", "venv", folder / "venv"], check=True)
    pip = [py, "-m", "pip"]
    subprocess.run([*pip, "install", "torch", "torchvision", "torchaudio",
                    "--extra-index-url", "https://download.pytorch.org/whl/cu130"], check=True)
    subprocess.run([*pip, "install", "-r", repo / "requirements.txt"], check=True)
    (folder / "packages.txt").write_text(output(*pip, "freeze") + "\n", encoding="utf-8")


def resolve(case, root):
    files = {}
    for role in ROLES:
        name = getattr(case, role) + ".safetensors"
        paths = [root / folder / name for folder in bench.FOLDERS[role]]
        path = next((p for p in paths if p.is_file()), None)
        if not path:
            raise ValueError(f"Missing {name} in {root}. Supply --models or MODELS_ROOT.")
        files[role] = path
    return files


def workflow(name, backend, index):
    case = CASES[name]
    dit = COMFY_DIT.get(name, case.dit) if backend == "comfy" else case.dit
    seed = 42 + index
    prompt = bench.PROMPT.replace("white lighthouse", COLORS[index] + " lighthouse")
    size = dict(width=case.size, height=case.size)
    latent = "EmptyFlux2LatentImage" if name in ("moss", "ideogram") else "EmptySD3LatentImage"

    def node(kind, **inputs):
        return dict(class_type=kind, inputs=inputs)

    graph = {
        "1": node("UNETLoader", unet_name=dit + ".safetensors", weight_dtype="default"),
        "2": node("CLIPLoader", clip_name=case.te + ".safetensors", type=CLIP[name], device="default"),
        "3": node("VAELoader", vae_name=case.vae + ".safetensors"),
        "4": node("CLIPTextEncode", clip=["2", 0], text=prompt),
        "5": node("ConditioningZeroOut", conditioning=["4", 0]),
        "6": node(latent, **size, batch_size=1),
        "8": node("VAEDecode", samples=["7", 0], vae=["3", 0]),
        "9": node("SaveImage", images=["8", 0], filename_prefix=f"coast_{index}"),
    }
    common = dict(model=["1", 0], positive=["4", 0], negative=["5", 0], latent_image=["6", 0], cfg=1.0)
    if name != "ideogram":
        graph["7"] = node("KSampler", **common, seed=seed, steps=case.steps, sampler_name=case.sampler,
                          scheduler=case.scheduler, denoise=1.0)
    elif backend == "comfy":
        graph["10"] = node("Ideogram4Scheduler", **size, steps=case.steps, mu=1.25, std=2.25, alpha=0.25)
        graph["11"] = node("KSamplerSelect", sampler_name=case.sampler)
        graph["7"] = node("SamplerCustom", **common, add_noise=True, noise_seed=seed, sampler=["11", 0], sigmas=["10", 0])
    else:
        graph["7"] = node("SwarmKSampler", **common, noise_seed=seed, steps=case.steps, sampler_name=case.sampler,
                          scheduler=case.scheduler, start_at_step=0, end_at_step=case.steps, add_noise="enable",
                          return_with_leftover_noise="disable", var_seed=0, var_seed_strength=0.0, sigma_min=-1.0,
                          sigma_max=-1.0, rho=7.0, previews="none", tile_sample=False, tile_size=1024)
    return graph


def request(url, payload=None):
    body = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as response:
            return json.load(response)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read(2048).decode(errors='replace')}") from e


def guard(proc, start_swap):
    if proc.poll() is not None:
        raise RuntimeError(f"server exited with status {proc.returncode}")
    if start_swap is not None:
        available = next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
                         if line.startswith("MemAvailable:"))
        swapped = bench.swap_out() - start_swap
        if available < 1024**2 or swapped > 2 * 1024**3:
            raise MemoryError(f"memory guard: {available / 1024**2:.2f} GiB RAM available (limit 1), "
                              f"{swapped / 1024**3:.2f} GiB of swap writes in this server session (limit 2)")


def native_env():
    env = os.environ.copy()
    cuda = env.get("CUDA_HOME") or env.get("CUDA_PATH")
    if cuda and sys.platform.startswith("linux"):
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [str(Path(cuda) / "lib64"), env.get("LD_LIBRARY_PATH")]))
    return env


@contextmanager
def server(args, backend, folder, files, case):
    # One model per server process, no other benchmark server resident during measurement.
    folder.mkdir()
    for d in ("output", "input", "temp", "user"):
        (folder / d).mkdir()
    if backend == "comfy" and "comfy_dit" in files:
        files = dict(files, dit=files["comfy_dit"])
    config = folder / "paths.yaml"
    write(config, {"bench": {key: str(files[r].parent) for r, key in ROLES.items()}})
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    common = ["--listen", "127.0.0.1", "--port", str(port), "--extra-model-paths-config", config]
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1")
    if backend == "comfy":
        cmd = [python_in(args.install), "-u", args.install / "ComfyUI/main.py", *common,
               "--output-directory", folder / "output", "--input-directory", folder / "input",
               "--temp-directory", folder / "temp", "--user-directory", folder / "user", *FLAGS]
        marker = "Using Comfy Kitchen attention"
    else:
        env = native_env()
        cmd = [SERVER, "--engine", "native", *common, "--output-dir", folder / "output",
               "--input-dir", folder / "input", "--temp-dir", folder / "temp",
               "--max-pinned-ram", str(case.pin_mib), "--gpu-profile", args.profile]
        marker = "INT8 tile overrides on"
    write(folder / "command.json", list(map(str, cmd)))
    path = folder / "server.log"
    swap = bench.swap_out()
    with path.open("wb") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=folder, env=env)
        try:
            deadline = time.monotonic() + 180
            while True:
                guard(proc, swap)
                try:
                    stats = request(url + "/system_stats")
                    break
                except (urllib.error.URLError, ConnectionError, TimeoutError):
                    if time.monotonic() > deadline:
                        raise TimeoutError("startup timeout")
                    time.sleep(0.25)
            write(folder / "system.json", stats)
            if marker not in path.read_text(encoding="utf-8", errors="replace"):
                raise RuntimeError(f"missing startup confirmation: {marker}")
            yield url, lambda: guard(proc, swap)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def validate_graph(url, graph):
    for spec in graph.values():
        kind = spec["class_type"]
        schema = request(url + "/object_info/" + kind)[kind]["input"]
        required = schema.get("required", {})
        missing = required.keys() - spec["inputs"].keys()
        if missing:
            raise ValueError(f"{kind} missing {missing}")
        for key, value in spec["inputs"].items():
            field = (required | schema.get("optional", {}))[key]
            options = field[0] if isinstance(field[0], list) else field[1].get("options") if len(field) > 1 else None
            if options is not None and value not in options:
                raise ValueError(f"{kind}.{key} unavailable: {value}")


def generate(url, graph, check, timeout):
    payload = {"client_id": str(uuid.uuid4()), "prompt": graph}
    check()
    start = time.perf_counter()
    pid = request(url + "/prompt", payload)["prompt_id"]
    while True:
        check()
        row = request(url + "/history/" + pid).get(pid)
        elapsed = time.perf_counter() - start
        if elapsed > timeout:
            raise TimeoutError(f"generation exceeded {timeout}s")
        if row is not None:
            status = row["status"]
            if not status.get("completed") or status.get("status_str") != "success":
                raise RuntimeError(str(status.get("messages", status))[-1500:])
            images = row["outputs"]["9"]["images"]
            if len(images) != 1 or images[0]["type"] != "output":
                raise RuntimeError("expected one saved image")
            return elapsed, images[0]["filename"]
        time.sleep(0.025)


def verify_images(folder, rows, size):
    from PIL import Image
    seen = set()
    for row in rows:
        path = folder / "output" / row["filename"]
        if path.resolve().parent != (folder / "output").resolve():
            raise ValueError("unexpected output location")
        with Image.open(path) as im:
            im.load()
            if im.format != "PNG" or im.size != (size, size):
                raise ValueError(f"unexpected output: {im.format}, {im.size}")
            rgb = im.convert("RGB")
            if max(hi - lo for lo, hi in rgb.getextrema()) < 2:
                raise ValueError("blank output")
            digest = hashlib.sha256(rgb.tobytes()).hexdigest()
            if digest in seen:
                raise ValueError("duplicate pixel data across different prompts and seeds")
            seen.add(digest)
            row["pixels_sha256"] = digest


def step_seconds(log, steps):
    """Each image's median seconds per step from a server log, from the third step on.

    ComfyUI queues work ahead of the GPU, so its first two steps read fast, and so does the average it prints last.
    """
    images, times, done = [], [], False
    for bar, total, rate, unit, evaluation, ms in re.findall(
            r"(\d+)/(\d+) \[[^\]\r\n]*?([\d.]+)(it/s|s/it)[^\]\r\n]*\]|^evaluation (\d+) sigma \S+: (\d+) ms", log, re.M):
        if bar and int(total) != steps:
            continue
        i = int(bar or evaluation)
        if i < steps:
            done = False
        if done:
            continue
        if i >= 3:
            times.append(int(ms) / 1000 if ms else float(rate) if unit == "s/it" else 1 / float(rate))
        if i == steps:
            images.append(median(times))
            times, done = [], True
    return images


def measure(args, name, backend, folder, files):
    print(f"{name} / {backend}: starting", flush=True)
    rows = []
    case = CASES[name]
    with server(args, backend, folder, files, case) as (url, check):
        validate_graph(url, workflow(name, backend, 0))
        if args.command == "check":
            print("  startup and graph schema OK", flush=True)
            return
        with bench.monitor(folder / "gpu.csv"):
            for i in range(args.warmups + args.runs):
                graph = workflow(name, backend, i)
                write(folder / f"prompt-{i}.json", graph)
                phase = "warmup" if i < args.warmups else "timed"
                before = bench.swap_out()
                seconds, filename = generate(url, graph, check, args.timeout)
                check()
                rows.append(dict(phase=phase, seed=42+i, prompt=graph["4"]["inputs"]["text"], seconds=seconds,
                                 filename=filename, swap_bytes=None if before is None else bench.swap_out() - before))
                write(folder / "samples.json", rows)
                print(f"  {phase} seed {42+i}: {seconds:.3f} s", flush=True)
    verify_images(folder, rows, case.size)
    speeds = step_seconds((folder / "server.log").read_text(encoding="utf-8", errors="replace"), case.steps)
    if len(speeds) != len(rows):
        raise ValueError(f"expected step times for {len(rows)} images in server.log, got {len(speeds)}")
    for row, speed in zip(rows, speeds):
        row["step_s"] = round(speed, 4)
    write(folder / "samples.json", rows)
    write(folder / "gpu.json", bench.gpu_stats(folder / "gpu.csv"))
    return rows


def summarize(pairs, runs):
    times, steps = {}, {}
    keys = None
    for backend in ("comfy", "rust"):
        samples = [row for row in pairs[backend] if row["phase"] == "timed"]
        current = [(row["seed"], row["prompt"]) for row in samples]
        if (len(samples) != runs or any(len(set(values)) != runs for values in zip(*current))
                or (keys is not None and current != keys)):
            raise ValueError("incomplete or unpaired measurements")
        keys = current
        times[backend] = [row["seconds"] for row in samples]
        steps[backend] = [row["step_s"] for row in samples]
    return totals(times, steps)


def totals(times, steps):
    comfy, rust = median(times["comfy"]), median(times["rust"])
    return dict(seconds=times, comfy_median_s=comfy, rust_median_s=rust, comfy_over_rust=comfy / rust,
                step_seconds=steps, comfy_step_s=median(steps["comfy"]), rust_step_s=median(steps["rust"]))


def rate(seconds):
    return f"{seconds:.2f} s/it ({1 / seconds:.2f} it/s)"


def report(folder, results):
    lines = ["| Case | Square size | Steps | ComfyUI median | Rust median | ComfyUI time / Rust time | "
             "ComfyUI step | Rust step |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, row in results.items():
        case = CASES[name]
        lines.append(f"| {name} | {case.size} | {case.steps} | {row['comfy_median_s']:.3f} s | "
                     f"{row['rust_median_s']:.3f} s | {row['comfy_over_rust']:.3f}× | "
                     f"{rate(row['comfy_step_s'])} | {rate(row['rust_step_s'])} |")
    write(folder / "results.json", results)
    (folder / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["setup", "check", "run"])
    ap.add_argument("--install", type=Path, default=INSTALL)
    ap.add_argument("--models", type=Path)
    ap.add_argument("--profile", type=Path, help="Existing local GPU calibration, otherwise benchmark this GPU first")
    ap.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    ap.add_argument("--first", choices=["comfy", "rust"], default="comfy", help="Order alternates between cases")
    ap.add_argument("--both-orders", action="store_true", help="Repeat each case in reverse order and pool the warm samples")
    ap.add_argument("--warmups", type=int, default=2)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--timeout", type=int, default=600, help="seconds per request")
    args = ap.parse_args()
    args.install = args.install.resolve()
    if args.command == "setup":
        setup(args.install)
        return
    if args.warmups < 1 or args.runs < 3 or args.warmups + args.runs > len(COLORS) or args.timeout <= 0:
        ap.error("need at least one warmup, three timed runs, at most 12 total and a positive timeout")
    if len(set(args.cases)) != len(args.cases):
        ap.error("repeated cases")
    py = python_in(args.install)
    if not py.exists():
        ap.error("run setup first")
    # Use the reference venv's Pillow to decode images after each server stops.
    if Path(sys.prefix).resolve() != (args.install / "venv").resolve():
        raise SystemExit(subprocess.call([py, *sys.argv]))
    if not SERVER.is_file():
        ap.error("build the native release server first")
    repo = args.install / "ComfyUI"
    if output("git", "-C", repo, "rev-parse", "HEAD") != REV or output("git", "-C", repo, "status", "--porcelain"):
        ap.error("reference checkout is not clean at the pinned revision")
    models = bench.models_root(args.models)
    inputs = {name: resolve(CASES[name], models) for name in args.cases}
    for name in inputs.keys() & COMFY_DIT.keys():
        inputs[name]["comfy_dit"] = resolve(CASES[name]._replace(dit=COMFY_DIT[name]), models)["dit"]
    folder = ROOT / "prof" / "compare" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    folder.mkdir(parents=True)
    print(f"Results under {folder}", flush=True)
    if args.profile:
        args.profile = args.profile.resolve(strict=True)
    else:
        args.profile = folder / "gpu-profile.json"
        subprocess.run([bench.CLI, "--benchmark-gpu", args.profile], check=True, env=native_env())
    write(folder / "profile.json", json.loads(args.profile.read_bytes()))
    (folder / "packages.txt").write_text(output(py, "-m", "pip", "freeze") + "\n", encoding="utf-8")
    order = ["comfy", "rust"] if args.first == "comfy" else ["rust", "comfy"]
    write(folder / "manifest.json", dict(command=args.command, comfy_commit=REV,
          rust_commit=output("git", "-C", ROOT, "rev-parse", "HEAD"), binary_sha256=bench.digest(SERVER),
          platform=platform.platform(), python=platform.python_version(), runs=args.runs, warmups=args.warmups,
          first=args.first, both_orders=args.both_orders, cases={n: CASES[n]._asdict() for n in args.cases},
          models={n: {key: [str(p), p.stat().st_size, p.stat().st_mtime_ns] for key, p in files.items()}
                  for n, files in inputs.items()}))
    results = {}
    for name, files in inputs.items():
        pooled, steps = {"comfy": [], "rust": []}, {"comfy": [], "rust": []}
        passes = [order, order[::-1]] if args.both_orders and args.command == "run" else [order]
        for index, sequence in enumerate(passes):
            pairs = {}
            for backend in sequence:
                work = folder / (f"{name}-{backend}" + ("-reverse" if index else ""))
                try:
                    pairs[backend] = measure(args, name, backend, work, files)
                except Exception as e:
                    write(folder / "failure.json", dict(case=name, backend=backend, error=str(e)))
                    raise RuntimeError(f"{name}/{backend} failed. See {work / 'server.log'}") from e
            if args.command == "run":
                summary = summarize(pairs, args.runs)
                for backend, seconds in summary["seconds"].items():
                    pooled[backend].extend(seconds)
                    steps[backend].extend(summary["step_seconds"][backend])
        if args.command == "run":
            results[name] = totals(pooled, steps)
            report(folder, results)
        order.reverse()


if __name__ == "__main__":
    main()
