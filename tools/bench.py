"""Fixed workloads for the release diffusion CLI. See docs/TESTING.md.

    python tools/bench.py list
    python tools/bench.py run before anima moss
    python tools/bench.py run after anima moss
    python tools/bench.py compare before after
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comfy_env

ROOT = Path(comfy_env.REPO)
RESULTS = ROOT / "prof" / "bench"
CLI = ROOT / "target" / "release" / ("diffusion.exe" if os.name == "nt" else "diffusion")
PROMPT = "no humans, scenery, a white lighthouse on a rocky cliff above the ocean, sunset, waves, clouds, seascape"
EDIT = "no humans, scenery, paint broad red and white stripes on the lighthouse, keep the rocky cliff and ocean unchanged"


class Case(NamedTuple):
    mode: str
    size: int
    steps: int
    sampler: str
    scheduler: str
    pin_mib: int
    dit: str
    te: str
    vae: str


H3 = Case("h3-image", 1024, 6, "euler", "simple", 4096, "minimax_h3_image_pruned_nvfp4",
          "qwen3vl_32b_minimax_h3_nvfp4_awq", "minimax_h3_image_vae_fp16")
CASES = {
    "anima": Case("anima", 1024, 6, "er_sde", "simple", 4096, "anima-turbo-v1.2",
                  "qwen_3_06b_base", "qwen_image_vae"),
    "moss": Case("moss", 768, 8, "euler", "simple", 6144, "moss_image_base_int8_convrot",
                 "qwen3.5_9b_int8_convrot", "flux2-vae"),
    "ideogram": Case("ideogram", 1024, 12, "euler", "ideogram46", 6144, "ideogram_4.6_int8_convrot",
                     "qwen3vl_8b_int8_convrot", "flux2-vae"),
    "h3": H3,
    "h3-edit": H3,
}
FOLDERS = {
    "dit": ["diffusion_models", "Stable-Diffusion", "Stable-diffusion"],
    "te": ["clip", "text_encoders"],
    "vae": ["VAE", "VAE/Flux", "VAE/MiniMaxH3"],
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def models_root(given):
    if given:
        return given.resolve()
    if os.getenv("MODELS_ROOT"):
        return Path(comfy_env.models_root()).resolve()
    if os.getenv("SWARM_DIR"):
        return Path(comfy_env.swarm_dir()).resolve() / "Models"
    local = ROOT / "data" / "bench-models.txt"
    if local.is_file():
        return Path(local.read_text(encoding="utf-8").strip()).expanduser().resolve()
    return ROOT / "models"


def prepare(name, root, args):
    case = CASES[name]
    files, identity = {}, {}
    for role, folders in FOLDERS.items():
        stem = getattr(case, role)
        paths = [root / folder / (stem + ".safetensors") for folder in folders]
        path = next((p for p in paths if p.is_file()), None)
        if path is None:
            raise ValueError(f"{name} needs {stem}.safetensors under {root} in {', '.join(folders)}. Check --models.")
        # Don't read gigabytes of weights into the OS cache before measuring the first image.
        stat = path.stat()
        identity[role] = [path.name, stat.st_size, stat.st_mtime_ns]
        files[role] = str(path)
    if name == "h3-edit":
        if not args.image:
            raise ValueError("h3-edit needs --image pointing to the same scenery PNG for both builds")
        files["image"] = str(args.image.resolve())
        identity["image"] = digest(args.image)

    cap = case.pin_mib if args.max_pinned_ram is None else args.max_pinned_ram
    flags = ["--" + case.mode, "--width", str(case.size), "--height", str(case.size),
             "--steps", str(case.steps), "--sampler", case.sampler, "--scheduler", case.scheduler,
             "--cfg", "1", "--seed", "42", "--attention", "int8", "--threads", "1",
             "--max-pinned-ram", str(cap)]
    if args.fp16_shortcuts is not None:
        flags.append("--fp16-shortcuts" if args.fp16_shortcuts else "--no-fp16-shortcuts")
    settings = dict(flags=flags, files=identity, profile=args.profile, runs=args.runs,
                    prompt=EDIT if name == "h3-edit" else PROMPT)
    return settings, files


def swap_out():
    try:
        for line in Path("/proc/vmstat").read_text().splitlines():
            if line.startswith("pswpout "):
                return int(line.split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except OSError:
        pass
    return None


@contextmanager
def monitor(path):
    """Best-effort device-wide telemetry, out of the timed CLI's process."""
    fields = "timestamp,index,name,driver_version,clocks.current.sm,temperature.gpu,memory.used"
    with path.open("w", encoding="utf-8") as f:
        try:
            proc = subprocess.Popen(["nvidia-smi", "--query-gpu=" + fields, "--format=csv,nounits",
                                     "--loop-ms=1000"], stdout=f, stderr=subprocess.DEVNULL)
        except OSError:
            proc = None
        try:
            yield
        finally:
            if proc is not None:
                proc.terminate()
                proc.wait()


def gpu_stats(path):
    devices = {}
    with path.open(encoding="utf-8", errors="replace") as f:
        for row in csv.reader(f, skipinitialspace=True):
            if len(row) != 7 or not row[1].isdigit():
                continue
            _, index, name, driver, clock, temp, used = row
            gpu = devices.setdefault(index, dict(name=name, driver=driver, sm_mhz=[], temp_c=[], used_mib=[]))
            for key, value in zip(("sm_mhz", "temp_c", "used_mib"), (clock, temp, used)):
                if re.fullmatch(r"\d+(?:\.\d+)?", value):
                    gpu[key].append(float(value))
    for gpu in devices.values():
        for key, fn in (("sm_mhz", median), ("temp_c", max), ("used_mib", max)):
            values = gpu.pop(key)
            gpu[("median_" if fn == median else "peak_") + key] = fn(values) if values else None
    return devices


def parse_image(lines, elapsed, steps):
    """One prompt up to its saved PNG. Require complete timings, including the last evaluation."""
    text = "".join(lines)
    evaluations = re.findall(r"^evaluation (\d+) sigma \S+: (\d+) ms$", text, re.M)
    sampling = re.findall(r"^sampling ([\d.]+)s ", text, re.M)
    if len(sampling) != 1 or [int(i) for i, _ in evaluations] != list(range(1, steps + 1)):
        raise ValueError(f"expected one sampling time and {steps} evaluations, got {len(sampling)} and {len(evaluations)}")
    times = [int(t) for _, t in evaluations]
    result = dict(wall_s=round(elapsed, 4), sampling_s=float(sampling[0]), evaluations_ms=times,
                  steady_ms=round(median(times[1:]), 2))
    for key, pattern, factor in [
        ("prompt_ms", r"^text: .* in (\d+) ms", 1),
        ("prompt_ms", r"^text encoded in ([\d.]+)s", 1000),
        ("reference_ms", r"^reference picture .* encoded in (\d+) ms", 1),
        ("decode_ms", r"^VAE decode (\d+) ms", 1),
        ("decode_ms", r"^decoded in ([\d.]+)s", 1000),
        ("streamed_gb", r"^([\d.]+) GB streamed over PCIe", 1),
    ]:
        match = re.search(pattern, text, re.M)
        if match:
            result[key] = round(float(match[1]) * factor, 2)
    for resident, total in re.findall(r"^\[\S+ blocks\] (\d+) of (\d+) units in VRAM", text, re.M):
        result["resident_blocks"] = f"{resident}/{total}"
    waits = re.findall(r"^\[prof\] step: .*?\bstream (\d+)\b", text, re.M)
    if waits:
        result["stream_wait_ms"] = sum(map(int, waits))
    return result


def measure(cmd, directory, settings, steps):
    env = os.environ.copy()
    env.pop("PROFILE", None)
    if settings["profile"]:
        env["PROFILE"] = "1"
    log = directory / "cli.log"
    images, lines = [], []
    peak = None
    before = swap_out()
    with monitor(directory / "gpu.csv"), log.open("w", encoding="utf-8", buffering=1) as out:
        start = time.perf_counter()
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                              text=True, encoding="utf-8", errors="replace") as proc:
            try:
                for line in proc.stdout:
                    out.write(line)
                    lines.append(line)
                    if re.match(r"^(?:\[\d+\] )?saved .* \(seed 42\)", line):
                        now = time.perf_counter()
                        image = parse_image(lines, now - start, steps)
                        images.append(image)
                        print(f"  {'first' if len(images) == 1 else 'warm ' + str(len(images)-1)}"
                              f"   wall {image['wall_s']:.2f}s   sampling {image['sampling_s']:.2f}s"
                              f"   steady {image['steady_ms']:.0f} ms/eval", flush=True)
                        start, lines = now, []
                    elif match := re.match(r"^Peak pinned host RAM: ([\d.]+) MiB", line):
                        peak = float(match[1])
                if proc.wait():
                    raise ValueError(f"CLI exited with {proc.returncode}. See {log}\n{''.join(lines[-5:])}")
            except BaseException:
                if proc.poll() is None:
                    proc.kill()
                raise
    after = swap_out()
    if len(images) != settings["runs"] + 1:
        raise ValueError(f"missing image timings, see {log}")
    for i, image in enumerate(images):
        image["png_sha256"] = digest(directory / f"out_{i}.png")
    return dict(settings=settings, command=cmd, first=images[0], warm=images[1:],
                peak_pinned_mib=peak, gpus=gpu_stats(directory / "gpu.csv"),
                system_swap_out_mib=None if before is None or after is None else round((after - before) / 2**20, 2))


def metrics(case):
    return {
        "First image (s)": case["first"]["wall_s"],
        "First sampling (s)": case["first"]["sampling_s"],
        "Warm image (s)": median(r["wall_s"] for r in case["warm"]),
        "Warm sampling (s)": median(r["sampling_s"] for r in case["warm"]),
        "Steady eval (ms)": median(r["steady_ms"] for r in case["warm"]),
    }


def hashes(case):
    return {r["png_sha256"] for r in [case["first"], *case["warm"]]}


def conditions(case):
    warm = [r["wall_s"] for r in case["warm"]]
    blocks = sorted({r.get("resident_blocks", "?") for r in case["warm"]})
    parts = [f"warm range {min(warm):.2f}-{max(warm):.2f}s", f"resident {', '.join(blocks)}"]
    for key, label in (("peak_pinned_mib", "peak pinned"), ("system_swap_out_mib", "system swap writes")):
        if case[key] is not None:
            parts.append(f"{label} {case[key]:g} MiB")
    return ", ".join(parts)


def warnings(case):
    samples = case["warm"]
    if len(samples) < 3:
        yield "Fewer than three warm images. Use more runs to check repeatability."
    for key, metric in (("wall_s", "image"), ("sampling_s", "sampling")):
        times = [image[key] for image in samples]
        if max(times) - min(times) > 0.1 * median(times):
            yield f"Warm {metric} times vary by more than 10% of the median. Repeat on an idle system."
    if any(image["sampling_s"] > image["wall_s"] + 0.05 for image in [case["first"], *samples]):
        yield "GPU sampling exceeded wall time. Check the log for interruptions or timer skew."


def devices(case):
    return [(v["name"], v["driver"]) for v in case["gpus"].values()]


def label(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise argparse.ArgumentTypeError("use a run name like before or v1.2")
    return value


def run(args):
    names = args.cases or ["anima", "moss"]
    if len(set(names)) != len(names) or not set(names) <= CASES.keys():
        raise ValueError("choose distinct cases from " + ", ".join(CASES))
    if args.runs < 1 or (args.max_pinned_ram is not None and args.max_pinned_ram < 0):
        raise ValueError("--runs must be positive and --max-pinned-ram nonnegative")
    if bool(args.image) != ("h3-edit" in names):
        raise ValueError("use --image with h3-edit only")
    binary = args.binary.resolve(strict=True)
    root = models_root(args.models)
    jobs = {name: prepare(name, root, args) for name in names}
    dest = RESULTS / args.name
    if args.check:
        print(f"CLI: {binary}")
        for name, (_, files) in jobs.items():
            print(name, *files.values(), sep="\n  ")
        return
    if dest.exists():
        raise ValueError(f"{dest} already exists. Use a new run name.")
    dest.mkdir(parents=True)
    report = dict(version=1, created=datetime.now(timezone.utc).isoformat(), platform=platform.platform(),
                  binary_sha256=digest(binary), cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"), cases={})
    print(f"Saving {dest}", flush=True)
    for name, (settings, files) in jobs.items():
        folder = dest / name
        folder.mkdir()
        prompts = folder / "prompts.txt"
        prompts.write_text((settings["prompt"] + "\n") * (args.runs + 1), encoding="utf-8")
        cmd = [str(binary), *settings["flags"], "--prompt-file", str(prompts), "--out", str(folder / "out.png")]
        for key, path in files.items():
            cmd.extend(["--" + key, path])
        print(f"{name}   {CASES[name].size}x{CASES[name].size}, {CASES[name].steps} steps", flush=True)
        result = measure(cmd, folder, settings, CASES[name].steps)
        report["cases"][name] = result
        (dest / "partial.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("  " + "   ".join(f"{key} {value:.2f}" for key, value in metrics(result).items()))
        if len(hashes(result)) != 1:
            print("  WARNING: PNGs changed between repetitions")
        print("  " + conditions(result))
        for warning in warnings(result):
            print("  WARNING: " + warning)
    (dest / "partial.json").rename(dest / "report.json")


def compare(before, after):
    for report in (before, after):
        if report["version"] != 1 or not report["cases"]:
            raise ValueError("missing cases or unsupported report version")
    if list(before["cases"]) != list(after["cases"]):
        raise ValueError("case lists differ. Run the same cases in the same order for both builds.")
    for name, old in before["cases"].items():
        new = after["cases"][name]
        keys = old["settings"].keys() | new["settings"].keys()
        different = sorted(key for key in keys if old["settings"].get(key) != new["settings"].get(key))
        if different:
            raise ValueError(f"{name} differs in {', '.join(different)}. Use identical workloads.")
    if before["binary_sha256"] == after["binary_sha256"]:
        print("Same binary in both reports.")
    print(f"{'Case':<11} {'Metric':<19} {'Before':>9} {'After':>9} {'Time delta':>12}   (negative is faster)")
    for name, old in before["cases"].items():
        new = after["cases"][name]
        current = metrics(new)
        for key, a in metrics(old).items():
            b = current[key]
            delta = f"{(b / a - 1):+.1%}" if a else "n/a"
            print(f"{name:<11} {key:<19} {a:9.2f} {b:9.2f} {delta:>12}")
        status = "identical" if len(hashes(old) | hashes(new)) == 1 else "CHANGED"
        print(f"  PNGs: {status}")
        print("  Before  " + conditions(old))
        print("  After   " + conditions(new))

        for warning in sorted(set(warnings(old)) | set(warnings(new))):
            print("  WARNING: " + warning)
        if devices(old) != devices(new) or before["cuda_visible_devices"] != after["cuda_visible_devices"]:
            print("  WARNING: GPU, driver or CUDA visibility changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="show the fixed workloads")
    p = commands.add_parser("run", help="save the first image and repeated warm images")
    p.add_argument("name", type=label, help="new directory name under prof/bench")
    p.add_argument("cases", nargs="*", help="default: anima moss. See list for available names")
    p.add_argument("--binary", type=Path, default=CLI, help="release diffusion executable")
    p.add_argument("--models", type=Path, help="override MODELS_ROOT")
    p.add_argument("--runs", type=int, default=3, help="warm images after the first (default 3)")
    p.add_argument("--image", type=Path, help="fixed lighthouse PNG for h3-edit")
    p.add_argument("--max-pinned-ram", type=int, metavar="MIB", help="override each preset's pin cap")
    precision = p.add_mutually_exclusive_group()
    precision.add_argument("--fp16-shortcuts", "--fp16-shortcut", action="store_true", default=None,
                           help="enable fp16 shortcuts for all cases (automatic on Turing)")
    precision.add_argument("--no-fp16-shortcuts", dest="fp16_shortcuts", action="store_false",
                           help="disable fp16 shortcuts for all cases")
    p.add_argument("--profile", action="store_true", help="enable PROFILE=1 for detailed stage timings")
    p.add_argument("--check", action="store_true", help="resolve files without running the engine")
    p = commands.add_parser("compare", help="compare two completed runs without loading the models")
    p.add_argument("before", type=label)
    p.add_argument("after", type=label)
    args = parser.parse_args()
    try:
        if args.command == "list":
            for name, case in CASES.items():
                print(f"{name:10} {case.size:4}x{case.size} {case.steps:2} steps  {case.pin_mib:5} MiB pinned cap  {case.dit}")
        elif args.command == "run":
            run(args)
        else:
            compare(*(json.loads((RESULTS / name / "report.json").read_text(encoding="utf-8"))
                      for name in (args.before, args.after)))
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Benchmark error: {exc}\n")


if __name__ == "__main__":
    main()
