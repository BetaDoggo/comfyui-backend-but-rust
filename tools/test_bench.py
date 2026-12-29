"""CPU-only tests for bench.py. Run with python tools/test_bench.py."""
from argparse import Namespace
import contextlib
import copy
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench


class BenchmarkTests(unittest.TestCase):
    def test_preflight_and_preset_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = Namespace(profile=False, runs=3, max_pinned_ram=None, fp16_shortcuts=None)
            with self.assertRaisesRegex(ValueError, "anima-turbo"):
                bench.prepare("anima", root, args)
            for role, folders in bench.FOLDERS.items():
                folder = root / folders[-1]
                folder.mkdir(parents=True)
                (folder / (getattr(bench.CASES["anima"], role) + ".safetensors")).touch()
            settings, files = bench.prepare("anima", root, args)
            self.assertEqual(set(files), {"dit", "te", "vae"})
            self.assertIn("4096", settings["flags"])
            args.max_pinned_ram = 0
            limited, _ = bench.prepare("anima", root, args)
            self.assertNotEqual(settings["flags"], limited["flags"])
            self.assertIn("0", limited["flags"])
            self.assertFalse(any("fp16-shortcut" in flag for flag in settings["flags"]))
            for enabled, flag in [(True, "--fp16-shortcuts"), (False, "--no-fp16-shortcuts")]:
                args.fp16_shortcuts = enabled
                override, _ = bench.prepare("anima", root, args)
                self.assertEqual([f for f in override["flags"] if "fp16-shortcut" in f], [flag])

    def test_timing_warnings_preserve_outliers(self):
        case = dict(first=dict(wall_s=10, sampling_s=2),
                    warm=[dict(wall_s=t, sampling_s=s) for t, s in [(4, 3), (12, 14), (4, 3)]])
        warnings = list(bench.warnings(case))
        self.assertTrue(any("timer skew" in warning for warning in warnings))
        self.assertTrue(any("10%" in warning for warning in warnings))
        self.assertEqual(len(case["warm"]), 3)

    def test_h3_edit_timings(self):
        lines = """text encoded in 12.34s, 1066 tokens
reference picture 1024x1024 encoded in 1440 ms
[prof] step: gpu 750 ms, wall 751 ms: fp4 610, stream 40 | host: pack 100
evaluation 1 sigma 1.0000: 751 ms
[prof] step: gpu 700 ms, wall 701 ms: fp4 611, stream 0 | host: pack 100
evaluation 2 sigma 0.5000: 701 ms
sampling 1.45s (726 ms/evaluation)
[h3 blocks] 12 of 50 units in VRAM (2480 MB), 38 streamed
[prof] tiles: gpu 100 ms, wall 101 ms: stream 20 | host: prep 1
decoded in 0.10s
""".splitlines(True)
        result = bench.parse_image(lines, 16.75, 2)
        self.assertEqual(result["resident_blocks"], "12/50")
        self.assertEqual(result["stream_wait_ms"], 40)
        self.assertEqual(result["steady_ms"], 701)
        self.assertEqual(result["prompt_ms"], 12340)
        self.assertEqual(result["reference_ms"], 1440)
        self.assertEqual(result["decode_ms"], 100)
        with self.assertRaises(ValueError):
            bench.parse_image(lines, 16.75, 3)
        with self.assertRaises(ValueError):
            bench.parse_image(lines + lines, 33.5, 2)

    def test_optional_telemetry(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gpu.csv"
            path.write_text("timestamp, index, name, driver, MHz, temp, memory\n"
                            "day, 0, test, v1, 1600, 45.5, 2000\n"
                            "day, 0, test, v1, 1800, [N/A], 2500\n")
            device = bench.gpu_stats(path)["0"]
            self.assertEqual(device["median_sm_mhz"], 1700)
            self.assertEqual(device["peak_temp_c"], 45.5)
            self.assertEqual(device["peak_used_mib"], 2500)

    def test_process_and_comparison(self):
        # Simulate the CLI with a disproportionately slow first sample and a warm outlier.
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            fake = directory / "fake.py"
            fake.write_text("""
from pathlib import Path
for i, seconds in enumerate([20, 1, 8, 2]):
    print("evaluation 1 sigma 1.0000: 900 ms")
    print("evaluation 2 sigma 0.5000: 100 ms")
    print(f"sampling {seconds}.00s (500 ms/evaluation)")
    print("[moss blocks] 28 of 42 units in VRAM (3027 MB), 14 streamed")
    print("10.50 GB streamed over PCIe")
    print("VAE decode 320 ms")
    Path(__file__).with_name(f"out_{i}.png").write_bytes(b"same")
    print(f"[{i}] saved out_{i}.png (seed 42)")
print("Peak pinned host RAM: 123.25 MiB of 4096 MiB")
""")
            (directory / "gpu.csv").touch()
            with patch.object(bench, "monitor", return_value=contextlib.nullcontext()), contextlib.redirect_stdout(io.StringIO()):
                case = bench.measure([sys.executable, str(fake)], directory, dict(runs=3, profile=False), 2)
        self.assertEqual(bench.metrics(case)["Warm sampling (s)"], 2)
        self.assertEqual(case["first"]["sampling_s"], 20)
        self.assertEqual(case["peak_pinned_mib"], 123.25)
        self.assertEqual(case["warm"][0]["streamed_gb"], 10.5)
        report = dict(version=1, binary_sha256="old", cuda_visible_devices=None, cases={"moss": case})
        other = copy.deepcopy(report)
        candidate = other["cases"]["moss"]
        candidate["warm"][0]["png_sha256"] = "changed"
        candidate["warm"][2]["sampling_s"] = 1.5
        with contextlib.redirect_stdout(io.StringIO()) as output:
            bench.compare(report, other)
        self.assertIn("-25.0%", output.getvalue())
        self.assertIn("CHANGED", output.getvalue())
        candidate["settings"]["profile"] = True
        with self.assertRaisesRegex(ValueError, "profile"):
            bench.compare(report, other)

    def test_failed_process_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "monitor", return_value=contextlib.nullcontext()):
            with self.assertRaisesRegex(ValueError, "exited with 3"):
                bench.measure([sys.executable, "-c", "raise SystemExit(3)"], Path(tmp), dict(profile=False, runs=1), 2)


if __name__ == "__main__":
    unittest.main()
