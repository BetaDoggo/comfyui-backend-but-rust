"""Host-only regression tests for compare_backends.py."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import compare_backends as cb


class ComparisonTests(unittest.TestCase):
    def test_same_prompts_seeds_and_workloads(self):
        for name, case in cb.CASES.items():
            prompts, seeds = set(), set()
            for i in range(7):
                comfy, rust = (cb.workflow(name, b, i) for b in ("comfy", "rust"))
                if name == "ideogram":
                    custom = comfy.pop("7")["inputs"]
                    swarm = rust.pop("7")["inputs"]
                    schedule = comfy.pop("10")["inputs"]
                    self.assertEqual(schedule, dict(width=1024, height=1024, steps=12, mu=1.25, std=2.25, alpha=0.25))
                    self.assertEqual(swarm["scheduler"], "ideogram46")
                    self.assertEqual(swarm["steps"], schedule["steps"])
                    self.assertEqual(swarm["sampler_name"], comfy.pop("11")["inputs"]["sampler_name"])
                    for key in ("noise_seed", "cfg", "model", "positive", "negative", "latent_image"):
                        self.assertEqual(swarm[key], custom[key])
                    seeds.add(swarm["noise_seed"])
                else:
                    seeds.add(comfy["7"]["inputs"]["seed"])
                    self.assertEqual(comfy["7"]["inputs"]["steps"], case.steps)
                if name in cb.COMFY_DIT:
                    self.assertEqual(comfy["1"]["inputs"].pop("unet_name"), cb.COMFY_DIT[name] + ".safetensors")
                    self.assertEqual(rust["1"]["inputs"].pop("unet_name"), case.dit + ".safetensors")
                self.assertEqual(comfy, rust)
                prompts.add(comfy["4"]["inputs"]["text"])
                self.assertEqual(comfy["6"]["inputs"]["width"], case.size)
            self.assertEqual(len(prompts), 7)
            self.assertEqual(len(seeds), 7)

    def test_medians_keep_outliers_and_exclude_warmups(self):
        def rows(seconds):
            return [dict(phase="timed" if i else "warmup", seed=i, prompt=str(i), seconds=t, step_s=t / 10)
                    for i, t in enumerate(seconds)]
        pairs = dict(comfy=rows([101, 5, 80, 6]), rust=rows([300, 2, 4, 10]))
        result = cb.summarize(pairs, 3)
        self.assertEqual(result["seconds"]["comfy"], [5, 80, 6])
        self.assertEqual(result["comfy_over_rust"], 1.5)
        self.assertEqual((result["comfy_step_s"], result["rust_step_s"]), (0.6, 0.4))
        with self.assertRaises(ValueError):
            cb.summarize(pairs, 4)
        altered = copy.deepcopy(pairs)
        altered["rust"][2]["prompt"] = "different"
        with self.assertRaises(ValueError):
            cb.summarize(altered, 3)

    def test_step_times_skip_the_first_two_steps_and_comfyui_average(self):
        image = ("\r  0%|  | 0/4 [00:00<?, ?it/s,   Model Initializing ...  ]\r 25%|  | 1/4 [00:01<00:01,  9.00it/s,  Done  ]"
                 "\r 50%|  | 2/4 [00:01<00:01,  8.00it/s]\r 75%|  | 3/4 [00:03<00:02,  2.00s/it]"
                 "\r100%|  | 4/4 [00:05<00:00,  2.00it/s]\r100%|  | 4/4 [00:05<00:00,  7.00it/s]\n")
        self.assertEqual(cb.step_seconds(image * 2, 4), [1.25, 1.25])
        rust = "".join(f"evaluation {i} sigma 0.5: {ms} ms\n" for i, ms in enumerate((900, 800, 400, 500), 1))
        self.assertEqual(cb.step_seconds(rust * 2, 4), [0.45, 0.45])

    def test_failed_history_is_terminal(self):
        status = {"completed": False, "status_str": "error", "messages": ["out of memory"]}
        with patch.object(cb, "request", side_effect=[{"prompt_id": "x"}, {"x": {"status": status}}]):
            with self.assertRaisesRegex(RuntimeError, "out of memory"):
                cb.generate("http://localhost", {}, lambda: None, 30)

    def test_setup_never_overwrites_existing_folder(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(FileExistsError):
                cb.setup(Path(temp))

    def test_model_discovery_without_writes(self):
        root = cb.ROOT / "absent-benchmark-models"
        with self.assertRaises(ValueError):
            cb.resolve(cb.CASES["anima"], root)
        self.assertFalse(root.exists())


if __name__ == "__main__":
    unittest.main()
