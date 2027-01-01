"""Compare a dump of tools/flux_ref.py or tools/sd3_ref.py with the CLI's --dump: the relative error and cosine of every tensor both have.

usage: python flux_cmp.py <ref_dir>/dump.safetensors <ours>.safetensors
"""
import sys

from safetensors import safe_open

ref, ours = (safe_open(p, "pt") for p in sys.argv[1:3])
for name in sorted(set(ref.keys()) & set(ours.keys())):
    a, b = ref.get_tensor(name).double().flatten(), ours.get_tensor(name).double().flatten()
    if a.shape != b.shape:
        print(f"{name:10} {tuple(ref.get_tensor(name).shape)} against {tuple(ours.get_tensor(name).shape)}")
        continue
    print(f"{name:10} rel {((a - b).norm() / a.norm()).item():.5f}  cos {(a @ b / a.norm() / b.norm()).item():.6f}  std {a.std().item():.4f} {b.std().item():.4f}")
