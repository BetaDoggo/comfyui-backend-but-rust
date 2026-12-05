"""Compare csrc/spark_attn.cu's reblock order with Spark-H3's own on the same q and k.

Spark-H3 is github.com/zechengtang/Spark-H3 at 916ee61. Point SPARK_H3 at a checkout of it, and run with a Python that
has CUDA PyTorch and Triton, such as SwarmUI's python_embeded:

    python -I tools/spark_reblock_ref.py make <dir>      # writes q.bin, k.bin, grid.txt and Spark-H3's ref_perm.bin
    set SPARK_REF=<dir> && cargo test --release -p diffusion --lib spark_reblock_dump -- --ignored
    python -I tools/spark_reblock_ref.py compare <dir>   # how far the engine's perm.bin is from ref_perm.bin

The keys have structure the tree can find: a few directions shared by regions of the video grid, plus noise.
"""

import os
import sys

import numpy as np
import torch

# frames, height and width in latent patches: 5760 rows, 90 blocks; SPARK_GRID="t h w" for another
GRID = tuple(map(int, os.environ.get("SPARK_GRID", "6 24 40").split()))
HEADS = 4
D = 128


def inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    t, h, w = GRID
    n = t * h * w
    tt, hh, ww = torch.meshgrid(torch.arange(t), torch.arange(h), torch.arange(w), indexing="ij")
    region = ((hh // 6) * 7 + (ww // 8) + tt * 3).flatten() % 11
    centres = torch.randn(HEADS, 11, D, generator=g)
    k = centres[:, region] * 1.5 + torch.randn(HEADS, n, D, generator=g)
    q = centres[:, (region + 1) % 11] + torch.randn(HEADS, n, D, generator=g)
    # [video, heads, D] bf16, as the engine's rows hold them
    return q.permute(1, 0, 2).bfloat16().contiguous(), k.permute(1, 0, 2).bfloat16().contiguous()


def make(out):
    sys.path.insert(0, os.environ.get("SPARK_H3") or sys.exit("set SPARK_H3 to a Spark-H3 checkout"))
    from h3_sparse_attention.processor import H3SparseAttentionConfig, PackedLayout, _Controller
    from h3_sparse_attention.spark_integration import _landmark_tree_v2_qk_block_permutations

    os.makedirs(out, exist_ok=True)
    q, k = inputs()
    n = q.shape[0]
    q.view(torch.int16).numpy().tofile(os.path.join(out, "q.bin"))
    k.view(torch.int16).numpy().tofile(os.path.join(out, "k.bin"))
    with open(os.path.join(out, "grid.txt"), "w", encoding="utf-8") as f:
        f.write(f"{GRID[0]} {GRID[1]} {GRID[2]} {HEADS}\n")
    # the ComfyUI node's settings: q_reuse_k is the API's q_from_k
    config = H3SparseAttentionConfig.spark(20, landmark_tree_v2_layout_reuse="q_from_k")
    ctl = _Controller(config)
    ident = torch.arange(n, device="cuda")
    layout = PackedLayout(permutation=ident, inverse_permutation=ident, grid=GRID, video_tokens=n, sequence_length=n,
                          video_positions=ident)
    qb, kb = q.cuda()[None], k.cuda()[None]  # BTHD
    _, _, perm, _, _, diag = _landmark_tree_v2_qk_block_permutations(ctl, qb, kb, layout)
    perm[0].to(torch.int32).cpu().numpy().tofile(os.path.join(out, "ref_perm.bin"))
    print("Spark-H3:", {x: diag[x] for x in ("layout_reuse", "m2_side", "distance", "order_mode", "num_excluded")})


def compare(out):
    t, h, w, heads = map(int, open(os.path.join(out, "grid.txt"), encoding="utf-8").read().split())
    n = t * h * w
    ref = np.fromfile(os.path.join(out, "ref_perm.bin"), np.int32).reshape(heads, n)
    got = np.fromfile(os.path.join(out, "perm.bin"), np.int32).reshape(heads, n)
    blocks = n // 64
    for hd in range(heads):
        same = (ref[hd] == got[hd]).mean()
        # the same rows in the same 64-row block, in any order within it
        rb = np.empty(n, np.int64)
        gb = np.empty(n, np.int64)
        rb[ref[hd]] = np.arange(n) // 64
        gb[got[hd]] = np.arange(n) // 64
        block = (rb == gb).mean()
        first = int(np.argmax(ref[hd] != got[hd])) if same < 1 else -1
        print(f"head {hd}: {same:.4f} same position, {block:.4f} same block of {blocks}, first difference at {first}")


if __name__ == "__main__":
    {"make": make, "compare": compare}[sys.argv[1]](sys.argv[2])
