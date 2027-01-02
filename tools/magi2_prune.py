"""Cut MAGI-2's mixture of experts down to one fixed set, and write the file the engine loads (about 14 GB), or to a smaller
mixture (about 24 GB with 32 experts a head).

MAGI-2 routes every token to 8 of 256 experts in each of the 16 heads of its 36 mixture layers. This keeps exactly 8
experts a head, so the router has nothing left to choose: every token of every pass uses the same ones, and the model's
482B weights become the 27B or so that one token of the full model uses. The router's rows for those 8 stay, because they
still weigh the experts against each other.

Which 8 is in tools/magi2_experts.json. They were found a layer at a time: the model as pruned so far ran on a few prompts
and noise levels, the source's own router was asked which experts it would give each token, and the 8 with the largest
share of the routing were kept before going on to the next layer. Tokens of the picture count for 70% of that share, those
of the sound and the text for 15% each. Only the routers of the whole model are needed for this, not its experts.

    python tools/magi2_prune.py <out.safetensors> [--source <folder or Hugging Face repo path>] [--experts <file>]
        [--base <file>] [--layers N]

With `--experts tools/magi2_experts_32.json` it keeps 32 a head, and every token is routed to 8 of those. They are the
experts that matter most by the measurement behind Alissonerdx/MAGI-2-ComfyUI's per-expert versions, which store each
head's experts in that order, less the ones the default source lacks. `--base` takes everything but the experts from a file
that this tool wrote before, so that only the experts are fetched.

The source is a sharded QTIP folder, by default JonathanColetti/MAGI-2-ComfyUI-Turbo's `magi2_lite25`, which already
lacks the quarter of the experts that mattered least to its author's prompts. From Hugging Face only the bytes of the
tensors that are kept are fetched, never a whole shard. Weights are copied as stored, nothing is quantized again. Needs
only numpy. The output appears under its name once it's complete; an interrupted run leaves a `.part` file and starts over.

What the file holds, under the original names:
  * `mlp.moe_mlp.*`: 128 rows (16 heads x 8 experts), or 16 x 32, where the source has 16 x N. QTIP codes, 2 or 1.5 bits a weight.
  * everything else: 4-bit codes with a codebook, or F32, as shipped.
  * metadata: `magi2` (the format version), `kept_experts` (each layer's kept rows in the source), the source's licence
    notice.

MAGI-2 is under the MAGI Model Community License: non-commercial use only, and a copy that is passed on needs the
licence, its NOTICE and a note that it was modified.
"""

import argparse
import http.client
import json
import os
import struct
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

import numpy as np

# one fixed set of 8 a head, or more to route among
FORMAT, ROUTED = "magi2-one-set-v1", "magi2-routed-v1"
HEADS, CHOSEN = 16, 8
SOURCE = "JonathanColetti/MAGI-2-ComfyUI-Turbo/diffusion_models/magi2_lite25"
NOTICE = ("A modification based on the MAGI model: {} experts a head are kept, the other weights are unchanged. The MAGI model is "
          "released under the MAGI Model Community License Agreement. Copyright (c) 2026 SANDAI PTE. LIMITED. All rights reserved.")
WORKERS = 24
# ranges closer than this are read together
GAP = 64 * 1024


class Remote:
    """Byte ranges of one file on Hugging Face, over connections that stay open."""

    local = threading.local()

    def __init__(self, repo, path):
        self.first = f"https://huggingface.co/{repo}/resolve/main/{urllib.parse.quote(path)}"
        self.url = None
        self.lock = threading.Lock()

    def _get(self, url, headers):
        u = urllib.parse.urlsplit(url)
        kept = getattr(self.local, "kept", None)
        if kept is None:
            kept = self.local.kept = {}
        c = kept.get(u.netloc) or http.client.HTTPSConnection(u.netloc, timeout=60)
        kept[u.netloc] = c
        try:
            c.request("GET", u.path + (f"?{u.query}" if u.query else ""), headers=headers)
            r = c.getresponse()
            return r.status, r.headers, r.read()
        except Exception:
            kept.pop(u.netloc).close()
            raise

    def _resolve(self, stale):
        """The storage server's address for the file, which Hugging Face signs for a while."""
        with self.lock:
            if self.url is None or self.url == stale:
                url = self.first
                for _ in range(5):
                    status, headers, _ = self._get(url, {"Range": "bytes=0-0"})
                    if status not in (301, 302, 303, 307, 308):
                        break
                    url = urllib.parse.urljoin(url, headers["Location"])
                if status not in (200, 206):
                    raise OSError(f"{self.first}: HTTP {status}")
                self.url = url
            return self.url

    def _retry(self, get):
        """`get()`'s bytes, asked for again after a dropped connection, a name lookup that failed or an expired address."""
        error = None
        for attempt in range(10):
            try:
                data, error = get()
                if error is None:
                    return data
            except (OSError, http.client.HTTPException) as e:
                error = e
            time.sleep(min(2**attempt * 0.25, 15))
        raise OSError(f"{self.first}: {error}")

    def read(self, a, b):
        def get():
            url = self._resolve(None)
            status, _, data = self._get(url, {"Range": f"bytes={a}-{b - 1}"})
            if status == 206 and len(data) == b - a:
                return data, None
            self._resolve(url)
            return None, f"HTTP {status}, {len(data)} bytes of {b - a}"

        return self._retry(get)

    def all(self):
        def get():
            status, _, data = self._get(self._resolve(None), {})
            return data, None if status == 200 else f"HTTP {status}"

        return self._retry(get)


class Local:
    def __init__(self, path):
        self.path = path

    def read(self, a, b):
        with open(self.path, "rb") as f:
            f.seek(a)
            data = f.read(b - a)
        if len(data) != b - a:
            raise OSError(f"{self.path} ends before byte {b}")
        return data

    def all(self):
        with open(self.path, "rb") as f:
            return f.read()


def opener(source):
    if os.path.isdir(source):
        return lambda name: Local(os.path.join(source, name))
    user, repo, folder = source.split("/", 2)
    return lambda name: Remote(f"{user}/{repo}", f"{folder}/{name}")


def header(f):
    n = struct.unpack("<Q", f.read(0, 8))[0]
    h = json.loads(f.read(8, 8 + n))
    return {k: (v["dtype"], v["shape"], 8 + n + v["data_offsets"][0], 8 + n + v["data_offsets"][1]) for k, v in h.items() if k != "__metadata__"}


def load_experts(path):
    """How many experts a head to keep, and each mixture layer's rows of them in the source's order. They only mean something
    for the source they were found in."""
    with open(path, encoding="utf-8") as f:
        rows = {int(k): v for k, v in json.load(f).items()}
    keep = len(next(iter(rows.values()))) // HEADS
    for layer, r in rows.items():
        if keep < CHOSEN or len(r) != HEADS * keep or r != sorted(set(r)):
            raise ValueError(f"{path}: layer {layer} needs {HEADS * max(keep, CHOSEN)} different rows in order")
    return keep, rows


def check(rows, count):
    """Whether `rows` are as many of each head's experts, out of `count` rows."""
    each, keep = count // HEADS, len(rows) // HEADS
    return count % HEADS == 0 and all(r // each == i // keep for i, r in enumerate(rows))


def runs(rows, size):
    """Byte ranges (start, end) that cover `rows` of `size` bytes, and where each row lies in them joined."""
    spans, at, total = [], [], 0
    for r in rows:
        a = int(r) * size
        if spans and a - spans[-1][1] <= GAP:
            total += a + size - spans[-1][1]
            spans[-1][1] = a + size
        else:
            spans.append([a, a + size])
            total += size
        at.append(total - size)
    return spans, at


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--source", default=SOURCE, help="a local folder, or user/repo/folder on Hugging Face")
    ap.add_argument("--experts", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "magi2_experts.json"),
                    help="the rows to keep in each layer; the list that comes with this tool is for the default source")
    ap.add_argument("--base", help="a file this tool wrote from the same source: everything but the experts is read from it")
    ap.add_argument("--layers", type=int, default=0, help="only the first N shards, to check the download: the file won't load")
    args = ap.parse_args()
    if os.path.exists(args.out):
        ap.error(f"{args.out} exists")
    keep, wanted = load_experts(args.experts)
    base, held = None, {}
    if args.base:
        base = Local(args.base)
        held = header(base)
        said = json.loads(base.read(8, 8 + struct.unpack("<Q", base.read(0, 8))[0]))["__metadata__"]
        if said.get("magi2") not in (FORMAT, ROUTED) or said.get("source") != args.source:
            ap.error(f"{args.base} isn't a file of this tool from {args.source}")
    open_shard = opener(args.source)
    index = json.loads(open_shard("model.safetensors.index.json").all())["weight_map"]
    shards = sorted(set(index.values()))
    if args.layers:
        shards = shards[: args.layers]

    with ThreadPoolExecutor(WORKERS) as pool:
        files = {s: open_shard(s) for s in shards}
        heads = dict(zip(shards, pool.map(lambda s: header(files[s]), shards)))
        kept = {}
        for s in shards:
            for k in heads[s]:
                if k.endswith("router.expert_bias"):
                    layer, count = int(k.split("layers.")[1].split(".")[0]), heads[s][k][1][0]
                    if layer not in wanted or not check(wanted[layer], count):
                        raise ValueError(f"{args.experts} doesn't fit layer {layer} of {args.source}, which has {count} rows")
                    kept[k.rsplit("router.", 1)[0]] = np.array(wanted[layer])

        # the plan: every tensor's place in the output and the ranges it's read from
        entries, plan, at = {}, [], 0
        # the settings of each quantized tensor have odd lengths: at the end, they leave the rest on multiples of 4 bytes
        order = [(s, name) for s in shards for name in sorted(heads[s], key=lambda n: heads[s][n][2])]
        order.sort(key=lambda sn: sn[1].endswith("comfy_quant"))
        for s, name in order:
            dtype, shape, a, b = heads[s][name]
            moe = name.rsplit("moe_mlp.", 1)[0] + "moe_mlp."
            rows = kept.get(moe) if "moe_mlp." in name and not name.endswith(("comfy_quant", "weight_codebook_qtip")) else None
            if rows is None:
                size, f = b - a, files[s]
                if base and name in held:
                    if held[name][:2] != (dtype, shape):
                        raise ValueError(f"{args.base}: {name} is {held[name][:2]}, not {(dtype, shape)}")
                    f, (a, b) = base, held[name][2:]
                # large tensors in pieces, so that the pool shares them
                step = 16 << 20
                for p in range(0, size, step):
                    plan.append((f, a + p, min(a + p + step, b), [(0, at + p, min(step, size - p))]))
            else:
                one = (b - a) // shape[0]
                if one * shape[0] != b - a or rows[-1] >= shape[0]:
                    raise ValueError(f"{name}: {shape} doesn't have one row per expert")
                spans, places = runs(rows, one)
                size, done, i = one * len(rows), 0, 0
                for x, y in spans:
                    parts = []
                    while i < len(rows) and places[i] < done + y - x:
                        parts.append((places[i] - done, at + i * one, one))
                        i += 1
                    plan.append((files[s], a + x, a + y, parts))
                    done += y - x
                shape = [len(rows), *shape[1:]]
            entries[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + size]}
            at += size
        layers = {k.split("layers.")[1].split(".")[0]: v.tolist() for k, v in kept.items()}
        meta = {"format": "pt", "magi2": FORMAT if keep == CHOSEN else ROUTED, "experts": str(keep), "source": args.source, "kept_experts": json.dumps(layers, separators=(",", ":")),
                "notice": NOTICE.format(keep)}
        text = json.dumps({"__metadata__": meta, **entries}, separators=(",", ":")).encode()
        text += b" " * (-(len(text) + 8) % 4096)
        start, need = 8 + len(text), sum(y - x for _, x, y, _ in plan)
        remote = sum(y - x for f, x, y, _ in plan if isinstance(f, Remote))
        print(f"{at / 1e9:.2f} GB to write, {need / 1e9:.2f} GB to read in {len(plan)} ranges, {remote / 1e9:.2f} GB of it from Hugging Face", flush=True)

        part = args.out + ".part"
        with open(part, "wb") as out:
            out.write(struct.pack("<Q", len(text)) + text)
            out.truncate(start + at)
            out.flush()
            fd, done, t0, said = out.fileno(), 0, time.time(), 0.0

            def fetch(job):
                f, x, y, parts = job
                data = memoryview(f.read(x, y))
                for src, dst, n in parts:
                    os.pwrite(fd, data[src : src + n], start + dst)
                return y - x

            for n in pool.map(fetch, plan):
                done += n
                if time.time() - said > 10:
                    said = time.time()
                    print(f"{done / 1e9:.2f} / {need / 1e9:.2f} GB, {done / 1e6 / (said - t0 + 1e-9):.0f} MB/s", flush=True)
            os.fsync(fd)
    os.replace(part, args.out)
    print(f"{args.out}: {(start + at) / 1e9:.2f} GB, {len(kept)} mixture layers, {keep} experts a head", flush=True)


if __name__ == "__main__":
    main()
