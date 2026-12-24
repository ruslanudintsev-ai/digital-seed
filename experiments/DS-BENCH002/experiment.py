"""DS-BENCH002: isolated synthetic association scaling, CPU only."""
import argparse
import io
import json
import os
import pickle
import random
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from mixture import SparseMixture

SIZES = (10, 100, 1000, 10000)
SEEDS = (73100, 73101)
DEV = 73000
PASSES = 3
BATCH = 32
LIMIT = 25
TOTAL = 150
THRESHOLD = .95
METHODS = ("dictionary", "mixture", "transformer", "extra", "replay")


def world(n, seed):
    rng = random.Random(seed)
    keys = list(range(n))
    labels = list(range(n))
    rng.shuffle(keys)
    rng.shuffle(labels)
    truth = dict(zip(keys, labels))
    a, b = keys[:n//2], keys[n//2:]
    blocks = []
    for phase in (a, b):
        for _ in range(PASSES):
            order = phase.copy()
            rng.shuffle(order)
            blocks.append([(k, truth[k]) for k in order])
    return truth, a, b, blocks


class Dictionary:
    def __init__(self, n):
        self.rows = {}

    def learn(self, x, y):
        row = self.rows.setdefault(x, {})
        row[y] = row.get(y, 0) + 1

    def frozen(self, keys):
        return [max(self.rows.get(x, {0: 0}), key=self.rows.get(x, {0: 0}).get) for x in keys]

    def size(self):
        return {"serialized_bytes": len(pickle.dumps(self.rows, protocol=5)),
                "entries": sum(map(len, self.rows.values()))}


class Mixture:
    def __init__(self, n):
        self.m = SparseMixture(n, n)

    def learn(self, x, y):
        self.m.predict(x)
        self.m.feedback(y)

    def frozen(self, keys):
        out = []
        for x in keys:
            self.m.predict(x)
            out.append(self.m.prediction())
            self.m.pending = None
        return out

    def size(self):
        s = vars(self.m)
        return {"serialized_bytes": len(pickle.dumps(s, protocol=5)),
                "components": len(self.m.components), "internal_updates": self.m.updates,
                "stored_counts": sum(len(r[1]) for c in self.m.components
                                     for t in c.values() for r in t.values())}


class Transformer:
    def __init__(self, n, seed):
        import torch
        from torch import nn
        torch.manual_seed(seed)
        self.t = torch
        self.radix = __import__("math").ceil(n ** .5)
        radix = self.radix

        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.token = nn.Embedding(radix, 16)
                self.pos = nn.Parameter(torch.randn(2, 16) * .02)
                self.qkv = nn.Linear(16, 48)
                self.proj = nn.Linear(16, 16)
                self.n1 = nn.LayerNorm(16)
                self.n2 = nn.LayerNorm(16)
                self.ff = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 16))
                self.head = nn.Linear(16, n)
                self.register_buffer("mask", torch.ones(2, 2, dtype=torch.bool).triu(1))

            def forward(self, x):
                h = self.token(x) + self.pos
                q, k, v = self.qkv(h).reshape(-1, 2, 3, 2, 8).permute(2, 0, 3, 1, 4).unbind(0)
                att = ((q @ k.transpose(-2, -1)) / (8 ** .5)).masked_fill(self.mask, float("-inf")).softmax(-1)
                z = (att @ v).transpose(1, 2).reshape(-1, 2, 16)
                h = self.n1(h + self.proj(z))
                h = self.n2(h + self.ff(h))
                return self.head(h[:, -1])

        self.m = Block()
        self.opt = torch.optim.Adam(self.m.parameters(), lr=.01)
        self.steps = self.examples = 0

    def inputs(self, keys):
        return self.t.tensor([(x // self.radix, x % self.radix) for x in keys], dtype=self.t.long)

    def batch(self, pairs):
        if not pairs:
            return
        x = self.inputs([p[0] for p in pairs])
        y = self.t.tensor([p[1] for p in pairs], dtype=self.t.long)
        self.opt.zero_grad(set_to_none=True)
        self.t.nn.functional.cross_entropy(self.m(x), y).backward()
        self.opt.step()
        self.steps += 1
        self.examples += len(pairs)

    def frozen(self, keys):
        out = []
        with self.t.no_grad():
            for i in range(0, len(keys), 256):
                out.extend(self.m(self.inputs(keys[i:i+256])).argmax(-1).tolist())
        return out

    def size(self):
        buf = io.BytesIO()
        self.t.save({"model": self.m.state_dict(), "optimizer": self.opt.state_dict()}, buf)
        return {"serialized_bytes": buf.tell(), "parameters": sum(p.numel() for p in self.m.parameters()),
                "optimizer_steps": self.steps, "optimizer_examples": self.examples}


def rss():
    import psutil
    m = psutil.Process().memory_info()
    return getattr(m, "peak_wset", m.rss)


def worker(method, n, seed):
    start = time.perf_counter()
    cpu_start = time.process_time()
    before = rss()
    if method in ("transformer", "extra", "replay"):
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    imported = time.perf_counter()
    after = rss()
    truth, a, b, blocks = world(n, seed)
    model = Dictionary(n) if method == "dictionary" else Mixture(n) if method == "mixture" else Transformer(n, seed)
    replay_rng = random.Random(seed + 1000000)
    history = []
    wall = cpu = 0.
    examples = 0
    curve = []
    hits = {"A": None, "all": None}
    status = "complete"

    def accuracy(keys):
        return sum(y == truth[x] for x, y in zip(keys, model.frozen(keys))) / len(keys)

    for i, block in enumerate(blocks):
        for j in range(0, len(block), BATCH):
            if time.perf_counter() - start >= LIMIT:
                status = "censored"
                break
            batch = block[j:j+BATCH]
            w, c = time.perf_counter(), time.process_time()
            if isinstance(model, Transformer):
                model.batch(batch)
                if method == "extra" and examples > 0:
                    model.batch(batch)
                elif method == "replay" and history:
                    model.batch([history[replay_rng.randrange(len(history))] for _ in batch])
                if method == "replay":
                    history.extend(batch)
            else:
                for x, y in batch:
                    model.learn(x, y)
            wall += time.perf_counter() - w
            cpu += time.process_time() - c
            examples += len(batch)
        if status != "complete":
            break
        aa = accuracy(a)
        bb = accuracy(b) if i >= PASSES else None
        overall = accuracy(a+b) if i >= PASSES else None
        row = dict(block=i+1, observations=examples, A=aa, B=bb, all=overall,
                   train_wall_s=wall, train_cpu_s=cpu)
        curve.append(row)
        for label, value in (("A", aa), ("all", overall)):
            if hits[label] is None and value is not None and value >= THRESHOLD:
                hits[label] = dict(row)
        if time.perf_counter() - start >= LIMIT and i < len(blocks)-1:
            status = "censored"
            break
    size = model.size()
    if method == "replay":
        size["replay_buffer_bytes"] = len(pickle.dumps(history, protocol=5))
    return dict(method=method, n=n, seed=seed, status=status, observations=examples,
                curve=curve, hits=hits, state=size, train_wall_s=wall, train_cpu_s=cpu,
                import_wall_s=imported-start, rss_before_import_bytes=before,
                rss_after_import_bytes=after, peak_rss_bytes=rss(),
                process_wall_s=time.perf_counter()-start, process_cpu_s=time.process_time()-cpu_start)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--worker", nargs=3, metavar=("METHOD", "N", "SEED"))
    p.add_argument("--split", choices=("dev", "test"))
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.worker:
        method, n, seed = args.worker
        print(json.dumps(worker(method, int(n), int(seed))))
        return
    if not args.split or not args.output or args.output.exists():
        p.error("provide split and a new output path")
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    start = time.perf_counter()
    rows = []
    sizes = (10, 100) if args.split == "dev" else SIZES
    seeds = (DEV,) if args.split == "dev" else SEEDS
    for n in sizes:
        for seed in seeds:
            for method in METHODS:
                remaining = TOTAL - (time.perf_counter() - start)
                if remaining < 2:
                    rows.append(dict(n=n, seed=seed, method=method, status="not_run_budget"))
                    continue
                try:
                    proc = subprocess.run([sys.executable, __file__, "--worker", method, str(n), str(seed)],
                        capture_output=True, text=True, env=env, timeout=min(LIMIT+5, remaining))
                    if proc.returncode:
                        raise RuntimeError(proc.stderr[-2000:])
                    rows.append(json.loads(proc.stdout))
                except subprocess.TimeoutExpired:
                    rows.append(dict(n=n, seed=seed, method=method, status="censored_timeout"))
                print(n, seed, method, rows[-1]["status"], file=sys.stderr, flush=True)
                args.output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    args.output.write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

