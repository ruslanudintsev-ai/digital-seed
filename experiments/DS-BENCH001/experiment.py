"""Synthetic DS-BENCH001. Run from repository root with python."""
import argparse
import copy
import io
import json
import os
import pickle
import random
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
KEYS = [(a, b) for a in range(3) for b in range(3)]
DEV = range(61000, 61002)
TEST = range(62000, 62008)


def stream(seed):
    rng = random.Random(seed)
    labels = [0, 1, 2] * 3
    rng.shuffle(labels)
    keys = KEYS.copy()
    rng.shuffle(keys)
    truth = dict(zip(keys, labels))
    a, b = keys[:5], keys[5:]
    blocks = []
    for phase in (a, b):
        for _ in range(20):
            order = phase.copy()
            rng.shuffle(order)
            blocks.append([(k, truth[k]) for k in order])
    return truth, a, b, blocks


class Local:
    def __init__(self, seed):
        from digital_seed.local_mixture import LocalMixture
        self.m = LocalMixture()

    def predict(self, key):
        return self.m.predict(SimpleNamespace(a=key[0], b=key[1], z1=0, z2=0))

    def learn(self, y):
        self.m.feedback(y)

    def frozen(self, keys):
        out = []
        for key in keys:
            m = copy.deepcopy(self.m)
            p = m.predict(SimpleNamespace(a=key[0], b=key[1], z1=0, z2=0))
            out.append(max(range(3), key=p.__getitem__))
        return out

    def size(self):
        state = self.m.state()
        cells = sum(len(row) for c in self.m.components
                    for table in c.values() for row in table.values())
        return dict(serialized_bytes=len(pickle.dumps(state, protocol=5)),
                    components=len(self.m.components), updates=self.m.updates,
                    count_cells=cells, trainable_parameters=None)


class Counts:
    def __init__(self, seed):
        self.rows = {}
        self.key = None

    def predict(self, key):
        self.key = key
        row = self.rows.get(key, [0, 0, 0])
        total = sum(row) + 3
        return [(n + 1) / total for n in row]

    def learn(self, y):
        self.rows.setdefault(self.key, [0, 0, 0])[y] += 1
        self.key = None

    def frozen(self, keys):
        return [max(range(3), key=self.rows.get(k, [0, 0, 0]).__getitem__) for k in keys]

    def size(self):
        return dict(serialized_bytes=len(pickle.dumps(self.rows, protocol=5)),
                    count_cells=3 * len(self.rows), trainable_parameters=None)


class Transformer:
    def __init__(self, seed):
        import torch
        from torch import nn
        torch.manual_seed(seed)
        self.t = torch

        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.token = nn.Embedding(3, 16)
                self.pos = nn.Parameter(torch.zeros(2, 16))
                nn.init.normal_(self.pos, std=0.02)
                self.qkv = nn.Linear(16, 48)
                self.proj = nn.Linear(16, 16)
                self.n1 = nn.LayerNorm(16)
                self.n2 = nn.LayerNorm(16)
                self.ff = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 16))
                self.head = nn.Linear(16, 3)

            def forward(self, x):
                h = self.token(x) + self.pos
                q, k, v = self.qkv(h).reshape(-1, 2, 3, 2, 8).permute(2, 0, 3, 1, 4).unbind(0)
                scores = q @ k.transpose(-2, -1) / (8 ** 0.5)
                mask = torch.ones(2, 2, dtype=torch.bool).triu(1)
                att = scores.masked_fill(mask, float("-inf")).softmax(-1)
                z = (att @ v).transpose(1, 2).reshape(-1, 2, 16)
                h = self.n1(h + self.proj(z))
                h = self.n2(h + self.ff(h))
                return self.head(h[:, -1])

        self.m = Block()
        self.opt = torch.optim.Adam(self.m.parameters(), lr=0.01)
        self.x = None

    def predict(self, key):
        self.x = self.t.tensor([key], dtype=self.t.long)
        with self.t.no_grad():
            return self.m(self.x).softmax(-1)[0].tolist()

    def learn(self, y):
        self.opt.zero_grad(set_to_none=True)
        loss = self.t.nn.functional.cross_entropy(self.m(self.x), self.t.tensor([y]))
        loss.backward()
        self.opt.step()
        self.x = None

    def frozen(self, keys):
        with self.t.no_grad():
            return self.m(self.t.tensor(keys, dtype=self.t.long)).argmax(-1).tolist()

    def size(self):
        state = self.m.state_dict()
        buf = io.BytesIO()
        self.t.save({"model": state, "optimizer": self.opt.state_dict()}, buf)
        return dict(serialized_bytes=buf.tell(),
                    model_tensor_bytes=sum(v.numel() * v.element_size() for v in state.values()),
                    trainable_parameters=sum(p.numel() for p in self.m.parameters()))


def rss():
    import psutil
    info = psutil.Process().memory_info()
    return getattr(info, "peak_wset", info.rss)


def accuracy(model, keys, truth):
    pred = model.frozen(keys)
    return sum(p == truth[k] for p, k in zip(pred, keys)) / len(keys)


def life(name, seed):
    truth, a, b, blocks = stream(seed)
    model = {"local": Local, "counts": Counts, "transformer": Transformer}[name](seed)
    wall = cpu = 0.0
    n = correct = 0
    curve = []
    threshold = {"A": None, "all": None}
    for i, block in enumerate(blocks, 1):
        for key, y in block:
            w, c = time.perf_counter(), time.process_time()
            p = model.predict(key)
            model.learn(y)
            wall += time.perf_counter() - w
            cpu += time.process_time() - c
            correct += max(range(3), key=p.__getitem__) == y
            n += 1
        aa = accuracy(model, a, truth)
        bb = accuracy(model, b, truth) if i > 20 else None
        all_acc = accuracy(model, KEYS, truth) if i > 20 else None
        row = dict(block=i, examples=n, A=aa, B=bb, all=all_acc,
                   prequential=correct/n, train_wall_s=wall, train_cpu_s=cpu)
        curve.append(row)
        for label, value in (("A", aa), ("all", all_acc)):
            if threshold[label] is None and value is not None and value >= 0.95:
                threshold[label] = dict(examples=n, train_wall_s=wall, train_cpu_s=cpu)
    return dict(seed=seed, curve=curve, threshold=threshold, state=model.size(),
                train_wall_per_step_s=wall/n, train_cpu_per_step_s=cpu/n,
                random_expected=1/3, oracle=1.0)


def worker(name, split):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    start, cpu = time.perf_counter(), time.process_time()
    before = rss()
    if name == "transformer":
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    after = rss()
    imp_wall, imp_cpu = time.perf_counter()-start, time.process_time()-cpu
    rows = [life(name, seed) for seed in (DEV if split == "dev" else TEST)]
    return dict(method=name, import_wall_s=imp_wall, import_cpu_s=imp_cpu,
                rss_before_import_bytes=before, rss_after_import_bytes=after,
                peak_rss_bytes=rss(), process_wall_s=time.perf_counter()-start,
                process_cpu_s=time.process_time()-cpu, lives=rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["dev", "test"], required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--worker", choices=["local", "counts", "transformer"])
    args = p.parse_args()
    if args.worker:
        print(json.dumps(worker(args.worker, args.split)))
        return
    if not args.output or args.output.exists():
        p.error("output must be a new file")
    results = {}
    for name in ("local", "counts", "transformer"):
        raw = subprocess.check_output([sys.executable, __file__, "--split", args.split, "--worker", name], text=True)
        results[name] = json.loads(raw)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
