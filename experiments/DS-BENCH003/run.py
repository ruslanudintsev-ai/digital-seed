"""Isolated pixel benchmark. Run --dev, freeze, then --test."""
import os
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
import argparse
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone
import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location("e017", HERE.parent / "DS-E017-A" / "run.py")
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)
METHODS = ("temporal", "raw", "linear", "transformer", "extra", "replay")
NS = (1, 4, 16, 64, 256)
DEV, TEST = (84100,), (84200, 84201, 84202)

def utc():
    return datetime.now(timezone.utc).isoformat()

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def dump(p, x):
    p.write_text(json.dumps(x, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")

def pixels(rng, shape, held=False):
    return e.render(rng, shape, held=held)

def array(p):
    return np.asarray(p["rgb"], dtype=np.float32).reshape(-1) / 127.5 - 1

def stream(seed):
    r = np.random.default_rng(seed)
    order = r.permutation(3).tolist()
    tokens = ["opaque-" + str(v) for v in r.permutation(1000000)[:3]]
    labels = dict(zip(order, tokens))
    pairs = []
    for _ in range(128):
        s = int(r.integers(4))
        pairs.append((pixels(r, s), pixels(r, s)))
    train = {s: [pixels(r, s) for _ in range(256)] for s in order}
    probes = {(s, h): [pixels(r, s, h) for _ in range(32)]
              for s in range(4) for h in (False, True)}
    return order, labels, pairs, train, probes

def torch_setup():
    import torch
    from torch import nn
    torch.set_num_threads(1)
    return torch, nn

def network(torch, nn, linear):
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            if linear:
                self.head = nn.Linear(768, 3)
            else:
                self.patch = nn.Linear(48, 32)
                self.pos = nn.Parameter(torch.randn(1, 16, 32) * .02)
                self.block = nn.TransformerEncoderLayer(32, 4, 64, dropout=0,
                    batch_first=True, activation="gelu")
                self.head = nn.Linear(32, 3)
        def forward(self, x):
            if linear:
                return self.head(x), x
            x = x.reshape(-1, 4, 4, 4, 4, 3).permute(0, 1, 3, 2, 4, 5).reshape(-1, 16, 48)
            z = self.block(self.patch(x) + self.pos).mean(1)
            return self.head(z), z
    return Net()

class Model:
    def __init__(self, method, seed, pairs, history):
        self.method = method
        self.labels, self.images = [], []
        self.steps = 0
        self.t = self.opt = self.net = None
        if method == "temporal":
            self.c = e.Learner("temporal")
            if history:
                for a, b in pairs:
                    self.c.pair(a, b)
        elif method not in ("raw",):
            self.t, nn = torch_setup()
            self.t.manual_seed(seed)
            self.net = network(self.t, nn, method == "linear")
            self.opt = self.t.optim.Adam(self.net.parameters(), lr=.003)
            if history and method != "linear":
                # Paired, unlabeled contrastive learning on the identical frames.
                for i in range(0, len(pairs), 16):
                    a, b = zip(*pairs[i:i+16])
                    _, za = self.net(self.tensor(a))
                    _, zb = self.net(self.tensor(b))
                    za = nn.functional.normalize(za, dim=1)
                    zb = nn.functional.normalize(zb, dim=1)
                    loss = nn.functional.cross_entropy(za @ zb.T / .1, self.t.arange(len(a)))
                    self.opt.zero_grad()
                    loss.backward()
                    self.opt.step()
                    self.steps += 1

    def tensor(self, ps):
        return self.t.from_numpy(np.stack([array(p) for p in ps]))

    def learn(self, ps, token, rng):
        if token not in self.labels:
            self.labels.append(token)
        idx = self.labels.index(token)
        if self.method == "temporal":
            for p in ps:
                self.c.observe(p)
                self.c.feedback(token)
        elif self.net is not None:
            nn = self.t.nn
            def step(xs, ys):
                logits, _ = self.net(self.tensor(xs))
                loss = nn.functional.cross_entropy(logits[:, :len(self.labels)], self.t.tensor(ys))
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
                self.steps += 1
            step(ps, [idx] * len(ps))
            if self.method in ("extra", "replay"):
                if self.method == "replay" and self.images:
                    ids = rng.integers(len(self.images), size=len(ps))
                    step([self.images[j] for j in ids], [self.targets[j] for j in ids])
                else:
                    step(ps, [idx] * len(ps))
        if not hasattr(self, "targets"):
            self.targets = []
        self.images.extend(ps)
        self.targets.extend([idx] * len(ps))

    def predict(self, ps):
        if self.method == "temporal":
            x = np.stack([e.sensor(p) for p in ps])
            mem = np.stack([v for v, _ in self.c.examples])
            d = np.mean(((x[:, None] - mem[None]) @ self.c.basis)**2, axis=2)
            ix = d.argmin(1)
            return [self.c.examples[j][1] for j in ix], -d[np.arange(len(ix)), ix]
        if self.net is None:
            x = np.stack([array(p) for p in ps])
            m = np.stack([array(p) for p in self.images])
            d = np.mean((x[:, None] - m[None])**2, axis=2)
            ix = d.argmin(1)
            return [self.labels[self.targets[j]] for j in ix], -d[np.arange(len(ix)), ix]
        with self.t.no_grad():
            logits, z = self.net(self.tensor(ps))
            _, m = self.net(self.tensor(self.images))
            d = ((z[:, None] - m[None])**2).mean(2).min(1).values
            ix = logits[:, :len(self.labels)].argmax(1).tolist()
            return [self.labels[j] for j in ix], -d.numpy()

    def state(self):
        if self.net is None:
            s = self.c.snapshot() if self.method == "temporal" else []
            # Raw images are retained for neural rejection and raw NN.
            b = len(json.dumps(s).encode()) if self.method == "temporal" else len(self.images)*768
            return dict(parameters=0, bytes=b, steps=0)
        buf = io.BytesIO()
        self.t.save({"model": self.net.state_dict(), "optimizer": self.opt.state_dict()}, buf)
        return dict(parameters=sum(p.numel() for p in self.net.parameters()),
                    bytes=buf.tell() + len(self.images)*768*4, steps=self.steps)

def worker(method, history, seeds, thresholds=None):
    rows = []
    for seed in seeds:
        order, labels, pairs, train, probes = stream(seed)
        for n in NS:
            t0, c0 = time.perf_counter(), time.process_time()
            model = Model(method, seed, pairs, history)
            init_wall = time.perf_counter()-t0
            rng = np.random.default_rng(seed + 900)
            train_wall = train_cpu = 0.
            for stage, shape in enumerate(order):
                t0, c0 = time.perf_counter(), time.process_time()
                for i in range(0, n, 16):
                    model.learn(train[shape][i:min(i+16, n)], labels[shape], rng)
                train_wall += time.perf_counter()-t0
                train_cpu += time.process_time()-c0
                if stage == 1:
                    continue
                key = f"{n}:{stage}"
                known = order[:stage+1]
                unknown = [s for s in range(4) if s not in known]
                predictions = {}
                t0, c0 = time.perf_counter(), time.process_time()
                for h in (False, True):
                    for s in known + unknown:
                        pred, score = model.predict(probes[s, h])
                        predictions[f"{s}:{int(h)}"] = [pred, score.tolist()]
                infer_wall, infer_cpu = time.perf_counter()-t0, time.process_time()-c0
                if thresholds is None:
                    rows.append(dict(seed=seed, key=key, known=known, unknown=unknown,
                        labels=labels, predictions=predictions))
                    continue
                threshold = thresholds[key]
                metrics = {}
                for h in (0, 1):
                    acc, cov = [], []
                    for s in known:
                        pred, scores = predictions[f"{s}:{h}"]
                        accept = np.asarray(scores) >= threshold
                        acc.append(float(np.mean(accept & (np.asarray(pred) == labels[s]))))
                        cov.append(float(np.mean(accept)))
                    fa = [float(np.mean(np.asarray(predictions[f"{s}:{h}"][1]) >= threshold)) for s in unknown]
                    metrics[str(h)] = dict(known=float(np.mean(acc)), coverage=float(np.mean(cov)),
                        abstention=1-float(np.mean(cov)), false_accept=float(np.mean(fa)),
                        first_class=acc[0])
                rows.append(dict(seed=seed, n=n, stage=stage, metrics=metrics, init_wall=init_wall,
                    train_wall=train_wall, train_cpu=train_cpu, infer_wall=infer_wall,
                    infer_cpu=infer_cpu, state=model.state(), rss_peak=psutil.Process().memory_info().peak_wset))
    return rows

def calibrate(rows):
    out = {}
    for key in sorted({r["key"] for r in rows}):
        k, u = [], []
        for row in rows:
            if row["key"] != key:
                continue
            for s in row["known"] + row["unknown"]:
                pred, scores = row["predictions"][f"{s}:1"]
                for p, v in zip(pred, scores):
                    if s in row["known"]:
                        k.append((v, p == row["labels"][str(s)]))
                    else:
                        u.append(v)
        candidates = sorted(set(v for v, _ in k) | set(u))
        out[key] = max(candidates, key=lambda t: (
            sum(ok and v >= t for v, ok in k)/len(k) + sum(v < t for v in u)/len(u), t))
    return out

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dev", action="store_true")
    p.add_argument("--test", action="store_true")
    p.add_argument("--worker", choices=METHODS)
    p.add_argument("--history", type=int)
    p.add_argument("--split", choices=("dev", "test"))
    a = p.parse_args()
    if a.worker:
        th = None
        if a.split == "test":
            th = json.loads((HERE / "thresholds.json").read_text())[f"{a.worker}:{a.history}"]
        print(json.dumps(worker(a.worker, bool(a.history), DEV if a.split == "dev" else TEST, th)))
        return
    if a.dev == a.test:
        p.error("choose --dev or --test")
    target = HERE / ("thresholds.json" if a.dev else "results.json")
    if target.exists():
        raise SystemExit("output exists; preserve frozen results")
    start = time.monotonic()
    if a.test:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        inputs = {str(p.relative_to(ROOT)): sha(p) for p in
                  (Path(__file__), HERE/"PROTOCOL.md", HERE/"thresholds.json", HERE/"test_bench.py",
                   HERE.parent/"DS-E017-A"/"run.py")}
        dump(HERE/"execution-start.json", dict(utc=utc(), git=head, inputs=inputs, seeds=TEST))
    result = {}
    for method in METHODS:
        for hist in (0, 1):
            remaining = 300 - (time.monotonic()-start)
            if remaining <= 0:
                raise SystemExit("300s budget exhausted")
            cmd = [sys.executable, str(Path(__file__)), "--worker", method, "--history", str(hist),
                   "--split", "dev" if a.dev else "test"]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=min(remaining, 90), check=True)
            data = json.loads(proc.stdout)
            result[f"{method}:{hist}"] = calibrate(data) if a.dev else data
    dump(target, result)
    if a.test:
        dump(HERE/"end.json", dict(utc=utc(), results_sha256=sha(target),
             start_sha256=sha(HERE/"execution-start.json"), wall=time.monotonic()-start))

if __name__ == "__main__":
    main()
