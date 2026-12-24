"""E016-C: robustness of the unchanged E016-B temporal learner."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location("e016b", ROOT / "experiments/DS-E016-B/run.py")
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)

METHODS = ("temporal", "shuffled", "whiten", "raw")
CONDITIONS = ("warm", "fresh", "unrelated")
REGIMES = {"reference": (0., 0.), "mixed-0": (.65, 0.),
           "mixed-25": (.65, .25), "mixed-50": (.65, .5), "mixed-100": (.65, 1.)}
SEEDS = tuple(range(98400, 98412))
DEV = 98300
BLOCK = b.REFRESH

def permutation(seed, block, n=BLOCK):
    # Independent of the world RNG and of episode ordering.
    rng = np.random.default_rng(np.random.SeedSequence([seed, block, 721]))
    while True:
        p = rng.permutation(n)
        if np.all(p != np.arange(n)):
            return p

class Shuffled(b.Learner):
    """Same covariance and NN; replace cross-products by within-block derangements."""
    def __init__(self, control_seed):
        super().__init__("temporal")
        self.control_seed = control_seed
        self.buffer = []

    def observe_pair(self, first, second, outcome=None):
        self.buffer.append((first.copy(), second.copy()))
        prediction = super().observe_pair(first, second, outcome)
        if len(self.buffer) == BLOCK:
            p = permutation(self.control_seed, self.pairs // BLOCK - 1)
            left = np.asarray([x for x, _ in self.buffer])
            right = np.asarray([y for _, y in self.buffer])
            correction = left[p].T @ right - left.T @ right
            self.stat += (correction + correction.T) * .5
            values, vectors = np.linalg.eigh(self.cov / self.pairs)
            whitening = (vectors * (values.clip(0) + .1) ** -.5) @ vectors.T
            _, directions = np.linalg.eigh(whitening @ self.stat @ whitening)
            self.basis = whitening @ directions[:, -b.R:]
            self.buffer.clear()
        return prediction

    def state(self):
        state = super().state()
        state["shuffle_seed"] = self.control_seed
        state["shuffle_buffer"] = [(x.tolist(), y.tolist()) for x, y in self.buffer]
        return state

def restore(state):
    base = b.Learner.restore(state)
    if "shuffle_seed" not in state:
        return base
    obj = Shuffled(state["shuffle_seed"])
    obj.__dict__.update(base.__dict__)
    obj.buffer = [(np.array(x), np.array(y)) for x, y in state["shuffle_buffer"]]
    return obj

class World(b.World):
    def __init__(self, seed, mixing):
        super().__init__(seed)
        rng = np.random.default_rng(np.random.SeedSequence([seed, 201]))
        tilt = rng.normal(size=(b.R, b.D-b.R)) / np.sqrt(b.D-b.R)
        self.noise = self.noise + mixing * self.signal @ tilt
        self.order_rng = np.random.default_rng(np.random.SeedSequence([seed, 202]))
        self.break_rng = np.random.default_rng(np.random.SeedSequence([seed, 203]))

    def stream(self, corruption):
        latent = []
        def pair(a, group):
            # Always draw the same random variables at every corruption level.
            alternatives = [v for v in group if v != a]
            other = int(self.break_rng.choice(alternatives))
            broken = self.break_rng.random() < corruption
            left = other if broken else a
            return (self.frame(left, int(self.rng.integers(0, 4))),
                    self.frame(a, int(self.rng.integers(0, 4)))), (left, a)
        passive = []
        for _ in range(16):
            for a in self.order_rng.permutation(16):
                frames, ids = pair(int(a), range(16))
                passive.append(frames)
                latent.append(ids)
        groups = [list(range(8)), list(range(8, 16)), list(range(16, 24))]
        labeled = []
        for group in groups:
            rounds = []
            for _ in range(4):
                rows = []
                for a in self.order_rng.permutation(group):
                    frames, _ = pair(int(a), group)
                    rows.append((frames, int(self.labels[a])))
                rounds.append(rows)
            labeled.append(rounds)
        probes = [[(self.frame(a, int(self.rng.integers(4, 6))), int(self.labels[a]))
                   for a in group for _ in range(8)] for group in groups]
        return (passive, labeled, probes), latent

def make_worlds(seed, regime):
    mixing, corruption = REGIMES[regime]
    world = World(seed, mixing)
    target, latent = world.stream(corruption)
    other = World(seed + 1000000, mixing)
    # Same sensor and background, independently generated causes and disjoint tokens.
    other.signal, other.noise, other.bg = world.signal, world.noise, world.bg
    other.labels = other.labels + 24
    prior, _ = other.stream(corruption)
    return target, prior, latent, world

def correlation(x, y):
    x, y = np.asarray(x), np.asarray(y)
    x, y = x - x.mean(axis=0), y - y.mean(axis=0)
    denom = np.sqrt(np.sum(x*x) * np.sum(y*y))
    return float(np.sum(x*y) / denom) if denom else 0.

def diagnostics(stream, latent, world, seed):
    frames = np.asarray(stream[0])
    ids = np.asarray(latent)
    order = np.concatenate([start + permutation(seed, start // BLOCK)
                            for start in range(0, len(ids), BLOCK)])
    left, right = world.z[ids[:, 0]], world.z[ids[:, 1]]
    return dict(latent_paired=correlation(left, right),
                latent_shuffled=correlation(left[order], right),
                sensor_paired=correlation(frames[:, 0], frames[:, 1]),
                sensor_shuffled=correlation(frames[order, 0], frames[:, 1]),
                mixing_overlap=float(np.linalg.norm(world.signal.T @ world.noise, "fro")))

def run_condition(method, condition, seed, target, prior):
    model = Shuffled(seed) if method == "shuffled" else b.Learner(method)
    wall, cpu = time.perf_counter(), time.process_time()
    latencies = []
    def score(probes):
        correct = 0
        for x, y in probes:
            t = time.perf_counter_ns()
            prediction = model.predict(x)
            latencies.append(time.perf_counter_ns() - t)
            correct += prediction == y
        return correct / len(probes)
    if condition != "fresh":
        source = target if condition == "warm" else prior
        for pair in source[0]:
            model.observe_pair(*pair)
        for group in source[1][:2]:
            for rows in group:
                for pair, label in rows:
                    model.observe_pair(*pair, label)
    retention_probes = (prior if condition == "unrelated" else target)[2][:2]
    before = [score(p) for p in retention_probes] if condition != "fresh" else None
    with tempfile.TemporaryDirectory(prefix="ds-e016c-") as temp:
        path = Path(temp) / "synthetic.json"
        state = model.state()
        b.dump(path, state)
        restored = restore(b.load(path))
        if restored.state() != state:
            raise AssertionError("checkpoint state mismatch")
        # Check continuation on copies without changing the actual trajectory.
        shadow = restore(state)
        pair, label = target[1][2][0][0]
        if (shadow.observe_pair(*pair, label) != restored.observe_pair(*pair, label)
                or shadow.state() != restored.state()):
            raise AssertionError("checkpoint continuation mismatch")
        model = restore(b.load(path))
    scores, retention = {}, {}
    for step in range(5):
        if step in b.ROUNDS:
            scores[str(step)] = score(target[2][2])
            if before is not None:
                retention[str(step)] = [score(p) for p in retention_probes]
        if step == 4:
            break
        for pair, label in target[1][2][step]:
            model.observe_pair(*pair, label)
    return dict(scores=scores, before=before, retention=retention, checkpoint=True,
                pairs=model.pairs, updates=model.updates, examples=len(model.examples),
                state_bytes=model.serialized_size(), cpu=time.process_time()-cpu,
                wall=time.perf_counter()-wall, latency_ns_mean=float(np.mean(latencies)),
                latency_ns_p95=float(np.percentile(latencies, 95)))

def worker(method, seeds):
    rows = []
    for seed in seeds:
        for regime in REGIMES:
            target, prior, latent, world = make_worlds(seed, regime)
            rows.append(dict(seed=seed, regime=regime,
                             diagnostics=diagnostics(target, latent, world, seed),
                             conditions={c: run_condition(method, c, seed, target, prior)
                                         for c in CONDITIONS}))
    return dict(method=method, rows=rows, peak_rss=b.peak_working_set())

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.dev == args.test:
        parser.error("select --dev or --test")
    seeds = (DEV,) if args.dev else SEEDS
    if args.test:
        if (HERE / "execution-start.json").exists():
            raise SystemExit("Test already started; preserve evidence")
        if b.git("status", "--porcelain", "--untracked-files=all"):
            raise SystemExit("Freeze and commit all inputs before testing")
        inputs = ["experiments/DS-E016-C/" + f for f in
                  ("run.py", "PROTOCOL.md", "test_experiment.py", "analyze.py")]
        inputs += ["experiments/DS-E016-B/run.py", "digital_seed/lifelong.py"]
        b.dump(HERE / "execution-start.json", dict(utc=b.utc(), head=b.git("rev-parse", "HEAD"),
               inputs={p: b.sha(ROOT / p) for p in inputs}, seeds=seeds,
               numpy=np.__version__, python=sys.version))
    result = {}
    for method in METHODS:
        output = subprocess.check_output([sys.executable, str(HERE / "run.py"), "_worker",
                                          method, ",".join(map(str, seeds))],
                                         cwd=ROOT, text=True, timeout=180)
        result[method] = json.loads(output)
    if args.dev:
        print("Development run complete", list(result))
    else:
        b.dump(HERE / "results.json", result)
        b.dump(HERE / "end.json", dict(utc=b.utc(), head=b.git("rev-parse", "HEAD"),
                                      results_sha256=b.sha(HERE / "results.json")))

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "_worker":
        print(json.dumps(worker(sys.argv[2], tuple(map(int, sys.argv[3].split(",")))),
                         allow_nan=False))
    else:
        main()
