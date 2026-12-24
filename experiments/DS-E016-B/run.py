"""DS-E016-B: bounded temporal subspace experiment. World metadata stays in evaluator."""
import os

# Bound native linear algebra before importing NumPy.
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from digital_seed.lifelong import peak_working_set

D, R = 32, 6
METHODS = ("temporal", "pca", "whiten", "raw", "lagged")
CONDITIONS = ("warm", "fresh", "unrelated")
SEEDS = tuple(range(96200, 96212))
DEV = 96100
ROUNDS = (0, 1, 2, 4)
REFRESH = 16


def utc():
    return datetime.now(timezone.utc).isoformat()


def dump(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                               allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


class World:
    """Evaluator only. Factors, group membership and labels never enter observe_pair."""
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        q, _ = np.linalg.qr(self.rng.normal(size=(D, D)))
        self.signal, self.noise = q[:, :R], q[:, R:]
        z = self.rng.normal(size=(24, R))
        self.z = z / np.linalg.norm(z, axis=1, keepdims=True) * np.sqrt(R)
        self.bg = self.rng.normal(size=(6, D-R))
        self.bg[:4] -= self.bg[:4].mean(axis=0)
        self.labels = self.rng.permutation(24)

    def frame(self, a, b):
        z = self.z[a] + self.rng.normal(0, .12, R)
        nuisance = 1.8 * self.bg[b] + self.rng.normal(0, 1.4, D-R)
        return self.signal @ z + self.noise @ nuisance

    def pair(self, a, held=False):
        bs = self.rng.integers(4, 6, size=2) if held else self.rng.integers(0, 4, size=2)
        return self.frame(a, bs[0]), self.frame(a, bs[1])

    def stream(self):
        order = self.rng.permutation(16)
        passive = [self.pair(int(a)) for _ in range(16) for a in order]
        groups = [list(range(0, 8)), list(range(8, 16)), list(range(16, 24))]
        labeled = []
        for group in groups:
            rows = []
            for _ in range(4):
                rows.append([(self.pair(int(a)), int(self.labels[a]))
                             for a in self.rng.permutation(group)])
            labeled.append(rows)
        probes = [[(self.pair(a, held=True)[1], int(self.labels[a]))
                   for a in group for _ in range(8)] for group in groups]
        return passive, labeled, probes


class Learner:
    """One persistent representation and one shared store of observed outcomes.

    Input is a pair of consecutive sensory frames and optional observed outcome.
    Prediction uses only the second frame before any update or outcome.
    """
    def __init__(self, method):
        self.method = method
        self.identity = str(uuid.uuid4())
        self.pairs = 0
        self.stat = np.zeros((D, D)) if method in ("temporal", "lagged", "pca") else None
        self.cov = np.zeros((D, D)) if method in ("temporal", "lagged", "whiten") else None
        self.basis = None if method == "raw" else np.eye(D) if method == "whiten" else np.eye(D)[:, :R]
        self.previous = None
        self.examples = []
        self.updates = 0

    def encode(self, x):
        return x if self.method == "raw" else x @ self.basis

    def predict(self, x):
        if not self.examples:
            return None
        q = self.encode(x)
        # Store sensory examples so all can be re-encoded as the basis changes.
        xs = np.asarray([row[0] for row in self.examples])
        zs = xs if self.method == "raw" else xs @ self.basis
        i = int(np.argmin(np.sum((zs-q)**2, axis=1)))
        return self.examples[i][1]

    def observe_pair(self, first, second, outcome=None):
        prediction = self.predict(second)
        if self.method == "pca":
            self.stat += np.outer(first, first) + np.outer(second, second)
            self.updates += 1
        elif self.method in ("temporal", "lagged", "whiten"):
            self.cov += (np.outer(first, first) + np.outer(second, second)) * .5
            left = first if self.method == "temporal" else self.previous
            if self.method == "whiten":
                left = None
                self.updates += 1
            if left is not None:
                cross = np.outer(left, second)
                self.stat += (cross + cross.T) * .5
                self.updates += 1
            self.previous = first.copy() if self.method == "lagged" else None
        self.pairs += 1
        if self.method != "raw" and self.pairs % REFRESH == 0:
            if self.method == "pca":
                _, vectors = np.linalg.eigh(self.stat)
                self.basis = vectors[:, -R:]
            else:
                values, vectors = np.linalg.eigh(self.cov / self.pairs)
                whitening = (vectors * (values.clip(0) + .1) ** -.5) @ vectors.T
                if self.method == "whiten":
                    self.basis = whitening
                else:
                    _, directions = np.linalg.eigh(whitening @ self.stat @ whitening)
                    self.basis = whitening @ directions[:, -R:]
        if outcome is not None:
            self.examples.append((second.copy(), int(outcome)))
        return prediction

    def state(self):
        return dict(version=1, method=self.method, identity=self.identity, pairs=self.pairs,
                    stat=None if self.stat is None else self.stat.tolist(),
                    cov=None if self.cov is None else self.cov.tolist(),
                    basis=None if self.basis is None else self.basis.tolist(),
                    previous=None if self.previous is None else self.previous.tolist(),
                    examples=[(x.tolist(), y) for x, y in self.examples], updates=self.updates)

    @classmethod
    def restore(cls, state):
        if state["version"] != 1:
            raise ValueError("unsupported state")
        obj = cls(state["method"])
        obj.identity, obj.pairs, obj.updates = state["identity"], state["pairs"], state["updates"]
        obj.stat = None if state["stat"] is None else np.array(state["stat"])
        obj.basis = None if state["basis"] is None else np.array(state["basis"])
        obj.cov = None if state["cov"] is None else np.array(state["cov"])
        obj.previous = None if state["previous"] is None else np.array(state["previous"])
        obj.examples = [(np.array(x), y) for x, y in state["examples"]]
        return obj

    def serialized_size(self):
        return len(json.dumps(self.state(), separators=(",", ":")).encode())


def score(model, probes):
    return sum(model.predict(x) == y for x, y in probes) / len(probes)


def external_probe(model, support, probes):
    """Phase-aware evaluator-only ridge readout, never installed in learner."""
    if not support:
        return None
    labels = sorted(set(y for _, y in support))
    x = np.asarray([model.encode(v) for v, _ in support])
    y = np.asarray([[float(label == target) for label in labels] for _, target in support])
    q = np.asarray([model.encode(v) for v, _ in probes])
    weights = np.linalg.solve(x @ x.T + np.eye(len(x)), y)
    predicted = np.asarray(labels)[np.argmax(q @ x.T @ weights, axis=1)]
    return float(np.mean(predicted == [v for _, v in probes]))


def run_condition(method, condition, seed, stream):
    passive, labeled, probes = stream
    model = Learner(method)
    wall, cpu = time.perf_counter(), time.process_time()
    if condition != "fresh":
        prior = stream if condition == "warm" else World(seed + 1000000).stream()
        for first, second in prior[0]:
            model.observe_pair(first, second)
        for group in prior[1][:2]:
            for rows in group:
                for pair, label in rows:
                    model.observe_pair(*pair, label)
    before = [score(model, p) for p in probes[:2]] if condition == "warm" else None
    # Actual disk checkpoint and reload, including temporal accumulator and memory.
    with tempfile.TemporaryDirectory(prefix="ds-e016b-") as temp:
        path = Path(temp) / "synthetic.json"
        state = model.state()
        dump(path, state)
        model = Learner.restore(load(path))
        if model.state() != state:
            raise AssertionError("checkpoint mismatch")
    support, scores, diagnostic, retention = [], {}, {}, {}
    for step in range(5):
        if step in ROUNDS:
            scores[str(step)] = score(model, probes[2])
            diagnostic[str(step)] = external_probe(model, support, probes[2])
            if condition == "warm":
                retention[str(step)] = [score(model, p) for p in probes[:2]]
        if step == 4:
            break
        for pair, label in labeled[2][step]:
            model.observe_pair(*pair, label)
            support.append((pair[1], label))
    return dict(scores=scores, external=diagnostic, retention=retention, before=before,
                pairs=model.pairs, updates=model.updates, examples=len(model.examples),
                state_bytes=model.serialized_size(), wall=time.perf_counter()-wall,
                cpu=time.process_time()-cpu)


def worker(method, seeds):
    rows = []
    for seed in seeds:
        stream = World(seed).stream()
        rows.append(dict(seed=seed, conditions={c: run_condition(method, c, seed, stream)
                                                for c in CONDITIONS}))
    return dict(method=method, rows=rows, peak_rss=peak_working_set())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=METHODS)
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.worker:
        raise SystemExit("Use the internal worker entry point")
    if args.dev == args.test:
        parser.error("select --dev or --test")
    seeds = (DEV,) if args.dev else SEEDS
    if args.test:
        if (HERE / "execution-start.json").exists():
            raise SystemExit("Test already started; preserve evidence")
        if git("status", "--porcelain", "--untracked-files=no"):
            raise SystemExit("Tracked worktree must be clean before test")
        inputs = ["experiments/DS-E016-B/run.py", "experiments/DS-E016-B/PROTOCOL.md",
                  "experiments/DS-E016-B/test_experiment.py", "experiments/DS-E016-B/analyze.py",
                  "digital_seed/lifelong.py"]
        start = dict(utc=utc(), head=git("rev-parse", "HEAD"),
                     inputs={p: sha(ROOT / p) for p in inputs}, seeds=seeds,
                     numpy=np.__version__, python=sys.version)
        dump(HERE / "execution-start.json", start)
    result = {}
    for method in METHODS:
        out = subprocess.check_output([sys.executable, str(HERE / "run.py"), "_worker",
                                       method, ",".join(map(str, seeds))], cwd=ROOT, text=True,
                                      timeout=90)
        result[method] = json.loads(out)
    if args.dev:
        print(json.dumps(result, indent=2))
    else:
        dump(HERE / "results.json", result)
        dump(HERE / "end.json", dict(utc=utc(), head=git("rev-parse", "HEAD"),
                                    results_sha256=sha(HERE / "results.json")))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "_worker":
        print(json.dumps(worker(sys.argv[2], tuple(map(int, sys.argv[3].split(",")))),
                         allow_nan=False))
    else:
        main()
