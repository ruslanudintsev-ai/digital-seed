"""Reverse temporal control. F's learner is imported unchanged; see PROTOCOL.md."""
import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import psutil

spec = importlib.util.spec_from_file_location(
    "e014f", Path(__file__).resolve().parents[1] / "DS-E014-F" / "experiment.py")
f = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f)

DEV = (820701, 820702)
TEST = (920801, 920802, 920803, 920804, 920805, 920806)
REGIMES = ("shape_var", "color_var")
METHODS = ("ordered", "within_shuffle", "initial", "raw", "silhouette")
EPISODES, BLOCK = 256, 4


def training_pair(s, c):
    return (c - s) % 4 in (0, 1)


def pose(rng, shifted=False):
    if shifted:
        xy = rng.choice((4.1, 6.9), size=2) + rng.uniform(-0.3, 0.3, 2)
        radius = rng.uniform(3.2, 3.6)
    else:
        xy = rng.uniform(5, 6, 2)
        radius = rng.uniform(2.4, 2.8)
    return *xy, radius


def stream(seed, regime):
    """Two discrete states per episode. Pose is independently drawn per frame."""
    if regime not in REGIMES:
        raise ValueError(regime)
    rng = np.random.default_rng(seed + 100)
    shuffle = np.random.default_rng(seed + 200)
    frames, labels, perm = [], [], []
    for stable in rng.permutation(np.repeat(np.arange(4), EPISODES // 4)):
        pairs = [(s, c) for s in range(4) for c in range(4)
                 if training_pair(s, c) and (c if regime == "shape_var" else s) == stable]
        if rng.integers(2):
            pairs.reverse()
        start = len(frames)
        for s, c in pairs:
            for _ in range(BLOCK):
                frames.append(f.render(s, f.PALETTE[c], *pose(rng)))
                labels.append((s, c))
        perm.extend(start + shuffle.permutation(2 * BLOCK))
    return np.stack(frames), np.array(labels), np.array(perm)


def probes(seed, shifted=False, repeats=16):
    """Full factorial, independent poses. Labels remain in the evaluator."""
    rng = np.random.default_rng(seed)
    labels, frames = [], []
    for s in range(4):
        for c in range(4):
            for _ in range(repeats):
                frames.append(f.render(s, f.PALETTE[c], *pose(rng, shifted)))
                labels.append((s, c))
    return np.stack(frames), np.array(labels)


def silhouette(x):
    """Nonlearned max-channel alpha; all palette anchors have max channel 1."""
    return x.reshape(len(x), f.SIDE, f.SIDE, 3).max(axis=-1).reshape(len(x), -1)


def evaluate(encode, seed):
    tr, yl = probes(seed + 400)
    metrics = {}
    a = encode(tr).astype(np.float64)
    for name, shifted in (("matched", False), ("shifted", True)):
        te, yt = probes(seed + (500 if not shifted else 600), shifted)
        b = encode(te).astype(np.float64)
        scores, _ = f.readout(a, yl, b)
        held = ~np.array([training_pair(s, c) for s, c in yt])
        result = {}
        for subset_name, subset in (("held", held), ("all", np.ones(len(yt), dtype=bool))):
            result[subset_name] = {
                "shape": f.balanced(scores[subset, :4].argmax(axis=1), yt[subset, 0]),
                "color": f.balanced(scores[subset, 4:].argmax(axis=1), yt[subset, 1])}
        centered = b - b.mean(axis=0)
        power = np.linalg.svd(centered, compute_uv=False) ** 2
        result["variance"] = float(power.sum() / len(b))
        result["effective_rank"] = float(power.sum() ** 2 / max(float(power @ power), 1e-24))
        metrics[name] = result
    return metrics


def worker(seed, regime, method):
    cpu, wall = time.process_time(), time.perf_counter()
    x, labels, perm = stream(seed, regime)
    assert all(training_pair(s, c) for s, c in labels)
    digest = hashlib.sha256(x.tobytes()).hexdigest()
    model = f.TemporalSubspace(seed + 300)
    tc, tw = time.process_time(), time.perf_counter()
    if method in ("ordered", "within_shuffle"):
        for i in (range(len(x)) if method == "ordered" else perm):
            model.observe(x[i])
        model.w = f.orthogonal(model.w)
    tc, tw = time.process_time() - tc, time.perf_counter() - tw
    if method == "raw":
        encode = lambda a: a / f.SIDE
    elif method == "silhouette":
        encode = silhouette
    else:
        encode = model.encode
    metrics = evaluate(encode, seed)
    mem = psutil.Process().memory_info()
    peak = getattr(mem, "peak_wset", None)
    if peak is None:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    state = 0 if method in ("raw", "silhouette") else model.w.nbytes + model.mean.nbytes + (
        0 if model.prev is None else model.prev.nbytes)
    return {"seed": seed, "regime": regime, "method": method, "stream_sha256": digest,
            "permutation_sha256": hashlib.sha256(perm.tobytes()).hexdigest(),
            "frames": len(x), "updates": model.n, "state_bytes": state, "metrics": metrics,
            "resources": {"train_cpu_s": tc, "train_wall_s": tw,
                          "worker_cpu_s": time.process_time() - cpu,
                          "worker_wall_s": time.perf_counter() - wall,
                          "peak_rss_bytes": peak, "energy_j": None}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("dev", "test"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", nargs=3, metavar=("SEED", "REGIME", "METHOD"))
    args = parser.parse_args()
    if args.worker:
        seed, regime, method = args.worker
        if int(seed) not in DEV + TEST or regime not in REGIMES or method not in METHODS:
            parser.error("invalid worker")
        print(json.dumps(worker(int(seed), regime, method), allow_nan=False))
        return
    if not args.split or not args.output:
        parser.error("--split and --output required")
    with args.output.open("x", encoding="utf8") as out:
        rows = []
        for seed in DEV if args.split == "dev" else TEST:
            for regime in REGIMES:
                for method in METHODS:
                    raw = subprocess.check_output([sys.executable, __file__, "--worker", str(seed), regime, method], text=True)
                    rows.append(json.loads(raw))
                    print(seed, regime, method, flush=True)
        json.dump({"split": args.split, "rows": rows}, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
