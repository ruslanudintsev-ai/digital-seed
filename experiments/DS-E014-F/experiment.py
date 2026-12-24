"""DS-E014-F: streaming linear temporal subspace experiment. See PROTOCOL.md."""
import os

# Avoid machine-dependent BLAS oversubscription, including in child workers.
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import colorsys
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import psutil

DEV = (810401, 810402)
TEST = (910501, 910502, 910503, 910504, 910505, 910506)
METHODS = ("ordered", "shuffled", "initial", "raw")
SIDE, SHAPES, COLORS = 12, 4, 4
DIM, K, SEQUENCES, STEPS = SIDE * SIDE * 3, 12, 256, 4
RATE, SLOW, QR_EVERY, RIDGE = 0.15, 0.5, 16, 0.01
PALETTE = np.array([colorsys.hsv_to_rgb(i / COLORS, 1, 1) for i in range(COLORS)])


def allowed(shape):
    return tuple((shape + j) % COLORS for j in (1, 2, 3))


def render(shape, rgb, x, y, radius):
    """Environment only. Four fixed silhouettes, 3x supersampled on black."""
    q = (np.arange(SIDE * 3) + 0.5) / 3
    u, v = np.meshgrid((q - x) / radius, (q - y) / radius)
    if shape == 0:
        mask = u * u + v * v <= 1
    elif shape == 1:
        mask = (abs(u) <= 0.8) & (abs(v) <= 0.8)
    elif shape == 2:
        mask = (v >= -1) & (v <= 0.8) & (abs(u) <= (v + 1) / 1.8)
    elif shape == 3:
        mask = ((abs(u) <= 0.35) & (abs(v) <= 1)) | ((abs(v) <= 0.35) & (abs(u) <= 1))
    else:
        raise ValueError("invalid shape")
    alpha = mask.reshape(SIDE, 3, SIDE, 3).mean(axis=(1, 3))
    return (alpha[:, :, None] * rgb).astype(np.float32).reshape(-1)


def pose(rng, test=False):
    if test:
        xy = rng.choice((4.1, 6.9), size=2) + rng.uniform(-0.3, 0.3, 2)
        radius = rng.uniform(3.2, 3.6)
    else:
        xy = rng.uniform(5, 6, 2)
        radius = rng.uniform(2.4, 2.8)
    return *xy, radius


def stream(seed):
    rng = np.random.default_rng(seed + 100)
    frames, bins = [], []
    for shape in rng.permutation(np.repeat(np.arange(SHAPES), SEQUENCES // SHAPES)):
        colors = list(allowed(int(shape)))
        if rng.integers(2):
            colors.reverse()
        xyz = pose(rng)
        for a, b in zip(colors, colors[1:]):
            for step in range(STEPS):
                t = step / STEPS
                rgb = (1 - t) * PALETTE[a] + t * PALETTE[b]
                frames.append(render(shape, rgb, *xyz))
                bins.append((int(shape), a if t < 0.5 else b))
        frames.append(render(shape, PALETTE[colors[-1]], *xyz))
        bins.append((int(shape), colors[-1]))
    x = np.stack(frames)
    order = np.random.default_rng(seed + 200).permutation(len(x))
    return x, order, bins


def probes(seed, test, repeats):
    rng = np.random.default_rng(seed)
    xs, labels = [], []
    for s in range(SHAPES):
        for c in range(COLORS):
            if not test and c == s:
                continue
            for _ in range(repeats):
                xs.append(render(s, PALETTE[c], *pose(rng, test)))
                labels.append((s, c))
    return np.stack(xs), np.array(labels)


def orthogonal(w):
    q, r = np.linalg.qr(w.T, mode="reduced")
    signs = np.where(np.diag(r) < 0, -1, 1)
    return (q * signs).T.astype(np.float32)


class TemporalSubspace:
    """Online raw-frame update. No labels, boundaries or sequence IDs accepted."""

    def __init__(self, seed):
        self.w = orthogonal(np.random.default_rng(seed).normal(size=(K, DIM)).astype(np.float32))
        self.mean = np.zeros(DIM, dtype=np.float32)
        self.prev = None
        self.n = 0

    def observe(self, frame):
        x = np.asarray(frame, dtype=np.float32).reshape(DIM) / SIDE
        self.n += 1
        self.mean += (x - self.mean) / self.n
        centered = x - self.mean
        delta = np.zeros_like(x) if self.prev is None else x - self.prev
        self.prev = x.copy()
        self.w += RATE * (np.outer(self.w @ centered, centered)
                          - SLOW * np.outer(self.w @ delta, delta))
        if self.n % QR_EVERY == 0:
            self.w = orthogonal(self.w)

    def encode(self, frames):
        return (np.asarray(frames, dtype=np.float32) / SIDE - self.mean) @ self.w.T


def balanced(pred, truth):
    return float(np.mean([np.mean(pred[truth == c] == c) for c in range(4)]))


def readout(train, labels, test):
    # Evaluator only. Fit centering, scale and ridge on independent train-pair probes.
    mu = train.mean(axis=0)
    z = train - mu
    scale = max(float(np.sqrt(np.mean(np.sum(z * z, axis=1)))), 1e-12)
    z, t = z / scale, (test - mu) / scale
    targets = np.concatenate([np.eye(4)[labels[:, j]] for j in range(2)], axis=1)
    prior = targets.mean(axis=0)
    coef = np.linalg.solve(z @ z.T + len(z) * RIDGE * np.eye(len(z)), targets - prior)
    return t @ z.T @ coef + prior, mu


def retrieval(query, positive, negative, center):
    def norm(x):
        x = x - center
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    q, p, n = map(norm, (query, positive, negative))
    margin = np.sum(q * (p - n), axis=1)
    return {"accuracy": float(np.mean((margin > 0) + 0.5 * (margin == 0))),
            "margin": float(np.mean(margin))}


def worker(seed, method):
    cpu, wall = time.process_time(), time.perf_counter()
    x, perm, bins = stream(seed)
    digest = hashlib.sha256(x.tobytes()).hexdigest()
    if any(s == c for s, c in bins):
        raise AssertionError("held-out bin in experience")
    model = TemporalSubspace(seed + 300)
    train_cpu, train_wall = time.process_time(), time.perf_counter()
    if method in ("ordered", "shuffled"):
        for i in (range(len(x)) if method == "ordered" else perm):
            model.observe(x[i])
        model.w = orthogonal(model.w)
    train_cpu, train_wall = time.process_time() - train_cpu, time.perf_counter() - train_wall
    encode = (lambda a: a / SIDE) if method == "raw" else model.encode
    tr, yl = probes(seed + 400, False, 12)
    te, yt = probes(seed + 500, True, 16)
    gallery, yg = probes(seed + 600, True, 16)
    a, b, g = encode(tr), encode(te), encode(gallery)
    scores, center = readout(a.astype(np.float64), yl, b.astype(np.float64))
    held = yt[:, 0] == yt[:, 1]
    metrics = {}
    for name, subset in (("held", held), ("seen", ~held)):
        metrics[name] = {"shape": balanced(scores[subset, :4].argmax(axis=1), yt[subset, 0]),
                         "color": balanced(scores[subset, 4:].argmax(axis=1), yt[subset, 1])}
    # Independent gallery frames. Match positive by shape and different color,
    # negative by color and different shape. Labels are used only by evaluator.
    pos, neg = [], []
    for s, c in yt[held]:
        pos.append(np.flatnonzero((yg[:, 0] == s) & (yg[:, 1] == (c + 1) % 4))[len(pos) % 16])
        neg.append(np.flatnonzero((yg[:, 0] == (s + 1) % 4) & (yg[:, 1] == c))[len(neg) % 16])
    metrics["retrieval"] = retrieval(b[held], g[pos], g[neg], center)
    centered = b.astype(np.float64) - b.mean(axis=0)
    sv = np.linalg.svd(centered, compute_uv=False)
    power = sv * sv
    metrics["variance"] = float(power.sum() / len(b))
    metrics["effective_rank"] = float(power.sum() ** 2 / max(float(power @ power), 1e-24))
    mem = psutil.Process().memory_info()
    peak = getattr(mem, "peak_wset", None)
    if peak is None:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    return {"seed": seed, "method": method, "stream_sha256": digest,
            "permutation_sha256": hashlib.sha256(perm.tobytes()).hexdigest(),
            "frames": len(x), "updates": model.n, "state_bytes": 0 if method == "raw" else
            model.w.nbytes + model.mean.nbytes + (0 if model.prev is None else model.prev.nbytes),
            "metrics": metrics, "resources": {"train_cpu_s": train_cpu, "train_wall_s": train_wall,
            "worker_cpu_s": time.process_time() - cpu, "worker_wall_s": time.perf_counter() - wall,
            "peak_rss_bytes": peak, "energy_j": None}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("dev", "test"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", nargs=2, metavar=("SEED", "METHOD"))
    args = parser.parse_args()
    if args.worker:
        seed, method = args.worker
        if method not in METHODS or int(seed) not in DEV + TEST:
            parser.error("invalid worker")
        print(json.dumps(worker(int(seed), method), allow_nan=False))
        return
    if not args.split or not args.output:
        parser.error("--split and --output required")
    # Exclusive creation preserves interrupted runs and prevents silent overwrites.
    with args.output.open("x", encoding="utf8") as out:
        rows = []
        for seed in DEV if args.split == "dev" else TEST:
            for method in METHODS:
                raw = subprocess.check_output([sys.executable, __file__, "--worker", str(seed), method], text=True)
                row = json.loads(raw)
                rows.append(row)
                print(seed, method, flush=True)
        json.dump({"split": args.split, "rows": rows}, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
