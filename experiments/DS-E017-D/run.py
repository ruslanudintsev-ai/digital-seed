import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime, timezone

import numpy as np

ROOT = Path(__file__).resolve().parent
DEV = tuple(range(71000, 71006))
TEST = tuple(range(82000, 82006))
GATE = .90
RADIUS = 4
Y, X = np.mgrid[:32, :32]


def frame(rng, shape, x=16, y=16, nuisance="base"):
    dx, dy = X-x, Y-y
    r = rng.uniform(3, 5) if nuisance == "radius" else RADIUS
    masks = (dx*dx+dy*dy <= r*r,
             (abs(dx) <= r) & (abs(dy) <= r),
             abs(dx)+abs(dy) <= r,
             (dy >= -r) & (dy <= r) & (abs(dx) <= (dy+r)/2),
             ((abs(dx) <= 1) & (abs(dy) <= r)) |
             ((abs(dy) <= 1) & (abs(dx) <= r)))
    bg, fg = (210., 65.)
    if nuisance == "palette":
        bg, fg = rng.uniform(185, 230), rng.uniform(40, 100)
    background = np.full((32, 32), bg)
    if nuisance == "gradient":
        background += (X-15.5)*1.2
    a = np.where(masks[shape], fg, background)
    return np.clip(a + rng.normal(0, 3, a.shape), 0, 255).astype("float32")


def align(a):
    edge = np.concatenate((a[0], a[-1], a[1:-1, 0], a[1:-1, -1]))
    weight = np.maximum(abs(a-np.median(edge))-20, 0)
    total = weight.sum()
    if total == 0:
        return a.copy()
    x = int(np.rint((weight*X).sum()/total))
    y = int(np.rint((weight*Y).sum()/total))
    # Fill with estimated background rather than wrapping pixels.
    out = np.full_like(a, np.median(edge))
    x0, x1 = max(0, x-16), min(32, 32+x-16)
    y0, y1 = max(0, y-16), min(32, 32+y-16)
    out[y0-y+16:y1-y+16, x0-x+16:x1-x+16] = a[y0:y1, x0:x1]
    return out


def samples(rng, classes, n, shifted, nuisance="base"):
    imgs, labels = [], []
    for c in classes:
        for _ in range(n):
            if shifted:
                while True:
                    x, y = rng.integers(8, 24, size=2)
                    if (x, y) != (16, 16):
                        break
            else:
                x = y = 16
            imgs.append(frame(rng, c, x, y, nuisance))
            labels.append(c)
    return np.stack(imgs), np.array(labels)


def pixels(imgs, aligned):
    if aligned:
        imgs = np.stack([align(a) for a in imgs])
    return imgs.reshape(len(imgs), -1) / 255


def nearest(train, labels, query):
    d = ((query*query).sum(1)[:, None] + (train*train).sum(1)[None, :]
         - 2 * query @ train.T)
    idx = d.argmin(1)
    return labels[idx], np.maximum(d[np.arange(len(idx)), idx], 0)


def balanced(y, pred):
    return float(np.mean([np.mean(pred[y == c] == c) for c in np.unique(y)]))


def control(seed, nuisance="base"):
    rng = np.random.default_rng(seed)
    train, labels = samples(rng, range(3), 4, False)
    query, truth = samples(rng, range(3), 16, True, nuisance)
    out = {}
    for method in ("raw", "aligned"):
        aligned = method == "aligned"
        pred, _ = nearest(pixels(train, aligned), labels, pixels(query, aligned))
        out[method] = balanced(truth, pred)
    same, sy = samples(rng, range(3), 8, False)
    pred, _ = nearest(pixels(train, False), labels, pixels(same, False))
    out["centered_raw"] = balanced(sy, pred)
    return out


def stream(seed, mode, n=240):
    rng = np.random.default_rng(seed)
    frames = []
    c, x, y = 0, 16, 16
    for t in range(n):
        if t % 12 == 0:
            c = int(rng.integers(3))
            x, y = map(int, rng.integers(10, 22, size=2))
        elif mode == "swap" and t % 4 == 0:
            c = (c + 1) % 3
        if mode != "static":
            dx, dy = rng.integers(-1, 2, size=2)
            x, y = int(np.clip(x+dx, 8, 23)), int(np.clip(y+dy, 8, 23))
        frames.append(frame(rng, c, x, y))
    return np.stack(frames)


def local_features(imgs, filters):
    # Shared 3x3 random filters, rectification, 2x2 mean pooling,
    # then 4x4 spatial bins. No shape templates or labels.
    patches = np.lib.stride_tricks.sliding_window_view(imgs / 255, (3, 3), axis=(1, 2))
    z = patches.reshape(len(imgs), 30, 30, 9) @ filters.T
    z = np.maximum(z, 0)
    z = z.reshape(len(imgs), 15, 2, 15, 2, -1).mean(axis=(2, 4))
    bins = np.array_split(np.arange(15), 3)
    return np.stack([z[:, i[:, None], j, :].mean(axis=(1, 2))
                     for i in bins for j in bins], axis=1).reshape(len(imgs), -1)


def fit_projection(features, order, temporal):
    f = features[order].astype("float64")
    mu = f.mean(0)
    centered = f-mu
    cov = centered.T @ centered / len(f)
    vals, vecs = np.linalg.eigh(cov)
    white = vecs @ np.diag(1 / np.sqrt(np.maximum(vals, 0) + 1e-4))
    if temporal:
        delta = np.diff(centered, axis=0) @ white
        _, directions = np.linalg.eigh(delta.T @ delta / len(delta))
        white = white @ directions[:, :16]
    else:
        white = white[:, -16:]
    return mu, white


def stage(seed, calibration=None):
    rng = np.random.default_rng(seed)
    filters = rng.normal(0, 1/3, (8, 9)).astype("float32")
    filters -= filters.mean(1, keepdims=True)
    movie = stream(seed+1000, "motion")
    shuffled = np.random.default_rng(seed+2000).permutation(len(movie))
    features = local_features(movie, filters)
    models = {}
    for name, mode in (("temporal", "motion"), ("shuffled", "shuffle"),
                       ("static", "static"), ("swap", "swap"),
                       ("fresh", "fresh"), ("fixed", "fixed")):
        if mode in ("static", "swap"):
            f = local_features(stream(seed+1000, mode), filters)
        else:
            f = features
        if mode == "fresh":
            models[name] = None
        else:
            order = shuffled if mode == "shuffle" else np.arange(len(f))
            models[name] = fit_projection(f, order, mode != "fixed")
    train, labels = samples(rng, range(3), 4, False)
    added, al = samples(rng, [3], 4, False)
    query, truth = samples(rng, range(5), 16, True)
    alltrain = np.concatenate((train, added))
    alllabels = np.concatenate((labels, al))
    def encode(imgs, name):
        if name in ("raw", "aligned"):
            return pixels(imgs, name == "aligned")
        f = local_features(imgs, filters)
        model = models[name]
        return f if model is None else (f-model[0]) @ model[1]
    results, thresholds = {}, {}
    for name in ("raw", "aligned", *models):
        tr = encode(alltrain, name)
        q = encode(query, name)
        p0, d0 = nearest(tr[:len(labels)], labels, q)
        p1, d1 = nearest(tr, alllabels, q)
        # Calibration uses a separate dev world, known classes only.
        threshold = (float(np.quantile(d0[truth < 3], .95))
                     if calibration is None else calibration[name])
        thresholds[name] = threshold
        p0 = np.where(d0 <= threshold, p0, -1)
        p1 = np.where(d1 <= threshold, p1, -1)
        old = truth < 3
        known = truth < 4
        results[name] = {
            "before": balanced(truth[old], p0[old]),
            "after": balanced(truth[old], p1[old]),
            "known": balanced(truth[known], p1[known]),
            "unknown_reject": float(np.mean(p1[~known] == -1)),
            "balanced_with_unknown": balanced(np.where(known, truth, -1), p1),
            "retention_drop": balanced(truth[old], p0[old])-balanced(truth[old], p1[old]),
        }
    return results, thresholds


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not args.run:
        parser.error("explicit --run required")
    if (ROOT / "results.json").exists():
        parser.error("results already exist; use a clean checkout")
    start = {"utc": utc(), "sha": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip(),
        "inputs": {p.name: sha(p) for p in (ROOT / "run.py", ROOT / "PROTOCOL.md")}}
    (ROOT / "execution-start.json").write_text(json.dumps(start, indent=2), encoding="utf8")
    wall, cpu = time.perf_counter(), time.process_time()
    def budget():
        if time.process_time()-cpu > 290:
            raise RuntimeError("CPU budget exceeded")
    out = {"control": {}, "nuisances": {}, "learning": "NOT_RUN"}
    for split, seeds in (("dev", DEV), ("test", TEST)):
        out["control"][split] = {str(s): control(s) for s in seeds}
        budget()
    gate = all(np.mean([v["aligned"] for v in out["control"][split].values()]) >= GATE
               for split in ("dev", "test"))
    out["gate"] = bool(gate)
    if gate:
        for nuisance in ("radius", "palette", "gradient"):
            out["nuisances"][nuisance] = {str(s): control(s, nuisance) for s in TEST}
            budget()
        # Each dev world calibrates its own threshold. Use pooled median across
        # independent dev worlds for all test worlds.
        dev = [stage(s)[1] for s in DEV]
        thresholds = {k: float(np.median([d[k] for d in dev])) for k in dev[0]}
        out["thresholds"] = thresholds
        out["learning"] = {}
        for s in TEST:
            out["learning"][str(s)] = stage(s, thresholds)[0]
            budget()
    out["resources"] = {"cpu_seconds": time.process_time()-cpu,
                        "wall_seconds": time.perf_counter()-wall,
                        "energy": "NOT_MEASURED"}
    if sys.platform != "win32":
        import resource; out["resources"]["peak_rss_native"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    else:
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize",
                "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
        c = Counters()
        c.cb = ctypes.sizeof(c)
        ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(),
                                                 ctypes.byref(c), c.cb)
        out["resources"]["peak_rss_bytes"] = c.PeakWorkingSetSize
    (ROOT / "results.json").write_text(json.dumps(out, indent=2), encoding="utf8")
    end = {"utc": utc(), "sha": start["sha"], "results_sha256": sha(ROOT / "results.json")}
    (ROOT / "end.json").write_text(json.dumps(end, indent=2), encoding="utf8")
    print(json.dumps(out["resources"]), "gate", gate)


if __name__ == "__main__":
    main()
