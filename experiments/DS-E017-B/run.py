"""DS-E017-B: isolated, paired refusal diagnosis."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import ctypes
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import time
from datetime import datetime, timezone
import tempfile
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location("e017a", HERE.parent / "DS-E017-A" / "run.py")
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)
DEV = tuple(range(98100, 98103))
TEST = tuple(range(98200, 98208))
STAGES = (1, 4, 16, 64, 68)
FPRS = (0.05, 0.10, 0.20)
COVER = (0.10, 0.25, 0.50, 0.75, 1.0)
METHODS = a.METHODS

def utc():
    return datetime.now(timezone.utc).isoformat()

def dump(path, obj):
    path.write_text(json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def rss():
    if os.name == "nt":
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (n, ctypes.c_size_t) for n in ("peak_working", "working", "peak_paged", "paged",
                "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")]
        c = Counters()
        c.cb = ctypes.sizeof(c)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        fn = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if not fn(kernel.GetCurrentProcess(), ctypes.byref(c), c.cb):
            raise OSError(ctypes.get_last_error())
        return c.peak_working
    import resource
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    import sys
    return int(value if sys.platform == "darwin" else value * 1024)

class Draws:
    """Consume original draws even when matching a nuisance to the anchor."""
    def __init__(self, rng, anchor=None, factors=()):
        self.rng, self.anchor, self.factors = rng, anchor, factors
        self.values = []
    def uniform(self, *args, **kwargs):
        value = self.rng.uniform(*args, **kwargs)
        index = len(self.values)
        self.values.append(np.array(value, copy=True))
        if self.anchor is not None and index in self.factors:
            return self.anchor[index].copy()
        return value
    def normal(self, *args, **kwargs):
        return self.rng.normal(*args, **kwargs)

def image(seed, shape, held, anchor=None, factors=()):
    d = Draws(np.random.default_rng(seed), anchor, factors)
    pixels = a.render(d, shape, held=held)
    return pixels, d.values

def distance(basis, examples, query):
    delta = (np.asarray(examples) - query) @ basis
    return np.mean(delta * delta, axis=1)

def scores(basis, examples, labels, probes):
    out = []
    for x, truth in probes:
        ds = distance(basis, examples, x)
        i = int(np.argmin(ds))
        out.append([float(ds[i]), bool(truth is not None), bool(truth is not None and labels[i] == truth)])
    return out

def make_world(seed, method):
    m = a.Learner(method)
    a.pretrain(m, seed, "warm")
    return m

def make_data(seed):
    # Independent image streams ensure labels never affect pixels.
    rng = np.random.default_rng(seed + 400000)
    ids = rng.integers(0, 2**63-1, size=64+4+96+24, dtype=np.int64).tolist()
    train = [image(i, 0 if j < 64 else 1, False)[0] for j,i in enumerate(ids[:68])]
    probes = {}
    base = [(a.sensor(image(i, s, True)[0]), s) for i,s in
            zip(ids[68:164], [0]*48 + [1]*16 + [2]*16 + [3]*16)]
    extra = [(a.sensor(image(i, s, True)[0]), s) for i,s in
             zip(ids[164:], [1]*8 + [2]*8 + [3]*8)]
    for stage in STAGES:
        probes[stage] = (base[:24] + base[48:] + extra) if stage == 68 else base
    return train, probes, ids[0]

def trajectory(seed, method, train, probes, mapping, checkpoint=False):
    m = make_world(seed, method)
    result = {}
    for j, pixels in enumerate(train):
        m.observe(pixels)
        m.feedback(mapping[0 if j < 64 else 1])
        n = j+1 if j < 64 else (68 if j == 67 else -1)
        if n not in STAGES:
            continue
        examples = [x for x,_ in m.examples]
        labels = [y for _,y in m.examples]
        known = (0,1) if n == 68 else (0,)
        q = [(x, mapping[s] if s in known else None) for x,s in probes[n]]
        result[n] = scores(m.basis, examples, labels, q)
        if n in (4, 16, 64):
            prior = {4:1, 16:4, 64:16}[n]
            if any(v[0] > old[0] + 1e-12 for v,old in zip(result[n], result[prior])):
                raise AssertionError("minimum distance increased with fixed basis")
        if checkpoint:
            # Exercise disk restoration and continuation at an intermediate stage.
            with tempfile.TemporaryDirectory(prefix="ds-e017b-") as td:
                p = Path(td)/"synthetic.json"
                dump(p, m.snapshot())
                restored = a.Learner.restore(json.loads(p.read_text(encoding="utf-8")))
                size = p.stat().st_size
            if restored.snapshot() != m.snapshot():
                raise AssertionError("snapshot mismatch")
            if j+1 < len(train):
                # Continue isolated copies with identical observations and feedback.
                label2 = mapping[0 if j+1 < 64 else 1]
                import copy
                clone = copy.deepcopy(m)
                continued = copy.deepcopy(restored)
                for obj in (clone, continued):
                    obj.observe(train[j+1])
                    obj.feedback(label2)
                if clone.snapshot() != continued.snapshot():
                    raise AssertionError("continuation mismatch")
            restored_scores = scores(restored.basis, [x for x,_ in restored.examples],
                                     [y for _,y in restored.examples], q)
            if any(x[1:] != y[1:] or not math.isclose(x[0], y[0], rel_tol=1e-12, abs_tol=1e-12)
                   for x,y in zip(restored_scores, result[n])):
                raise AssertionError("restored predictions differ")
            sizes[n] = size
    return result

# Sizes are collected only during measured test trajectories.
sizes = {}

def threshold(rows, max_fpr=None):
    from itertools import groupby
    n_unknown = sum(not k for _,k,_ in rows)
    correct = false = 0
    best = ((n_unknown if max_fpr is None else 0, 1.0), -1.0)
    for t, group in groupby(sorted(rows), key=lambda r:r[0]):
        group = list(group)
        correct += sum(c for _,_,c in group)
        false += sum(not k for _,k,_ in group)
        if max_fpr is not None and false > max_fpr * n_unknown + 1e-9:
            continue
        objective = (correct + n_unknown - false if max_fpr is None else correct, -t)
        if objective > best[0]:
            best = objective, t
    return best[1]

def summarize(rows, t):
    nk = sum(k for _,k,_ in rows)
    nu = len(rows)-nk
    accepted = sum(d <= t for d,_,_ in rows)
    right = sum(d <= t and c for d,_,c in rows)
    ka = sum(d <= t and k for d,k,_ in rows)
    return dict(threshold=t, known_correct=right/nk, known_accept=ka/nk,
                false_accept=(accepted-ka)/nu, coverage=accepted/len(rows),
                precision=right/accepted if accepted else None)

def curve(rows):
    ordered = sorted(rows, key=lambda r:r[0])
    nk = sum(k for _,k,_ in rows)
    nu = len(rows)-nk
    ka = ua = right = 0
    points = [dict(coverage=0., precision=None, known_accept=0., false_accept=0., known_correct=0.)]
    auc_num = 0.
    i = 0
    while i < len(ordered):
        j = i
        while j < len(ordered) and ordered[j][0] == ordered[i][0]:
            j += 1
        group = ordered[i:j]
        gk = sum(k for _,k,_ in group)
        gu = len(group)-gk
        auc_num += gu * (ka + gk/2)
        ka += gk
        ua += gu
        right += sum(c for _,_,c in group)
        points.append(dict(coverage=(ka+ua)/len(rows), precision=right/(ka+ua),
                           known_accept=ka/nk, false_accept=ua/nu, known_correct=right/nk))
        i = j
    return auc_num/(nk*nu), [next(p for p in points if p["coverage"] >= c) for c in COVER], points

def correlation(xs, ys):
    if len(xs) < 2 or np.std(xs) == 0 or np.std(ys) == 0:
        return None
    return float(np.corrcoef(xs, ys)[0,1])

def nuisance(seed, method):
    m = make_world(seed, method)
    anchor_pixels, anchor = image(seed+700000, 0, False)
    x = a.sensor(anchor_pixels)
    records = []
    for shape in (0,1,2,3):
        for j in range(24):
            qseed = seed*1000 + shape*24 + j + 900000
            natural, params = image(qseed, shape, True)
            diffs = [float(np.linalg.norm(params[3]-anchor[3])),
                     float(np.linalg.norm(params[0]-anchor[0])),
                     float(abs(params[1]-anchor[1]))]
            def dist(p):
                return float(distance(m.basis, [x], a.sensor(p))[0])
            values = [dist(natural)]
            for factors in ((3,), (0,), (1,), (3,0,1)):
                matched, _ = image(qseed, shape, True, anchor, factors)
                values.append(dist(matched))
            records.append([shape, diffs, values])
    return records

def calibrate():
    pooled = {(m,n):[] for m in METHODS for n in STAGES}
    for seed in DEV:
        train, probes, _ = make_data(seed)
        for method in METHODS:
            r = trajectory(seed, method, train, probes, ["a","b","c","d"])
            for n in STAGES:
                pooled[method,n].extend(r[n])
    return {m: {str(n): dict(balanced=threshold(pooled[m,n]),
             fpr={str(f):threshold(pooled[m,n], f) for f in FPRS}) for n in STAGES} for m in METHODS}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dev", action="store_true")
    p.add_argument("--run", action="store_true")
    args = p.parse_args()
    if args.dev:
        dump(HERE/"thresholds.json", calibrate())
        return
    if not args.run:
        p.error("choose --dev or --run")
    if (HERE/"results.json").exists():
        raise SystemExit("results exist; reproduce in isolated copy")
    start, cpu = time.perf_counter(), time.process_time()
    thresholds = json.loads((HERE/"thresholds.json").read_text(encoding="utf-8"))
    if thresholds != calibrate():
        raise AssertionError("dev calibration differs")
    sha_git = subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip()
    inputs = {str(f.relative_to(ROOT)):sha(f) for f in
              (HERE/"run.py", HERE/"PROTOCOL.md", HERE/"thresholds.json",
               HERE/"test_experiment.py", HERE/"analyze.py", HERE.parent/"DS-E017-A"/"run.py")}
    dump(HERE/"execution-start.json", dict(utc=utc(), git=sha_git, inputs=inputs, dev=DEV, test=TEST))
    rows, controls = [], []
    for seed in TEST:
        if time.process_time()-cpu > 115 or time.perf_counter()-start > 115:
            dump(HERE/"partial.json", dict(rows=rows, controls=controls))
            raise SystemExit("120s budget approaching; partial saved")
        train, probes, _ = make_data(seed)
        for method in METHODS:
            t0, c0 = time.perf_counter(), time.process_time()
            sizes.clear()
            base = trajectory(seed, method, train, probes, ["p17","p28","p39","p40"], True)
            state_sizes = dict(sizes)
            alternate = trajectory(seed, method, train, probes, ["z91","z04","z73","z12"], True)
            if base != alternate:
                raise AssertionError("label permutation changed scores")
            rows.append(dict(seed=seed, method=method, scores=base, state_bytes=state_sizes,
                             cpu=time.process_time()-c0, wall=time.perf_counter()-t0))
            controls.append(dict(seed=seed, method=method, records=nuisance(seed, method)))
    dump(HERE/"results.json", dict(rows=rows, controls=controls))
    dump(HERE/"end.json", dict(utc=utc(), results_sha256=sha(HERE/"results.json"),
         cpu=time.process_time()-cpu, wall=time.perf_counter()-start, peak_rss_bytes=rss()))

if __name__ == "__main__":
    main()
