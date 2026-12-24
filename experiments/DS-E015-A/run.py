"""DS-E015-A synthetic masked completion. No evaluator information enters the learner."""
import argparse
import json
import random
import time
import tracemalloc
from pathlib import Path

D, K = 64, 6
P = K / D


class Correlation:
    def __init__(self, weights=None):
        self.weights = weights if weights is not None else [[0.0] * D for _ in range(D)]

    def learn(self, signal):
        x = [v - P for v in signal]
        for i in range(D):
            for j in range(D):
                if i != j:
                    self.weights[i][j] += x[i] * x[j]

    def recall(self, values, mask):
        scores = [sum(row[j] * (values[j] - P) for j in range(D) if mask[j])
                  for row in self.weights]
        return complete(scores, values, mask)


def complete(scores, values, mask):
    missing = sorted((i for i in range(D) if not mask[i]), key=lambda i: -scores[i])
    need = max(0, min(len(missing), K - sum(v for v, m in zip(values, mask) if m)))
    if not any(v and m for v, m in zip(values, mask)) or not need:
        return None
    if need < len(missing) and abs(scores[missing[need-1]] - scores[missing[need]]) < 1e-9:
        return None
    return set(missing[:need])


def search(patterns, values, mask, exact=False):
    candidates = []
    for p in patterns:
        overlap = sum(p[i] * values[i] for i in range(D) if mask[i])
        mismatches = sum(p[i] != values[i] for i in range(D) if mask[i])
        if exact and mismatches:
            continue
        if overlap >= (1 if exact else 2):
            candidates.append((overlap - P * mismatches, p))
    candidates.sort(key=lambda item: -item[0])
    if not candidates or (len(candidates) > 1 and candidates[0][0] == candidates[1][0]):
        return None
    return {i for i in range(D) if not mask[i] and candidates[0][1][i]}


def pattern(rng):
    active = set(rng.sample(range(D), K))
    return [int(i in active) for i in range(D)]


def queries(rng, patterns):
    out = []
    for index, p in enumerate(patterns):
        for count in (16, 32, 48):
            for noise in (0, 1):
                for _ in range(2):
                    visible = set(rng.sample(range(D), count))
                    mask = [i in visible for i in range(D)]
                    values = [int(p[i] ^ (rng.random() < 0.05 if noise else False))
                              if mask[i] else 0 for i in range(D)]
                    out.append((index, count, noise, p, values, mask))
    return out


def run(seed):
    rng = random.Random(seed)
    patterns = []
    while len(patterns) < 24:
        p = pattern(rng)
        if p not in patterns:
            patterns.append(p)
    qs = queries(rng, patterns)
    unknown = []
    while len(unknown) < 24:
        p = pattern(rng)
        if p not in patterns:
            unknown.append(p)
    uq = queries(rng, unknown)
    learner = Correlation()
    results = []
    for stage, start, end in (("A", 0, 12), ("AB", 12, 24)):
        for p in patterns[start:end]:
            learner.learn(p)
        stored = patterns[:end]
        cases = [(q, "old" if q[0] < 12 else "new") for q in qs if q[0] < end]
        cases += [(q, "unknown") for q in uq]
        cases += [((0, 0, 0, [0]*D, [0]*D, [False]*D), "empty")]
        for (index, count, noise, target, values, mask), group in cases:
            hidden_indices = [i for i in range(D) if not mask[i]]
            need = max(0, min(len(hidden_indices), K - sum(v for v, m in zip(values, mask) if m)))
            chance = set(rng.sample(hidden_indices, need)) if need else None
            predictions = {"correlation": learner.recall(values, mask),
                           "nearest": search(stored, values, mask),
                           "exact": search(stored, values, mask, True),
                           "chance": chance if group not in ("empty", "unknown") else None}
            hidden = {i for i in range(D) if not mask[i]}
            truth = {i for i in hidden if target[i]}
            observed = sum(values[i] and target[i] for i in range(D) if mask[i])
            compatible = sum(all(p[i] == values[i] for i in range(D) if mask[i]) for p in stored)
            for method, pred in predictions.items():
                answer = pred or set()
                results.append(dict(stage=stage, group=group, count=count, noise=noise,
                    method=method, observed=observed, compatible=compatible,
                    accepted=pred is not None, tp=len(answer & truth), fp=len(answer - truth),
                    positives=len(truth), negatives=len(hidden - truth),
                    exact=answer == truth and pred is not None))
    return results, len(json.dumps(learner.weights, separators=(",", ":")).encode())


def aggregate(rows):
    groups = {}
    for r in rows:
        key = "/".join(str(r[k]) for k in ("stage", "group", "count", "noise", "method"))
        g = groups.setdefault(key, dict(n=0, accepted=0, tp=0, fp=0, positives=0, negatives=0, exact=0))
        g["n"] += 1
        for k in ("accepted", "tp", "fp", "positives", "negatives", "exact"):
            g[k] += r[k]
    for g in groups.values():
        g["balanced_accuracy"] = (g["tp"]/max(1, g["positives"]) +
                                   1-g["fp"]/max(1, g["negatives"]))/2
    return groups


def peak_rss():
    try:
        import os
        if os.name == 'nt':
            import ctypes
            from ctypes import wintypes
            class Counters(ctypes.Structure):
                _fields_ = [('cb', wintypes.DWORD), ('faults', wintypes.DWORD)] + [
                    (name, ctypes.c_size_t) for name in ('peak', 'working', 'quota_peak_paged',
                    'quota_paged', 'quota_peak_nonpaged', 'quota_nonpaged', 'pagefile', 'peak_pagefile')]
            c = Counters()
            c.cb = ctypes.sizeof(c)
            kernel = ctypes.windll.kernel32
            kernel.GetCurrentProcess.restype = wintypes.HANDLE
            psapi = ctypes.windll.psapi
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
            return c.peak if psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(c), c.cb) else None
        import resource
        import sys
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return value if sys.platform == 'darwin' else value * 1024
    except (ImportError, AttributeError, OSError):
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    seeds = range(81000, 81002) if args.split == "dev" else range(81100, 81106)
    tracemalloc.start()
    cpu, wall = time.process_time(), time.perf_counter()
    lives = []
    for seed in seeds:
        rows, size = run(seed)
        lives.append(dict(seed=seed, rows=rows, summary=aggregate(rows), state_json_bytes=size))
    _, peak = tracemalloc.get_traced_memory()
    result = dict(split=args.split, lives=lives, resources=dict(cpu_s=time.process_time()-cpu,
                  wall_s=time.perf_counter()-wall, peak_python_bytes=peak,
                  peak_rss_bytes=peak_rss(), energy="not measured"))
    args.output.write_text(json.dumps(result, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
