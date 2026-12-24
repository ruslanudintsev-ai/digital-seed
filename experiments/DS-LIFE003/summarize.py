"""Preregistered paired-life analysis. All intervals use lives as the unit."""
import argparse
import json
import os
from pathlib import Path
import random
import statistics

from run import HERE, CHECKS, dump

BOOTSTRAPS = 2000
BOOT_SEED = 731999


def mean(xs):
    return statistics.fmean(xs)


def interval(xs):
    rng = random.Random(BOOT_SEED)
    n = len(xs)
    samples = sorted(mean([xs[rng.randrange(n)] for _ in range(n)])
                     for _ in range(BOOTSTRAPS))
    return dict(mean=mean(xs), low=samples[49], high=samples[1949], n=n,
                sd=statistics.stdev(xs) if n > 1 else 0.0)


def difference(a, b):
    return interval([x-y for x, y in zip(a, b, strict=True)])


def savings_interval(a, b):
    """Bootstrap the ratio of pooled CPU times, retaining zero-time lives."""
    rng = random.Random(BOOT_SEED)
    n = len(a)
    if not n or sum(b) <= 0:
        return None
    samples = []
    for _ in range(BOOTSTRAPS):
        indices = [rng.randrange(n) for _ in range(n)]
        denominator = sum(b[i] for i in indices)
        if denominator <= 0:
            return None
        samples.append(1 - sum(a[i] for i in indices) / denominator)
    samples.sort()
    return dict(mean=1-sum(a)/sum(b), low=samples[49], high=samples[1949], n=n)


def analyze(rows):
    by = {}
    for row in rows:
        by.setdefault(row["method"], {})[row["seed"]] = row["results"]
    result = {"methods": {}, "efficiency": {}, "energy": "NOT_MEASURED"}
    quality = {}
    for method in ("q", "model", "nearest", "random"):
        seeds = sorted(by[method])
        def values(regime, *keys, metric="reward"):
            out = []
            for seed in seeds:
                v = by[method][seed][regime]
                for key in keys:
                    v = v[key]
                out.append(v[metric])
            return out
        mr = {}
        for regime in by[method][seeds[0]]:
            rr = {"curves": {}, "retention": {}}
            conditions = ("warm", "fresh", "unrelated") if method in ("q", "model") else ("warm",)
            for phase in ("C", "I"):
                for condition in conditions:
                    key = f"{condition}_{phase}"
                    curve = {}
                    for stop in CHECKS:
                        curve[str(stop)] = {
                            kind: {metric: interval(values(regime, key, f"{kind}{stop}", metric=metric))
                                   for metric in ("reward", "path")}
                            for kind in ("train", "probe")}
                    rr["curves"][key] = curve
                for p in "AB":
                    pre = values(regime, "pre_"+p)
                    post = values(regime, f"warm_{phase}", "post_"+p)
                    rr["retention"][phase+"_"+p] = difference(pre, post)
            if method in ("q", "model"):
                rr["primary"] = {}
                for condition in ("fresh", "unrelated"):
                    for metric in ("reward", "path"):
                        rr["primary"][f"warm_minus_{condition}_{metric}"] = difference(
                            values(regime, "warm_C", "train128", metric=metric),
                            values(regime, condition+"_C", "train128", metric=metric))
                rr["independent_harm"] = difference(values(regime, "fresh_I", "train128"),
                                                      values(regime, "warm_I", "train128"))
                p = rr["primary"]
                if regime == "active":
                    rr["pass"] = (all(p[f"warm_minus_{c}_reward"]["mean"] >= .03 and
                                  p[f"warm_minus_{c}_reward"]["low"] > 0
                                  for c in ("fresh", "unrelated"))
                              and all(v["mean"] <= .05 for v in rr["retention"].values())
                              and rr["independent_harm"]["mean"] <= .05)
                if regime == "active":
                    life_quality = {}
                    for seed in seeds:
                        w = by[method][seed][regime]["warm_C"]
                        hit = None
                        for previous, stop in zip(CHECKS, CHECKS[1:]):
                            if w[f"probe{previous}"]["reward"] >= .8 and w[f"probe{stop}"]["reward"] >= .8:
                                hit = dict(stop=stop, **w[f"cumulative{stop}"])
                                break
                        life_quality[str(seed)] = hit
                    quality[method] = life_quality
                    rr["quality"] = life_quality
            mr[regime] = rr
        result["methods"][method] = mr
    q, m = quality["q"], quality["model"]
    paired = [s for s in q if q[s] is not None and m[s] is not None]
    for candidate, baseline in (("q", "model"), ("model", "q")):
        a, b = quality[candidate], quality[baseline]
        # Windows process_time can advance in 15.625 ms ticks. Each cumulative
        # measurement contains two elapsed intervals (history and C branch).
        aa = [a[s]["cpu"] for s in paired]
        bb = [b[s]["cpu"] for s in paired]
        ci = savings_interval(aa, bb) if len(paired) >= 2 else None
        uncertainty = len(paired) * 2 * (1/64 if os.name == "nt" else 1e-9)
        resolved = bool(sum(bb) > uncertainty and
                        sum(aa) + uncertainty < sum(bb) - uncertainty)
        gates = all(result["methods"][x]["active"]["pass"] for x in ("q", "model"))
        result["efficiency"][candidate] = dict(paired=len(paired), total=len(q),
            cpu_savings=ci, clock_resolved=resolved, uncertainty_seconds=uncertainty,
            established=bool(resolved and len(paired) == len(q) and ci and
                ci["mean"] >= .2 and ci["low"] > 0 and gates))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=("dev", "test"))
    folder = HERE / ap.parse_args().split
    rows = json.loads((folder / "lives.json").read_text(encoding="utf-8"))
    dump(folder / "summary.json", analyze(rows))
