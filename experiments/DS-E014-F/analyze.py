"""Summarize saved measurements without training or accessing the test generator."""
import json
import sys
from pathlib import Path

from experiment import np, METHODS


def summarize(data):
    rows = data["rows"]
    seeds = sorted({r["seed"] for r in rows})
    by_key = {(r["seed"], r["method"]): r for r in rows}
    if len(by_key) != len(seeds) * len(METHODS) or len(by_key) != len(rows):
        raise ValueError("incomplete or duplicate rows")
    for s in seeds:
        if len({by_key[s, m]["stream_sha256"] for m in METHODS}) != 1:
            raise ValueError("unmatched experience")

    def values(method, path):
        result = []
        for s in seeds:
            v = by_key[s, method]
            for key in path.split("."):
                v = v[key]
            result.append(v)
        return np.array(result, dtype=float)

    paths = ("metrics.held.shape", "metrics.held.color", "metrics.seen.shape", "metrics.seen.color",
             "metrics.retrieval.accuracy", "metrics.retrieval.margin", "metrics.variance",
             "metrics.effective_rank", "state_bytes", "updates", "resources.train_cpu_s",
             "resources.train_wall_s", "resources.worker_cpu_s", "resources.worker_wall_s",
             "resources.peak_rss_bytes")
    means = {m: {p: float(values(m, p).mean()) for p in paths} for m in METHODS}
    rng = np.random.default_rng(741901)
    draws = rng.integers(0, len(seeds), size=(5000, len(seeds)))
    contrasts = {}
    for other in ("shuffled", "initial", "raw"):
        contrasts[other] = {}
        for p in ("metrics.held.shape", "metrics.held.color", "metrics.retrieval.accuracy"):
            d = values("ordered", p) - values(other, p)
            lo, hi = np.quantile(d[draws].mean(axis=1), (0.025, 0.975))
            contrasts[other][p] = {"mean": float(d.mean()), "ci95": [float(lo), float(hi)],
                                    "by_seed": d.tolist()}
    primary = contrasts["shuffled"]["metrics.held.shape"]
    return {"seeds": seeds, "means": means, "ordered_minus": contrasts,
            "primary_pass": bool(primary["mean"] >= 0.05 and primary["ci95"][0] > 0)}


if __name__ == "__main__":
    print(json.dumps(summarize(json.loads(Path(sys.argv[1]).read_text(encoding="utf8"))), indent=2))
