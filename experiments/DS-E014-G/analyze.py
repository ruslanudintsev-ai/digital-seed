"""Analyze saved results only. No model training or test generation."""
import json
from pathlib import Path
import sys

from experiment import np, REGIMES, METHODS, DEV, TEST


def summarize(data):
    seeds = DEV if data["split"] == "dev" else TEST if data["split"] == "test" else None
    if seeds is None:
        raise ValueError("invalid split")
    rows = data["rows"]
    index = {(r["seed"], r["regime"], r["method"]): r for r in rows}
    expected = {(s, g, m) for s in seeds for g in REGIMES for m in METHODS}
    if set(index) != expected or len(index) != len(rows):
        raise ValueError("incomplete or duplicate results")
    for s in seeds:
        for g in REGIMES:
            for field in ("stream_sha256", "permutation_sha256", "frames"):
                if len({index[s, g, m][field] for m in METHODS}) != 1:
                    raise ValueError("unmatched experience")

    def values(g, m, path):
        out = []
        for s in seeds:
            v = index[s, g, m]
            for key in path.split("."):
                v = v[key]
            out.append(v)
        return np.array(out, dtype=float)

    draws = np.random.default_rng(742901).integers(0, len(seeds), size=(5000, len(seeds)))

    def interval(d):
        return {"mean": float(d.mean()), "ci95": np.quantile(d[draws].mean(axis=1), [0.025, 0.975]).tolist(),
                "by_seed": d.tolist()}

    paths = ("metrics.matched.held.shape", "metrics.matched.held.color", "metrics.matched.all.shape",
             "metrics.matched.all.color", "metrics.shifted.held.shape", "metrics.shifted.held.color",
             "metrics.shifted.all.shape", "metrics.shifted.all.color", "metrics.matched.variance",
             "metrics.matched.effective_rank", "metrics.shifted.variance", "metrics.shifted.effective_rank",
             "updates", "frames", "state_bytes", "resources.train_cpu_s", "resources.train_wall_s",
             "resources.worker_cpu_s", "resources.worker_wall_s", "resources.peak_rss_bytes")
    means, contrasts, recovery, valid = {}, {}, {}, {}
    for g in REGIMES:
        means[g] = {m: {p: float(values(g, m, p).mean()) for p in paths} for m in METHODS}
        contrasts[g] = {}
        for p in ("metrics.matched.held.shape", "metrics.matched.held.color",
                  "metrics.matched.all.shape", "metrics.matched.all.color"):
            contrasts[g][p] = interval(values(g, "ordered", p) - values(g, "within_shuffle", p))
        recovery[g] = {}
        for feature in ("shape", "color"):
            d = values(g, "ordered", "metrics.matched.all." + feature)
            ci = interval(d)
            recovery[g][feature] = {**ci, "recovered": bool(ci["mean"] >= 0.5 and ci["ci95"][0] > 0.25)}
        valid[g] = bool(values(g, "silhouette", "metrics.matched.all.shape").mean() >= 0.8 and
                        values(g, "raw", "metrics.matched.all.color").mean() >= 0.9)
    stable = {g: contrasts[g]["metrics.matched.all." + ("color" if g == "shape_var" else "shape")]
              for g in REGIMES}
    temporal = all(v["mean"] >= 0.05 and v["ci95"][0] > 0 for v in stable.values())
    noncollapse = {g: bool(np.all(values(g, "ordered", "metrics.matched.variance") > 1e-10) and
                             np.all(values(g, "ordered", "metrics.matched.effective_rank") > 1.05))
                   for g in REGIMES}
    return {"seeds": list(seeds), "means": means, "ordered_minus_within": contrasts,
            "stable_feature_contrasts": stable, "ordered_recovery": recovery, "positive_controls_valid": valid,
            "noncollapse": noncollapse, "temporal_support": bool(temporal and all(valid.values())),
            "dual_recovery": bool(all(valid.values()) and all(noncollapse.values()) and
                                  all(v["recovered"] for g in recovery.values() for v in g.values()))}


if __name__ == "__main__":
    print(json.dumps(summarize(json.loads(Path(sys.argv[1]).read_text(encoding="utf8"))), indent=2))
