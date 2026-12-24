"""Aggregate saved results only. No training or test-seed generation."""
import json
from pathlib import Path
import random
import statistics

HERE = Path(__file__).resolve().parent
BOOT = 10000


def interval(values):
    rng = random.Random(96199)
    n = len(values)
    samples = sorted(sum(rng.choice(values) for _ in range(n)) / n for _ in range(BOOT))
    return [statistics.mean(values), samples[249], samples[9749]]


def aggregate(data):
    rows = {m: {r["seed"]: r["conditions"] for r in v["rows"]} for m, v in data.items()}
    seeds = sorted(rows["temporal"])
    assert all(sorted(r) == seeds for r in rows.values())
    def early(row):
        return (row["scores"]["1"] + row["scores"]["2"]) / 2
    def paired(a, b):
        return interval([early(x)-early(y) for x, y in zip(a, b)])
    out = {"n": len(seeds), "methods": {}, "contrasts": {}}
    for method, lives in rows.items():
        out["methods"][method] = {}
        for cond in ("warm", "fresh", "unrelated"):
            v = [lives[s][cond] for s in seeds]
            out["methods"][method][cond] = {
                "scores": {k: interval([x["scores"][k] for x in v]) for k in ("0", "1", "2", "4")},
                "external": {k: interval([x["external"][k] for x in v]) for k in ("1", "2", "4")},
                "mean_cpu": statistics.mean(x["cpu"] for x in v),
                "mean_wall": statistics.mean(x["wall"] for x in v),
                "mean_state_bytes": statistics.mean(x["state_bytes"] for x in v),
                "pairs": v[0]["pairs"], "updates": v[0]["updates"],
                "peak_rss_worker": data[method]["peak_rss"],
            }
        w = [lives[s]["warm"] for s in seeds]
        out["methods"][method]["retention_change"] = {
            str(i): interval([x["retention"]["4"][i] - x["before"][i] for x in w])
            for i in (0, 1)}
    def values(m, c):
        return [rows[m][s][c] for s in seeds]
    warm = values("temporal", "warm")
    for c in ("fresh", "unrelated"):
        out["contrasts"]["temporal_warm_minus_" + c] = paired(warm, values("temporal", c))
    for m in ("raw", "pca", "whiten", "lagged"):
        out["contrasts"]["temporal_warm_minus_" + m] = paired(warm, values(m, "warm"))
    return out


if __name__ == "__main__":
    data = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    (HERE / "summary.json").write_text(json.dumps(aggregate(data), indent=2, sort_keys=True) + "\n",
                                      encoding="utf-8")
