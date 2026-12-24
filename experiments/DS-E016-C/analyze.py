"""Aggregate recorded evidence only."""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
BOOT = np.random.default_rng(96199).integers(0, 12, size=(10000, 12))

def interval(values):
    v = np.asarray(values, dtype=float)
    assert len(v) == 12
    samples = v[BOOT].mean(axis=1)
    return [float(v.mean()), *map(float, np.quantile(samples, [.025, .975]))]

def aggregate(data):
    indexed = {m: {(r["regime"], r["seed"]): r for r in w["rows"]}
               for m, w in data.items()}
    regimes = list(dict.fromkeys(r["regime"] for r in data["temporal"]["rows"]))
    seeds = sorted({r["seed"] for r in data["temporal"]["rows"]})
    assert len(seeds) == 12
    out = {}
    for regime in regimes:
        result = {"methods": {}, "contrasts": {}}
        def rows(m):
            return [indexed[m][regime, s] for s in seeds]
        diag = [r["diagnostics"] for r in rows("temporal")]
        result["diagnostics"] = {k: interval([d[k] for d in diag]) for k in diag[0]}
        result["shuffle_warning_worlds"] = sum(abs(d["latent_shuffled"]) > .15 for d in diag)
        for method in data:
            result["methods"][method] = {}
            for cond in ("warm", "fresh", "unrelated"):
                v = [r["conditions"][cond] for r in rows(method)]
                assert all(x["checkpoint"] for x in v)
                entry = {"scores": {k: interval([x["scores"][k] for x in v])
                                    for k in ("0", "1", "2", "4")},
                         "resources": {k: float(np.mean([x[k] for x in v]))
                                       for k in ("cpu", "wall", "state_bytes", "pairs",
                                                 "updates", "examples", "latency_ns_mean",
                                                 "latency_ns_p95")},
                         "peak_rss_worker": data[method]["peak_rss"]}
                if cond != "fresh":
                    entry["retention"] = {k: [interval([x["retention"][k][i] for x in v])
                                                   for i in (0, 1)]
                                          for k in ("0", "1", "2", "4")}
                    entry["change"] = [interval([x["retention"]["4"][i] - x["before"][i]
                                                 for x in v]) for i in (0, 1)]
                result["methods"][method][cond] = entry
        def early(m, c):
            return [(r["conditions"][c]["scores"]["1"] +
                     r["conditions"][c]["scores"]["2"]) / 2 for r in rows(m)]
        warm = np.asarray(early("temporal", "warm"))
        for m, c in (("temporal", "fresh"), ("temporal", "unrelated"),
                     ("shuffled", "warm"), ("whiten", "warm"), ("raw", "warm")):
            result["contrasts"][m + "_" + c] = interval(warm - early(m, c))
        t = result["methods"]["temporal"]["warm"]
        c = result["contrasts"]
        result["criteria"] = {
            "transfer": c["temporal_fresh"][0] > .05 and c["temporal_fresh"][1] > 0,
            "temporal": c["shuffled_warm"][1] > 0 and c["whiten_warm"][1] > 0,
            "C4": t["scores"]["4"][0] >= .75 and t["scores"]["4"][1] > .125,
            "retention": all(t["retention"][k][i][0] >= .75
                             for k in ("0", "4") for i in (0, 1))
                         and all(d[0] >= -.05 for d in t["change"])}
        out[regime] = result
    return out

if __name__ == "__main__":
    data = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    (HERE / "summary.json").write_text(json.dumps(aggregate(data), sort_keys=True, indent=2)
                                      + "\n", encoding="utf-8")
