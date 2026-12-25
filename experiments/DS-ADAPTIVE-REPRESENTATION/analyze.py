"""World-level analysis of saved predictions. No learner or generator access."""
import json
import gzip
from pathlib import Path
import numpy as np
from model import METHODS, PHASES

POINTS = (32, 64, 128, 256, 512, 1024)


def scores(y, p):
    if not y or len(y) != len(p):
        return {"n": len(y), "accuracy": None, "balanced": None}
    a = np.frombuffer(y.encode(), dtype=np.uint8)
    b = np.frombuffer(p.encode(), dtype=np.uint8)
    correct = a == b
    classes = [float(correct[a == v].mean()) for v in (43, 45) if np.any(a == v)]
    return {"n": len(y), "accuracy": float(correct.mean()),
            "balanced": float(np.mean(classes)) if len(classes) == 2 else None}


def recovery(y, p):
    previous = False
    for end in range(32, len(y)+1, 32):
        s = scores(y[end-32:end], p[end-32:end])["accuracy"]
        good = s is not None and s >= .85
        if good and previous:
            return {"labels": end, "censored": False}
        previous = good
    return {"labels": len(y), "censored": True}


def read_records(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def index(records, seeds, stress=False, methods=METHODS):
    data = {}
    for r in records:
        if r["stress"] != stress:
            continue
        key = (r["seed"], r["method"])
        if key in data or not r["complete"] or r["position"] != 6656:
            raise ValueError("duplicate or incomplete record")
        if any(len(p["y"]) != 1024 or len(p["pred"]) != 1024 for p in r["phases"]):
            raise ValueError("incomplete predictions")
        data[key] = r
    if set(data) != {(s, m) for s in seeds for m in methods}:
        raise ValueError("missing records")
    for seed in seeds:
        rows = [data[seed, m] for m in methods]
        if len({r["stream_sha256"] for r in rows}) != 1:
            raise ValueError("unequal streams")
    return data


def dev_gate(records, seeds):
    result = {}
    for stress, methods in ((False, METHODS), (True, ("candidate", "full", "raw"))):
        data = index(records, seeds, stress, methods)
        rows = {}
        for seed in seeds:
            rows[str(seed)] = {}
            for m in methods:
                r = data[seed, m]
                rows[str(seed)][m] = {
                    PHASES[i]: scores(p["y"][-256:], p["pred"][-256:])["balanced"]
                    for i, p in enumerate(r["phases"]) if i in (2, 3)}
                if m == "raw":
                    rows[str(seed)]["oracle"] = {
                        PHASES[i]: scores(p["y"][-256:], p["oracle"][-256:])["balanced"]
                        for i, p in enumerate(r["phases"]) if i in (2, 3)}
        result["stress" if stress else "normal"] = rows
    normal = result["normal"]
    counts = {m: {f: sum(v[m][f] is not None and v[m][f] >= threshold
                          for v in normal.values()) for f in ("C", "D")}
              for m, threshold in (("raw", .80), ("full", .80), ("oracle", .85))}
    return {"pass": all(n >= 3 for v in counts.values() for n in v.values()),
            "counts": counts, "worlds": result}


def paired(values):
    a = np.asarray(values, dtype=float)
    gen = np.random.default_rng(91377)
    means = a[gen.integers(0, len(a), size=(10000, len(a)))].mean(axis=1)
    return {"mean": float(a.mean()), "positive": int((a > 0).sum()),
            "ci95": np.quantile(means, [.025, .975]).tolist(),
            "world_differences": a.tolist()}


def test_summary(records, seeds):
    data = index(records, seeds)
    worlds, costs = {}, {}
    for seed in seeds:
        worlds[str(seed)] = {}
        for m in METHODS:
            r = data[seed, m]
            phases = r["phases"]
            rows = {str(i): {"family": PHASES[i], **scores(p["y"], p["pred"]),
                             "curve": {str(n): scores(p["y"][:n], p["pred"][:n])
                                       for n in POINTS}}
                    for i, p in enumerate(phases)}
            first = [scores(phases[i]["y"][:256], phases[i]["pred"][:256]) for i in (2, 3)]
            probes = {pos: {f: scores(r["probe_y"][int(f)], p)
                            for f, p in group.items()} for pos, group in r["probes"].items()}
            diag = None
            if m in METHODS[:2]:
                p = phases[2]
                diag = {name: scores(p["y"][:256], p[key][:256])
                        for name, key in (("warm", "pred"), ("fresh", "fresh"), ("equal", "equal"))}
            worlds[str(seed)][m] = {"phases": rows, "first256_CD": first,
                                    "probes": probes, "diagnostic": diag,
                                    "return_recovery": {PHASES[i]: recovery(phases[i]["y"],
                                                         phases[i]["pred"]) for i in (4, 5)}}
            costs.setdefault(m, []).append(r["resources"] | {"state_bytes": r["state_bytes"]})
    errors = {m: [1 - np.mean([x["accuracy"] for x in worlds[str(s)][m]["first256_CD"]])
                  for s in seeds] for m in METHODS}
    comparisons = {m: paired(np.asarray(errors[m]) - errors["candidate"])
                   for m in METHODS[1:]}
    phase_comparisons = {
        f: {m: paired([worlds[str(s)][m]["first256_CD"][i]["accuracy"] * -1
                       + worlds[str(s)]["candidate"]["first256_CD"][i]["accuracy"]
                       for s in seeds]) for m in METHODS[1:]}
        for i, f in enumerate(("C", "D"))}
    retention = {}
    for m in METHODS:
        retention[m] = {}
        for f, initial in (("0", "1536"), ("1", "2560")):
            vals = []
            for s in seeds:
                probes = worlds[str(s)][m]["probes"]
                before = probes[initial][f]["accuracy"]
                after = probes["4608"][f]["accuracy"]
                vals.append({"initial": before, "after_D": after, "drop": before-after,
                             "return": probes["5632" if f == "0" else "6656"][f]["accuracy"]})
            retention[m]["AB"[int(f)]] = {"worlds": vals, "pass_count": sum(
                v["initial"] >= .8 and v["after_D"] >= .8 and v["drop"] <= .05 + 1e-12
                for v in vals)}
    diag = {m: {k: paired([worlds[str(s)][m]["diagnostic"]["warm"]["accuracy"]
                             - worlds[str(s)][m]["diagnostic"][k]["accuracy"] for s in seeds])
                for k in ("fresh", "equal")} for m in METHODS[:2]}
    return {"worlds": worlds, "mean_error": {m: float(np.mean(v)) for m, v in errors.items()},
            "comparisons_gain": comparisons, "phase_gain": phase_comparisons,
            "retention": retention, "diagnostic_gain": diag, "costs": costs}


def decision(summary, ledger, checkpoint):
    gains = summary["comparisons_gain"]
    quality = all(gains[m]["mean"] >= .05 and gains[m]["positive"] >= 12
                  and gains[m]["ci95"][0] > 0 for m in ("full", "r6"))
    quality = quality and gains["raw"]["mean"] >= -.02
    retention = all(v["pass_count"] >= 12 for v in summary["retention"]["candidate"].values())
    costs = ledger["methods"]
    cpu_ratio = costs["candidate"]["cpu"] / costs["full"]["cpu"]
    rss_ratio = costs["candidate"]["peak_rss"] / costs["full"]["peak_rss"]
    resource = cpu_ratio <= 1.25 and rss_ratio <= 1.25
    return {"decision": "GO" if quality and retention and resource and checkpoint else "STOP",
            "quality": quality, "retention": retention, "resources": resource,
            "checkpoint": checkpoint, "cpu_ratio": cpu_ratio, "rss_ratio": rss_ratio}
