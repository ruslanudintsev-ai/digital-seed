"""Analyze only saved predictions. No learner or world generation."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
import gzip
import json
from pathlib import Path
import time
import numpy as np

HERE = Path(__file__).resolve().parent
POINTS = (0, 1, 2, 4, 8, 16, 32)
SIZES = (4, 8, 16, 12)


def load(name):
    with gzip.open(HERE / name, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def score(pred, target):
    assert len(pred) == len(target)
    correct = np.asarray([p == y for p, y in zip(pred, target)], dtype=float)
    # Equal probe counts per cause make the mean equal to cause macro accuracy.
    return dict(accuracy=float(correct.mean()),
                recall=[float(correct[np.asarray(target) == c].mean()) for c in range(4)])


def threshold(points, group, targets, phase):
    vals = [(p, points[str(p)], score(points[str(p)]["predictions"][str(group)],
                                      targets[str(group)])["accuracy"])
            for p in POINTS]
    first = next((i for i in range(len(vals)-1)
                  if vals[i][2] >= .95 and vals[i+1][2] >= .95), None)
    def record(i):
        p, v, a = vals[i]
        return dict(per_cause=p, phase_pairs=p*SIZES[phase],
                    birth_pairs=v["pairs"], birth_labels=v["labels"],
                    cpu=v["cpu"], wall=v["wall"], accuracy=a)
    return dict(status="REACHED" if first is not None else "UNREACHED",
                first=record(first) if first is not None else None,
                confirmation=record(first+1) if first is not None else None,
                censored=None if first is not None else record(len(vals)-1),
                isolated=[p for i, (p, _, a) in enumerate(vals)
                          if a >= .95 and (i == 0 or vals[i-1][2] < .95)
                          and (i == len(vals)-1 or vals[i+1][2] < .95)])


def summarize_phase(p, targets):
    phase = p["phase"]
    groups = [phase] if phase < 3 else [0, 1]
    curves = {str(g): {str(k): score(p["points"][str(k)]["predictions"][str(g)],
                                    targets[str(g)]) for k in POINTS} for g in groups}
    preq = p["rows"]
    return dict(curves=curves,
        threshold={str(g): threshold(p["points"], g, targets, phase) for g in groups},
        end={g: score(pred, targets[g]) for g, pred in p["end"].items()},
        prequential=dict(n=len(preq), correct=sum(r["prediction"] == r["label"] for r in preq),
            recall=[sum(r["prediction"] == c and r["label"] == c for r in preq) /
                    sum(r["label"] == c for r in preq) for c in range(4)]))


def interval(values):
    a = np.asarray(values, dtype=float)
    draws = np.random.default_rng(96199).integers(0, len(a), size=(10000, len(a)))
    return dict(mean=float(a.mean()), low=float(np.percentile(a[draws].mean(axis=1), 2.5)),
                high=float(np.percentile(a[draws].mean(axis=1), 97.5)))


def main():
    start = time.process_time()
    heldout = (HERE / "heldout.jsonl.gz").exists()
    rows = load("heldout.jsonl.gz" if heldout else "dev.jsonl.gz")
    by = {}
    streams = {}
    for row in rows:
        seed, method, r = row["seed"], row["method"], row["result"]
        if method == "oracle":
            continue
        phases = r["phases"]
        stream = phases[0]["stream"] if method == "temporal" else r["stream"]
        assert streams.setdefault(seed, stream) == stream, "nonidentical world"
        if method == "temporal":
            assert all(p["stream"] == stream for p in phases)
            assert r["history"]["stream"] == stream
        targets = phases[0]["targets"] if method == "temporal" else r["targets"]
        result = [summarize_phase(p, targets) for p in phases]
        baseline = [result[g]["end"][str(g)]["accuracy"] for g in range(3)]
        for i, phase in enumerate(result):
            phase["retention_drop_pp"] = {
                g: 100*(baseline[int(g)]-v["accuracy"])
                for g, v in phase["end"].items() if int(g) < min(i, 3)}
            phase["minimum_pass"] = all(v["accuracy"] >= .75 for v in phase["end"].values())
            phase["retention_pass"] = all(v <= 5 + 1e-9 for v in phase["retention_drop_pp"].values())
        entry = dict(phases=result, cpu=r["cpu"], rss=r["rss"])
        if method == "temporal":
            entry["snapshots"] = [p["snapshot"] for p in phases]
            entry["restart"] = [p["restart"] for p in phases]
            entry["history"] = {}
            for key, arm in r["history"]["arms"].items():
                target = int(key[0])
                entry["history"][key] = dict(
                    curve={str(k): score(arm["points"][str(k)]["predictions"][str(target)],
                                          targets[str(target)]) for k in POINTS},
                    threshold=threshold(arm["points"], target, targets, target),
                    prequential=dict(n=len(arm["rows"]),
                                     correct=sum(x["prediction"] == x["label"] for x in arm["rows"])),
                    state_bytes=arm["state_bytes"])
            entry["shuffled_equal"] = r["history"]["shuffled_equal"]
        by.setdefault(method, {})[str(seed)] = entry
    aggregate = {}
    for method, worlds in by.items():
        vals = list(worlds.values())
        aggregate[method] = []
        for phase in range(4):
            groups = [phase] if phase < 3 else [0, 1, 2]
            tracked = [phase] if phase < 3 else [0, 1]
            aggregate[method].append(dict(
                end={str(g): interval([v["phases"][phase]["end"][str(g)]["accuracy"]
                                      for v in vals]) for g in groups},
                reached={str(g): sum(v["phases"][phase]["threshold"][str(g)]["status"] == "REACHED"
                                     for v in vals) for g in tracked},
                min_pass=sum(v["phases"][phase]["minimum_pass"] for v in vals),
                retention_pass=sum(v["phases"][phase]["retention_pass"] for v in vals)))
    contrasts = {}
    if "temporal" in by:
        for mode in ("fresh", "no_old_labels", "shuffled"):
            effects = []
            for seed, v in by["temporal"].items():
                diffs = []
                for phase in (1, 2):
                    for point in ("1", "2"):
                        a = v["phases"][phase]["curves"][str(phase)][point]["accuracy"]
                        b = v["history"][f"{phase}:{mode}"]["curve"][point]["accuracy"]
                        diffs.append(100*(a-b))
                effects.append(float(np.mean(diffs)))
            contrasts[mode] = interval(effects) if heldout else dict(mean=float(np.mean(effects)))
    result = dict(split="heldout" if heldout else "dev", worlds=by, aggregate=aggregate,
                  early_effect_pp=contrasts, analysis_cpu=time.process_time()-start,
                  interval_note="Paired world bootstrap, marginal 95% percentile; dev descriptive only.")
    if heldout:
        result["linked_outcomes_supported"] = all(
            contrasts[m]["mean"] >= 5 and contrasts[m]["low"] > 0
            for m in ("no_old_labels", "shuffled"))
        result["continuous_go"] = all(
            p["minimum_pass"] and p["retention_pass"]
            for v in by["temporal"].values() for p in v["phases"])
    (HERE / "summary.json").write_text(json.dumps(result, separators=(",", ":"), allow_nan=False)
                                        + "\n", encoding="utf-8")
    print(json.dumps(dict(split=result["split"], early_effect_pp=contrasts,
                          aggregate=aggregate, analysis_cpu=result["analysis_cpu"]), indent=2))


if __name__ == "__main__":
    main()
