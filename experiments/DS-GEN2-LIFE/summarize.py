"""Paired life bootstrap and fixed decision rules."""
import json
import random
import statistics
from pathlib import Path
from experiment import CFG, HERE, METHODS


def mean(v):
    return statistics.mean(v)


def acc(s):
    return s["correct"] / s["n"]


def bits(s):
    return s["bits_sum"] / s["n"]


def interval(values):
    rng = random.Random(CFG["bootstrap_seed"])
    n = len(values)
    samples = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n
                     for _ in range(CFG["bootstrap_repeats"]))
    return {"mean": mean(values), "low": samples[int(.025 * len(samples))],
            "high": samples[int(.975 * len(samples))]}


def load(split, name):
    d = json.loads((HERE / f"{split}-{name}.json").read_text(encoding="utf8"))
    assert d["complete"]
    assert [r["seed"] for r in d["rows"]] == CFG[split + "_seeds"]
    return d


def summarize(split):
    data = {name: load(split, name) for name in METHODS}
    rows = {k: d["rows"] for k, d in data.items()}
    def curve(name, condition, mode, n):
        return [r["results"][condition][mode]["curve"][str(n)] for r in rows[name]]
    def av(name, condition, mode, n):
        ss = curve(name, condition, mode, n)
        return {"accuracy": mean(map(acc, ss)), "bits": mean(map(bits, ss))}
    def diff(a, b):
        return interval([acc(x) - acc(y) for x, y in zip(a, b)])
    def probe(name, checkpoint, phase, mode):
        key = f"{phase}:{mode}"
        if checkpoint in ("related", "independent"):
            return [r["results"][checkpoint]["warm"]["probes"][key] for r in rows[name]]
        return [r["checkpoints"][checkpoint]["probes"][key] for r in rows[name]]
    def cost(name, n, field="cpu"):
        return mean(r["results"]["related"]["warm"]["costs"][str(n)]["total"][field]
                    for r in rows[name])
    shared = "shared"
    warm = curve(shared, "related", "warm", 128)
    contrasts = {
        "warm-fresh": diff(warm, curve(shared, "related", "fresh", 128)),
        "warm-unrelated": diff(warm, curve(shared, "related", "unrelated", 128)),
        "shared-independent": diff(warm, curve("independent", "related", "warm", 128)),
        "independent_C_warm-fresh": diff(curve(shared, "independent", "warm", 128),
                                         curve(shared, "independent", "fresh", 128))}
    retention = {}
    for mode in ("static", "filter", "oriented"):
        for label, phase, after, before in (
                ("A_after_B", 0, "1", "0"), ("A_after_return", 0, "2", "0"),
                ("B_after_return", 1, "2", "1"), ("A_after_C", 0, "related", "2"),
                ("B_after_C", 1, "related", "2"),
                ("A_after_independent_C", 0, "independent", "2"),
                ("B_after_independent_C", 1, "independent", "2")):
            retention[f"{label}:{mode}"] = diff(probe(shared, after, phase, mode),
                                                 probe(shared, before, phase, mode))
    simple = ("global", "flat", "decay", "mixture", "factor")
    prices = {name: cost(name, 128) for name in METHODS}
    eligible = [name for name in simple if prices[name] <= prices[shared]]
    best = max(eligible, key=lambda name: av(name, "related", "warm", 128)["accuracy"]) if eligible else None
    contrasts["shared-best_simple"] = (diff(warm, curve(best, "related", "warm", 128))
                                       if best else None)
    checks = {
        "warm-fresh": contrasts["warm-fresh"]["mean"] >= .03 and contrasts["warm-fresh"]["low"] > 0,
        "warm-unrelated": contrasts["warm-unrelated"]["mean"] >= .03 and contrasts["warm-unrelated"]["low"] > 0,
        "shared-independent": contrasts["shared-independent"]["low"] > 0,
        "retention": all(v["mean"] >= -.05 for k, v in retention.items() if k.endswith(":oriented")),
        "independent_C": contrasts["independent_C_warm-fresh"]["mean"] >= -.05,
        "best_simple": bool(best and contrasts["shared-best_simple"]["low"] > 0)}
    curves = {name: {condition: {mode: {str(n): av(name, condition, mode, n)
                        for n in CFG["points"]} for mode in ("warm", "fresh", "unrelated")}
                     for condition in ("related", "independent")} for name in METHODS}
    probes = {name: {cp: {f"{phase}:{mode}": {
        "accuracy": mean(map(acc, probe(name, cp, phase, mode))),
        "bits": mean(map(bits, probe(name, cp, phase, mode)))}
        for phase in (0, 1) for mode in ("static", "filter", "oriented")}
        for cp in ("0", "1", "2", "related", "independent")} for name in METHODS}
    resources = {}
    for name in METHODS:
        d = data[name]
        prices_full = {}
        for n in CFG["points"]:
            prices_full[str(n)] = {}
            for field in ("cpu", "wall", "context_cpu", "hands", "context_updates", "trace_cpu"):
                vals = [r["results"]["related"]["warm"]["costs"][str(n)]["total"][field]
                        for r in rows[name]]
                prices_full[str(n)][field] = None if vals[0] is None else mean(vals)
            prices_full[str(n)]["cpu_per_hand"] = (prices_full[str(n)]["cpu"] /
                                                       prices_full[str(n)]["hands"])
            prices_full[str(n)]["context_cpu_per_hand"] = (
                None if prices_full[str(n)]["context_cpu"] is None else
                prices_full[str(n)]["context_cpu"] / prices_full[str(n)]["hands"])
        # First recorded C prefix whose mean accuracy reaches shared C128 quality.
        target = av(shared, "related", "warm", 128)["accuracy"]
        reached = next((n for n in CFG["points"]
                        if av(name, "related", "warm", n)["accuracy"] >= target), None)
        resources[name] = {"process": d["cost"], "totals": d["totals"],
                           "peak_state": d["peak_state"], "trace_events": d["trace_events"],
                           "warm_total_by_C": prices_full, "quality_target_C": reached,
                           "quality_target_cpu": cost(name, reached) if reached else None}
    assert data["shared"]["trace_events"] == data["independent"]["trace_events"]
    feasibility = {k: mean(r["feasibility"][k] for r in rows[shared])
                   for k in rows[shared][0]["feasibility"]}
    return {"split": split, "checks": checks, "decision": "PASS_TO_POPPER" if all(checks.values()) else "STOP",
            "contrasts": contrasts, "retention": retention, "best_simple": best,
            "cpu_prices_C128": prices, "curves": curves, "probes": probes,
            "resources": resources, "feasibility": feasibility, "energy": "NOT_MEASURED"}


if __name__ == "__main__":
    import sys
    split = sys.argv[1]
    result = summarize(split)
    (HERE / f"{split}-summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(result["decision"], result["checks"])
