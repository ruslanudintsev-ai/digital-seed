"""Descriptive post-run tables from existing results. No environment interaction."""
import json
import statistics

from run import HERE, CHECKS, dump
from summarize import interval, difference


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def describe():
    folder = HERE / "test"
    rows = load(folder / "lives.json")
    summary = load(folder / "summary.json")
    by = {(r["method"], r["seed"]): r["results"] for r in rows}
    seeds = list(range(731000, 731016))
    out = dict(methods={}, paired_q_minus_model={}, resources={})
    for method in ("q", "model", "nearest", "random"):
        m = out["methods"][method] = {}
        for regime in ("active", "common"):
            if regime == "common" and method in ("nearest", "random"):
                continue
            lives = [by[method, s][regime] for s in seeds]
            r = m[regime] = {}
            for phase in ("C", "I"):
                for cond in (("warm", "fresh", "unrelated") if method in ("q", "model") else ("warm",)):
                    key = f"{cond}_{phase}"
                    r[key] = {}
                    for metric in ("reward", "path"):
                        r[key][metric+"128"] = interval([v[key]["train128"][metric] for v in lives])
                        r[key][metric+"512"] = interval([
                            statistics.fmean(v[key][f"train{k}"][metric] for k in CHECKS) for v in lives])
                        r[key][metric+"probe512"] = interval([v[key]["probe512"][metric] for v in lives])
            r["frozen_AB"] = {
                f"{when}_{p}": interval([v[f"pre_{p}"]["reward"] if when == "pre" else
                    v[f"warm_{when}"][f"post_{p}"]["reward"] for v in lives])
                for when in ("pre", "C", "I") for p in "AB"}
            r["cost_seconds"] = {
                f"{stage}_{unit}": interval([
                    v["pre_cost"][unit] if stage == "pre" else
                    v["warm_C"][f"cumulative{stage}"][unit] if stage != "C512" else
                    v["warm_C"]["cumulative512"][unit] - v["pre_cost"][unit]
                    for v in lives])
                for stage in ("pre", "128", "256", "384", "512", "C512")
                for unit in ("cpu", "wall")}
        if method in ("q", "model"):
            hits = [x for x in summary["methods"][method]["active"]["quality"].values() if x]
            m["quality"] = dict(reached=len(hits), cpu=interval([x["cpu"] for x in hits]) if hits else None,
                                wall=interval([x["wall"] for x in hits]) if hits else None)
    for regime in ("active", "common"):
        contrast = out["paired_q_minus_model"][regime] = {}
        for metric in ("reward", "path"):
            for key in ("train128", "probe128", "probe512"):
                a = [by["q", s][regime]["warm_C"][key][metric] for s in seeds]
                b = [by["model", s][regime]["warm_C"][key][metric] for s in seeds]
                contrast[f"{key}_{metric}"] = difference(a, b)
    dev, test = load(HERE / "dev" / "complete.json"), load(folder / "complete.json")
    replay = load(folder / "action-verification.json")["totals"]
    for method in test["cpu_by_method"]:
        out["resources"][method] = dict(
            dev_cpu=dev["cpu_by_method"][method],
            test_cpu=test["cpu_by_method"][method]-dev["cpu_by_method"][method],
            dev_test_cpu=test["cpu_by_method"][method],
            test_replay=replay[method],
            max_checkpoint_bytes=max(dev["max_state_bytes"][method], test["max_state_bytes"][method]))
    out["resources"]["peak_rss_bytes"] = max(dev["peak_rss_bytes"], test["peak_rss_bytes"])
    return out


if __name__ == "__main__":
    dump(HERE / "test" / "descriptive.json", describe())
