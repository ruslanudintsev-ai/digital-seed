"""Read-only analysis of frozen DS-E017-B results."""
import importlib.util
import json
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location("experiment", Path(__file__).with_name("run.py"))
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)
here = Path(__file__).resolve().parent

def main():
    data = json.loads((here/"results.json").read_text(encoding="utf-8"))
    dev = json.loads((here/"thresholds.json").read_text(encoding="utf-8"))
    old = json.loads((here.parent/"DS-E017-A"/"thresholds.json").read_text(encoding="utf-8"))
    summary = {}
    for method in b.METHODS:
        worlds = [r for r in data["rows"] if r["method"] == method]
        stages = {}
        for n in b.STAGES:
            rows = [v for w in worlds for v in w["scores"][str(n)]]
            d = dev[method][str(n)]
            auc, points, full = b.curve(rows)
            stages[str(n)] = dict(auc=auc, world_auc=[b.curve(w["scores"][str(n)])[0] for w in worlds],
                original=b.summarize(rows, old[method]), balanced=b.summarize(rows, d["balanced"]),
                fpr_operating={f:b.summarize(rows,t) for f,t in d["fpr"].items()},
                coverage_points=points,
                roc_points=[next(p for p in reversed(full) if p["false_accept"] <= f) for f in b.FPRS],
                distance_quantiles={str(k):np.quantile([v[0] for v in rows if v[1] == k],
                                      [.1,.5,.9]).tolist() for k in (False,True)},
                state_bytes=[w["state_bytes"][str(n)] for w in worlds])
        records = [r for c in data["controls"] if c["method"] == method for r in c["records"]]
        nuisance = {}
        for known in (True, False):
            subset = [r for r in records if (r[0] == 0) == known]
            nuisance[str(known)] = dict(
                pearson={name:b.correlation([r[1][i] for r in subset], [r[2][0] for r in subset])
                         for i,name in enumerate(("color","position","size"))},
                mean_distance_change={name:float(np.mean([r[2][i]-r[2][0] for r in subset]))
                         for i,name in enumerate(("color","position","size","all"), 1)})
        post = {}
        for name, indices in (("circle",range(24)), ("square",list(range(24,40))+list(range(72,80)))):
            vals = [w["scores"]["68"][i] for w in worlds for i in indices]
            t = dev[method]["68"]["balanced"]
            post[name] = sum(v[0] <= t and v[2] for v in vals)/len(vals)
        summary[method] = dict(stages=stages, nuisance=nuisance, post_class_accuracy=post,
            cpu_mean=float(np.mean([w["cpu"] for w in worlds])),
            wall_mean=float(np.mean([w["wall"] for w in worlds])))
    b.dump(here/"summary.json", summary)

if __name__ == "__main__":
    main()
