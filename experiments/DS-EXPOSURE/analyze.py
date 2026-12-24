"""Deterministic postprocessing of preregistered criteria; no learner execution."""
import json, hashlib
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent
methods=("temporal","whiten","raw")
points=(100,1000,10000,100000)
idx=np.random.default_rng(96199).integers(0,12,size=(10000,12))
def ci(v):
    v=np.asarray(v,float)
    return dict(mean=float(v.mean()),ci95=np.percentile(v[idx].mean(axis=1),[2.5,97.5]).tolist())
def early(d):
    return (d["scores"]["1"]+d["scores"]["2"])/2
def main():
    out={}
    for method in methods:
        shards=[json.loads((p/f"test-{method}-{s}.json").read_text()) for s in range(2)]
        worlds=sorted([w for sh in shards for w in sh["worlds"]],key=lambda w:w["seed"])
        assert [w["seed"] for w in worlds]==list(range(98800,98812))
        assert all(not w.get("partial") and len(w["rows"])==4 for w in worlds)
        dev=json.loads((p/f"dev-{method}.json").read_text())
        table={}
        for j,n in enumerate(points):
            arms={}
            for arm in ("new","repeat"):
                linked=[w["rows"][j]["arms"][arm]["linked"] for w in worlds]
                unrelated=[w["rows"][j]["arms"][arm]["unrelated"] for w in worlds]
                a=np.array([early(x) for x in linked])
                u=np.array([early(x) for x in unrelated])
                fresh=np.array([early(w["fresh_ab"]) for w in worlds])
                before=np.array([x["before"] for x in linked])
                after=np.array([x["retention"]["4"] for x in linked])
                arms[arm]=dict(early=ci(a),scores={k:ci([x["scores"][k] for x in linked]) for k in ("0","1","2","4")},
                    before=before.mean(axis=0).tolist(),after=after.mean(axis=0).tolist(),
                    drop=(before-after).mean(axis=0).tolist(),minus_fresh=ci(a-fresh),minus_unrelated=ci(a-u),
                    unrelated=ci(u),retention={k:np.mean([x["retention"][k] for x in linked],axis=0).tolist() for k in ("0","1","2","4")})
            table[str(n)]=arms
        vals=lambda j,arm:np.array([early(w["rows"][j]["arms"][arm]["linked"]) for w in worlds])
        gain=ci(vals(3,"new")-vals(0,"new"))
        diversity=ci(vals(3,"new")-vals(3,"repeat"))
        slope=ci(vals(3,"new")-vals(2,"new"))
        end=table["100000"]["new"]
        go=(gain["mean"]>=.05 and gain["ci95"][0]>0 and diversity["mean"]>=.05 and diversity["ci95"][0]>0
            and end["scores"]["4"]["mean"]>=.75 and min(end["before"]+end["after"])>=.75 and max(end["drop"])<=.05)
        stop=diversity["ci95"][1]<=.05 and slope["ci95"][1]<=.05
        out[method]=dict(points=table,gain=gain,diversity=diversity,slope=slope,
            verdict="GO" if go else "STOP" if stop else "INCONCLUSIVE",
            fresh_ab=ci([early(w["fresh_ab"]) for w in worlds]),fresh_c=ci([early(w["fresh_c"]) for w in worlds]),
            cpu_dev=dev["cpu"],cpu_test=sum(s["cpu"] for s in shards),cpu_total=dev["cpu"]+sum(s["cpu"] for s in shards),
            peak_rss_conservative=max(dev["peak_rss"],sum(s["peak_rss"] for s in shards)),
            coverage={str(n):dict(unique=[w["rows"][j]["unique_pairs"] for w in worlds],
                combinations=[w["rows"][j]["cause_background_combinations"] for w in worlds]) for j,n in enumerate(points)})
    (p/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__":
    main()
