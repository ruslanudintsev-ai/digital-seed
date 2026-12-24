"""Native replay of jointly calibrated slow populations, no cell-target fit."""
import json,numpy as np
from pathlib import Path
path=Path(__file__).parent
exec(compile((path/"nav-slow-current-replay.py").read_text().split("rows=[]",1)[0],"nav-slow-current-replay.py","exec"))
cal=json.loads((path/"nav-slow-joint-fit.json").read_text(encoding="utf-8-sig"))["rows"]
def enable(sec,p,floor_kind,enabled=True):
    gb=sec.gbar_na_human;shift=sec.vshift_na_human
    sec.uninsert("na_human");sec.insert("na_human_slow2")
    sec.gbar_na_human_slow2=gb;sec.vshift_na_human_slow2=shift
    z=sec(.5).na_human_slow2
    q=p["params"];n=p["populations"]
    z.slow_floor,z.slow_half,z.slow_k=q[:3]
    z.tau0,z.tau120=np.exp(q[3:5])
    if n==2:
        z.floor2,z.half2,z.k2=q[5:8]
        z.tau02,z.tau1202=np.exp(q[8:10])
        z.weight=q[-1]
    else:z.weight=1
    z.slow_enabled=int(enabled)
rows=[]
for p in cal:
    for kind in ("entry","recovery","voltage"):
        data=ref["nav12_"+kind][p["condition"]]
        for dt in (.1,.05):
            result=assay(p,"joint",dt,kind,[x["x"] for x in data],0)
            for r,m,a in zip(result,data,p["curves"][kind]["points"]):r.update(measured=m["mean"],train=a["train"],analytic=a["predicted"])
            rmse=lambda rr:float(np.sqrt(np.mean([(r["ratio"]-r["measured"])**2 for r in rr]))) if rr else None
            rows.append(dict(condition=p["condition"],populations=p["populations"],split=p["split"],kind=kind,dt_ms=dt,train_rmse=rmse([r for r in result if r["train"]]),test_rmse=rmse([r for r in result if not r["train"]]),points=result))
print(json.dumps(dict(protocol="Native NEURON replay of prior joint fit, unchanged parameters, independently initialized sweeps and same exact peak current normalization as nav-slow-current-replay. Holdout points are same-source interpolations, not independent cells.",rows=rows),indent=2,allow_nan=False))