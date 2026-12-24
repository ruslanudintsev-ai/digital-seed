"""Summarize completed fixed runs; no training or tuning."""
from diagnostic import *
import importlib.util
spec=importlib.util.spec_from_file_location("night_run",ROOT/"experiments/DS-NIGHT-PARAMETER-SEARCH/run.py")
nr=importlib.util.module_from_spec(spec)
spec.loader.exec_module(nr)
rows=[]
for method in METHODS:
    rows.extend(json.loads(x) for x in (HERE/(method+".jsonl")).read_bytes().splitlines())
expected=8*(5*2*2+5*2)
if len(rows)!=expected: raise RuntimeError(f"Incomplete {len(rows)}/{expected}")
keys=set()
out=[]
for r in rows:
    k=tuple(r[x] for x in ("seed","rank","signal_match","nuisance_match","birth","method"))
    if k in keys: raise RuntimeError("Duplicate")
    keys.add(k)
    m=nr.metrics(r)
    out.append(dict(key=k,metrics=m,cpu=r["cpu"],state_bytes=r["state_bytes"],
                    peak_rss=r["peak_rss"],powers=r["powers"]))
with (HERE/"endpoints.jsonl").open("w",encoding="utf-8",newline="\n") as f:
    for x in out: f.write(json.dumps(x,separators=(",",":"))+"\n")
ix={x["key"]:x for x in out}
def get(s,r,a,b,birth,m):
    return ix[(s,r,a,b,birth,m)]["metrics"]["worst"]
contrasts={}
def contrast(name,fn):
    d=[fn(s) for s in SEEDS]
    contrasts[name]=dict(differences=d,mean=float(np.mean(d)),positive=sum(v>1e-12 for v in d),
                         meaningful=bool(np.mean(d)>=.05-1e-12 and sum(v>1e-12 for v in d)>=6))
for birth in (3,6):
    for method in ("nn","ridge"):
        contrast(f"rank3-rank6 birth{birth} {method}",lambda s: get(s,3,0,0,birth,method)-get(s,6,0,0,birth,method))
        for a,b in ((1,0),(0,1),(1,1)):
            contrast(f"rank3 match{a}{b}-original birth{birth} {method}",lambda s: get(s,3,a,b,birth,method)-get(s,3,0,0,birth,method))
    for r in (3,6):
        for a,b in (((0,0),(1,0),(0,1),(1,1)) if r==3 else ((0,0),)):
            contrast(f"ridge-nn rank{r} match{a}{b} birth{birth}",lambda s: get(s,r,a,b,birth,"ridge")-get(s,r,a,b,birth,"nn"))
for r in (3,6):
    for a,b in (((0,0),(1,0),(0,1),(1,1)) if r==3 else ((0,0),)):
        for method in ("nn","ridge"):
            contrast(f"oracle-learned rank{r} match{a}{b} {method}",lambda s: get(s,r,a,b,r,"oracle_"+method)-get(s,r,a,b,r,method))
summary=dict(count=len(out),contrasts=contrasts,evidence_sha256={m:digest((HERE/(m+".jsonl")).read_bytes()) for m in METHODS},
             resources={m:dict(cpu_max=max(r["worker_cpu"] for r in rows if r["method"]==m),
                               rss_max=max(r["peak_rss"] for r in rows if r["method"]==m)) for m in METHODS})
(HERE/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
print(json.dumps(summary,indent=2))
