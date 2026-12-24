import json, hashlib
from pathlib import Path
p=Path(__file__).resolve().parent
m=hashlib.sha256((p/"manifest.json").read_bytes()).hexdigest()
manifest=json.loads((p/"manifest.json").read_text())
root=p.parents[1]
for name,h in manifest["inputs"].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==h,name
rows={}
for method in ("temporal","whiten","raw"):
    r=json.loads((p/("dev-"+method+".json")).read_text())
    complete=len(r["worlds"])==2 and all(not w.get("partial") for w in r["worlds"])
    rows[method]=dict(dev_cpu=r["cpu"],forecast_total_cpu=r["cpu"]*8.5,
                      peak_rss=r["peak_rss"],complete=complete)
ok=all(r["complete"] and r["forecast_total_cpu"]<=300 and r["peak_rss"]*1.25<=512*1024**2 for r in rows.values())
out=dict(test_authorized=ok,manifest_sha256=m,methods=rows,
         recommendation="full test" if ok else "NOT_RUN; ARGON preregister horizon >=10000 before test")
(p/"gate.json").write_text(json.dumps(out,indent=2)+"\n")
print(json.dumps(out,indent=2))
