import json
from pathlib import Path
from statistics import mean
p = Path(__file__).resolve().parent
rows = json.loads((p/"results.json").read_text(encoding="utf-8"))
keys = ("circle1","unknown1","circle4","unknown4","retained","square","cpu","wall","state_bytes")
out = {}
for method in ("temporal","shuffled","raw"):
    for condition in ("warm","fresh","unrelated"):
        group = [r for r in rows if r["method"] == method and r["condition"] == condition]
        out[method+"/"+condition] = {k:mean(r[k] for r in group) for k in keys}
        out[method+"/"+condition]["restart_equal"] = all(r["restart_equal"] for r in group)
(p/"summary.json").write_text(json.dumps(out, indent=2, sort_keys=True)+"\n", encoding="utf-8")
for k,v in out.items():
    print(k, " ".join(f"{v[x]:.3f}" for x in keys[:6]))
