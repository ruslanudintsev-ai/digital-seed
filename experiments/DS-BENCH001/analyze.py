import json
import statistics as s
from pathlib import Path

d = json.loads(Path(__file__).with_name("results.json").read_text(encoding="utf-8"))
for name, r in d.items():
    lives = r["lives"]
    mean = lambda x: round(s.mean(x), 6)
    span = lambda x: [round(min(x), 6), round(max(x), 6)]
    print("\n", name)
    print("import wall/cpu", r["import_wall_s"], r["import_cpu_s"], "rss before/after/peak MiB",
          [round(r[k]/2**20, 2) for k in ("rss_before_import_bytes","rss_after_import_bytes","peak_rss_bytes")])
    print("process wall/cpu", r["process_wall_s"], r["process_cpu_s"])
    for ix in (0, 1, 4, 19, 20, 24, 39):
        rows = [v["curve"][ix] for v in lives]
        print("block", ix+1, "n", rows[0]["examples"],
              {k:mean([z[k] for z in rows]) for k in ("A","B","all","prequential","train_wall_s","train_cpu_s") if rows[0][k] is not None})
    for k in ("A","all"):
        hits = [v["threshold"][k] for v in lives if v["threshold"][k]]
        print("threshold", k, len(hits), {f:(mean([h[f] for h in hits]),span([h[f] for h in hits])) for f in ("examples","train_wall_s","train_cpu_s")} if hits else {})
    print("step ms", mean([v["train_wall_per_step_s"]*1000 for v in lives]),
          mean([v["train_cpu_per_step_s"]*1000 for v in lives]))
    for k in lives[0]["state"]:
        vals=[v["state"][k] for v in lives]
        print(k, mean(vals) if isinstance(vals[0],(int,float)) else vals[0],
              span(vals) if isinstance(vals[0],(int,float)) else "")
