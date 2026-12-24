import json
from pathlib import Path

root = Path(__file__).resolve().parent
data = json.loads((root / "results.json").read_text())
lines = ["# DS-BENCH003 results", "",
         "Held-out renders, mean over three seeds. N is labels per class.",
         "Each cell lists N, known accuracy, false acceptance, coverage, first-class accuracy.",
         "Stage 0 has one known class; stage 2 has three.", ""]
for method, rows in data.items():
    lines += [f"## {method}", ""]
    for stage in (0, 2):
        cells = []
        hit = []
        for n in (1, 4, 16, 64, 256):
            rs = [r for r in rows if r["n"] == n and r["stage"] == stage]
            ms = [r["metrics"]["1"] for r in rs]
            avg = lambda k: sum(m[k] for m in ms)/len(ms)
            cells.append(f"{n}: {avg('known'):.1%} / {avg('false_accept'):.1%} / {avg('coverage'):.1%} / {avg('first_class'):.1%}")
            if all(m["known"] >= .8 and m["false_accept"] <= .2 and m["coverage"] >= .8
                   and (stage == 0 or m["first_class"] >= .8) for m in ms):
                hit.append(n)
        lines += [f"Stage {stage}: " + "; ".join(cells) + ".",
                  "First robust N: " + (str(hit[0]) if hit else "unreached") + ".", ""]
    last = [r for r in rows if r["n"] == 256 and r["stage"] == 2]
    avg = lambda k: sum(r[k] for r in last)/len(last)
    lines += [f"N=256 stage 2 train wall/CPU {avg('train_wall'):.3f}/{avg('train_cpu'):.3f} s, "
              f"inference wall/CPU {avg('infer_wall'):.3f}/{avg('infer_cpu'):.3f} s, "
              f"peak RSS {max(r['rss_peak'] for r in last)/2**20:.1f} MiB, "
              f"state {sum(r['state']['bytes'] for r in last)/len(last):.0f} B, "
              f"parameters {last[0]['state']['parameters']}, steps {last[0]['state']['steps']}.", ""]
lines += ["Energy NOT_RUN. Thresholds and results are descriptive for this synthetic world.",
          "Independent POPPER review NOT_RUN. No claim of general architectural superiority."]
(root / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
