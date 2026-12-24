"""Summarize recorded results, optionally including the registered continuation."""
import json
import statistics
from pathlib import Path

here = Path(__file__).resolve().parent
rows = json.loads((here / "results.json").read_text(encoding="utf-8"))
if (here / "continuation.json").exists():
    continuation = json.loads((here / "continuation.json").read_text(encoding="utf-8"))
    replacements = {(r["n"], r["seed"], r["method"]): r for r in continuation}
    rows = [replacements.get((r["n"], r["seed"], r["method"]), r) for r in rows]

for n in sorted({r["n"] for r in rows}):
    print("\nN =", n)
    for method in ("dictionary", "mixture", "transformer", "extra", "replay"):
        group = [r for r in rows if r["n"] == n and r["method"] == method]
        done = [r for r in group if r["status"] == "complete"]
        if not done:
            print(method, [r["status"] for r in group])
            continue
        avg = lambda values: round(statistics.mean(values), 6)
        metrics = {k: avg([r["curve"][-1][k] for r in done]) for k in ("A", "B", "all")}
        hits = [r["hits"]["all"] for r in done if r["hits"]["all"]]
        print(method, "complete", len(done), "/", len(group), metrics,
              "train wall", avg([r["train_wall_s"] for r in done]),
              "CPU", avg([r["train_cpu_s"] for r in done]),
              "peak MiB", avg([r["peak_rss_bytes"]/2**20 for r in done]),
              "state B", avg([r["state"]["serialized_bytes"] for r in done]),
              "95% hits", len(hits), "wall", avg([h["train_wall_s"] for h in hits]) if hits else None,
              "import wall", avg([r["import_wall_s"] for r in done]),
              "process wall", avg([r["process_wall_s"] for r in done]),
              "replay B", avg([r["state"].get("replay_buffer_bytes", 0) for r in done]))
