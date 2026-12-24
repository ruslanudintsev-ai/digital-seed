"""Supplementary matched fresh adaptive control; see FRESH-CONTROL.md."""
import importlib.util
import json
from pathlib import Path
import time

p = Path(__file__).with_name("experiment.py")
spec = importlib.util.spec_from_file_location("e022", p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def main():
    start, cpu = time.perf_counter(), time.process_time()
    rows = []
    for seed in m.SEEDS:
        _, B, _ = m.e.rules(seed)
        obj = m.Mixed(m.e.Agent("local", seed+17), True)
        before = m.snapshot(obj, B, "mixed")
        blocks = m.run(obj, B, seed+400, 1000, "mixed")
        assert all(abs(b["expected_probes"]-20) < 1e-9 for b in blocks)
        rows.append(dict(seed=seed, b_before=before, blocks=blocks,
                         b_after=m.snapshot(obj, B, "mixed")))
    result = dict(lives=rows, resources=dict(cpu_seconds=time.process_time()-cpu,
        wall_seconds=time.perf_counter()-start, peak_rss_bytes=m.e.peak_rss(),
        energy="NOT_MEASURED"))
    with p.with_name("fresh-adaptive.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, sort_keys=True, indent=2)
        f.write("\n")
    print(result["resources"])


if __name__ == "__main__":
    main()
