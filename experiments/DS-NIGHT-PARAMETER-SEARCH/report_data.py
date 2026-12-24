"""Post-run accounting of saved results only. Does not instantiate worlds."""
from pathlib import Path
import json
import statistics
import run as r

H = Path(__file__).resolve().parent


def main():
    detail = []
    audit = {}
    for split, seeds in (("dev", r.m.DEV), ("validation", r.m.VALID)):
        rows = r.read_rows(H/(split+".jsonl"))
        ix = r.index(rows)
        hashes = {}
        for x in rows:
            seed, rank, cfg = x["seed"], x["rank"], x["config"]
            assert seed in seeds and rank in r.m.RANKS
            hashes.setdefault((seed, rank), set()).add(x["stream_sha256"])
            assert x["pairs"] == cfg[3]+40*cfg[4]
            assert x["frames"] == 2*x["pairs"] and x["labels"] == 40*cfg[4]
            assert all(0 <= n <= x["probe_sizes"][g] for cp in x["checkpoints"]
                       for g,n in enumerate(cp["correct"]))
            base = (6, .1, 16, cfg[3], cfg[4], "temporal")
            fixed = (6, .1, 16, 0, cfg[4], "temporal")
            met = r.metrics(x)
            comparisons = {}
            for label, config in (("matched",base), ("fixed",fixed)):
                k = r.key(seed, rank, config)
                if k not in ix:
                    continue
                b = r.metrics(ix[k])
                comparisons[label] = dict(endpoint_pp=[100*(a-c) for a,c in
                    zip(met["endpoints"],b["endpoints"])],
                    return_pp=[100*(a-c) for a,c in zip(met["returned"],b["returned"])],
                    worst_pp=100*(met["worst"]-b["worst"]),
                    drop_pp=100*(met["drop"]-b["drop"]))
            detail.append(dict(split=split, seed=seed, rank=rank, config=cfg,
                metrics=met, comparisons=comparisons, cpu=x["cpu"], wall=x["wall"],
                eval_cpu=x["eval_cpu"], passive_cpu=x["passive_cpu"],
                state_bytes=x["state_bytes"], pairs=x["pairs"]))
        assert all(len(v)==1 for v in hashes.values())
        audit[split] = dict(lives=len(rows), worlds=len(hashes), stream_match=True)
        if split == "dev":
            for configs in (r.stage1(), r.stage2(rows), r.stage3(rows)):
                assert all(r.key(s,rank,c) in ix for s,rank,c in r.jobs(configs,seeds))
        else:
            lock = json.loads((H/"ranking.json").read_text(encoding="utf-8"))
            assert all(r.key(s,rank,c) in ix for s,rank,c in
                       r.jobs(r.validation_configs(lock["selected"]),seeds))
    path = H/"life-metrics.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for d in detail:
            f.write(json.dumps(d, separators=(",",":"), allow_nan=False)+"\n")
    r.write(H/"audit.json", audit)
    lock = json.loads((H/"ranking.json").read_text(encoding="utf-8"))
    selected = lock["selected"]
    for rank in r.m.RANKS:
        group = [d for d in detail if d["split"]=="validation" and d["rank"]==rank
                 and d["config"]==selected]
        print("rank", rank, "ABC", [round(100*statistics.mean(d["metrics"]["endpoints"][g]
              for d in group),2) for g in range(3)], "worst",
              round(100*min(d["metrics"]["worst"] for d in group),2), "drop",
              round(100*max(d["metrics"]["drop"] for d in group),2))
    for cfg in sorted(set(tuple(d["config"]) for d in detail if d["split"]=="validation"),
                      key=lambda x: tuple(map(str,x))):
        group = [d for d in detail if d["split"]=="validation" and tuple(d["config"])==cfg]
        print("config", cfg, "sustained", [sum(d["metrics"]["sustained"][g]["first"] is not None
              for d in group) for g in range(4)], "cpu", round(sum(d["cpu"] for d in group),3),
              "state", max(d["state_bytes"] for d in group))
        for label in ("matched","fixed"):
            print(label, "ABC pp", [round(statistics.mean(d["comparisons"][label]["endpoint_pp"][g]
                for d in group),2) for g in range(3)], "worst pp",
                round(statistics.mean(d["comparisons"][label]["worst_pp"] for d in group),2),
                "drop pp", round(statistics.mean(d["comparisons"][label]["drop_pp"] for d in group),2))


if __name__ == "__main__":
    main()
