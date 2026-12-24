"""Recompute registered metrics from saved DEV predictions only."""
import gzip
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent


def read():
    with gzip.open(HERE/"dev.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def score(pred, targets):
    assert len(pred) == len(targets)
    return sum(p == y for p, y in zip(pred, targets))/len(targets)


def main():
    rows = read() if (HERE/"dev.jsonl.gz").exists() else []
    results = []
    for row in rows:
        cps = row["checkpoints"]
        scores = [{g: score(p, row["targets"][int(g)]) for g, p in cp["predictions"].items()}
                  for cp in cps]
        ends = [next(i for i, cp in enumerate(cps) if cp["phase"] == phase and
                     cp["point"] == row["level"]) for phase in range(4)]
        sustained = []
        for phase in range(4):
            indices = [i for i, cp in enumerate(cps) if cp["phase"] == phase]
            hit = next(((a,b) for a,b in zip(indices, indices[1:])
                        if scores[a][str(phase) if phase < 3 else "0"] >= .95
                        and (phase < 3 or scores[a]["1"] >= .95)
                        and scores[b][str(phase) if phase < 3 else "0"] >= .95
                        and (phase < 3 or scores[b]["1"] >= .95)), None)
            def stamp(i):
                cp = cps[i]
                return {k: cp[k] for k in ("point", "pairs", "cpu", "wall")}
            sustained.append(dict(first=stamp(hit[0]) if hit else None,
                confirmation=stamp(hit[1]) if hit else None,
                censored=None if hit else stamp(indices[-1])))
        drops = [max([0.] + [scores[ends[g]][str(g)] - s[str(g)]
                 for i,s in enumerate(scores) if i > ends[g] and str(g) in s])
                 for g in range(3)]
        endpoint = [scores[i] for i in ends]
        gate = all(endpoint[g][str(g)] >= .95 for g in range(3)) and max(drops) <= .05+1e-12
        results.append(dict(seed=row["seed"], method=row["method"], level=row["level"],
            endpoints=endpoint, max_drop_pp=[100*d for d in drops], gate=gate,
            sustained=sustained, cpu=row["cpu"], rss=row["rss"], state_bytes=row["state_bytes"]))
    paired = []
    lookup = {(r["seed"],r["level"],r["method"]): r for r in results}
    for (seed, level, method), r in lookup.items():
        if method == "temporal":
            for other in ("second_ridge", "temporal_ridge"):
                if (seed,level,other) in lookup:
                    q = lookup[seed,level,other]
                    paired.append(dict(seed=seed,level=level,contrast=other+" minus temporal",
                        pp=[100*(q["endpoints"][g][str(g)]-r["endpoints"][g][str(g)]) for g in range(3)]))
    output = dict(lives=results, paired=paired)
    (HERE/"metrics.json").write_text(json.dumps(output, indent=2)+"\n", encoding="utf-8")
    for method in ("temporal","second_ridge","temporal_ridge"):
        for level in (32,64,128):
            subset = [r for r in results if r["method"] == method and r["level"] == level]
            means = [round(100*statistics.mean(r["endpoints"][g][str(g)] for r in subset), 2)
                     for g in range(3)] if subset else []
            print(method, level, len(subset), means, "gate", sum(r["gate"] for r in subset))


if __name__ == "__main__":
    main()
