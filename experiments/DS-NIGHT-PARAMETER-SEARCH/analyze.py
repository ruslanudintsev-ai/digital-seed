"""Summarize saved results without generating or accessing any worlds."""
import json
from pathlib import Path
import statistics
import run as r

H = Path(__file__).resolve().parent


def describe(rows, baseline):
    ms = [r.metrics(x) for x in rows]
    bs = [r.metrics(x) for x in baseline]
    mean = lambda xs: statistics.mean(xs)
    return dict(lives=len(rows), worst=min(x["worst"] for x in ms),
        max_drop=max(x["drop"] for x in ms), gates=sum(x["gate"] for x in ms),
        mean_endpoints=[mean(x["endpoints"][g] for x in ms) for g in range(3)],
        mean_return=[mean(x["returned"][g] for x in ms) for g in range(2)],
        sustained=[sum(x["sustained"][g]["first"] is not None for x in ms) for g in range(4)],
        paired_endpoint_pp=[100*mean(x["endpoints"][g]-b["endpoints"][g]
                                    for x,b in zip(ms,bs)) for g in range(3)] if bs else None,
        paired_worst_pp=100*mean(x["worst"]-b["worst"] for x,b in zip(ms,bs)) if bs else None,
        cpu=sum(x["cpu"] for x in rows), eval_cpu=sum(x["eval_cpu"] for x in rows),
        passive_cpu=sum(x["passive_cpu"] for x in rows),
        max_state_bytes=max(x["state_bytes"] for x in rows),
        pairs_per_life=rows[0]["pairs"], labels_per_life=rows[0]["labels"])


def summarize(filename, seeds):
    rows = r.read_rows(H/filename)
    ix = r.index(rows)
    configs = sorted(set(tuple(x["config"]) for x in rows), key=lambda x: tuple(map(str,x)))
    result = []
    for c in configs:
        keys = [(s, rank) for s in seeds for rank in r.m.RANKS]
        available = [(s, rank) for s, rank in keys if r.key(s, rank, c) in ix]
        group = [ix[r.key(s, rank, c)] for s, rank in available]
        base = (6, .1, 16, c[3], c[4], "temporal")
        matched = all(r.key(s, rank, base) in ix for s, rank in available)
        baseline = [ix[r.key(s, rank, base)] for s, rank in available] if matched else []
        desc = describe(group, baseline)
        desc.update(config=c, complete=len(group)==len(keys), matched_baseline=matched)
        result.append(desc)
    return result


def main():
    out = dict(dev=summarize("dev.jsonl", r.m.DEV))
    if (H/"validation.jsonl").exists():
        out["validation"] = summarize("validation.jsonl", r.m.VALID)
    out["sessions"] = r.read_rows(H/"sessions.jsonl")
    r.write(H/"summary.json", out)
    for split in ("dev", "validation"):
        for x in out.get(split, []):
            print(split, x["config"], "n", x["lives"], "worst", round(100*x["worst"],2),
                  "drop", round(100*x["max_drop"],2), "gates", x["gates"],
                  "ABC", [round(100*v,2) for v in x["mean_endpoints"]])


if __name__ == "__main__":
    main()
