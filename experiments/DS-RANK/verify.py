"""Post-run integrity checks only. Does not train or act as independent review."""
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import analyze as a

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]

def digest(b):
    return hashlib.sha256(b).hexdigest()

def matches(path,h):
    raw=path.read_bytes()
    lf=raw.replace(b"\r\n",b"\n")
    mixed = lf[:-1]+b"\r\n" if lf.endswith(b"\n") else lf
    return any(digest(b)==h for b in (raw,lf,lf.replace(b"\n",b"\r\n"),mixed))

def main():
    manifest=a.load("manifest.json")
    assert all(matches(ROOT/p,h) for p,h in manifest["inputs"].items())
    gate=a.load("gate.json")
    assert gate["authorized"] and matches(HERE/"manifest.json",gate["manifest_sha256"])
    assert all(matches(HERE/p,h) for p,h in gate["dev_sha256"].items())
    summary=a.load("summary.json")
    family={"temporal":0.,"whiten":0.,"raw":0.}
    rows={}
    vectors={}

    for config in a.CONFIGS:
        d=a.load(f"test-{config}.json")
        dev=a.load(f"dev-{config}.json")
        marker=a.load(f"started-{config}.json")
        assert marker["manifest_sha256"]==gate["manifest_sha256"]
        assert len(d["rows"])==24 and len(dev["rows"])==6
        family[config.split("-")[0]]+=d["cpu"]+dev["cpu"]
        assert max(d["peak_rss"],dev["peak_rss"])<=512*1024**2
        for row in d["rows"]:
            seed,rank=row["seed"],row["true_rank"]
            assert seed in a.SEEDS and rank in a.RANKS
            key=(seed,rank)
            if key in rows:
                assert rows[key]==(row["stream_sha256"],row["targets"])
            rows[key]=(row["stream_sha256"],row["targets"])
        lookup={(r["seed"],r["true_rank"]):r for r in d["rows"]}
        for rank in a.RANKS:
            for arm in ("warm","fresh_ab","fresh_c"):
                ms=[a.metrics(lookup[seed,rank],arm) for seed in a.SEEDS]
                vectors[(rank,config,arm)]=[m["early"] for m in ms]
                for metric in ms[0]:
                    actual=a.interval([m[metric] for m in ms])
                    expected=summary["cells"][f"{rank}/{config}/{arm}"][metric]
                    assert all(abs(actual[k]-expected[k])<1e-12 for k in actual)
    for rank in a.RANKS:
        left=vectors[(rank,f"temporal-{rank}","warm")]
        for config in a.CONFIGS:
            right=vectors[(rank,config,"warm")]
            actual=a.interval([x-y for x,y in zip(left,right)])
            expected=summary["contrasts"][f"{rank}/matched-minus-{config}"]
            assert all(abs(actual[k]-expected[k])<1e-12 for k in actual)
    assert max(family.values())<=300
    assert len(rows)==24
    print("PASS: input hashes (LF/CRLF), gate, budgets, paired streams, all cell intervals",family)

if __name__=="__main__":
    main()
