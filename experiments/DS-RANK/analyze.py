"""Pre-specified paired analysis of saved predictions; never trains."""
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
RANKS=(3,6,12)
CONFIGS=("temporal-3","temporal-6","temporal-12","whiten","raw")
SEEDS=tuple(range(110800,110808))

def load(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))

def accuracy(pred,target):
    assert len(pred)==len(target)
    return float(np.mean(np.asarray(pred,dtype=object)==np.asarray(target,dtype=object)))

def metrics(row,arm):
    t=row["targets"]
    d=row[arm]
    c={k:accuracy(p,t[2]) for k,p in d["c"].items()}
    before=[accuracy(p,y) for p,y in zip(d["ab_before"],t)]
    after=[accuracy(p,y) for p,y in zip(d["ab_after"],t)]
    return dict(early=(c["1"]+c["2"])/2,c0=c["0"],c1=c["1"],c2=c["2"],c4=c["4"],
                a_pre=before[0],b_pre=before[1],a_post=after[0],b_post=after[1],
                a_drop=before[0]-after[0],b_drop=before[1]-after[1])

def interval(x):
    x=np.asarray(x,dtype=float)
    idx=np.random.default_rng(110899).integers(0,len(x),size=(10000,len(x)))
    lo,hi=np.quantile(x[idx].mean(axis=1),[.025,.975])
    return dict(mean=float(x.mean()),lo=float(lo),hi=float(hi))

def main():
    data={c:load(f"test-{c}.json") for c in CONFIGS}
    rows={}
    for config,d in data.items():
        assert not d.get("partial")
        assert len(d["rows"])==len(SEEDS)*len(RANKS)
        for row in d["rows"]:
            key=(row["seed"],row["true_rank"])
            assert key not in rows.setdefault(config,{})
            rows[config][key]=row
    for seed in SEEDS:
        for rank in RANKS:
            key=(seed,rank)
            assert len({rows[c][key]["stream_sha256"] for c in CONFIGS})==1
            assert all(rows[c][key]["targets"]==rows[CONFIGS[0]][key]["targets"] for c in CONFIGS)
    cells={}
    vectors={}
    for rank in RANKS:
        for config in CONFIGS:
            for arm in ("warm","fresh_ab","fresh_c"):
                ms=[metrics(rows[config][seed,rank],arm) for seed in SEEDS]
                key=f"{rank}/{config}/{arm}"
                vectors[key]={k:np.array([m[k] for m in ms]) for k in ms[0]}
                cells[key]={k:interval(v) for k,v in vectors[key].items()}
    def contrast(rank,left,right,metric="early"):
        a=vectors[f"{rank}/{left}"][metric]
        b=vectors[f"{rank}/{right}"][metric]
        return interval(a-b)
    contrasts={}
    for rank in RANKS:
        matched=f"temporal-{rank}/warm"
        for config in CONFIGS:
            contrasts[f"{rank}/matched-minus-{config}"]=contrast(rank,matched,f"{config}/warm")
            contrasts[f"{rank}/{config}-warm-minus-fresh"]=contrast(rank,f"{config}/warm",f"{config}/fresh_ab")
    loss={str(r):contrasts[f"{r}/matched-minus-temporal-6"] for r in (3,12)}
    sensitive=any(v["mean"]>=.05 and v["lo"]>0 for v in loss.values())
    robust=all(v["hi"]<=.05 for v in loss.values())
    verdict="SENSITIVE" if sensitive else "ROBUST_WITHIN_MARGIN" if robust else "INCONCLUSIVE"
    quality={}
    for rank in RANKS:
        for config in CONFIGS:
            m=cells[f"{rank}/{config}/warm"]
            quality[f"{rank}/{config}"]=dict(c4=m["c4"]["mean"]>=.75 and m["c4"]["lo"]>.125,
                retention=all(m[k]["mean"]>=.75 for k in ("a_pre","b_pre","a_post","b_post"))
                    and all(m[k]["mean"]<=.05 for k in ("a_drop","b_drop")))
    resources={}
    for c,d in data.items():
        dev=load(f"dev-{c}.json")
        resources[c]=dict(dev_cpu=dev["cpu"],test_cpu=d["cpu"],
            total_cpu=dev["cpu"]+d["cpu"],peak_rss=max(dev["peak_rss"],d["peak_rss"]),
            mean_world_cpu=float(np.mean([r["cpu"] for r in d["rows"]])),
            mean_world_wall=float(np.mean([r["wall"] for r in d["rows"]])),
            mean_passive_state_bytes=float(np.mean([r["passive_state_bytes"] for r in d["rows"]])))
    result=dict(verdict=verdict,primary_loss=loss,cells=cells,contrasts=contrasts,
                quality=quality,resources=resources,energy="NOT_MEASURED",
                pairing_verified=True)
    with (HERE/"summary.json").open("x",encoding="utf-8",newline="\n") as f:
        json.dump(result,f,sort_keys=True,separators=(",",":"),allow_nan=False)
        f.write("\n")
    print(verdict,json.dumps(loss))

if __name__=="__main__":
    main()
