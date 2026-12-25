"""Independent POPPER calculations from saved records; no worker analysis imports."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[k]="1"
import gzip, json, hashlib, subprocess, time
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
ROOT=P.parents[1]
M=("candidate","full","r6","raw","white")
def sha(b): return hashlib.sha256(b).hexdigest()
def norm(b): return b.removeprefix(b"\xef\xbb\xbf").replace(b"\r\n",b"\n")
def read(n): return json.loads((P/n).read_text(encoding="utf-8"))
def records(n):
    with gzip.open(P/n,"rt",encoding="utf-8") as f: return [json.loads(l) for l in f]
def score(y,p):
    assert len(y)==len(p)>0 and set(y+p)<=set("+-")
    hits=sum(a==b for a,b in zip(y,p))
    return hits/len(y), sum(sum(a==b for a,b in zip(y,p) if a==c)/y.count(c) for c in "+-")/2
def mean(v): return float(np.mean(v))
def pair(v):
    a=np.array(v); g=np.random.default_rng(91377)
    boot=a[g.integers(len(a),size=(10000,len(a)))].mean(axis=1)
    return dict(mean=mean(a),positive=int(sum(x>0 for x in v)),ci95=np.quantile(boot,[.025,.975]).tolist(),world_differences=v)
def recovery(y,p):
    prev=False
    for e in range(32,len(y)+1,32):
        good=score(y[e-32:e],p[e-32:e])[0]>=.85
        if prev and good: return dict(labels=e,censored=False)
        prev=good
    return dict(labels=len(y),censored=True)
def main():
    start=time.process_time(); lock=read("manifest.json"); status=read("status.json"); ledger=read("ledger.json")
    hashes={}
    for n,h in lock["sources"].items():
        rel=(P/n).relative_to(ROOT).as_posix()
        blob=subprocess.check_output(["git","show","940d7ac:"+rel],cwd=ROOT)
        assert sha(norm((P/n).read_bytes()))==sha(norm(blob))==h
        hashes[n]=h
    for n,key in (("manifest.json","lock_sha256"),("dev.jsonl.gz","dev_sha256"),("test.jsonl.gz","test_sha256"),("ledger.json","ledger_sha256")):
        assert sha((P/n).read_bytes())==status[key]
        hashes[n]=status[key]
    assert ledger["lock_sha256"]==status["lock_sha256"]
    sources={"research/CAJAL-ADAPTIVE-REPRESENTATION.ru.md":"b5f71acfe88df474de32bc616e40199998ae6bc335cc882f9f09f4202d0b9bd1",
      "research/DARWIN-ADAPTIVE-REPRESENTATION.ru.md":"909562e00e010cbb66140c86636af894b3d0cd9c25d71e5919478e8e13e52efe",
      "experiments/DS-NIGHT-PARAMETER-SEARCH/POPPER.md":"f8990a409722a9fd0d00b6e5ac8e156d44fb2c3a0c28bb04cbc7054da7802f3c",
      "experiments/DS-NIGHT-PARAMETER-SEARCH/model.py":"68aa16e017e42dda105f07e92a7b58bef265cf0d9a89481bdc7b46173bc42c4b",
      "experiments/DS-RANK-SNR-DIAGNOSTIC/POPPER.md":"71832c1f91bdb1164bd7aadb58211c1201c3e2073903d109d8fbeba3d640512d"}
    for n,h in sources.items():
        blob=subprocess.check_output(["git","show","940d7ac:"+n],cwd=ROOT)
        assert sha(norm((ROOT/n).read_bytes()))==sha(norm(blob))==h,(n,sha(norm((ROOT/n).read_bytes())))
    dev=records("dev.jsonl.gz"); test=records("test.jsonl.gz")
    def index(rows):
        d={}
        for r in rows:
            key=(r["seed"],r["method"],r["stress"])
            assert key not in d and r["complete"] and r["position"]==6656
            assert len(r["phases"])==6 and all(len(p["y"])==len(p["pred"])==1024 for p in r["phases"])
            d[key]=r
        for s in {r["seed"] for r in rows}:
            for stress in {r["stress"] for r in rows if r["seed"]==s}:
                group=[r for r in rows if r["seed"]==s and r["stress"]==stress]
                assert len({r["stream_sha256"] for r in group})==1
                assert all([p["y"] for p in r["phases"]]==[p["y"] for p in group[0]["phases"]] for r in group)
        return d
    d=index(dev); t=index(test)
    assert set(d)=={(s,m,False) for s in range(126900,126904) for m in M}|{(s,m,True) for s in range(126900,126904) for m in ("candidate","full","raw")}
    assert set(t)=={(s,m,False) for s in range(127000,127016) for m in M}
    ds=read("dev-summary.json"); ts=read("test-summary.json")
    devmeans={}; counts={}
    for stress in (False,True):
        tag="stress" if stress else "normal"; devmeans[tag]={}
        for m in (("candidate","full","raw","oracle") if stress else M+("oracle",)):
            values=[]
            for s in range(126900,126904):
                r=d[s,"raw" if m=="oracle" else m,stress]
                vals=[]
                for i,f in ((2,"C"),(3,"D")):
                    p=r["phases"][i]; v=score(p["y"][-256:],p["oracle" if m=="oracle" else "pred"][-256:])[1]
                    assert abs(v-ds["worlds"][tag][str(s)][m][f])<1e-12 if m in ds["worlds"][tag][str(s)] else True
                    vals.append(v)
                values.append(vals)
            devmeans[tag][m]=np.mean(values,axis=0).tolist()
            if not stress and m in ("raw","full","oracle"):
                counts[m]=[sum(v[i]>=(.85 if m=="oracle" else .80) for v in values) for i in range(2)]
    errors={m:[] for m in M}; ret={f:[] for f in "AB"}; diag={m:{"fresh":[],"equal":[]} for m in M[:2]}
    phase={f:{m:[] for m in M} for f in "CD"}; recovery_out={m:{} for m in M}
    for s in range(127000,127016):
        for m in M:
            r=t[s,m,False]; ps=r["phases"]
            acc=[score(p["y"][:256],p["pred"][:256])[0] for p in ps[2:4]]
            errors[m].append(1-sum(acc)/2)
            for i,f in enumerate("CD"): phase[f][m].append(acc[i])
            w=ts["worlds"][str(s)][m]
            for i,p in enumerate(ps):
                for n in (32,64,128,256,512,1024):
                    a,b=score(p["y"][:n],p["pred"][:n]); q=w["phases"][str(i)]["curve"][str(n)]
                    assert abs(a-q["accuracy"])<1e-12 and abs(b-q["balanced"])<1e-12
                if i>=4:
                    assert recovery(p["y"],p["pred"])==w["return_recovery"]["AB"[i-4]]
            for f,ini in (("0","1536"),("1","2560")):
                before=score(r["probe_y"][int(f)],r["probes"][ini][f])[0]
                after=score(r["probe_y"][int(f)],r["probes"]["4608"][f])[0]
                if m=="candidate": ret["AB"[int(f)]].append(before>=.8 and after>=.8 and before-after<=.05+1e-12)
            if m in M[:2]:
                p=ps[2]; warm=acc[0]
                for k in ("fresh","equal"): diag[m][k].append(warm-score(p["y"][:256],p[k][:256])[0])
    gains={m:pair([a-b for a,b in zip(errors[m],errors["candidate"])]) for m in M[1:]}
    for m,g in gains.items():
        q=ts["comparisons_gain"][m]
        assert g["positive"]==q["positive"] and np.allclose(g["world_differences"],q["world_differences"],atol=1e-14) and np.allclose(g["ci95"],q["ci95"],atol=1e-14)
    for m in M: assert abs(mean(errors[m])-ts["mean_error"][m])<1e-12
    for m in M[:2]:
        for k in ("fresh","equal"):
            assert np.allclose(pair(diag[m][k])["ci95"],ts["diagnostic_gain"][m][k]["ci95"])
    workers=ledger["workers"]; assert len(workers)==len(dev)+len(test)
    costs={}
    for m in M:
        ww=[w for w in workers if w["method"]==m]
        costs[m]={"cpu":sum(w["cpu"] for w in ww),"rss":max(w["peak_rss"] for w in ww)}
        assert abs(costs[m]["cpu"]-ledger["methods"][m]["cpu"])<1e-9
        assert costs[m]["rss"]==ledger["methods"][m]["peak_rss"]
    assert abs(sum(w["cpu"] for w in workers)+ledger["parent_cpu"]-ledger["total_cpu"])<1e-9
    for r in dev+test:
        w=[w for w in workers if all(w[k]==r[k] for k in ("seed","method","stress","stage"))]
        assert len(w)==1 and abs(w[0]["cpu"]-r["resources"]["process_cpu"]-r["resources"]["child_cpu"])<1.1
    result=dict(hashes=hashes,historical_hashes=sources,dev_counts=counts,dev_balanced_means=devmeans,
      errors={m:mean(v) for m,v in errors.items()},gains=gains,
      phase_gain={f:{m:mean([a-b for a,b in zip(phase[f]["candidate"],phase[f][m])]) for m in M[1:]} for f in "CD"},
      retention_candidate={f:sum(v) for f,v in ret.items()},
      diagnostic={m:{k:pair(v) for k,v in dd.items()} for m,dd in diag.items()},
      costs=costs,total_cpu=ledger["total_cpu"],parent_cpu=ledger["parent_cpu"],
      cpu_ratio=costs["candidate"]["cpu"]/costs["full"]["cpu"],rss_ratio=costs["candidate"]["rss"]/costs["full"]["rss"])
    result["audit_calculation_cpu_s"]=time.process_time()-start
    (P/"popper-metrics.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("metrics PASS",result["errors"],counts)
if __name__=="__main__": main()
