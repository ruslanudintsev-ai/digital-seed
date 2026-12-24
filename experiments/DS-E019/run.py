"""DS-E019: one preregistered geometry diagnostic; E018 supplies fixed primitives."""
import os
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = "1"
import gzip
import hashlib
import importlib.util
import json
import pickle
import platform
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e018", ROOT.parent/"DS-E018"/"run.py")
e = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = e
spec.loader.exec_module(e)
DEV = (101000, 101001, 101002)
TEST = tuple(range(102000, 102006))
METHODS = ("temporal", "shuffled", "pca", "fixed", "unprojected")
VARIANTS = ("raw", "center_rms")
BUDGETS = (0, 60, 240)
START = time.process_time()
WALL = time.perf_counter()

def guard():
    if time.process_time()-START > 290:
        raise RuntimeError("CPU budget reached")

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def trajectory_images(seed, world, factors, on_b=False):
    r = e.rng(seed, 140+world+10*int(on_b))
    bg = e.background(seed, 1 if on_b else world)
    classes = range(world*5, world*5+5)
    support = np.stack([e.render(c, 23.5, 23.5, 1, bg, r, factors)
                        for c in classes for _ in range(4)])
    paths = []
    for _ in range(8):
        cx, cy = [r.uniform(10, 15) if r.integers(2)==0 else r.uniform(32, 37) for _ in range(2)]
        scale = r.uniform(.65, .75) if r.integers(2)==0 else r.uniform(1.30, 1.50)
        path = []
        for t in range(4):
            if t:
                cx, cy = np.clip(np.array([cx, cy])+r.uniform(-.6, .6, 2), 9.5, 37.5)
                scale = np.clip(scale+r.uniform(-.01, .01), .64, 1.51)
            path.append((cx, cy, scale, bg+r.uniform(-3, 3)))
        paths.append(path)
    query = np.stack([e.render(c, x, y, s, b, r, factors)
                      for c in classes for path in paths for x, y, s, b in path])
    return support, query

def pack(images):
    t = time.process_time()
    rgb = e.normalized(images)
    norm_time = time.process_time()-t
    t = time.process_time()
    raw = e.features(images)
    raw_time = time.process_time()-t
    t = time.process_time()
    centered = (rgb.reshape(-1, 48, 48, 3)*255 + 128).astype(np.float32)
    norm = e.features(centered)
    feature_time = time.process_time()-t
    guard()
    return {"raw": raw, "center_rms": norm, "rgb": rgb}, {"raw": raw_time, "center_rms": norm_time+feature_time, "rgb": norm_time}

def encode(method, state, f):
    if method == "unprojected":
        return f
    if method == "fixed":
        return f @ e.INITIAL
    return state.encode(f)

def choose(support, labels, query, seed):
    # Average squared distance over all four frames to each support.
    # A shared random support order makes exact ties independent of class order.
    order = e.rng(seed, 190).permutation(len(labels))
    support = support[order].astype(np.float64)
    query = query.astype(np.float64)
    d = ((query*query).sum(1)[:, None]+(support*support).sum(1)[None, :]
         - 2*query @ support.T)
    d = np.maximum(d, 0).reshape(-1, 4, len(labels)).mean(1)
    idx = d.argmin(1)
    best = d[np.arange(len(idx)), idx]
    second = np.partition(d, 1, axis=1)[:, 1]
    ties = int(np.sum(second-best <= 1e-12*np.maximum(1, abs(best))))
    return np.asarray(labels)[order[idx]], best, ties, float(np.min(second-best))

LABELS = e.LABELS

def evaluate(data, variant, method, state, budget, fresh, seed):
    key = "rgb" if method=="rgb" else variant
    def enc(p):
        return p[key] if method=="rgb" else encode(method, state, p[key])
    rows = []
    for phase in (3, 4):
        supports, labels = [], []
        for w in (0, 1):
            ix = [i for i in range(20) if i//4 < phase]
            supports.append(enc(data[w][0])[ix])
            labels.extend(int(LABELS[5*w+i//4]) for i in ix)
        supports = np.concatenate(supports)
        for w in (0, 1, 2):
            if w==2 and (budget!=0 or fresh):
                continue
            if w==2:
                ix = [i for i in range(20) if i//4 < phase]
                ss = enc(data[0][0])[ix]
                ll = np.repeat(LABELS[:phase], 4)
                truth = np.repeat(LABELS[:5], 8)
            else:
                ss, ll = supports, labels
                truth = np.repeat(LABELS[5*w:5*w+5], 8)
            p, d, ties, gap = choose(ss, ll, enc(data[w][1]), seed)
            rows.append(dict(variant=variant, method=method, budget=budget, fresh=fresh,
                             phase=phase, domain=("A", "B", "A_on_B")[w],
                             truth=truth.tolist(), pred=p.tolist(), dist=d.tolist(),
                             ties=ties, min_gap=gap))
    return rows

def run_pair(seed, factors):
    states = {(v,m): e.Projector() for v in VARIANTS for m in METHODS[:3]}
    fresh_states = {(v,m): e.Projector() for v in VARIANTS for m in METHODS[:3]}
    costs = []
    moving, _ = e.train_stream(seed, 0, factors)
    f, seconds = pack(moving)
    del moving
    order = e.rng(seed, 170).permutation(240)
    a_cost = {}
    for v in VARIANTS:
        for m in METHODS[:3]:
            t = time.process_time()
            states[v,m].update(f[v][order] if m=="shuffled" else f[v], pca=m=="pca")
            a_cost[v,m] = seconds[v]+time.process_time()-t
    del f
    data = {}
    for w in (0, 1, 2):
        s, q = trajectory_images(seed, 0 if w==2 else w, factors, w==2)
        data[w] = (pack(s)[0], pack(q)[0])
    records = []
    b_cost = {(v,m,f): 0. for v in VARIANTS for m in METHODS for f in (False, True)}
    checkpoints = []
    for budget in BUDGETS:
        if budget:
            if budget==60:
                moving, _ = e.train_stream(seed, 1, factors)
                order_b = np.concatenate((e.rng(seed, 171).permutation(60), 60+e.rng(seed, 172).permutation(180)))
            lo, hi = (0, 60) if budget==60 else (60, 240)
            f, seconds = pack(moving[lo:hi])
            for v in VARIANTS:
                for m in METHODS[:3]:
                    z = f[v][order_b[lo:hi]-lo] if m=="shuffled" else f[v]
                    for fr, pool in ((False, states), (True, fresh_states)):
                        t = time.process_time()
                        pool[v,m].update(z, pca=m=="pca")
                        b_cost[v,m,fr] += seconds[v]+time.process_time()-t
            del f
            if budget==240:
                del moving
        for v in VARIANTS:
            for m in METHODS+("rgb",):
                for fr, pool in ((False, states), (True, fresh_states)):
                    state = pool.get((v,m))
                    if state is not None:
                        blob = pickle.dumps(state, protocol=5)
                        restored = pickle.loads(blob)
                        probe = data[0][0][v]
                        if not np.array_equal(state.encode(probe), restored.encode(probe)):
                            raise RuntimeError("checkpoint mismatch")
                        checkpoints.append(dict(variant=v, method=m, budget=budget, fresh=fr,
                                                bytes=len(blob), frames=state.n, rank=state.rank))
                    records.extend(evaluate(data, v, m, state, budget, fr, seed))
                    costs.append(dict(variant=v, method=m, budget=budget, fresh=fr,
                                      a_cpu=0 if fr else a_cost.get((v,m), 0),
                                      b_cpu=b_cost.get((v,m,fr), 0)))
        guard()
    return records, costs, checkpoints

def key(r):
    return tuple(r[k] for k in ("variant","method","budget","fresh","phase","domain"))

def calibrate(records):
    values = {}
    for r in records:
        known = e.known_labels(r["phase"], r["domain"]=="A_on_B")
        values.setdefault(key(r), []).extend(d for y,d in zip(r["truth"],r["dist"]) if y in known)
    return {k: float(np.percentile(v,95)) for k,v in values.items()}

def summarize(records, thresholds):
    result = []
    for r in records:
        known = e.known_labels(r["phase"], r["domain"]=="A_on_B")
        y,p,d = map(np.asarray, (r["truth"],r["pred"],r["dist"]))
        mask = np.isin(y, list(known))
        reject = d > thresholds[key(r)]
        op = np.where(reject, -1, p)
        truth = np.where(mask,y,-1)
        confusion = {}
        for c in np.unique(y):
            vals, counts = np.unique(op[y==c], return_counts=True)
            confusion[str(c)] = dict(zip(map(str, vals), map(int,counts)))
        result.append({k:r[k] for k in ("variant","method","budget","fresh","phase","domain","ties","min_gap")}
                      | dict(known=float(np.mean(p[mask]==y[mask])),
                             open_balanced=float(np.mean([np.mean(op[y==c]==truth[y==c]) for c in np.unique(y)])),
                             unknown_reject=float(reject[~mask].mean()), false_reject=float(reject[mask].mean()),
                             auc=e.auc(d[~mask],d[mask]), confusion=confusion,
                             threshold=thresholds[key(r)]))
    return result

def get(rows,v,m,b=0,f=False,p=4,d="B",metric="known"):
    return next(r[metric] for r in rows if key(r)==(v,m,b,f,p,d))

def gates(pairs):
    def vals(v,m,**kw):
        return np.array([get(p["metrics"],v,m,**kw) for p in pairs])
    out = {}
    for v in VARIANTS:
        t = vals(v,"temporal")
        diffs = {m:(t-vals(v,m)).tolist() for m in ("shuffled","pca","fixed","unprojected","rgb")}
        wins = {m: bool(np.mean(diffs[m]) >= .05-1e-12 and np.sum(np.array(diffs[m])>0)>=4)
                for m in ("shuffled","fixed")}
        drop = vals(v,"temporal",d="A")-vals(v,"temporal",b=240,d="A")
        warm = vals(v,"temporal",b=240)-vals(v,"temporal",b=240,f=True)
        out[v] = dict(differences=diffs, temporal_gates=wins, retention_drop=drop.tolist(),
                      retention_pass=bool(drop.mean()<=.02+1e-12), warm_difference=warm.tolist(),
                      warm_pass=bool(warm.mean()>=.02-1e-12 and (warm>0).sum()>=4))
    out["normalization_gain"] = (vals("center_rms","unprojected")-vals("raw","unprojected")).tolist()
    return out

def main():
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,default=ROOT)
    out=ap.parse_args().out
    lock=json.loads((ROOT/"lock.json").read_text(encoding="utf-8-sig"))
    for name,h in lock.items():
        if digest(ROOT/name)!=h:
            raise RuntimeError("preregistration mismatch: "+name)
    sha=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    if subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],text=True).strip():
        raise RuntimeError("tracked worktree must be clean at execution start")
    out.mkdir(parents=True,exist_ok=True)
    if (out/"results.json").exists() or (out/"raw.json.gz").exists():
        raise RuntimeError("output exists")
    result=dict(status="RUNNING", start_sha=sha, start_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
                hashes_start=lock, dev_positive={}, pairs=[], energy="NOT_MEASURED",
                environment=dict(python=platform.python_version(),numpy=np.__version__,platform=platform.platform()))
    raw={"dev":{},"test":{}}
    try:
        factors=e.shape_factors()
        scores=[]
        for seed in DEV:
            vals=[]
            for w in (0,1):
                s,q=trajectory_images(seed,w,factors)
                sr=e.normalized(s[:16])
                qr=e.normalized(q).reshape(5,8,4,-1)[:4].reshape(128,-1)
                p,_,_,_=choose(sr,np.repeat(np.arange(4),4),qr,seed)
                vals.append(float(np.mean(p==np.repeat(np.arange(4),8))))
            result["dev_positive"][seed]=vals
            scores.extend(vals)
        if np.mean(scores)<.90:
            result["status"]="FAIL_DEV_GATE_STOP"
            return
        dev=[]
        for seed in DEV:
            r,_,_=run_pair(seed,factors)
            raw["dev"][seed]=r
            dev.extend(r)
        thresholds=calibrate(dev)
        for seed in TEST:
            r,c,k=run_pair(seed,factors)
            raw["test"][seed]=r
            result["pairs"].append(dict(seed=seed,metrics=summarize(r,thresholds),costs=c,checkpoints=k))
            print("completed",seed,flush=True)
        result["gates"]=gates(result["pairs"])
        result["status"]="COMPLETE"
    except Exception as exc:
        result["status"]="FAIL_OR_STOP"
        result["error"]=repr(exc)
        raise
    finally:
        result["hashes_end"]={n:digest(ROOT/n) for n in lock}
        result["resources"]=dict(cpu_seconds=time.process_time()-START,wall_seconds=time.perf_counter()-WALL,
                                 peak_rss_bytes=e.peak_rss(),process_count=1,blas_threads=1)
        with gzip.open(out/"raw.json.gz","wt",encoding="utf-8") as f:
            json.dump(raw,f,separators=(",",":"))
        (out/"results.json").write_text(json.dumps(result,ensure_ascii=False,separators=(",",":")),encoding="utf-8")
        print(result["status"],result["resources"],flush=True)

if __name__=="__main__":
    main()
