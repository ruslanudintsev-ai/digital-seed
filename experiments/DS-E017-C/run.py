"""DS-E017-C: isolated moving RGB diagnostic. No core or private state."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import ctypes
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEV = tuple(range(99100, 99103))
TEST = tuple(range(99200, 99206))
STAGES = ("A1","A4","A16","B1","B4","B16")
N = 24

def utc():
    return datetime.now(timezone.utc).isoformat()

def dump(path, data):
    path.write_text(json.dumps(data, sort_keys=True, separators=(",",":"), allow_nan=False)+"\n", encoding="utf-8")

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def rss():
    if os.name == "nt":
        from ctypes import wintypes as w
        class Counters(ctypes.Structure):
            _fields_ = [("cb",w.DWORD),("faults",w.DWORD)]+[(n,ctypes.c_size_t) for n in
                ("peak","working","peak_paged","paged","peak_nonpaged","nonpaged","pagefile","peak_pagefile")]
        c = Counters()
        c.cb = ctypes.sizeof(c)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = w.HANDLE
        fn = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        fn.argtypes = [w.HANDLE,ctypes.POINTER(Counters),w.DWORD]
        if not fn(kernel.GetCurrentProcess(),ctypes.byref(c),c.cb):
            raise OSError(ctypes.get_last_error())
        return int(c.peak)
    import resource, sys
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(v if sys.platform == "darwin" else v*1024)

def render(rng, shape, fixed=False, held=False):
    # Shape identities exist only in the environment and evaluator.
    yy,xx = np.mgrid[:N,:N]
    center = rng.uniform(6,18,2)
    if fixed:
        center[:] = 12
    radius = rng.uniform(3.1,4.8) if held else rng.uniform(2.8,4.2)
    x,y = (xx-center[0])/radius,(yy-center[1])/radius
    if shape == 0:
        mask = x*x+y*y <= 1
    elif shape == 1:
        mask = (abs(x)<=.87)&(abs(y)<=.87)
    elif shape == 2:
        mask = (y>=-1)&(y<=1)&(abs(x)<=(y+1)/2)
    else:
        mask = abs(x)+abs(y)<=1.2
    bg = rng.uniform(205,225,3)
    color = rng.uniform(20,145,3)
    im = np.broadcast_to(bg,(N,N,3)).copy()
    if held:
        im += ((xx-(N-1)/2)/N)[...,None]*rng.uniform(-20,20,3)
    im[mask] = color
    im += rng.normal(0,2,im.shape)
    return np.clip(np.rint(im),0,255).astype(np.uint8)

def pooled(x):
    return x.astype(float).reshape(6,4,6,4,3).mean(axis=(1,3)).reshape(-1)/255

def align(x):
    # Generic RGB contrast centroid relative to the image border.
    f = x.astype(float)
    border = np.concatenate((f[0],f[-1],f[1:-1,0],f[1:-1,-1]))
    bg = np.median(border,axis=0)
    weight = np.maximum(np.linalg.norm(f-bg,axis=2)-20,0)
    total = weight.sum()
    if total == 0:
        return f.reshape(-1)/255
    yy,xx = np.mgrid[:N,:N]
    dy = int(np.rint((N-1)/2-(weight*yy).sum()/total))
    dx = int(np.rint((N-1)/2-(weight*xx).sum()/total))
    return np.roll(f,(dy,dx),axis=(0,1)).reshape(-1)/255

def patches(x):
    f = x.astype(float)/255
    p = np.lib.stride_tricks.sliding_window_view(f,(5,5),axis=(0,1))[::2,::2]
    p = p.reshape(-1,3,25)
    return (p-p.mean(axis=2,keepdims=True)).reshape(-1,75)

def local_basis(frames):
    # Fixed deterministic subsampling of unlabeled observations.
    p = np.concatenate([patches(x)[::8] for x in frames])
    _,u = np.linalg.eigh(p.T@p / len(p))
    return u[:,-16:]

def local_features(x, basis):
    return np.abs(patches(x)@basis).mean(axis=0)

def temporal_basis(features, shuffled):
    a,b = features[:,0],features[:,1]
    if shuffled:
        b = np.roll(b,1,axis=0)
    mu = (a.mean(axis=0)+b.mean(axis=0))*.5
    a,b = a-mu,b-mu
    cov = (a.T@a+b.T@b)/(2*len(a))
    cross = (a.T@b+b.T@a)/(2*len(a))
    v,u = np.linalg.eigh(cov)
    w = (u*(v.clip(0)+1e-5)**-.5)@u.T
    _,z = np.linalg.eigh(w@cross@w)
    return mu,w@z[:,-8:]

def local_models(seed):
    rng = np.random.default_rng(seed+700000)
    pairs = []
    for _ in range(96):
        s = int(rng.integers(4))
        pairs.append((render(rng,s),render(rng,s)))
    basis = local_basis([x for pair in pairs for x in pair])
    f = np.array([[local_features(x,basis) for x in pair] for pair in pairs])
    return basis, {name:temporal_basis(f,name=="local_shuffled") for name in
                   ("local_temporal","local_shuffled")}

def features(x, method, models):
    if method in ("raw","fixed_raw"):
        return x.astype(float).reshape(-1)/255
    if method == "pooled":
        return pooled(x)
    if method in ("aligned","fixed_aligned"):
        return align(x)
    basis, temporal = models
    mu,proj = temporal[method]
    return (local_features(x,basis)-mu)@proj

def world(seed, methods):
    rng = np.random.default_rng(seed)
    labels = ["token-"+str(i) for i in rng.permutation(1000000)[:2]]
    train = [(render(rng,s,held=False),s) for s in [0]*16+[1]*16]
    probes = [(render(rng,s,held=True),s) for s in range(4) for _ in range(12)]
    fixed_train = [(render(rng,s,True,False),s) for s in [0]*16+[1]*16]
    fixed_probe = [(render(rng,s,True,True),s) for s in range(4) for _ in range(12)]
    models = local_models(seed) if any(m.startswith("local_") for m in methods) else None
    out = {}
    sizes = {}
    for method in methods:
        tr,pr = (fixed_train,fixed_probe) if method.startswith("fixed_") else (train,probes)
        tx = np.array([features(x,method,models) for x,_ in tr])
        px = np.array([features(x,method,models) for x,_ in pr])
        # Direct squared distances avoid cancellation for identical inputs.
        ds = ((px[:,None,:]-tx[None,:,:])**2).mean(axis=2)
        result = {}
        for stage,n in zip(STAGES,(1,4,16,17,20,32)):
            indices = list(range(min(n,16)))+list(range(16,n))
            known = {0} if n<=16 else {0,1}
            d = ds[:,indices]
            nearest = np.argmin(d,axis=1)
            pred = [labels[tr[indices[i]][1]] for i in nearest]
            rows = [[float(d[j,i]), int(s), s in known,
                     bool(s in known and pred[j]==labels[s])]
                    for j,(i,(_,s)) in enumerate(zip(nearest,pr))]
            result[stage] = rows
        out[method] = result
        extra = 0
        if method.startswith("local_"):
            b,t = models
            extra = b.nbytes+sum(v.nbytes for v in t[method])
        sizes[method] = int(tx.nbytes+extra+sum(len(t.encode()) for t in labels))
    return out,sizes

def auc(rows):
    pos = np.array([-r[0] for r in rows if r[2]])
    neg = np.array([-r[0] for r in rows if not r[2]])
    return float(((pos[:,None]>neg).sum()+.5*(pos[:,None]==neg).sum())/(len(pos)*len(neg)))

def rates(rows,t):
    kp = sum(r[2] for r in rows)
    un = len(rows)-kp
    return {"known_accept":sum(r[2] and r[0]<=t for r in rows)/kp,
            "correct_known":sum(r[3] and r[0]<=t for r in rows)/kp,
            "false_accept":sum(not r[2] and r[0]<=t for r in rows)/un}

def threshold(rows, limit=None):
    candidates = [-1.0]+sorted(set(r[0] for r in rows))
    def objective(t):
        v = rates(rows,t)
        return v["correct_known"]+1-v["false_accept"]
    if limit is not None:
        candidates = [t for t in candidates if rates(rows,t)["false_accept"]<=limit]
        return max(candidates,key=lambda t:(rates(rows,t)["correct_known"],-t))
    return max(candidates,key=lambda t:(objective(t),-t))

def collect(seeds,methods):
    worlds, sizes = {},{}
    for seed in seeds:
        worlds[str(seed)], sizes[str(seed)] = world(seed,methods)
    return worlds,sizes

def pool_rows(worlds,method,stage):
    return [r for w in worlds.values() for r in w[method][stage]]

def calibrate(worlds,methods):
    return {m:{s:{"balanced":threshold(pool_rows(worlds,m,s)),
                  "fpr10":threshold(pool_rows(worlds,m,s),.1)} for s in STAGES} for m in methods}

def summarize(worlds,methods,limits):
    summary = {}
    for m in methods:
        summary[m] = {}
        for s in STAGES:
            rows = pool_rows(worlds,m,s)
            t = limits[m][s]
            summary[m][s] = {"auc":auc(rows),"balanced":rates(rows,t["balanced"]),
                "fpr10":rates(rows,t["fpr10"]),
                "per_world_auc":[auc(w[m][s]) for w in worlds.values()],
                "class_correct":{str(c):sum(r[3] and r[0]<=t["balanced"] for r in rows if r[1]==c)/
                    sum(r[1]==c for r in rows) for c in range(4) if any(r[1]==c and r[2] for r in rows)}}
    return summary

def gate(dev):
    raw = auc(pool_rows(dev,"raw","A16"))
    aligned = auc(pool_rows(dev,"aligned","A16"))
    fixed = auc(pool_rows(dev,"fixed_raw","A16"))
    return fixed>=.70 and aligned>=.70 and aligned-raw>=.03, {"fixed_raw":fixed,"aligned":aligned,"raw":raw}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run",action="store_true")
    args = parser.parse_args()
    if not args.run:
        parser.error("use --run in a frozen checkout")
    start,cpu = time.perf_counter(),time.process_time()
    files = [HERE/"run.py",HERE/"PROTOCOL.md",HERE/"test_experiment.py"]
    hashes = {p.name:sha(p) for p in files}
    head = subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    dirty = subprocess.check_output(["git","status","--porcelain","--"]+[str(p.relative_to(ROOT)) for p in files],cwd=ROOT,text=True)
    if dirty:
        raise RuntimeError("Commit protocol and code before running")
    if (HERE/"results.json").exists():
        raise RuntimeError("Results already exist; use an isolated frozen checkout")
    dump(HERE/"execution-start.json",{"utc":utc(),"head":head,"sha256":hashes})
    base = ("raw","pooled","aligned","fixed_raw","fixed_aligned")
    dev,ds = collect(DEV,base)
    proceed,diagnostic = gate(dev)
    methods = base
    if proceed:
        methods += ("local_temporal","local_shuffled")
        extra,es = collect(DEV,methods[-2:])
        for seed in dev:
            dev[seed].update(extra[seed])
            ds[seed].update(es[seed])
    limits = calibrate(dev,methods)
    dump(HERE/"thresholds.json",{"gate":proceed,"diagnostic":diagnostic,"thresholds":limits})
    test,ts = collect(TEST,methods)
    dump(HERE/"results.json",{"dev":dev,"test":test,"state_bytes":{"dev":ds,"test":ts}})
    dump(HERE/"summary.json",summarize(test,methods,limits))
    dump(HERE/"end.json",{"utc":utc(),"head":head,"inputs":hashes,
        "outputs":{n:sha(HERE/n) for n in ("thresholds.json","results.json","summary.json")},
        "cpu_seconds":time.process_time()-cpu,"wall_seconds":time.perf_counter()-start,
        "peak_rss_bytes":rss(),"energy":"not measured"})

if __name__ == "__main__":
    main()
