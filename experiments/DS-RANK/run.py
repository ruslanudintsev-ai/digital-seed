"""Isolated fixed-rank sensitivity diagnostic. No changes to E016-B or core."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
import argparse
import copy
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RANKS = (3,6,12)
DEV = (110700,110701)
TEST = tuple(range(110800,110808))
CONFIGS = ("temporal-3","temporal-6","temporal-12","whiten","raw")

def load_module(name,path):
    spec = importlib.util.spec_from_file_location(name,path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

c = load_module("rank_world_reference",ROOT/"experiments/DS-E016-C/run.py")
reference = c.b
learner_module = load_module("rank_learner_isolated",ROOT/"experiments/DS-E016-B/run.py")

def sha(data):
    return hashlib.sha256(data).hexdigest()

def encoded(obj):
    return (json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()

def write(path,obj):
    with path.open("xb") as f:
        f.write(encoded(obj))

class RankWorld(c.World):
    """Evaluator only. E016-C construction with the signal dimension varied."""
    def __init__(self,seed,rank):
        self.rank = rank
        self.rng = np.random.default_rng(seed)
        q, _ = np.linalg.qr(self.rng.normal(size=(32,32)))
        self.signal, self.noise = q[:,:rank], q[:,rank:]
        z = self.rng.normal(size=(24,rank))
        self.z = z / np.linalg.norm(z,axis=1,keepdims=True) * np.sqrt(rank)
        self.bg = self.rng.normal(size=(6,32-rank))
        self.bg[:4] -= self.bg[:4].mean(axis=0)
        self.labels = self.rng.permutation(24)
        rng = np.random.default_rng(np.random.SeedSequence([seed,201]))
        tilt = rng.normal(size=(rank,32-rank)) / np.sqrt(32-rank)
        self.noise = self.noise + .65 * self.signal @ tilt
        self.order_rng = np.random.default_rng(np.random.SeedSequence([seed,202]))
        self.break_rng = np.random.default_rng(np.random.SeedSequence([seed,203]))
    def frame(self,a,bg):
        z = self.z[a] + self.rng.normal(0,.12,self.rank)
        nuisance = 1.8*self.bg[bg] + self.rng.normal(0,1.4,32-self.rank)
        return self.signal @ z + self.noise @ nuisance

class Stream:
    def __init__(self,seed,rank):
        self.world = RankWorld(seed,rank)
        (self.initial,self.labels,self.probes),_ = self.world.stream(.5)
        self.pos = 0
        self.pending = []
    def next(self):
        if self.pos < len(self.initial):
            pair = self.initial[self.pos]
        else:
            w = self.world
            if not self.pending:
                self.pending = [int(a) for a in w.order_rng.permutation(16)]
            a = self.pending.pop(0)
            other = int(w.break_rng.choice([v for v in range(16) if v != a]))
            left = other if w.break_rng.random() < .5 else a
            bg1,bg2 = int(w.rng.integers(0,4)),int(w.rng.integers(0,4))
            pair = w.frame(left,bg1),w.frame(a,bg2)
        self.pos += 1
        return pair

def configure(config):
    method,_,rank = config.partition("-")
    birth = int(rank) if rank else 6
    learner_module.R = birth
    for name in ("__init__","encode","predict","observe_pair","state","restore","serialized_size"):
        assert inspect.getsource(getattr(learner_module.Learner,name)) == inspect.getsource(getattr(reference.Learner,name)), name
    assert learner_module.Learner.__module__ == "rank_learner_isolated"
    return method,birth

def predictions(model,probes):
    return [model.predict(x) for x,_ in probes]

def diagnostic(base,stream,with_ab=True):
    m = copy.deepcopy(base)
    if with_ab:
        for group in stream.labels[:2]:
            for rows in group:
                for pair,y in rows:
                    m.observe_pair(*pair,y)
    before = [predictions(m,p) for p in stream.probes[:2]]
    scores = {}
    for step in range(5):
        if step in (0,1,2,4):
            scores[str(step)] = predictions(m,stream.probes[2])
        if step < 4:
            for pair,y in stream.labels[2][step]:
                m.observe_pair(*pair,y)
    after = [predictions(m,p) for p in stream.probes[:2]]
    state = m.state()
    state.pop("identity")
    return dict(c=scores,ab_before=before,ab_after=after,
                pairs=m.pairs,updates=m.updates,state_bytes=len(encoded(state)),
                state_sha256=sha(encoded(state)))

def world_run(seed,true_rank,method,birth):
    start = time.process_time()
    wall = time.perf_counter()
    stream = Stream(seed,true_rank)
    m = learner_module.Learner(method)
    fresh = learner_module.Learner(method)
    fresh_ab = diagnostic(fresh,stream)
    fresh_c = diagnostic(fresh,stream,False)
    h = hashlib.sha256()
    for i in range(10000):
        if i % 256 == 0:
            if time.process_time() > float(os.environ.get("RANK_CPU_REMAINING","300")) - 1:
                raise RuntimeError("CPU budget exhausted")
            rss = reference.peak_working_set()
            if rss is None or rss > 512*1024**2:
                raise RuntimeError("RSS budget exceeded or unavailable")
        pair = stream.next()
        h.update(pair[0].tobytes())
        h.update(pair[1].tobytes())
        m.observe_pair(*pair)
    assert m.basis is None or m.basis.shape == (32,32 if method=="whiten" else birth)
    state = m.state()
    state.pop("identity")
    targets = [[y for _,y in p] for p in stream.probes]
    result = dict(seed=seed,true_rank=true_rank,stream_sha256=h.hexdigest(),
                  targets=targets, warm=diagnostic(m,stream),fresh_ab=fresh_ab,
                  fresh_c=fresh_c,passive_state_bytes=len(encoded(state)),
                  passive_state_sha256=sha(encoded(state)),pairs=m.pairs,updates=m.updates)
    result.update(cpu=time.process_time()-start,wall=time.perf_counter()-wall)
    return result

def checks():
    # Check original generator equivalence on a dev seed, including continuation.
    original = c.World(DEV[0],.65)
    (pairs,labels,probes),_ = original.stream(.5)
    s = Stream(DEV[0],6)
    for a,b in zip(pairs,s.initial):
        assert all(np.array_equal(x,y) for x,y in zip(a,b))
    for a,b in zip(labels,s.labels):
        for ra,rb in zip(a,b):
            for (pa,ya),(pb,yb) in zip(ra,rb):
                assert ya==yb and all(np.array_equal(x,y) for x,y in zip(pa,pb))
    for a,b in zip(probes,s.probes):
        for (x,y),(z,w) in zip(a,b):
            assert y==w and np.array_equal(x,z)
    s.pos = len(s.initial)
    w = original
    pending = []
    for _ in range(40):
        if not pending:
            pending = [int(a) for a in w.order_rng.permutation(16)]
        a = pending.pop(0)
        other = int(w.break_rng.choice([v for v in range(16) if v != a]))
        left = other if w.break_rng.random() < .5 else a
        bg1,bg2 = int(w.rng.integers(0,4)),int(w.rng.integers(0,4))
        p = w.frame(left,bg1),w.frame(a,bg2)
        assert all(np.array_equal(x,y) for x,y in zip(p,s.next()))
    return dict(original_rank6_exact=True,continued=40)

def verify_manifest():
    manifest = json.loads((HERE/"manifest.json").read_text(encoding="utf-8"))
    for path,h in manifest["inputs"].items():
        assert sha((ROOT/path).read_bytes()) == h, path
    return manifest

def worker(mode,config):
    verify_manifest()
    method,birth = configure(config)
    path = HERE/f"{mode}-{config}.json"
    assert not path.exists()
    if mode=="test":
        gate = json.loads((HERE/"gate.json").read_text(encoding="utf-8"))
        assert gate["authorized"] and gate["manifest_sha256"] == sha((HERE/"manifest.json").read_bytes())
        assert gate["dev_sha256"] == {p.name:sha(p.read_bytes()) for p in HERE.glob("dev-*.json")}
        write(HERE/f"started-{config}.json",dict(head=reference.git("rev-parse","HEAD"),
             manifest_sha256=sha((HERE/"manifest.json").read_bytes())))
    validation = checks() if mode=="dev" and config=="temporal-6" else None
    rows = []
    for seed in DEV if mode=="dev" else TEST:
        for rank in RANKS:
            if time.process_time() > 290:
                write(path,dict(config=config,mode=mode,partial=True,rows=rows,
                      cpu=time.process_time(),peak_rss=reference.peak_working_set()))
                raise RuntimeError("CPU limit approaching")
            try:
                rows.append(world_run(seed,rank,method,birth))
            except RuntimeError as exc:
                write(HERE/f"partial-{mode}-{config}.json",dict(config=config,mode=mode,
                      rows=rows,seed=seed,true_rank=rank,error=str(exc),cpu=time.process_time()))
                raise
    result = dict(config=config,mode=mode,rows=rows,validation=validation,
                  cpu=time.process_time(),peak_rss=reference.peak_working_set(),
                  python=platform.python_version(),numpy=np.__version__,
                  learner_source_sha256=sha(inspect.getsource(learner_module.Learner.observe_pair).encode()),
                  energy="NOT_MEASURED")
    write(path,result)
    print(config,mode,round(result["cpu"],3),result["peak_rss"],flush=True)

def gate():
    manifest = verify_manifest()
    dev = [json.loads((HERE/f"dev-{config}.json").read_text(encoding="utf-8")) for config in CONFIGS]
    assert all(not d.get("partial") and len(d["rows"])==len(DEV)*len(RANKS) for d in dev)
    families = {"temporal":sum(d["cpu"] for d in dev[:3]),"whiten":dev[3]["cpu"],"raw":dev[4]["cpu"]}
    forecast = {k:v*6 for k,v in families.items()}  # 2 dev + 8 test, 25% margin on test
    rss = max(d["peak_rss"] for d in dev)*1.25
    result = dict(authorized=max(forecast.values())<=300 and rss<=512*1024**2,
                  forecast_cpu=forecast,forecast_rss=rss,
                  manifest_sha256=sha((HERE/"manifest.json").read_bytes()),
                  dev_sha256={p.name:sha(p.read_bytes()) for p in HERE.glob("dev-*.json")})
    write(HERE/"gate.json",result)
    print(json.dumps(result),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("dev","test","gate","worker"))
    p.add_argument("--mode",choices=("dev","test"))
    p.add_argument("--config",choices=CONFIGS)
    a=p.parse_args()
    if a.action=="worker":
        worker(a.mode,a.config)
    elif a.action=="gate":
        gate()
    else:
        verify_manifest()
        spent = {"temporal":0.,"whiten":0.,"raw":0.}
        if a.action == "test":
            gate_data=json.loads((HERE/"gate.json").read_text(encoding="utf-8"))
            assert gate_data["authorized"]
            for config in CONFIGS:
                d=json.loads((HERE/f"dev-{config}.json").read_text(encoding="utf-8"))
                spent[config.split("-")[0]] += d["cpu"]
        for config in CONFIGS:
            family=config.split("-")[0]
            env=dict(os.environ,RANK_CPU_REMAINING=str(300-spent[family]))
            subprocess.run([sys.executable,str(Path(__file__).resolve()),"worker","--mode",a.action,
                            "--config",config],check=True,timeout=330,env=env)
            d=json.loads((HERE/f"{a.action}-{config}.json").read_text(encoding="utf-8"))
            spent[family] += d["cpu"]
            assert spent[family] <= 300 and d["peak_rss"] <= 512*1024**2

if __name__=="__main__":
    main()
