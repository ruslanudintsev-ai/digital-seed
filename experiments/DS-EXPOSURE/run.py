"""Bounded exposure diagnostic. Synthetic evaluator; original E016 learners unchanged."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = "1"
import argparse, copy, hashlib, importlib.util, json, pickle, platform, subprocess, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location("e016c", ROOT / "experiments/DS-E016-C/run.py")
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
b = c.b
POINTS = (100,1000,10000,100000)
METHODS = ("temporal","whiten","raw")
DEV = (98700,98701)
TEST = tuple(range(98800,98812))

def digest(x):
    return hashlib.sha256(x).hexdigest()

def canonical(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()

def dump(path,x):
    path.write_bytes(canonical(x)+b"\n")

class TrackedWorld(c.World):
    def __init__(self,seed):
        self.frames_seen = []
        super().__init__(seed,.65)
    def frame(self,a,bg):
        if self.frames_seen is not None:
            self.frames_seen.append((int(a),int(bg)))
        return super().frame(a,bg)

class Stream:
    """Original stream first, then passive-only blocks with the same mixed-50 law."""
    def __init__(self,seed):
        self.world = TrackedWorld(seed)
        (initial,self.labels,self.probes), latent = self.world.stream(.5)
        meta = self.world.frames_seen[:512]
        self.world.frames_seen = None
        self.initial = [(p, (meta[2*i][0],meta[2*i][1],meta[2*i+1][0],meta[2*i+1][1]))
                        for i,p in enumerate(initial)]
        assert all((m[0],m[2]) == tuple(ids) for (_,m),ids in zip(self.initial,latent))
        other = c.World(seed+1000000,.65)
        other.signal,other.noise,other.bg = self.world.signal,self.world.noise,self.world.bg
        other.labels = other.labels+24
        (_,self.other_labels,_),_ = other.stream(.5)
        self.pos = 0
        self.pending = []
    def next(self):
        if self.pos < len(self.initial):
            row = self.initial[self.pos]
        else:
            if not self.pending:
                self.pending = [int(a) for a in self.world.order_rng.permutation(16)]
            a = self.pending.pop(0)
            w = self.world
            other = int(w.break_rng.choice([v for v in range(16) if v != a]))
            left = other if w.break_rng.random() < .5 else a
            bg1, bg2 = int(w.rng.integers(0,4)), int(w.rng.integers(0,4))
            row = ((w.frame(left,bg1),w.frame(a,bg2)),(left,bg1,a,bg2))
        self.pos += 1
        return row

def score(model,probes):
    return sum(model.predict(x)==y for x,y in probes)/len(probes)

def diagnostic(base,stream,unrelated=False):
    m = copy.deepcopy(base)
    labels = stream.other_labels if unrelated else stream.labels
    for group in labels[:2]:
        for rows in group:
            for pair,y in rows:
                m.observe_pair(*pair,y)
    # For unrelated A/B the corresponding retention probes are not available here.
    # Use target A/B probes for the linked arm only.
    before = [score(m,p) for p in stream.probes[:2]] if not unrelated else None
    scores, retention = {}, {}
    for step in range(5):
        if step in (0,1,2,4):
            scores[str(step)] = score(m,stream.probes[2])
            if not unrelated:
                retention[str(step)] = [score(m,p) for p in stream.probes[:2]]
        if step == 4:
            break
        for pair,y in stream.labels[2][step]:
            m.observe_pair(*pair,y)
    return dict(scores=scores,before=before,retention=retention,
                pairs=m.pairs,updates=m.updates,state_bytes=len(canonical(m.state())))

def run_world(method,seed,deadline):
    t,cpu = time.perf_counter(),time.process_time()
    stream = Stream(seed)
    fresh = b.Learner(method)
    # Fresh C-only uses the same diagnostic logic with empty A/B.
    fresh_ab = diagnostic(fresh,stream)
    temp = copy.copy(stream)
    temp.labels = [[],[],stream.labels[2]]
    fresh_c = diagnostic(fresh,temp)
    models = {arm:b.Learner(method) for arm in ("new","repeat")}
    first = []
    seen = set()
    combinations = set()
    framehash = hashlib.sha256()
    rows = []
    for n in range(1,POINTS[-1]+1):
        if n % 256 == 0 and time.process_time() > deadline:
            return dict(seed=seed,partial=True,position=n-1,rows=rows)
        pair,meta = stream.next()
        if n <= 100:
            first.append(pair)
        # Exact byte hashes establish diversity; metadata stays in evaluator.
        raw = pair[0].tobytes()+pair[1].tobytes()
        seen.add(hashlib.sha256(raw).digest())
        framehash.update(raw)
        combinations.add(meta)
        models["new"].observe_pair(*pair)
        models["repeat"].observe_pair(*first[(n-1)%100])
        if n in POINTS:
            arms = {}
            for arm,m in models.items():
                state = canonical(m.state())
                arms[arm] = dict(state_sha256=digest(state),state_bytes=len(state),
                                 pairs=m.pairs,updates=m.updates,
                                 linked=diagnostic(m,stream),
                                 unrelated=diagnostic(m,stream,True))
            cursor = digest(pickle.dumps((stream.world.rng.bit_generator.state,
                stream.world.order_rng.bit_generator.state,stream.world.break_rng.bit_generator.state,
                stream.pending,stream.pos),protocol=5))
            rows.append(dict(n=n,arms=arms,unique_pairs=len(seen),
                cause_background_combinations=len(combinations),stream_sha256=framehash.hexdigest(),
                cursor_sha256=cursor))
    return dict(seed=seed,rows=rows,fresh_ab=fresh_ab,fresh_c=fresh_c,
                cpu=time.process_time()-cpu,wall=time.perf_counter()-t)

def restart_test():
    s=Stream(70001)
    m=b.Learner("temporal")
    for _ in range(273):
        pair,_=s.next()
        m.observe_pair(*pair)
    blob=pickle.dumps((s,m.state()),protocol=5)
    s2,state=pickle.loads(blob)
    m2=b.Learner.restore(state)
    for _ in range(40):
        p,a=s.next()
        q,z=s2.next()
        assert a==z and all(np.array_equal(x,y) for x,y in zip(p,q))
        assert m.observe_pair(*p)==m2.observe_pair(*q)
        assert m.state()==m2.state()
    return dict(pass_exact=True,checkpoint_bytes=len(blob),continued=40)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("dev","test"),required=True)
    p.add_argument("--method",choices=METHODS,required=True)
    args=p.parse_args()
    if args.mode=="test":
        gate=json.loads((HERE/"gate.json").read_text())
        assert gate["test_authorized"] and gate["manifest_sha256"]==digest((HERE/"manifest.json").read_bytes())
        for path,h in json.loads((HERE/"manifest.json").read_text())["inputs"].items():
            assert digest((ROOT/path).read_bytes())==h, path
        marker=HERE/("started-"+args.method+".json")
        with marker.open("xb") as f:
            f.write(canonical(dict(method=args.method,head=b.git("rev-parse","HEAD"))))
    seeds=DEV if args.mode=="dev" else TEST
    start=time.process_time()
    deadline=start+300
    rows=[]
    for seed in seeds:
        row=run_world(args.method,seed,deadline)
        rows.append(row)
        if row.get("partial"):
            break
    result=dict(method=args.method,mode=args.mode,worlds=rows,cpu=time.process_time()-start,
                peak_rss=b.peak_working_set(),energy="NOT_MEASURED")
    dump(HERE/(args.mode+"-"+args.method+".json"),result)
    print(args.method,args.mode,result["cpu"],result["peak_rss"],flush=True)

if __name__=="__main__":
    main()
