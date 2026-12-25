"""Bounded actual-seed replay and independent stream reconstruction for POPPER."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[k]="1"
import hashlib,json,time,tempfile,subprocess,sys
from pathlib import Path
import numpy as np
from model import Life,digest
from run import save_checkpoint,load_checkpoint
from popper_metrics import records,sha
P=Path(__file__).resolve().parent
def independent(seed,stress):
    def gen(i): return np.random.default_rng(np.random.SeedSequence([seed,i]))
    q,r=np.linalg.qr(gen(1).normal(size=(32,32)))
    q=q*np.where(np.diag(r)<0,-1.,1.)
    s=float(gen(2).normal()); sr=gen(3); nr=gen(20)
    br=[gen(i) for i in range(10,14)]
    sizes=[1,4,2,5]; rho=[.3,.5,.6,.4]; blocks=[np.zeros(n) for n in sizes]
    def advance():
        for i,n in enumerate(sizes):
            g=br[i]
            if i==0: e=g.normal(size=n)
            elif i==1: e=g.laplace(size=n)/np.sqrt(2)
            elif i==2: e=g.uniform(-np.sqrt(3),np.sqrt(3),size=n)
            else: e=2*g.integers(0,2,size=n)-1
            if stress and i==2:
                blocks[i][0]=.95*blocks[i][0]+np.sqrt(1-.95**2)*e[0]
                blocks[i][1:]=rho[i]*blocks[i][1:]+np.sqrt(1-rho[i]**2)*e[1:]
            else: blocks[i]=rho[i]*blocks[i]+np.sqrt(1-rho[i]**2)*e
    for _ in range(256): advance()
    def frame(f):
        nonlocal s
        s=.85*s+np.sqrt(1-.85**2)*sr.normal()
        advance()
        o=1+sum(sizes[:f])
        x=q[:,0]*s+q[:,o:o+sizes[f]]@blocks[f]
        x+=np.sqrt(.1)*nr.normal(size=32)
        return x,1 if s>=0 else -1
    h=hashlib.sha256()
    for t in range(6656):
        f=0 if t<512 else [0,1,2,3,0,1][(t-512)//1024]
        a,_=frame(f); b,y=frame(f)
        h.update(a.tobytes()); h.update(b.tobytes())
        if t>=512: h.update(bytes([y+1]))
    return h.hexdigest()
def main():
    start=time.process_time(); dev=records("dev.jsonl.gz"); test=records("test.jsonl.gz")
    checked=[]
    for seed,stress in [(126900,False),(126900,True),(127000,False),(127015,False)]:
        rows=[r for r in dev+test if r["seed"]==seed and r["stress"]==stress]
        h=independent(seed,stress)
        assert all(r["stream_sha256"]==h for r in rows)
        checked.append(dict(seed=seed,stress=stress,sha256=h))
    replays=[]
    for seed,method,rows in [(126900,"candidate",dev),(127000,"candidate",test),(127000,"full",test),(127000,"r6",test)]:
        raw=next(r for r in rows if r["seed"]==seed and r["method"]==method and not r["stress"])
        life=Life(seed,diagnostics=seed==127000 and method in ("candidate","full"),methods=(method,))
        expected_indices=[]; reservoir_rng=np.random.default_rng(np.random.SeedSequence([seed,30]))
        trace=[]; direct=0; checkpoint=None; temp=None
        try:
            for t in range(6656):
                phase,p,y,branch,a,b=life.step()
                if phase>=0:
                    j=(t-512)%1024
                    row=raw["phases"][phase]
                    sym=lambda v: "+" if v==1 else "-"
                    assert sym(p[method])==row["pred"][j] and sym(y)==row["y"][j]
                    if branch:
                        assert sym(branch[method][0])==row["fresh"][j]
                        assert sym(branch[method][1])==row["equal"][j]
                    label=t-512
                    if label<512: expected_indices.append((b.copy(),y))
                    else:
                        ix=int(reservoir_rng.integers(label+1))
                        if ix<512: expected_indices[ix]=(b.copy(),y)
                if t in (767,2559,4607,6655):
                    m=life.models[method]
                    assert np.array_equal(m.x[:m.n],np.array([v[0] for v in expected_indices]))
                    assert np.array_equal(m.y[:m.n],np.array([v[1] for v in expected_indices]))
                    z=m.x[:m.n]@m.basis; yv=m.y[:m.n]
                    zc=z-z.mean(axis=0)
                    coef=np.linalg.solve(zc.T@zc+np.eye(z.shape[1]),zc.T@(yv-yv.mean()))
                    m.predict(b)
                    np.testing.assert_allclose(m.weight,m.basis@coef,rtol=1e-8,atol=1e-9)
                    direct+=1
                if seed==126900 and life.pos==2560:
                    temp=tempfile.TemporaryDirectory(prefix="popper-synthetic-")
                    path=Path(temp.name)/"life.ckpt"
                    lock=sha((P/"manifest.json").read_bytes())
                    save_checkpoint(path,life,lock)
                    proc=subprocess.run([sys.executable,str(P/"run.py"),"_resume",str(path),lock],capture_output=True,text=True,check=True)
                    resumed=json.loads(proc.stdout)
                if seed==126900 and 2560<life.pos<=2624:
                    trace.append([p,digest(life)])
                    if life.pos==2624:
                        assert trace==resumed["trace"]
                        checkpoint=dict(steps=64,trace_sha256=sha(json.dumps(trace,sort_keys=True).encode()),child_cpu_reported=resumed["cpu"],child_rss=resumed["rss"])
        finally:
            if temp: temp.cleanup()
        replays.append(dict(seed=seed,method=method,steps=6656,direct_reservoir_checks=direct,checkpoint=checkpoint))
    result=dict(independent_streams=checked,replays=replays,parent_cpu_s=time.process_time()-start,
                child_cpu_note="resume process CPU reported since process start; OS startup/exit overhead not measured",
                blas_threads=1,execution="sequential")
    (P/"popper-replay.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("replay PASS",result["parent_cpu_s"])
if __name__=="__main__": main()
