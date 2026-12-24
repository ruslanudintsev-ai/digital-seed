"""Register, verify and execute the fixed diagnostic in bounded workers."""
from diagnostic import *
import argparse

FILES=("diagnostic.py","run.py","PROTOCOL.md")
DEP="experiments/DS-NIGHT-PARAMETER-SEARCH/model.py"
def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT)
def hashes():
    paths=[HERE/f for f in FILES]+[ROOT/DEP]
    return {str(p.relative_to(ROOT)).replace("\\","/"):source_hash(p) for p in paths}
def register():
    dest=HERE/"prereg.json"
    if dest.exists(): raise RuntimeError("Already registered")
    dest.write_text(json.dumps(dict(sources=hashes(),python=sys.version,numpy=np.__version__,
        psutil=psutil.__version__,seeds=list(SEEDS),methods=METHODS,cpu=CPU,rss=MEM,
        blas=1,energy="NOT_MEASURED"),indent=2)+"\n",encoding="utf-8")
def verify():
    reg=json.loads((HERE/"prereg.json").read_text(encoding="utf-8-sig"))
    if reg["sources"]!=hashes() or reg["numpy"]!=np.__version__ or reg["psutil"]!=psutil.__version__:
        raise RuntimeError("Source or dependency mismatch")
    for rel,h in hashes().items():
        blob=git("show","HEAD:"+rel)
        if digest(blob.replace(b"\r\n",b"\n").lstrip(b"\xef\xbb\xbf"))!=h:
            raise RuntimeError("Source differs from committed blob: "+rel)
    if git("show","HEAD:"+str((HERE/"prereg.json").relative_to(ROOT)).replace("\\","/")) != (HERE/"prereg.json").read_bytes().replace(b"\r\n",b"\n"):
        raise RuntimeError("Preregistration not committed")
def worker(method):
    verify()
    proc=psutil.Process()
    try: proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name=="nt" else 10)
    except (AttributeError,psutil.Error): pass
    start=time.process_time()
    out=HERE/(method+".jsonl")
    if out.exists(): raise RuntimeError("Output exists")
    peak=0
    with out.open("xb") as f:
        for seed in SEEDS:
            for rank in (3,6):
                for sm,nm in ((0,0),(1,0),(0,1),(1,1)) if rank==3 else ((0,0),):
                    data,dual,powers=generate(seed,rank,sm,nm)
                    for birth in ((3,6) if not method.startswith("oracle") else (rank,)):
                        # Reuse the exact generated arrays for all readouts and births.
                        original=old.Learner
                        config=(birth,.1,16,512,128,"temporal_ridge" if "ridge" in method else "temporal")
                        if method.startswith("oracle"):
                            old.Learner=lambda cfg: Oracle(cfg,dual)
                        try: row=old.life(seed,rank,config,data)
                        finally: old.Learner=original
                        peak=max(peak,proc.memory_info().rss)
                        if time.process_time()-start>CPU or peak>MEM:
                            raise RuntimeError("Resource limit exceeded")
                        row.update(signal_match=sm,nuisance_match=nm,birth=birth,method=method,powers=powers,
                                   worker_cpu=time.process_time()-start,peak_rss=peak)
                        f.write((json.dumps(row,separators=(",",":"))+"\n").encode())
                        f.flush()
    print(method,"complete",time.process_time()-start,peak,flush=True)
def launch():
    verify()
    jobs=[subprocess.Popen([sys.executable,str(HERE/"run.py"),"--worker",m],cwd=ROOT) for m in METHODS]
    while any(p.poll() is None for p in jobs):
        for p in jobs:
            if p.poll() is None:
                try:
                    proc=psutil.Process(p.pid)
                    t=proc.cpu_times()
                    if t.user+t.system>CPU or proc.memory_info().rss>MEM: p.kill()
                except psutil.NoSuchProcess: pass
        time.sleep(.2)
    if any(p.returncode for p in jobs): raise RuntimeError("Worker failed; preserve partial evidence")
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--register",action="store_true")
    ap.add_argument("--verify",action="store_true")
    ap.add_argument("--run",action="store_true")
    ap.add_argument("--worker",choices=METHODS)
    a=ap.parse_args()
    if a.register: register()
    elif a.verify: verify()
    elif a.worker: worker(a.worker)
    elif a.run: launch()
