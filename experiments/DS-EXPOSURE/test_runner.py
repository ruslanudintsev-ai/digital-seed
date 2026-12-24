"""Test-only orchestration. Fixed shards, independent worlds, unchanged preregistered run_world."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[k]="1"
import argparse, json, subprocess, sys, time
from pathlib import Path
import run
p=run.HERE

def verify():
    gate=json.loads((p/"gate.json").read_text())
    assert gate["test_authorized"]
    assert gate["manifest_sha256"]==run.digest((p/"manifest.json").read_bytes())
    lock=json.loads((p/"test-lock.json").read_text())
    assert lock["gate_sha256"]==run.digest((p/"gate.json").read_bytes())
    assert lock["manifest_sha256"]==gate["manifest_sha256"]
    assert lock["runner_sha256"]==run.digest(Path(__file__).read_bytes())
    for f,h in json.loads((p/"manifest.json").read_text())["inputs"].items():
        assert run.digest((run.ROOT/f).read_bytes())==h,f
    return gate

def worker(method,shard):
    gate=verify()
    marker=p/("test-start-"+method+"-"+str(shard)+".json")
    with marker.open("xb") as f:
        f.write(run.canonical(dict(method=method,shard=shard,head=run.b.git("rev-parse","HEAD"))))
    # Each shard has half the remaining method budget, including startup.
    deadline=(300-gate["methods"][method]["dev_cpu"])/2
    rows=[]
    out=p/("test-"+method+"-"+str(shard)+".json")
    for seed in run.TEST[shard::2]:
        row=run.run_world(method,seed,deadline)
        rows.append(row)
        run.dump(out,dict(method=method,shard=shard,worlds=rows,cpu=time.process_time(),
                          peak_rss=run.b.peak_working_set(),energy="NOT_MEASURED"))
        if row.get("partial") or time.process_time()>deadline or run.b.peak_working_set()>512*1024**2:
            return 2
    return 0

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--worker",nargs=2)
    args=ap.parse_args()
    verify()
    if args.worker:
        return worker(args.worker[0],int(args.worker[1]))
    with (p/"test-start.json").open("xb") as f:
        f.write(run.canonical(dict(head=run.b.git("rev-parse","HEAD"),lock_sha256=run.digest((p/"test-lock.json").read_bytes()))))
    jobs=[subprocess.Popen([sys.executable,__file__,"--worker",m,str(s)],cwd=run.ROOT)
          for m in run.METHODS for s in range(2)]
    return int(any(code!=0 for code in [j.wait() for j in jobs]))
if __name__=="__main__":
    sys.exit(main())
