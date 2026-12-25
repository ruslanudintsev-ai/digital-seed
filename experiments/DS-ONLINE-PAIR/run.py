"""Executable protocol. World creation is gated by an external POPPER review."""
import time
START=time.perf_counter()
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[k]="1"
os.environ["CUDA_VISIBLE_DEVICES"]=""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import psutil
import torch
from learners import Models, Linear, configure, ROOT, HISTDIR
from metrics import POINTS, PROBES, ba, indices, contrast, primary, equivalent, retention, time_to_quality
import checkpoint

IMPORT_COST=[time.process_time(),time.perf_counter()-START]
HERE=Path(__file__).resolve().parent
spec=__import__("importlib.util",fromlist=["util"]).spec_from_file_location("pair_world",HISTDIR/"world.py")
worldmod=__import__("importlib.util",fromlist=["util"]).module_from_spec(spec)
spec.loader.exec_module(worldmod)
REG=HERE/"registration.json"
LIMIT=3600.
RSS=2*1024**3

def read(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def sha(p): return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
def write(p,obj):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+".tmp")
    t.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    os.replace(t,p)
def tick(): return np.array([time.process_time(),time.perf_counter()])
def elapsed(t): return (tick()-t).tolist()
def ledger(out):
    p=out/"budget.json"
    return read(p) if p.exists() else {"spent_cpu_wall_s":read(HERE/"config.json")["prior_spent_cpu_wall_s"],"phases":{}}
def verify():
    import register
    reg=read(REG)
    if reg["manifest"]!=register.manifest(): raise RuntimeError("registration hash/version mismatch")
    cfg=read(HERE/"config.json")
    if any(reg[k]!=cfg[k] for k in ("dev_seeds","test_seeds")):
        raise RuntimeError("registration seed mismatch")
    return reg
def approved(review):
    r=read(review)
    if r.get("reviewer")!="POPPER" or r.get("decision")!="PASS" or r.get("registration_sha256")!=sha(REG):
        raise RuntimeError("independent executable registration review required")
def half(world,z,g):
    return world.q[:,:6]@z + (world.q[:,6:]@(.35*g.normal(size=26))+.10*g.normal(size=32))/np.sqrt(2)

def prequential(models,a,b,h,reveal,methods,detail=None):
    predictions={}
    for name,obj in models.items.items():
        t=tick()
        predictions[name]=obj.predict(h,h) if name=="rawcum_half" else obj.predict(a,b)
        dt=tick()-t
        methods[name]+=dt
        if detail is not None: detail[name]["predict"]+=dt
    y=reveal()
    for name,obj in models.items.items():
        t=tick()
        if name=="rawcum_half": obj.observe(h,h,y)
        else: obj.observe(a,b,y)
        dt=tick()-t
        methods[name]+=dt
        if detail is not None: detail[name]["observe"]+=dt
    return predictions,y
def batch(obj,a,b,h,diagnostic=None):
    if isinstance(obj,Linear):
        obj=copy.deepcopy(obj)
        if diagnostic:
            return np.array([1 if obj.score(x,y,diagnostic)>=0 else -1 for x,y in zip(a,b)],dtype=np.int8)
        x=h if obj.view=="half" else None
        if x is not None:
            return np.array([obj.predict(v,v) for v in x],dtype=np.int8)
        return np.array([obj.predict(x,y) for x,y in zip(a,b)],dtype=np.int8)
    frames=[obj.frames(x,y) for x,y in zip(a,b)]
    if not obj.n: return np.ones(len(a),dtype=np.int8)
    with torch.no_grad():
        v=obj.obj.net(torch.from_numpy(np.asarray(frames,dtype=np.float32))).numpy()
    return np.where(v>=0,1,-1).astype(np.int8)

def life(seed,out,registration,guard,fixed_cost):
    life_start=tick()
    world=worldmod.World(seed)
    hg=worldmod.rng(seed,140)
    models=Models(seed)
    costs={k:np.zeros(2) for k in ("generation","evaluation","checkpoint","setup")}
    methods={k:np.zeros(2) for k in models.items}
    detail={k:{stage:np.zeros(2) for stage in ("predict","observe","probe")}
            for k in models.items}
    t=life_start
    probes=world.probes(seed in read(REG)["test_seeds"])
    probe_data={}
    for j,(name,(_,rows)) in enumerate(probes.items()):
        g=worldmod.rng(seed,150+j)
        a=np.stack([r[0] for r in rows]); b=np.stack([r[1] for r in rows])
        y=np.array([r[2] for r in rows],dtype=np.int8)
        h=np.stack([half(world,r[3],g) for r in rows])
        if len(np.unique(y))!=2: raise ValueError("probe missing class")
        probe_data[name]=(a,b,h,y)
    costs["setup"]+=tick()-t
    names=list(models.items)
    pred=np.zeros((10000,len(names)),dtype=np.int8)
    labels=np.zeros(10000,dtype=np.int8)
    snapshots={}
    quality_costs={}
    digest=hashlib.sha256()
    out.mkdir(parents=True,exist_ok=True)
    def persist(n):
        tmp=out/"raw.tmp"
        arrays={"online_pred":pred[:n],"online_y":labels[:n]}
        for point,values in snapshots.items():
            for key,value in values.items(): arrays[str(point)+"_"+key]=value
        with tmp.open("wb") as f: np.savez_compressed(f,**arrays)
        os.replace(tmp,out/"raw.npz")
        sizes=state_bytes(models)
        evaluator_bytes=(pred.nbytes+labels.nbytes+
            sum(v.nbytes for row in probe_data.values() for v in row)+
            sum(v.nbytes for snap in snapshots.values() for v in snap.values()))
        write(out/"progress.json",{"seed":seed,"n":n,"methods":names,"registration":registration,
            "costs":{k:v.tolist() for k,v in costs.items()},
            "method_costs":{k:v.tolist() for k,v in methods.items()},
            "method_stage_costs":{k:{s:v.tolist() for s,v in row.items()}
                                  for k,row in detail.items()},
            "quality_costs_cpu_wall_s":quality_costs,
            "stream_sha256":digest.hexdigest(),"state_bytes":sizes,
            "evaluator_array_bytes":evaluator_bytes,
            "updates":{k:v.labels if isinstance(v,Linear) else v.n for k,v in models.items.items()},
            "energy":"NOT_MEASURED"})
    n=0
    try:
        for i in range(10000):
            guard()
            t=tick()
            (_,first),_=world.step()
            a,b=first[0],first[1]
            h=half(world,first[3],hg)
            costs["generation"]+=tick()-t
            predictions,y=prequential(models,a,b,h,lambda:first[2],methods,detail)
            pred[i]=[predictions[name] for name in names]
            labels[i]=y
            digest.update(a.tobytes()); digest.update(b.tobytes())
            digest.update(bytes([int(y==1)]))
            n=i+1
            if n in POINTS:
                t=tick()
                snap={}
                for probe,(aa,bb,hh,yy) in probe_data.items():
                    if probe=="k2" and n<300: continue
                    snap[probe+"_y"]=yy
                    for name,obj in models.items.items():
                        mt=tick()
                        snap[probe+"_"+name]=batch(obj,aa,bb,hh)
                        dt=tick()-mt
                        methods[name]+=dt
                        detail[name]["probe"]+=dt
                        if name.startswith("r6cum"):
                            for d in ("u","scaled","scaled_u"):
                                snap[probe+"_"+name+"_"+d]=batch(obj,aa,bb,hh,d)
                snapshots[n]=snap
                costs["evaluation"]+=tick()-t
                t=tick()
                checkpoint.save(out/"checkpoint.bin",models,world,hg,registration)
                costs["checkpoint"]+=tick()-t
                # Charge identical shared work (generation, setup, checkpoint and
                # overhead) in full to each method. Other methods' measured work
                # is excluded. Wall times are sequential elapsed times.
                shared=np.maximum(0,tick()-life_start-sum(methods.values(),np.zeros(2)))+fixed_cost
                quality_costs[str(n)]={k:(v+shared).tolist() for k,v in methods.items()}
                persist(n)
    except BaseException:
        persist(n)
        raise
    write(out/"complete.json",{"registration":registration,"seed":seed,"n":10000})
    return costs,methods

def state_bytes(models):
    import pickle
    state=checkpoint.model_state(models)
    return {"all":len(pickle.dumps(state,protocol=5)),
            "methods":{k:len(pickle.dumps(v,protocol=5)) for k,v in state.items()}}

def worker(phase,out,review):
    verify()
    if phase in ("dev","test"): approved(review)
    registration=sha(REG)
    cfg=read(REG)
    if phase=="test":
        gate=read(out/"gate.json")
        frozen=ledger(out)["phases"].get("gate",{})
        if gate.get("decision")!="PASS" or gate.get("registration")!=registration or gate.get("dev_receipt")!=sha(out/"dev_receipt.json") or frozen.get("sha256")!=sha(out/"gate.json"):
            raise RuntimeError("valid frozen PASS gate required")
    configure()
    start=tick()
    proc=psutil.Process()
    peak=[0]
    prior=ledger(out)["spent_cpu_wall_s"]
    def guard():
        rss=proc.memory_info().rss; peak[0]=max(peak[0],rss)
        if rss>RSS or prior[0]+time.process_time()>LIMIT or prior[1]+time.perf_counter()-START>LIMIT:
            raise RuntimeError("resource limit")
    seeds=cfg[phase+"_seeds"]
    records=[]
    fixed_cost=np.array([time.process_time(),time.perf_counter()-START])
    try:
        for seed in seeds:
            t=tick()
            life(seed,out/phase/str(seed),registration,guard,fixed_cost)
            records.append({"seed":seed,"cost":elapsed(t)})
            write(out/(phase+"_progress.json"),{"records":records,"peak_rss":peak[0]})
    except BaseException as e:
        write(out/(phase+"_failure.json"),{"status":"UNRESOLVED","error_type":type(e).__name__,"records":records,"peak_rss":peak[0]})
        raise
    write(out/(phase+"_receipt.json"),{"registration":registration,"records":records,
        "cost":[time.process_time(),time.perf_counter()-START],
        "import_cpu_wall_s":IMPORT_COST,
        "peak_rss":peak[0],"energy":"NOT_MEASURED"})

def forecast(spent,current,maximum,fixed):
    return (np.asarray(spent)+np.asarray(current)
            +1.25*(8*np.asarray(maximum)+np.asarray(fixed)+np.array([61.,61.])))

def gate(out):
    verify()
    d=read(out/"dev_receipt.json")
    if d["registration"]!=sha(REG) or [r["seed"] for r in d["records"]]!=read(REG)["dev_seeds"]:
        raise ValueError("incomplete DEV")
    t=tick()
    maximum=np.max([r["cost"] for r in d["records"]],axis=0)
    fixed=np.maximum(0,np.array(ledger(out)["spent_cpu_wall_s"])
                     -np.sum([r["cost"] for r in d["records"]],axis=0))
    # Fixed report reserve is conservative and remains unmeasured until reporting.
    spent=np.array(ledger(out)["spent_cpu_wall_s"])
    # The ledger includes DEV, launcher and earlier phases. Reserve the
    # unrecorded gate/launcher tail as well as the final report.
    projected=forecast(spent,[time.process_time(),time.perf_counter()-START],maximum,fixed)
    measured_peak=max(d["peak_rss"],ledger(out)["phases"]["dev"]["peak_rss"])
    ok=bool(np.all(projected<=LIMIT) and 1.25*measured_peak<=RSS)
    write(out/"gate.json",{"decision":"PASS" if ok else "FAIL","registration":sha(REG),
        "dev_receipt":sha(out/"dev_receipt.json"),"projected_cpu_wall_s":projected.tolist(),
        "projected_rss":1.25*measured_peak,"fixed_report_reserve_s":60,"gate_tail_reserve_s":1,
        "energy":"NOT_MEASURED"})

def report(out):
    cfg=verify()
    seeds=cfg["test_seeds"]
    data=[]
    for seed in seeds:
        p=out/"test"/str(seed)
        if read(p/"complete.json")["registration"]!=sha(REG): raise ValueError("registration")
        data.append((np.load(p/"raw.npz"),read(p/"progress.json")))
    names=data[0][1]["methods"]
    idx=indices(len(data))
    scores={}
    for point in POINTS:
        for probe in PROBES:
            if probe=="k2" and point<300: continue
            for name in names:
                scores[(point,probe,name)]=np.array([ba(z[f"{point}_{probe}_y"],z[f"{point}_{probe}_{name}"]) for z,_ in data])
    def s(p,probe,name): return scores[p,probe,name]
    result={"registration":sha(REG),"primary":{},"secondary":{},"retention":{},"quality_cost":{},
            "scores":{"_".join(map(str,k)):v.tolist() for k,v in scores.items()},"energy":"NOT_MEASURED"}
    for view in ("b","m"):
        for p in (100,10000):
            result["primary"][f"{view}_{p}"]=primary(s(p,"combination","r6cum_"+view)-s(p,"combination","rawcum_"+view),idx)
            for left,right in (("r6native","r6cum"),("rawres","rawcum")):
                result["secondary"][f"{left}-{right}_{view}_{p}"]=contrast(s(p,"combination",left+"_"+view)-s(p,"combination",right+"_"+view),idx)
            for diag in ("u","scaled","scaled_u"):
                name="r6cum_"+view+"_"+diag
                v=np.array([ba(z[f"{p}_combination_y"],z[f"{p}_combination_{name}"]) for z,_ in data])
                result["secondary"][f"{diag}-{view}-{p}"]=contrast(v-s(p,"combination","r6cum_"+view),idx)
    for p in (100,10000):
        m=s(p,"combination","rawcum_m"); b=s(p,"combination","rawcum_b"); h=s(p,"combination","rawcum_half")
        result["secondary"][f"m-half_{p}"]=equivalent(m-h,idx)
        result["secondary"][f"half-b_{p}"]=contrast(h-b,idx)
        result["secondary"][f"m-b_{p}"]=contrast(m-b,idx)
        result["secondary"][f"gain_b-minus-m_{p}"]=contrast((s(p,"combination","r6cum_b")-b)-(s(p,"combination","r6cum_m")-m),idx)
        for net in ("gru","transformer"):
            for l,r in (("ab","mm"),("mm","bb")):
                result["secondary"][f"{net}_{l}-{r}_{p}"]=contrast(s(p,"combination",net+"_"+l)-s(p,"combination",net+"_"+r),idx)
    for name in names:
        result["retention"][name]={k:retention(s(p,k,name),s(10000,k,name),idx) for k,p in (("k1",100),("k2",300))}
        per_world=[]
        for z,progress in data:
            yvals=[ba(z[f"{p}_combination_y"],z[f"{p}_combination_{name}"]) for p in POINTS]
            costs=[progress["quality_costs_cpu_wall_s"][str(p)][name] for p in POINTS]
            per_world.append(time_to_quality(POINTS,yvals,costs))
        result["quality_cost"][name]={"worlds":per_world,
            "reached_fraction":sum(not v["censored"] for v in per_world)/len(per_world),
            "cost_unit":"CPU and wall seconds; shared costs charged in full per method"}
    result["paired_quality_cost"]={}
    for name in names:
        ref=("rawcum_"+name.rsplit("_",1)[-1]
             if name.startswith(("r6","rawres")) else "rawcum_b")
        if ref not in names or ref==name: continue
        left=result["quality_cost"][name]["worlds"]
        right=result["quality_cost"][ref]["worlds"]
        ratios=[(np.asarray(a["cost"])/np.asarray(b["cost"])).tolist()
                if not a["censored"] and not b["censored"] and min(b["cost"])>0
                else None for a,b in zip(left,right)]
        result["paired_quality_cost"][name]={"reference":ref,"world_ratios":ratios,
            "interpretation":"conditional on both reaching target; null means censored"}
    for name in names:
        intervals=[]
        for z,_ in data:
            j=names.index(name); y=z["online_y"]; pred=z["online_pred"][:,j]
            intervals.append([ba(y[a:b],pred[a:b]) for a,b in ((0,100),(100,300),(300,1000),(1000,5000),(5000,10000),(0,10000))])
        result.setdefault("prequential",{})[name]=intervals
    write(out/"report.json",result)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("phase",choices=("dev","test","gate","report"))
    ap.add_argument("--out",required=True,type=Path)
    ap.add_argument("--review",type=Path)
    ap.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    args=ap.parse_args()
    out=args.out.resolve()
    if out==ROOT or ROOT in out.parents: raise ValueError("use an output directory outside the repository")
    if args.phase in ("dev","test") and not args.review: raise ValueError("--review required")
    if args.worker:
        if os.environ.get("PAIR_SUPERVISOR_PID")!=str(os.getppid()):
            raise ValueError("worker requires budget supervisor")
        try:
            if args.phase in ("dev","test"): worker(args.phase,out,args.review)
            elif args.phase=="gate": gate(out)
            else:
                t=tick()
                report(out)
                write(out/"report_receipt.json",{"cpu_wall_s":elapsed(t)})
        finally:
            write(out/(args.phase+"_usage.json"),{"cpu_s":time.process_time()})
        return
    book=ledger(out)
    if args.phase=="dev" and out.exists() and any(out.iterdir()):
        raise ValueError("DEV requires a fresh output directory")
    if args.phase in book["phases"]: raise ValueError("phase already attempted; use a new registration for retries")
    required={"dev":None,"gate":"dev","test":"gate","report":"test"}[args.phase]
    if required and book["phases"].get(required,{}).get("status")!="PASS":
        raise ValueError("preceding phase required")
    prior=book["spent_cpu_wall_s"]
    if max(prior)>=LIMIT: raise RuntimeError("budget exhausted")
    cmd=[sys.executable,str(HERE/"run.py"),args.phase,"--out",str(out),"--worker"]
    if args.review: cmd.extend(["--review",str(args.review.resolve())])
    env=dict(os.environ,PAIR_SUPERVISOR_PID=str(os.getpid()))
    child=subprocess.Popen(cmd,env=env)
    peak=0
    cpu=0.
    limited=False
    while child.poll() is None:
        try:
            p=psutil.Process(child.pid); mem=p.memory_info().rss+psutil.Process().memory_info().rss
            cpu=max(cpu,sum(p.cpu_times()[:2])); peak=max(peak,mem)
        except psutil.NoSuchProcess: break
        if mem>RSS or cpu+time.process_time()+prior[0]>LIMIT-1 or time.perf_counter()-START+prior[1]>LIMIT-1:
            limited=True
            child.kill()
            break
        time.sleep(.05)
    rc=child.wait()
    usage=out/(args.phase+"_usage.json")
    if usage.exists(): cpu=max(cpu,read(usage)["cpu_s"])
    # Include a conservative tail allowance for the worker's final write and exit.
    used=[cpu+time.process_time()+.1,time.perf_counter()-START+.1]
    book["spent_cpu_wall_s"]=(np.array(prior)+used).tolist()
    entry={"status":"PASS" if rc==0 and not limited else "UNRESOLVED","peak_rss":peak}
    if args.phase=="gate" and rc==0 and (out/"gate.json").exists():
        entry["sha256"]=sha(out/"gate.json")
        if read(out/"gate.json")["decision"]!="PASS": entry["status"]="FAIL"
    book["phases"][args.phase]=entry
    write(out/"budget.json",book)
    if limited or rc!=0: raise RuntimeError("phase failed or hard budget exceeded")

if __name__=="__main__": main()

