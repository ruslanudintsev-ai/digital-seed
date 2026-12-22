"""DS-E001 frozen single-neuron experiment; reads no interactive state."""
import argparse, csv, hashlib, json, math, platform, random, statistics, subprocess, time, tracemalloc
from pathlib import Path
import numpy as np
import psutil
import scipy
import os
from .neuron import Cell, SPECS, DRIVE_LIMITS

ROOT=Path(__file__).resolve().parents[1]
LOCK=ROOT/"experiments"/"DS-E001-LOCK.json"
OFFICIAL=ROOT/".official-runs"
def write_json(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def settle(cell,cfg):
    s=cfg["settle"];interval=s["check_interval_ms"]; previous=None
    while cell.time<s["max_ms"]-1e-7:
        start=cell.time;old=tuple(cell.y)
        for _ in range(round(interval/cell.dt)):cell.step(0)
        if cell.spikes:raise ArithmeticError("spontaneous rest spikes")
        if cell.time>=s["ms"]-1e-7:
            if abs(cell.y[0]-old[0])<=s["delta_voltage_mv"] and max((abs(x-z) for x,z in zip(cell.y[1:],old[1:])),default=0)<=s["delta_other"]:
                return {"state":tuple(cell.y),"elapsed_ms":cell.time}
    raise ArithmeticError("rest not settled")

def simulate(kind,p,dt,segments,rest,root,name,keep=True):
    c=Cell(kind,p,dt);c.y=rest
    times=[0.];states=[c.y];inputs=[0.];ev=[];start=time.perf_counter();cpu=time.process_time()
    out={"model":kind,"dt":dt,"name":name,"segments":segments if len(segments)<20 else None}
    elapsed=0.
    try:
        for length,value in segments:
            n=round(length/dt)
            if abs(n*dt-length)>1e-7:raise ValueError("stimulus not aligned to step")
            if abs(value)>DRIVE_LIMITS[kind]:raise ValueError("drive exceeds registered bound")
            for index in range(n):
                if index%10000==0 and psutil.Process().memory_info().rss>24*1024**3:raise MemoryError("RSS cap")
                c.time=elapsed
                row=c.step(value);elapsed+=dt
                ev.extend(row["spikes_ms"])
                if keep:times.append(elapsed);states.append(c.y);inputs.append(value)
        out["status"]="OK"
    except (ValueError,ArithmeticError,OverflowError,MemoryError) as e:
        out.update(status="FAILED",error=str(e),failed_at_ms=elapsed,failed_state=list(c.y))
    out.update(wall_s=time.perf_counter()-start,cpu_s=time.process_time()-cpu,rss_bytes=psutil.Process().memory_info().rss,spikes=ev,elapsed_ms=elapsed,final_state=list(c.y))
    if keep:
        np.savez_compressed(root/(name+".npz"),t_ms=np.asarray(times),state=np.asarray(states),
                            input=np.asarray(inputs),spikes_ms=np.asarray(ev),segments=np.asarray(segments))
    return out

def in_stim(ev,end=1000):return [x for x in ev if 0<=x<end-1e-7]
def metric(row):
    ev=in_stim(row["spikes"]);isi=np.diff(ev)
    a=float(np.median(isi[-3:])/np.median(isi[:3])) if len(ev)>=7 else None
    initial_burst=False
    if len(ev)>=3:
        initial_burst=ev[1]-ev[0]<=10 and ev[2]-ev[1]<=10 and ((len(ev)>=4 and ev[3]-ev[2]>=20) or (len(ev)==3 and 1000-ev[2]>=20))
    return {"count":len(ev),"rate_hz":len(ev),"first_latency_ms":ev[0] if ev else None,
            "adaptation":a,"initial_burst":bool(initial_burst)}
def compare(a,b):
    x=in_stim(a["spikes"]);y=in_stim(b["spikes"])
    if a["status"]!="OK" or b["status"]!="OK" or len(x)!=len(y):return {"pass":False,"reason":"failure or unequal stimulus spike count"}
    diff=float(np.median(np.abs(np.asarray(x)-y))) if x else 0.
    return {"pass":bool(diff<=.1),"median_spike_delta_ms":diff,"count":len(x)}

def run():
    cfg=json.loads(LOCK.read_text(encoding="utf8"))
    if cfg["schema"]!=1 or cfg["id"]!="DS-E001":raise ValueError("Unknown manifest")
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    if subprocess.check_output(["git","status","--porcelain","--untracked-files=normal"],cwd=ROOT,text=True).strip():raise RuntimeError("Official run requires clean committed checkout")
    root=OFFICIAL/("DS-E001-"+commit[:12])
    root.mkdir(parents=True,exist_ok=False)
    trace=root/"traces";trace.mkdir()
    (root/"LOCK.json").write_bytes(LOCK.read_bytes())
    manifest={"commit":commit,"lock_sha256":digest(LOCK),"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,"psutil":psutil.__version__,"cpu":platform.processor(),"platform":platform.platform(),"machine":platform.machine(),"started_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"mode":"official","energy":"not measured"}
    write_json(root/"manifest.json",manifest)
    failures=[];results={};calrows=[];rows=[];all_aux=[];t0=time.perf_counter()
    for kind,m in cfg["models"].items():
        print("START",kind,flush=True)
        p=m["params"];ds=m["dt"];fine=ds[-1];r={}
        base={}
        for dt in ds:
            try:base[dt]=settle(Cell(kind,p,dt),cfg)
            except (ArithmeticError,ValueError,OverflowError) as e:failures.append({"model":kind,"dt":dt,"stage":"settle","reason":str(e)})
        r["rest"]={str(k):v for k,v in base.items()}; results[kind]=r
        if fine not in base:continue
        # First qualifying ascending grid point by finite-time criterion, no interpolation.
        grid=m["grid"];rh=None
        for j in range(round((grid["stop"]-grid["start"])/grid["step"])+1):
            amp=grid["start"]+j*grid["step"]
            data=simulate(kind,p,fine,[(1000,amp)],base[fine]["state"],trace,f"{kind}-cal-{j}",True)
            count=sum(500<=x<1000-1e-7 for x in data["spikes"])
            calrows.append({"model":kind,"amp":amp,"unit":m["unit"],"status":data["status"],"last500":count,"spikes":data["spikes"],"trace":data["name"],"error":data.get("error")})
            if data["status"]!="OK":failures.append(data)
            if data["status"]=="OK" and count>=3:
                rh=amp;break
        r["rheobase"]=rh
        if rh is None:continue
        print(kind,"calibrated",rh,m["unit"],flush=True)
        s1=[]
        for factor in cfg["s1"]["relative"]:
            level=[]
            for dt in ds:
                if dt not in base:continue
                data=simulate(kind,p,dt,[(1000,rh*factor),(300,0)],base[dt]["state"],trace,f"{kind}-s1-{factor}-{dt}",True)
                data.update(relative=factor,input=rh*factor,unit=m["unit"],metrics=metric(data));level.append(data);rows.append(data)
                if data["status"]!="OK":failures.append(data)
            pair=compare(level[-2],level[-1]) if len(level)>=2 else {"pass":False,"reason":"missing fine steps"}
            if len(level)>=2 and kind=="hh" and all(x["status"]=="OK" for x in level[-2:]):
                # Different dt; align continuous sampled voltage over shared sample times.
                aa=np.load(trace/(level[-2]["name"]+".npz"));bb=np.load(trace/(level[-1]["name"]+".npz"))
                v=np.interp(aa["t_ms"],bb["t_ms"],bb["state"][:,0])
                pair["hh_rms_mv"]=float(np.sqrt(np.mean((v-aa["state"][:,0])**2)))
                pair["pass"]=pair["pass"] and pair["hh_rms_mv"]<=.1
            if not pair["pass"]:failures.append({"model":kind,"relative":factor,"stage":"convergence",**pair})
            s1.append({"relative":factor,"level":level,"fine_pair":pair})
        r["s1"]=s1
        # Descriptive stimuli are deliberately distinct from H1.
        def aux(name,segments,params=p,rest=base[fine]["state"]):
            z=simulate(kind,params,fine,segments,rest,trace,kind+"-"+name,True)
            all_aux.append(z)
            if z["status"]!="OK":failures.append(z)
            return z
        aux("s0",[(10,.5*rh),(90,0)])
        pulse=None
        for f in cfg["s2"]["relative"]:
            a=aux("s2cal-"+str(f),[(5,rh*f),(100,0)])
            if a["status"]=="OK" and len(a["spikes"])==1:pulse=rh*f;break
        r["paired_pulse_amp"]=pulse
        if pulse is not None:
            for gap in cfg["s2"]["intervals_ms"]:aux("s2-"+str(gap),[(5,pulse),(gap,0),(5,pulse),(100,0)])
        aux("s3",[(100,-rh),(300,0)])
        ramp=[(1,2*rh*j/500) for j in range(500)]+[(1,2*rh*(500-j)/500) for j in range(500)]
        aux("s4",ramp)
        for seed in cfg["s5"]["seeds"]:
            rng=random.Random(seed);y=0.;stim=[]
            for _ in range(200):y=.8*y+.2*rng.gauss(0,1);stim.append((5,rh*(1.25+.2*y)))
            aux("s5-"+str(seed),stim)
        robust=[]
        keys={"lif":["tau","R","refractory"],"izh_rs":["a","b","d","c"],"izh_ib":["a","b","d","c"],"hh":["C","gNa","gK","gL"]}[kind]
        for key in keys:
            offsets=cfg["robustness"]["izh_c_mv"] if key=="c" else cfg["robustness"]["relative"]
            for off in offsets:
                pp=dict(p);pp[key]=p[key]+off if key=="c" else p[key]*(1+off)
                try:rr=settle(Cell(kind,pp,fine),cfg)
                except (ArithmeticError,ValueError,OverflowError) as e:
                    failures.append({"model":kind,"stage":"robustness-settle","parameter":key,"offset":off,"error":str(e)});continue
                z=aux(f"robust-{key}-{off}",[(1000,1.25*rh),(300,0)],pp,rr["state"])
                robust.append({"key":key,"offset":off,"status":z["status"],"metric":metric(z),"trace":z["name"]})
        r["robustness"]=robust
        r["benchmark"]={}
        for label,dt in (("common_dt",.01),("validated_fine",fine)):
            rr=settle(Cell(kind,p,dt),cfg);measured=[]
            for j in range(7):
                z=simulate(kind,p,dt,[(1000,1.25*rh)],rr["state"],trace,"unused",False)
                if j>=2:measured.append({k:z[k] for k in ("wall_s","cpu_s","rss_bytes","status")})
            r["benchmark"][label]=measured
        write_json(root/"partial.json",{"models":results,"failures":failures,"calibration":calrows,"aux":all_aux})
    primary=[]
    L={s["relative"]:s for s in results.get("lif",{}).get("s1",[])}
    R={s["relative"]:s for s in results.get("izh_rs",{}).get("s1",[])}
    consecutive=0;maxconsecutive=0
    for f in cfg["s1"]["relative"]:
        l=L.get(f);r=R.get(f); passed=False;la=ra=None;ln=rn=0
        if l and r:
            lm=l["level"][-1]["metrics"];rm=r["level"][-1]["metrics"];la=lm["adaptation"];ra=rm["adaptation"];ln=lm["count"];rn=rm["count"]
            passed=l["fine_pair"]["pass"] and r["fine_pair"]["pass"] and la is not None and ra is not None and .95<=la<=1.05 and ra>=1.25
        consecutive=consecutive+1 if passed else 0;maxconsecutive=max(maxconsecutive,consecutive)
        primary.append({"relative":f,"lif_spikes":ln,"rs_spikes":rn,"lif_A":la,"rs_A":ra,"pass":bool(passed)})
    summary={"manifest":manifest,"models":results,"calibration":calrows,"s1":rows,"aux":all_aux,"failures":failures,"h1":{"conditions":primary,"max_adjacent":maxconsecutive,"supported":maxconsecutive>=2},"wall_seconds":time.perf_counter()-t0,"other_claims":{"H5":"NOT RUN","H6_multivariate":"NOT RUN","energy":"NOT MEASURED","H4_confirmatory":"NOT RUN; descriptive timing only"}}
    write_json(root/"results.json",summary)
    print("RESULT",root,summary["h1"],"failures",len(failures),flush=True)

if __name__=="__main__":
    run()
