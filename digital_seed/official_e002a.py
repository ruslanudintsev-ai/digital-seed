import json,hashlib,subprocess,time
from pathlib import Path
from .synapse import Edge,Network
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip():raise RuntimeError('clean checkout required')
    o=ROOT/'.official-runs'/('DS-E002-A-'+commit[:12]);o.mkdir(parents=True,exist_ok=False);rows=[];t0=time.perf_counter();passed=True
    for w in (0,300,500,-500):
        pair=[]
        for dt in (.025,.0125):
            net=Network(2,[Edge(0,1,w,5,20)],dt).run(12,[400,0]).run(88,[0,0]);a=net.snapshot();path=o/f'w{w}-dt{dt}.json';path.write_text(json.dumps(a,allow_nan=False),encoding='utf8');ev=net.events;sp=net.spikes[1];arrival=ev[0]['arrival_ms'] if ev else float('inf');ok=len(net.spikes[0])==1 and len(ev)==int(w!=0) and all(abs(x['voltage_mv'][1]+65)<1e-9 for x in net.rows if x['t_ms']<arrival-1e-9) and (bool(sp) if w==500 else not sp) and all(x>arrival for x in sp);pair.append(sp);rows.append({'w':w,'dt':dt,'spikes_ms':sp,'source_spikes_ms':net.spikes[0],'events':ev,'pass':ok,'raw':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()});passed=passed and ok
        passed=passed and len(pair[0])==len(pair[1]) and all(abs(a-b)<=.1 for a,b in zip(*pair))
    result={'commit':commit,'protocol_sha256':hashlib.sha256((ROOT/'experiments/DS-E002-A-PROTOCOL.md').read_bytes()).hexdigest(),'passed':passed,'wall_s':time.perf_counter()-t0,'runs':rows};(o/'results.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(result)
