"Locked comparative screen and independent LIF validation."
import hashlib,json,platform,subprocess,time
from pathlib import Path
from .self_organization import *
ROOT=Path(__file__).resolve().parents[1]
def main():
    sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip():raise RuntimeError('clean checkout required')
    out=ROOT/'.official-runs'/('DS-E005-F-'+sha[:12]);out.mkdir(parents=True,exist_ok=False)
    t=time.perf_counter();rows=[]
    for spike,ss,dts in ((False,SEEDS,(.1,)),(True,SEEDS[:3],(.1,.05))):
      for seed in ss:
        for m in MODES:
          for dt in dts:
            name=f'{int(spike)}-{seed}-{m}-{dt}'
            try:r=trial(seed,m,spike,dt);status='OK';error=None
            except (ValueError,ArithmeticError,OverflowError) as e:r={'stages':[]};status='STOPPED';error=str(e)
            (out/(name+'.json')).write_text(json.dumps(r,allow_nan=False,separators=(',',':')),encoding='utf8')
            rows.append(dict(name=name,seed=seed,mode=m,spiking=spike,dt=dt,status=status,error=error,stages=[dict(label=s['label'],metrics=s['metrics'],state=s['state']) for s in r['stages']]))
            print(name,status,[(s['label'],s['metrics']['correct'],s['metrics']['frozen_old']) for s in r['stages']],flush=True)
    result=dict(commit=sha,protocol_sha256=hashlib.sha256((ROOT/'experiments/DS-E005-F-PROTOCOL.md').read_bytes()).hexdigest(),python=platform.python_version(),numpy=np.__version__,wall_s=time.perf_counter()-t,runs=rows)
    (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    (out/'RAW-SHA256.txt').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n' for p in sorted(out.glob('*.json'))),encoding='utf8')
    print(out,flush=True)
if __name__=='__main__':main()
