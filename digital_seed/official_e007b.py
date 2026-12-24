"""Lock separate structural plasticity follow-up; no interference with scale runner."""
import hashlib,json,subprocess,time,platform
from pathlib import Path
from .structural import *
ROOT=Path(__file__).resolve().parents[1]
SEEDS_B=(20270130,20270131,20270201,20270202,20270203,20270204)
def main():
 sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
 if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip():raise RuntimeError('clean checkout required')
 out=ROOT/'.official-runs'/('DS-E007-B-'+sha[:12]);out.mkdir(parents=True,exist_ok=False);t=time.perf_counter();rows=[]
 for dt,seeds in ((1.,SEEDS_B),(.5,SEEDS_B[:2])):
  for seed in seeds:
   for mode in ('fixed','static','rewire'):
    r=trial_reuse(seed,mode,dt=dt);name=f'{seed}-{mode}-{dt}'
    (out/(name+'.json')).write_text(json.dumps(r,allow_nan=False,separators=(',',':')),encoding='utf8')
    rows.append(dict(name=name,seed=seed,mode=mode,dt=dt,stages=[{k:s[k] for k in ('metrics','births','deaths','edges')} for s in r['stages']]))
    print(name,rows[-1]['stages'][-1],flush=True)
 result=dict(commit=sha,protocol_sha256=hashlib.sha256((ROOT/'experiments/DS-E007-B-PROTOCOL.md').read_bytes()).hexdigest(),wall_s=time.perf_counter()-t,python=platform.python_version(),numpy=np.__version__,rows=rows)
 (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
 (out/'RAW-SHA256.txt').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n' for p in sorted(out.glob('*.json'))),encoding='utf8')
 print(out,flush=True)
if __name__=='__main__':main()
