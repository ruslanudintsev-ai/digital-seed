import json,hashlib,subprocess,platform,time
from pathlib import Path
import numpy as np,numba
from .context_sequence import trial,SEEDS,MODES
ROOT=Path(__file__).resolve().parents[1]
def main():
    sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip():raise RuntimeError('clean checkout required')
    out=ROOT/'.official-runs'/('DS-E009-B-'+sha[:12]);out.mkdir(parents=True,exist_ok=False);start=time.perf_counter();rows=[]
    for dt,seeds in ((1.,SEEDS),(.5,SEEDS[:2])):
        for seed in seeds:
            for mode in MODES:
                r=trial(seed,mode,dt);name=f'{seed}-{mode}-{dt}'
                (out/(name+'.json')).write_text(json.dumps(r,allow_nan=False,separators=(',',':')),encoding='utf8')
                rows.append(dict(name=name,seed=seed,mode=mode,dt=dt,stages=[dict(stage=s['stage'],old=s['old'],new=s['new'],middle_unique=sum(x['prediction']!=-1 for x in s['middle_only'])) for s in r['stages']]))
                print(name,rows[-1]['stages'][-1],flush=True)
    result=dict(commit=sha,protocol_sha256=hashlib.sha256((ROOT/'experiments/DS-E009-B-PROTOCOL.md').read_bytes()).hexdigest(),wall_s=time.perf_counter()-start,python=platform.python_version(),numpy=np.__version__,numba=numba.__version__,platform=platform.platform(),rows=rows)
    (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    (out/'RAW-SHA256.txt').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n' for p in sorted(out.glob('*.json'))),encoding='utf8')
if __name__=='__main__':main()

