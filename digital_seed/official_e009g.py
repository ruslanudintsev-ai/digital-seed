import json, time, hashlib, subprocess,platform
from pathlib import Path
import numpy as np,numba
from .context_rest import trial,SEEDS,MODES
ROOT=Path(__file__).resolve().parents[1]
def summarize(rows):
    return dict(correct=sum(r['pred']==r['c'] and not r['early'] for r in rows if r['kind']=='both'),unique=sum(r['pred']!=-1 for r in rows if r['kind']=='both'),single=sum(r['pred']!=-1 for r in rows if r['kind']!='both'),early=sum(r['early'] for r in rows if r['kind']=='both'))
def main():
    sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip():raise RuntimeError('clean checkout required')
    out=ROOT/'.official-runs'/('DS-E009-G-'+sha[:12]);out.mkdir(parents=True,exist_ok=False);start=time.perf_counter();rows=[]
    for dt,seeds in ((1.,SEEDS),(.5,SEEDS[:3])):
        for seed in seeds:
            for mode in MODES:
                r=trial(seed,mode,dt);name=f'{seed}-{mode}-{dt}'
                (out/(name+'.json')).write_text(json.dumps(r,allow_nan=False,separators=(',',':')),encoding='utf8')
                z=dict(name=name,seed=seed,mode=mode,dt=dt,initial=summarize(r['initial']),after=summarize(r['after']),rest_events=r['rest_events'],rest_similarity=float(np.mean(r['rest_similarity'])) if r['rest_events'] else None,shuffled_similarity=float(np.mean(r['shuffled_similarity'])) if r['rest_events'] else None,rest_spikes=sum(len(v) for v in r['rest_spikes']),noise_events=r['noise_events'],steps=r['steps'],stimulus_count=r['stimulus_count'])
                rows.append(z);print(z,flush=True)
    result=dict(commit=sha,protocol_sha256=hashlib.sha256((ROOT/'experiments/DS-E009-G-PROTOCOL.md').read_bytes()).hexdigest(),wall_s=time.perf_counter()-start,python=platform.python_version(),numpy=np.__version__,numba=numba.__version__,platform=platform.platform(),rows=rows)
    (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    (out/'RAW-SHA256.txt').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n' for p in sorted(out.glob('*.json'))),encoding='utf8')
if __name__=='__main__':main()
