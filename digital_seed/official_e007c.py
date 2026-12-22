import json,hashlib,subprocess,platform,time
from pathlib import Path
from .reuse import *
ROOT=Path(__file__).resolve().parents[1]
def main():
 sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
 if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip():raise RuntimeError('clean checkout required')
 out=ROOT/'.official-runs'/('DS-E007-C-'+sha[:12]);out.mkdir(parents=True,exist_ok=False);start=time.perf_counter();rows=[]
 for dt,seeds in ((1.,(20270205,20270206,20270207,20270208)),(.5,(20270205,20270206))):
  for seed in seeds:
   for mode in ('fixed','static','rewire'):
    r=trial(seed,mode,dt);name=f'{seed}-{mode}-{dt}'
    assert len(r['patterns'])==12
    (out/(name+'.json')).write_text(json.dumps(r,allow_nan=False,separators=(',',':')),encoding='utf8')
    rows.append(dict(name=name,seed=seed,mode=mode,dt=dt,stages=[{k:s[k] for k in ('n_patterns','correct','total','old_correct','old_total','groups_per_neuron','edges','births','deaths')} for s in r['stages']]))
    print(name,[(s['n_patterns'],s['correct'],s['old_correct'],sum(x>1 for x in s['groups_per_neuron'])) for s in rows[-1]['stages']],flush=True)
 result=dict(commit=sha,protocol_sha256=hashlib.sha256((ROOT/'experiments/DS-E007-C-PROTOCOL.md').read_bytes()).hexdigest(),wall_s=time.perf_counter()-start,python=platform.python_version(),numpy=np.__version__,rows=rows)
 (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
 (out/'RAW-SHA256.txt').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n' for p in sorted(out.glob('*.json'))),encoding='utf8')
 print(out,flush=True)
if __name__=='__main__':main()
