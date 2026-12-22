import json,hashlib,subprocess,platform,time
from pathlib import Path
import numpy as np,numba
from .event_sequence import trial,SequenceNet,probe,score,MODES
ROOT=Path(__file__).resolve().parents[1]
def main():
    sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip():raise RuntimeError('clean checkout required')
    out=ROOT/'.official-runs'/('DS-E009-A-'+sha[:12]);out.mkdir(parents=True,exist_ok=False);start=time.perf_counter();rows=[]
    for gain in (1.5,2.,3.):
        for seed in range(20270501,20270507):
            for mode in MODES:
                r=trial(seed,mode,1.,gain);name=f'{seed}-{mode}-{gain}'
                for s in r['stages']:
                    n=SequenceNet(seed,mode,gain);n.w=np.asarray(s['w'],np.float32);n.meta=np.asarray(s['meta'],np.float32)
                    s['reverse_old_raw']=probe(n,[(b,a) for a,b in r['pairs']],1.);s['reverse_new_raw']=probe(n,[(b,a) for a,b in r['novel']],1.)
                    s['reverse_old']=score(s['reverse_old_raw']);s['reverse_new']=score(s['reverse_new_raw'])
                peak=max(len(x['spikes']) for x in r['training'])
                (out/(name+'.json')).write_text(json.dumps(r,allow_nan=False,separators=(',',':')),encoding='utf8')
                rows.append(dict(name=name,seed=seed,mode=mode,gain=gain,peak=peak,stages=[{k:s[k] for k in ('stage','old','new','reverse_old','reverse_new')} for s in r['stages']]))
                print(name,rows[-1]['stages'][-1],flush=True)
    result=dict(commit=sha,protocol_sha256=hashlib.sha256((ROOT/'experiments/DS-E009-A-PROTOCOL.md').read_bytes()).hexdigest(),wall_s=time.perf_counter()-start,python=platform.python_version(),numpy=np.__version__,numba=numba.__version__,platform=platform.platform(),rows=rows)
    (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    (out/'RAW-SHA256.txt').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n' for p in sorted(out.glob('*.json'))),encoding='utf8')
if __name__=='__main__':main()
