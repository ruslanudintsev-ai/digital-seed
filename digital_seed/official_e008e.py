import json,hashlib,subprocess,platform,time,argparse
from pathlib import Path
import numpy as np
import PIL,numba
from .glyphs import font_hashes
from .continuous_vision import trial,SEEDS,MODES,ORDERS
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument('--fonts',default='C:/Windows/Fonts');args=p.parse_args()
    sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip():raise RuntimeError('clean checkout required')
    out=ROOT/'.official-runs'/('DS-E008-E-'+sha[:12]);out.mkdir(parents=True,exist_ok=False);start=time.perf_counter();rows=[]
    for seed in SEEDS:
        for mode in MODES:
            for order in ORDERS:
                t=time.perf_counter();r=trial(seed,mode,order,1.,args.fonts,out);name=f'{seed}-{mode}-{order}-1.0'
                (out/(name+'.json')).write_text(json.dumps(r,allow_nan=False,separators=(',',':')),encoding='utf8')
                rows.append(dict(name=name,seed=seed,mode=mode,order=order,wall_s=time.perf_counter()-t,stream_sha256=r['stream_sha256'],checkpoints=r['checkpoints'],lesson=[s['metrics'] for s in r['lesson']]))
    result=dict(commit=sha,protocol_sha256=hashlib.sha256((ROOT/'experiments/DS-E008-E-PROTOCOL.md').read_bytes()).hexdigest(),wall_s=time.perf_counter()-start,python=platform.python_version(),numpy=np.__version__,numba=numba.__version__,pillow=PIL.__version__,platform=platform.platform(),font_sha256=font_hashes(args.fonts),rows=rows)
    (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    (out/'RAW-SHA256.txt').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n' for p in sorted(out.iterdir()) if p.suffix in ('.json','.npz')),encoding='utf8')
if __name__=='__main__':main()

