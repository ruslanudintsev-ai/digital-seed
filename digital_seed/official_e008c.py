import json,hashlib,subprocess,platform,time,argparse
from pathlib import Path
import numpy as np
import PIL
from .glyphs import font_hashes
from .visual_experience import trial,SEEDS,MODES
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument('--fonts',default='C:/Windows/Fonts');args=p.parse_args()
    sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip():raise RuntimeError('clean checkout required')
    out=ROOT/'.official-runs'/('DS-E008-C-'+sha[:12]);out.mkdir(parents=True,exist_ok=False);start=time.perf_counter();rows=[]
    for dt,seeds in ((1.,SEEDS),(.5,SEEDS[:1])):
        for seed in seeds:
            for mode in MODES:
                t=time.perf_counter();r=trial(seed,mode,dt,args.fonts);name=f'{seed}-{mode}-{dt}'
                np.savez_compressed(out/(name+'.npz'),inputs=r.pop('training_inputs'),responses=r.pop('training_response'))
                (out/(name+'.json')).write_text(json.dumps(r,allow_nan=False,separators=(',',':')),encoding='utf8')
                row=dict(name=name,seed=seed,mode=mode,dt=dt,wall_s=time.perf_counter()-t,checkpoints=[dict(experience=s['experience'],shape=s['shape'],glyph=s['glyph'],tuning={k:s['tuning'][k] for k in ('responsive','selective','mean_osi')}) for s in r['checkpoints']],lesson=[s['metrics'] for s in r['lesson']])
                rows.append(row);print(name,[(s['experience'],s['shape']['clean']['correct'],s['glyph']['clean']['correct'],s['tuning']['selective']) for s in row['checkpoints']],flush=True)
    result=dict(commit=sha,protocol_sha256=hashlib.sha256((ROOT/'experiments/DS-E008-C-PROTOCOL.md').read_bytes()).hexdigest(),wall_s=time.perf_counter()-start,python=platform.python_version(),numpy=np.__version__,pillow=PIL.__version__,platform=platform.platform(),font_sha256=font_hashes(args.fonts),rows=rows)
    (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    (out/'RAW-SHA256.txt').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n' for p in sorted(out.iterdir()) if p.suffix in ('.json','.npz')),encoding='utf8')
if __name__=='__main__':main()

