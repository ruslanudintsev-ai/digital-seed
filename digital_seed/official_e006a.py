"""Numerical follow-up only, original G verdicts unchanged."""
import json,hashlib,time,subprocess
from pathlib import Path
from .generalization import trial
ROOT=Path(__file__).resolve().parents[1]
def main():
 sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
 if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip():raise RuntimeError('clean checkout required')
 out=ROOT/'.official-runs'/('DS-E006-A-'+sha[:12]);out.mkdir(parents=True,exist_ok=False)
 start=time.perf_counter();rows=[]
 for mode in ('fixed','adapted'):
  r=trial(20270112,mode,True,.025)
  f=out/f'{mode}.json';f.write_text(json.dumps(r,allow_nan=False,separators=(',',':')),encoding='utf8')
  rows.append(dict(mode=mode,dt=.025,metrics=r['stages'][-1]['metrics'],sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
  print(mode,rows[-1]['metrics'],flush=True)
 (out/'results.json').write_text(json.dumps(dict(commit=sha,wall_s=time.perf_counter()-start,rows=rows),indent=2),encoding='utf8')
 print(out,flush=True)
if __name__=='__main__':main()
