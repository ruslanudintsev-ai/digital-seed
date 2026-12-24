"""Locked scale and sparse benchmark runner."""
import json,hashlib,platform,subprocess,time,sys
from pathlib import Path
import psutil
from .scale_learning import *
ROOT=Path(__file__).resolve().parents[1]
def main():
 sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
 if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip():raise RuntimeError('clean checkout required')
 out=ROOT/'.official-runs'/('DS-E007-'+sha[:12]);out.mkdir(parents=True,exist_ok=False);t=time.perf_counter();rows=[]
 for dt,ss in ((1.,SEEDS),(.5,SEEDS[:2])):
  for seed,size,depth,mode in product(ss,SIZES,DEPTHS,MODES):
   name=f'{seed}-{size}-{depth}-{mode}-{dt}';start=time.perf_counter()
   try:r=trial(seed,size,depth,mode,dt);status='OK';error=None
   except (ValueError,ArithmeticError,OverflowError) as e:r={'stages':[],'edges':None};status='STOPPED';error=str(e)
   (out/(name+'.json')).write_text(json.dumps(r,allow_nan=False,separators=(',',':')),encoding='utf8')
   rows.append(dict(name=name,seed=seed,size=size,depth=depth,mode=mode,dt=dt,status=status,error=error,edges=r['edges'],wall_s=time.perf_counter()-start,stages=[s['metrics'] for s in r['stages']]))
   print(name,status,r['stages'][-1]['metrics']['clean']['correct'] if status=='OK' else error,flush=True)
 (out/'learning.json').write_text(json.dumps(rows,indent=2,allow_nan=False),encoding='utf8')
 bench=[]
 for n,plastic in [(100,True),(1000,True),(10000,True),(100000,True),(1000000,True),(1000,False),(100000,False)]:
    if n==1000000 and psutil.virtual_memory().available<2*1024**3:
      bench.append(dict(n=n,plastic=plastic,status='SKIPPED',error='RAM below 2GB'));continue
    args=[sys.executable,'-m','digital_seed.sparse_scale','--n',str(n)]
    if not plastic:args.append('--fixed')
    try:
      res=subprocess.run(args,capture_output=True,text=True,timeout=180,cwd=ROOT)
      if res.returncode:raise RuntimeError(res.stderr[-1000:])
      row=json.loads(res.stdout);row.update(status='OK',plastic=plastic);bench.append(row)
    except (RuntimeError,subprocess.TimeoutExpired) as e:bench.append(dict(n=n,plastic=plastic,status='STOPPED',error=str(e)))
    print('benchmark',bench[-1],flush=True)
 try:gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,utilization.gpu','--format=csv,noheader'],text=True).strip()
 except (OSError,subprocess.CalledProcessError):gpu=None
 result=dict(commit=sha,protocol_sha256=hashlib.sha256((ROOT/'experiments/DS-E007-PROTOCOL.md').read_bytes()).hexdigest(),python=platform.python_version(),numpy=np.__version__,wall_s=time.perf_counter()-t,cpu=platform.processor(),ram_bytes=psutil.virtual_memory().total,gpu_snapshot=gpu,learning=rows,benchmark=bench)
 (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
 (out/'RAW-SHA256.txt').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n' for p in sorted(out.glob('*.json'))),encoding='utf8')
 print(out,flush=True)
if __name__=='__main__':main()
