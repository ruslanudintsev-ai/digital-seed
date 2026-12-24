import numpy as np, runpy, json, pathlib, time, hashlib
np.int=int; np.float=float; np.bool=bool; np.object=object; np.complex=complex
from matplotlib import pyplot as plt
path=pathlib.Path('../results');path.mkdir(exist_ok=True)
start=time.time()
d=runpy.run_path('sim_example.py')
v=d['v'];t=d['t'];times=d['t1'];np.savez_compressed(path/'example-soma.npz',time=t,soma=v[0]);
for i,fig in enumerate(plt.get_fignums()):plt.figure(fig).savefig(path/f'example-{i}.png',dpi=120)
print(json.dumps(dict(shape=list(v.shape),finite=bool(np.isfinite(v).all()),soma_min=float(v[0].min()),soma_max=float(v[0].max()),spikes_ms=times.tolist(),elapsed=time.time()-start)))
