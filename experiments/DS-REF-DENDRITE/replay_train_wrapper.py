import numpy as np, runpy, json, pathlib, time, traceback
np.int=int; np.float=float; np.bool=bool; np.object=object; np.complex=complex
from matplotlib import pyplot as plt
from dendrites import training
path=pathlib.Path('../results');path.mkdir(exist_ok=True)
start=time.time();original=training.train
# Save training return before final plotting so a plotting incompatibility cannot lose it.
def capture(*args,**kwargs):
    E,EP,WE,WI,P=original(*args,**kwargs)
    np.savez_compressed(path/'training.npz',error=E,pattern_error=EP,weights_e=WE,weights_i=WI)
    print('TRAIN_RETURN',json.dumps(dict(epochs=len(E)-1,last10_error=float(np.mean(E[-10:])/len(EP)),elapsed=time.time()-start)),flush=True)
    return E,EP,WE,WI,P
training.train=capture
try:
    d=runpy.run_path('train_example.py');v=d['V'];t=d['t'];labels=d['Labels'];counts=np.sum((v[:,:,1:]>0)&(v[:,:,:-1]<=0)&(t[1:]>d['stim_on']),axis=2);correct=(counts>0)==(labels[:,None]>0)
    np.savez_compressed(path/'training-test.npz',time=t,soma=v,labels=labels,counts=counts)
    for i,fig in enumerate(plt.get_fignums()):plt.figure(fig).savefig(path/f'train-{i}.png',dpi=120)
    print('FINAL',json.dumps(dict(epochs=len(d['E']),accuracy=float(correct.mean()),counts=counts.tolist(),labels=labels.tolist(),finite=bool(np.isfinite(v).all()),elapsed=time.time()-start)),flush=True)
except Exception:
    traceback.print_exc();raise
