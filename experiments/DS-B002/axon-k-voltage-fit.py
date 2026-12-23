"""Independent reproduction of published Fig2b Boltzmann fits (processed data)."""
import csv,hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy.optimize import curve_fit
root=Path(sys.argv[1]);manifest=json.loads((root/"manifest.json").read_text(encoding="utf-8-sig"))
def curve(v,half,k,bottom,top):
    return bottom+(top-bottom)/(1+np.exp((half-v)/k))
results={}
for typ in ("activation","inactivation"):
    name=f"t_Kv_{typ}_voltage_psd.csv";p=root/name
    f=next(f for f in manifest["files"] if f["name"]==name)
    assert hashlib.md5(p.read_bytes()).hexdigest()==f["computed_md5"]
    with p.open(newline="") as r:rows=list(csv.DictReader(r))
    g={}
    for r in rows:
        v=float(r[f"{typ}_pulse_amp"]);i=float(r["current_amp"])
        g.setdefault(r["exp_id"],[]).append((v,i/(v+105 if typ=="activation" else 145)))
    x=[];y=[]
    for exp in g.values():
        m=max(a for _,a in exp)
        x.extend(v for v,_ in exp);y.extend(a/m for _,a in exp)
    x=np.array(x);y=np.array(y)
    # Source author uses positive slope and free top/bottom, permitting decreasing curve.
    init=[-10,23,.1,1.1] if typ=="activation" else [-45,14,.1,1.1]
    popt,_=curve_fit(curve,x,y,p0=init,maxfev=20000)
    # canonicalize with positive k
    v,k,b,t=map(float,popt)
    if k<0:k=-k;b,t=t,b
    pred=curve(x,v,k,b,t)
    results[typ]=dict(n_recordings=len(g),n_points=len(x),half_voltage_source_mv=v,slope_mv=k,low_voltage_asymptote=b,high_voltage_asymptote=t,rmse=float(np.sqrt(np.mean((y-pred)**2))))
print(json.dumps(dict(source="10.6084/m9.figshare.24793218.v1, Fig2b; uncorrected source coordinates; no adjustment to cell model",results=results),indent=2))