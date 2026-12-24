"""Cross-check native sparse joint mechanism against matrix-exponential clamp."""
import json
import numpy as np
from pathlib import Path
from neuron import h
h.load_file("stdrun.hoc")
path=Path(__file__).parent
ref=json.loads((path/'bk-cav-joint.json').read_text())['voltage_steps']['consistent']
rows=[]
for dt in (.01,.005,.0025):
    for v in (-40,-20,0,20,40):
        h.dt=dt; h.celsius=34
        sec=h.Section();sec.L=sec.diam=10;sec.insert('cavbk_diag')
        sec(.5).cavbk_diag.density=0
        clamp=h.SEClamp(sec(.5));clamp.rs=.0000001;clamp.dur1=20;clamp.amp1=v;clamp.dur2=4;clamp.amp2=-80
        tv=h.Vector().record(h._ref_t)
        cv=h.Vector().record(sec(.5).cavbk_diag._ref_pca);bv=h.Vector().record(sec(.5).cavbk_diag._ref_pbk)
        h.finitialize(v);h.continuerun(24)
        c,b=np.asarray(cv),np.asarray(bv)
        row=dict(dt=dt,v=v,ca_peak=float(c.max()),bk_peak=float(b.max()),ca_error_pp=float(100*abs(c.max()-ref[str(v)]['ca_peak'])),bk_error_pp=float(100*abs(b.max()-ref[str(v)]['bk_peak'])))
        rows.append(row)
print(json.dumps({'scope':'Native clamp compared to independent matrix exponential; zero density, ideal low-resistance clamp, same initial state, fixed 37C kinetics', 'rows':rows},indent=2))