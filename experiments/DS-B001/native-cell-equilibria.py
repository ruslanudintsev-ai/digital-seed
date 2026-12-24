"""Zero-input equilibria and stability tests in the unchanged Na/K cell."""
import json,math,numpy as np
from neuron import h
h.load_file("stdrun.hoc");h.celsius=34
s=h.Section();s.L=s.diam=(10000/np.pi)**.5;s.Ra=200;s.cm=1
s.insert("pas");s.insert("na_human");s.insert("k_human")
s.g_pas=.0001;s.e_pas=-70;s.ena=68;s.ek=-86
s.vshift_na_human=-10;s.vshift_k_human=-10
s.gbar_na_human=114.47654963753565;s.gbar_k_human=29.045736151752504
seg=s(.5)
def sig(z):return 1/(1+math.exp(z))
def analytic(v):
    w=v-10
    m=sig((-42.29145668954657-w)/10.231152896063074)
    na_h=sig((w+64.48)/11.02)
    k_m=sig((-18.406163539758502-w)/19.199550273441083)
    k_h=sig((w+52.61)/13.09)
    na=1e-4*2.3**.9*114.47654963753565*m**3*na_h*(v-68)
    k=1e-4*29.045736151752504*k_m**2*(.85*k_h+.15)*(v+86)
    leak=.0001*(v+70)
    return na+k+leak
def native(v):
    h.finitialize(v);h.fcurrent()
    return float(seg.ina+seg.ik+seg.i_pas)
def roots(fun):
    grid=np.linspace(-100,60,1601)
    vals=[fun(float(v)) for v in grid]
    out=[]
    for a,b,fa,fb in zip(grid[:-1],grid[1:],vals[:-1],vals[1:]):
        if fa*fb<0:
            lo,hi=float(a),float(b)
            for _ in range(45):
                mid=(lo+hi)/2
                if fun(lo)*fun(mid)<=0:hi=mid
                else:lo=mid
            v=(lo+hi)/2
            out.append({"v":v,"current":fun(v),"slope_mA_cm2_per_mV":(fun(v+.001)-fun(v-.001))/.002})
    return out
r=roots(native);a=roots(analytic)
assert len(r)==len(a)
def evolve(dt,initial,perturb=0,conditioning=False):
    h.dt=dt;h.finitialize(initial);seg.v=initial+perturb;h.fcurrent()
    p=h.IClamp(seg);p.delay=150;p.dur=500;p.amp=.7 if conditioning else 0
    samples=[]
    for t in (1,100,650,1000,2650,5000,10000,20000):
        h.continuerun(t);samples.append({"t_ms":t,"v":float(seg.v),"na_h":float(seg.h_na_human),"K_h1":float(seg.h1_k_human),"K_h2":float(seg.h2_k_human),"net_ionic_mA_cm2":float(seg.ina+seg.ik+seg.i_pas)})
    return {"dt_ms":dt,"initial_gate_voltage":initial,"perturb_v_mV":perturb,"conditioning":conditioning,"samples":samples}
rows=[]
for dt in (.05,.025):
    for root in r:
        for shift in (-.5,0,.5):
            rows.append(evolve(dt,root["v"],shift))
    rows.append(evolve(dt,-70,conditioning=True))
print(json.dumps({"scope":"fixed original channels, zero applied current except explicit conditioning, native equilibrium found via equilibrated gates at clamped V; independent algebraic sigmoid current calculation; finite-time voltage perturbations, not proof of global stability. No fitting.","native_roots":r,"analytic_roots":a,"rows":rows},indent=2,allow_nan=False))