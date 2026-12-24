"""Independent steady-state two-compartment current-balance root search."""
import json,math,numpy as np
from scipy.optimize import root
AREA=10000.; NA=114.47654963753565; K=29.045736151752504
aa=np.pi*39.5*1.42;sa=AREA-aa
def sig(z):return 1/(1+np.exp(np.clip(z,-700,700)))
def ionic(v,na,k):
    w=v-10
    m=sig((-42.29145668954657-w)/10.231152896063074)
    nh=sig((w+64.48)/11.02)
    km=sig((-18.406163539758502-w)/19.199550273441083)
    kh=sig((w+52.61)/13.09)
    return 1e-4*2.3**.9*na*m**3*nh*(v-68)+1e-4*k*km**2*(.85*kh+.15)*(v+86)+.0001*(v+70)
# Density mA/cm2 * area um2 = .01 nA/um2, voltage / R MOhm -> nA.
r=24.964726045609712
configs=[("uniform",aa/AREA,aa/AREA),("Na25",.25,aa/AREA),("Na50",.5,aa/AREA),("Na75",.75,aa/AREA),("Na50K50",.5,.5),("Na75K75",.75,.75)]
out=[]
for mode,fna,fk in configs:
    ns=NA*AREA*(1-fna)/sa;ks=K*AREA*(1-fk)/sa
    na=NA*AREA*fna/aa;ka=K*AREA*fk/aa
    def balance(x):
        s,a=x;ax=(s-a)/r
        return np.array([ionic(s,ns,ks)*sa*.01+ax,ionic(a,na,ka)*aa*.01-ax])
    roots=[];n=0
    for s in np.linspace(-100,60,17):
        for a in np.linspace(-100,60,17):
            rr=root(balance,[s,a])
            if np.max(abs(balance(rr.x)))<1e-7 and np.all(np.abs(rr.x)<150):
                n+=1
                if not any(np.linalg.norm(rr.x-p)<1e-3 for p in roots):roots.append(rr.x)
    out.append(dict(mode=mode,starts=289,converged=n,roots=[dict(soma_mv=float(x[0]),ais_mv=float(x[1]),current_residual_nA=float(np.max(abs(balance(x))))) for x in sorted(roots,key=lambda r:r[0])]))
print(json.dumps(dict(protocol="Analytic steady-state equations from B001, fixed B002 geometry and conductance budgets, 289 initial guesses each. Root search does not prove absence of additional equilibria or dynamical stability. No fitting.",rows=out),indent=2,allow_nan=False))