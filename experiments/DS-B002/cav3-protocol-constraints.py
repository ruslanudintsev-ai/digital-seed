"""Human recombinant CaV3 protocol-specific constraints, not a fitted cell model.
Published Chemin 2002 and Uebachs 2006 summaries; no raw trace validation.
"""
import json,math
from pathlib import Path
import numpy as np
# Chemin 2002 Table 1, 2 mM external Ca. Uebachs 2006 Table 1, 5 mM.
# Ordered CaV3.1, 3.2, 3.3. V-half, slope magnitude, inactivation half/slope.
C=np.array([[-49.3,4.6,-74.2,5.5],[-48.4,5.2,-75.6,6.2],[-41.5,6.2,-69.8,6.1]])
U=np.array([[-28.8,6.64,-55.3,4.90],[-32.1,6.89,-60.7,4.51],[-29.4,5.83,-58.0,8.91]])
# Uebachs Table 2, t in seconds; exact conditioning voltage differs by isoform.
S=np.array([[.093,.114,.366,.288],[.601,.123,3.036,.202],[.173,.147,.531,.316]])
# Same-source onset, -55 mV, separate from recovery (Cav3.3 recovery at -65 mV).
ON=np.array([[.35,.52,3.67,.30],[.66,.30,6.,.56],[.79,.47,4.50,.26]])
def probability(v,half,slope):return 1/(1+np.exp((half-v)/slope))
def ghk_unit(v,ci,co,temp):
    """I/P in SI for mol/m3, volts, m/s; stable at zero voltage."""
    f=96485.33212;r=8.314462618;z=2
    x=z*f*(v/1000)/(r*(temp+273.15))
    if abs(x)<1e-7:
        return z*f*((ci-co)+(ci+co)*x/2)
    return z*f*x*(ci-co*np.exp(-x))/(-np.expm1(-x))
def main():
    voltages=[-110,-95,-80,-73.33,-70,-60,-56.82,-55,-39.61,-25,0,40]
    rows=[]
    for i,n in enumerate(['CaV3.1','CaV3.2','CaV3.3']):
        row={'isoform':n,'chemin_parameters':C[i].tolist(),'uebachs_parameters':U[i].tolist(),
             'voltage_curves':[],'onset':[],'recovery':[]}
        for v in voltages:
            a,h=[float(probability(v,p[0],p[1])) for p in [C[i],U[i]]],[float(probability(v,p[2],-p[3])) for p in [C[i],U[i]]]
            row['voltage_curves'].append({'mv':v,'chemin_activation':a[0],'chemin_available':h[0],'uebachs_activation':a[1],'uebachs_available':h[1]})
        tf,af,ts,ass=ON[i]
        for t in [0,.01,.1,.3,1,3,10,32]:
            y=1-af-ass+af*np.exp(-t/tf)+ass*np.exp(-t/ts)
            row['onset'].append({'conditioning_s':t,'relative_peak':float(y)})
        a,b,c,d=S[i]
        for t in [.3,1,3,10,30,100,300]:
            fast=a*(t/a)**b;slow=c*(t/c)**d
            row['recovery'].append({'conditioning_s':t,'fast_s':float(fast),'slow_s':float(slow)})
        row['conditioning_mv']=-65 if i==2 else -55
        # Derived endpoint scaling factor, not direct observation.
        row['300_vs_0.3_tau_ratio']=[float(1000**b),float(1000**d)]
        # Monotonicity / physical bounds; not biological validation.
        for p in [C[i],U[i]]:
            vs=np.linspace(-150,100,1001); act=probability(vs,p[0],p[1]);avail=probability(vs,p[2],-p[3])
            assert np.all(np.diff(act)>=0) and np.all(np.diff(avail)<=0)
            assert act.min()>=0 and act.max()<=1 and avail.min()>=0 and avail.max()<=1
        assert all(0<=r['relative_peak']<=1.00000001 for r in row['onset'])
        rows.append(row)
    # Illustrative free calcium concentrations, not experimental total pipette Ca.
    ci=.0001;co=2.;temp=34.
    ec=1000*8.314462618*(temp+273.15)/(2*96485.33212)*math.log(co/ci)
    checks={'illustrative_ECa_mv':ec,'zero_limit':ghk_unit(0,ci,co,temp),'zero_neighbor_error':max(abs(ghk_unit(v,ci,co,temp)-ghk_unit(0,ci,co,temp)) for v in [-1e-7,1e-7]),'reversal_residual':ghk_unit(ec,ci,co,temp)}
    assert abs(checks['reversal_residual'])<1e-6 and checks['zero_neighbor_error']<.01
    result={'status':'protocol-specific published fit replay; no channel density, kinetics extension or whole-cell change',
            'sources':['https://doi.org/10.1113/jphysiol.2001.013269','https://doi.org/10.1113/jphysiol.2005.103614'],
            'limitations':'Chemin activation from Boltzmann+Ohmic peak I-V, Uebachs from Boltzmann+constant-field permeability; 2 vs 5 mM external Ca, different protocols/construct expression. Do not interpret differences as errors or merge values into a single gate. Onset/recovery curves are author fitted summaries, not independent raw measurements. GHK unit check uses assumed free concentrations only.',
            'rows':rows,'ghk_checks':checks}
    Path(__file__).with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    for row in rows:
        print(row['isoform'],[(v['mv'],round(v['chemin_available']*100,2),round(v['uebachs_available']*100,2)) for v in row['voltage_curves'] if v['mv'] in [-70,-56.82,-39.61]],row['300_vs_0.3_tau_ratio'])
    print(checks)
if __name__=='__main__':main()
