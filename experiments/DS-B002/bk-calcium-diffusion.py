"""Muller 2007 Fig 6 radial diffusion replay (not human tissue validation).
Run with Python/numpy/scipy. Concentration uM, distance um, time ms, current pA.
"""
import json
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import diags, bmat, eye
from scipy.special import expit, erfinv

F=96485.33212
D=.220  # um^2/ms
REST=.05
# uM*um^3/ms per pA (1 uM = 1e-21 mol/um^3)
FLUX=1e6/(2*F)

def current(t):
    return .1*(1+np.tanh(5*(t-.2))) if t < .8 else 0.

def simulate(n, bapta):
    # hemisphere, geometrically increasing shell width; 30 um outer boundary
    edges=np.r_[0,np.geomspace(.0003,30,n)]
    r=(edges[1:]+edges[:-1])/2
    vol=2*np.pi/3*np.diff(edges**3)
    a=2*np.pi*edges[1:-1]**2/np.diff(r)
    lap=diags([a/vol[1:],-np.r_[a,0]/vol-np.r_[0,a]/vol,a/vol[:-1]],[-1,0,1],format='csr')
    # closed outer boundary: all incoming Ca must remain in free or bound pools
    fixed=500.; mobile=3000. if bapta else 0.
    b0=mobile*REST/(.22+REST)
    f0=fixed*REST/(50+REST)
    y0=np.r_[np.full(n,REST),np.full(n,b0),np.full(n,f0)]
    def rhs(t,y):
        c,b,f=y.reshape(3,n)
        rb=.4*(c*(mobile-b)-.22*b)
        rf=.1*(c*(fixed-f)-50*f)
        dc=D*(lap@c)-rb-rf
        dc[0]+=FLUX*current(t)/vol[0]
        return np.r_[dc,.110*(lap@b)+rb,rf]
    e=eye(n,format='csr')
    jac=bmat([[lap+e,e,e],[e,lap+e,None],[e,None,e]],format='csr')
    t=np.linspace(0,1.6,1601)
    # split at discontinuous closure
    first=solve_ivp(rhs,(0,.8),y0,method='BDF',rtol=2e-7,atol=1e-8,jac_sparsity=jac,t_eval=t[:801])
    second=solve_ivp(rhs,(.8,1.6),first.y[:,-1],method='BDF',rtol=2e-7,atol=1e-8,jac_sparsity=jac,t_eval=t[800:])
    assert first.success and second.success
    y=np.c_[first.y,second.y[:,1:]].reshape(3,n,-1)
    # Avoid catastrophic cancellation by subtracting initial state before summing.
    excess=np.sum((y-y0.reshape(3,n,1))*vol[None,:,None],axis=(0,1))
    # integral of source analytically, in pA ms
    u=np.minimum(t,.8)
    q=.1*(u+(np.log(np.cosh(5*(u-.2)))-np.log(np.cosh(-1)))/5)
    mass_error=float(np.max(np.abs(excess-q*FLUX)))
    assert mass_error < 1e-4
    assert y.min()>-1e-5
    samples={str(nm):np.array([np.interp(nm/1000,r,col) for col in y[0].T]) for nm in (13,15,50,200)}
    return t,samples,mass_error

def main():
    sims={}
    for n in (180,360,720):
        for b in (False,True):
            t,curves,err=simulate(n,b)
            sims[n,b]=(curves,err)
    comparisons={}
    for n in (180,360,720):
        a,ea=sims[n,False];b,eb=sims[n,True]
        rows={}
        for nm in ('13','15','50','200'):
            x,y=a[nm],b[nm]
            ix=int(np.argmax(x))
            rate=(y[ix]-REST)/(x[ix]-REST)
            # Eq. 2/3, nominal 3 mM BAPTA at 50 nM rest.
            free=3000*.22/(.22+REST)
            lam=np.sqrt(D/(.4*free))
            analytical=np.exp(-float(nm)/1000/lam)
            rows[nm]={'control_peak_uM':float(x[ix]),'buffered_at_control_peak_uM':float(y[ix]),'ratio':float(rate),'linear_steady_ratio':float(analytical)}
        comparisons[str(n)]={'distances_nm':rows,'max_mass_error_uM_um3':max(ea,eb)}
    refinement=max(abs(comparisons['360']['distances_nm'][nm]['ratio']-comparisons['720']['distances_nm'][nm]['ratio']) for nm in ('13','15','50','200'))
    assert refinement<.002
    # Eq.6; compute from the actual Table1 D rather than rounded erf argument.
    times={str(nm):float((nm/1000)**2/(4*D*erfinv(.1)**2)) for nm in (13,200)}
    # Human recombinant equilibrium G/Gmax; independent Liang 2022 Table 3 WT group 1.
    # No interpolation or kinetic model, no claim these are tissue channel probabilities.
    human={}
    for ca,vhalf,k in [(0,156.45,16.41),(1,122.42,11.85),(10,32.77,12.58)]:
        human[str(ca)]={str(v):float(expit((v-vhalf)/k)) for v in (-70,-40,0,40)}
    result={'source_diffusion':'https://doi.org/10.1523/JNEUROSCI.3816-06.2007','source_human_bk':'https://doi.org/10.1111/apha.13800','comparisons':comparisons,'max_ratio_refinement':refinement,'unbuffered_step_t90_ms':times,'human_WT_equilibrium_normalized_G':human,'scope':'Rat/mouse granule-cell diffusion simulation reference; separate human recombinant steady-state conductance reference. Not a human coupled channel validation or a whole-cell model.'}
    # Save full generated traces, not any downloaded experimental records.
    a,_=sims[720,False]; b,_=sims[720,True]
    columns=[t]+[curves[nm] for curves in (a,b) for nm in ('13','15','50','200')]
    header='time_ms,'+','.join(f'{label}_{nm}nm_uM' for label in ('control','bapta') for nm in ('13','15','50','200'))
    np.savetxt(Path(__file__).with_suffix('.csv'),np.column_stack(columns),delimiter=',',header=header,comments='',fmt='%.8g')
    Path(__file__).with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':
    main()