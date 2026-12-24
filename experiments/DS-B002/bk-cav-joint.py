"""Joint CaV-BK population kinetics; Cox (2014) Table 1/2 and Montefusco (2017) archived model.
Run: python bk-cav-joint.py <ModelDB 266841 code_ms directory>
No human native channel parameters or conductance density fitted.
"""
import json, sys, hashlib
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.io import loadmat

RTF=8.314462618*310.15/96485.33212*1000
F=96485.33212
D=250.
LAM=np.sqrt(D/(500*30))
def local(v,r,mode):
    # Published archive uses 8*pi (full sphere); previous diffusion replay uses 4*pi (hemisphere).
    i=2.8*max(60-v,0)*.001
    lam=np.sqrt(D/500*30) if mode=='archive_sensor' and r==.007 else LAM
    return i*1e9/(8*np.pi*D*F*r)*np.exp(-r/lam)
def link(q,a,b,rate):
    q[b,a]+=rate
    q[a,a]-=rate
def calcium(v,mode):
    q=np.zeros((7,7))
    a=3*np.exp((1.15 if mode=='archive_sensor' else 1.16)*v/RTF)
    b=.241*np.exp(-1.94*v/RTF)
    for j in range(4):
        link(q,j,j+1,(4-j)*a)
        link(q,j+1,j,(j+1)*b)
    link(q,4,5,30);link(q,5,4,11.25)
    link(q,5,6,.0025*(local(v,.007,mode)+.1));link(q,6,5,.002)
    return q
def bk(v,c):
    q=np.zeros((10,10))
    for j in range(4):
        for off,koff in [(0,11.917),(5,1.065)]:
            link(q,off+j,off+j+1,(4-j)*c)
            link(q,off+j+1,off+j,(j+1)*koff)
    for j,(a,b) in enumerate(zip([5.5,8,2,884,900],[8669,1127,25.2,1013,125.7])):
        link(q,j,5+j,a*.001*np.exp(.73*v/RTF))
        link(q,5+j,j,b*.001*np.exp(-.58*v/RTF))
    return q
def joint(v,r,mode):
    q=np.kron(calcium(v,mode),np.eye(10))
    for i in range(7):
        c=(local(v,r,mode)+.1) if i==5 else (0. if mode=='archive_sensor' else .1)
        q[i*10:(i+1)*10,i*10:(i+1)*10]+=bk(v,c)
    return q
def reduced(v,r):
    q=np.zeros((6,6))
    a=1.2979*np.exp(.0639*v); b=(1.0665*np.exp(-.0703*v)+a)*.309
    for j in (0,1):
        link(q,j,2+j,a); link(q,2+j,j,b)
        link(q,2+j,4+j,.0025*local(v,.007,'consistent'));link(q,4+j,2+j,.002)
    for state,c in [(0,.2),(2,local(v,r,'consistent')),(4,.2)]:
        k1=1.1093*np.exp(1.6012*.0223*v)
        k2=3.3206*np.exp(-.0223*v)
        link(q,state,state+1,k1*c**2.3298/(c**2.3298+16.5793**2.3298))
        link(q,state+1,state,k2*.1**.4614/(.1**.4614+c**.4614))
    return q
def extract(y,n):
    if n==70:
        x=y.reshape(7,10,-1)
        return x[5].sum(0),x[:,5:].sum((0,1))
    return y[2:4].sum(0),y[1::2].sum(0)
def generator(v,r,mode):
    return reduced(v,r) if mode=='six' else joint(v,r,mode)
def initial(n):
    y=np.zeros(n);y[0]=1.;return y
def check(q):
    off=q.copy(); np.fill_diagonal(off,0)
    assert np.min(off)>=0 and np.max(np.abs(q.sum(0)))<1e-10
def run(t,v,r,mode,tol=1e-7,step=.001):
    n=6 if mode=='six' else 70
    # precompute 0.1mV grid; interpolate matrix rates for continuously changing voltage.
    grid=np.arange(-100.,81.,.1)
    matrices=np.array([generator(x,r,mode) for x in grid])
    check(matrices[0]);check(matrices[-1])
    def g(x):
        s=(x-grid[0])/.1
        j=int(np.floor(s));f=s-j
        return matrices[j]*(1-f)+matrices[j+1]*f
    def rhs(tt,y):
        return g(np.interp(tt,t,v))@y
    def jac(tt,y):
        return g(np.interp(tt,t,v))
    y=initial(n)
    sol=solve_ivp(rhs,(t[0],t[-1]),y,t_eval=t,method='BDF',jac=jac,rtol=tol,atol=tol*.01,max_step=step*100)
    assert sol.success and np.max(np.abs(sol.y.sum(0)-1))<2e-7 and sol.y.min()>-2e-7
    return extract(sol.y,n)
def step_run(v,r,mode):
    n=6 if mode=='six' else 70
    y=initial(n)
    t=np.linspace(0,24,2401)
    p=expm(generator(v,r,mode)*.01);tail=expm(generator(-80,r,mode)*.01)
    out=[y]
    for j in range(2400):
        y=(p if j<2000 else tail)@y
        out.append(y)
    arr=np.array(out).T
    assert np.max(np.abs(arr.sum(0)-1))<1e-9 and arr.min()>-1e-12
    return extract(arr,n)
def metrics(c,b,rc,rb,t):
    return dict(ca_peak=float(c.max()),bk_peak=float(b.max()),
        ca_reference_peak=float(rc.max()),bk_reference_peak=float(rb.max()),
        ca_rmse_pp=float(100*np.sqrt(np.mean((c-rc)**2))),
        bk_rmse_pp=float(100*np.sqrt(np.mean((b-rb)**2))),
        ca_peak_ms=float(t[np.argmax(c)]),bk_peak_ms=float(t[np.argmax(b)]),
        bk_area_ms=float(np.trapezoid(b,t)))
def main():
    root=Path(sys.argv[1])
    files=[root/'data_AP_V1.mat',root/'MC_sim/Cox_model_AP_V1.mat',root/'MC_sim/Cox_model_voltage_steps_V1.mat']
    a,ref,st=[loadmat(f) for f in files]
    t=a['time_AP'].ravel();v=a['v_AP'].ravel()
    assert np.allclose(t,ref['t'].ravel(),rtol=0,atol=1e-10)
    rc=ref['open_cav_cox_AP'].ravel(); rb=ref['open_bk_cox_AP'].ravel()
    result={'source':'https://modeldb.science/266841','commit':'df4d306ce32505c84da657bf963cbcda59d07483',
        'hashes':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files},'ap':{},'voltage_steps':{},'distance':{}}
    for mode in ('archive_sensor','consistent','six'):
        c,b=run(t,v,.013,mode)
        result['ap'][mode]=metrics(c,b,rc,rb,t)
        result['voltage_steps'][mode]={}
        for s in [-40,-20,0,20,40]:
            key=('minus'+str(-s)) if s<0 else str(s)
            c,b=step_run(s,.013,mode)
            result['voltage_steps'][mode][str(s)]=metrics(c,b,st['open_cav_cox_'+key].ravel(),st['open_bk_cox_'+key].ravel(),np.linspace(0,24,2401))
    ca0,bk0=run(t,v,.013,'consistent')
    for r in (.013,.020,.030,.050):
        ca,bkr=run(t,v,r,'consistent')
        result['distance'][str(round(r*1000))]={'ca_peak':float(ca.max()),'bk_peak':float(bkr.max()),'bk_area_ms':float(np.trapezoid(bkr,t)),'max_ca_difference':float(np.max(np.abs(ca-ca0)))}
    # Deliberately erase the local correlation: every BK sees the same
    # ensemble-average free Ca, with the identical single-channel rate law.
    def mean_rhs(tt,x):
        voltage=np.interp(tt,t,v)
        cmean=.1+np.interp(tt,t,ca0)*local(voltage,.013,'consistent')
        return bk(voltage,cmean)@x
    ms=solve_ivp(mean_rhs,(t[0],t[-1]),initial(10),t_eval=t,method='BDF',
                 rtol=1e-8,atol=1e-10,max_step=.025)
    assert ms.success and np.max(np.abs(ms.y.sum(0)-1))<1e-8 and ms.y.min()>-1e-8
    bm=ms.y[5:].sum(0)
    result['mean_field_control']=metrics(ca0,bm,rc,rb,t)
    cf,bf=run(t,v,.013,'consistent',tol=1e-9,step=.0005)
    delta=max(np.max(abs(cf-ca0)),np.max(abs(bf-bk0)))
    result['tolerance_refinement_max_pp']=float(delta*100)
    assert delta<1e-4
    # Two alternative pure voltage-clamp propagators for each representative voltage.
    for v0 in [-80,-40,0,40]:
        q=joint(v0,.013,'consistent');check(q)
        y=initial(70)
        ref2=expm(.1*q)@y
        si=solve_ivp(lambda t,x:q@x,(0,.1),y,method='BDF',jac=q,rtol=1e-10,atol=1e-12)
        assert np.max(np.abs(si.y[:,-1]-ref2))<1e-8
    Path(__file__).with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()