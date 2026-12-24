"""Independent provisional Kv4.2 Model 2 reconstruction; no parameter fitting.
Baehring 2001 Table 2 and related Colinas 2008 Fig 10 topology (minus ICS).
The original Fig 11 image was not retrievable; exact protocol/temperature unresolved.
Voltage in mV, rates in s^-1, time in seconds. Only O conducts.
"""
import json
from pathlib import Path
import numpy as np
from scipy.linalg import expm, eig
from scipy.optimize import curve_fit

C = list(range(5))
I = list(range(5,10))
O, IO, IS = 10, 11, 12

def generator(v, temp):
    thermal = 1000 * 8.314462618 * (273.15+temp) / 96485.33212
    a,b=200*np.exp(v/thermal),4*np.exp(-1.58*v/thermal)
    f=.3
    q=np.zeros((13,13))
    def pair(i,j,forward,reverse):
        q[j,i]+=forward; q[i,i]-=forward
        q[i,j]+=reverse; q[j,j]-=reverse
    for j in range(4):
        pair(C[j],C[j+1],(4-j)*a,(j+1)*b)
        pair(I[j],I[j+1],(4-j)*a/f,(j+1)*b*f)
    for j in range(5):
        pair(C[j],I[j],30*f**(4-j),.1/f**(4-j))
    pair(C[4],O,400,1100)
    pair(O,IO,300,30)
    pair(IO,IS,30,15)
    return q

def equilibrium(q):
    a=q.copy(); a[-1,:]=1
    b=np.zeros(13); b[-1]=1
    return np.linalg.solve(a,b)

def trajectory(q,p,t):
    # Exact constant voltage propagation using spectral decomposition.
    lam, vec=eig(q)
    out=(vec @ (np.linalg.solve(vec,p)[:,None]*np.exp(lam[:,None]*t))).real.T
    assert np.max(np.abs(out.sum(1)-1)) < 1e-8
    assert out.min() > -1e-9
    return out

def peak(q,p):
    t=np.linspace(0,.025,1001)
    return float(trajectory(q,p,t)[:,O].max())

def run(temp):
    qs={v:generator(v,temp) for v in [-120,-100,-80,-60,-50,40]}
    p=equilibrium(qs[-100]); q=qs[40]
    t=np.linspace(0,2.5,25001)
    trace=trajectory(q,p,t)
    peak_idx=int(trace[:,O].argmax())
    # Fit only measured output summary, not transition rates.
    def decay(x,a,b,c,t1,t2,t3,offset):
        return a*np.exp(-x/t1)+b*np.exp(-x/t2)+c*np.exp(-x/t3)+offset
    y=trace[peak_idx:,O]/trace[peak_idx,O]
    x=t[peak_idx:]-t[peak_idx]
    coeff,_=curve_fit(decay,x,y,p0=[.6,.3,.1,.009,.027,.544,0],bounds=([0,0,0,.001,.012,.1,0],[2,2,2,.02,.1,3,.1]),maxfev=10000)
    recovery={}
    def mono(x,base,amplitude,tau):
        return base+amplitude*(1-np.exp(-x/tau))
    def falling(x,base,amplitude,tau):
        return base+amplitude*np.exp(-x/tau)
    # 2.5 s conditioning, 0-4 s recovery; exploratory protocol.
    intervals=np.r_[0,np.geomspace(.001,4,60)]
    prep=trace[-1]
    for v in [-60,-80,-120]:
        states=trajectory(qs[v],prep,intervals)
        vals=np.array([peak(q,s)/peak(q,p) for s in states])
        fit,_=curve_fit(mono,intervals,vals,p0=[0,.8,.2],bounds=([-1,0,.001],[1,2,10]))
        recovery[str(v)]={"tau_ms":float(fit[2]*1000),"asymptote":float(sum(fit[:2])),"samples":[[float(t*1000),float(y)] for t,y in zip(intervals,vals)]}
    ct=np.r_[0,np.geomspace(.001,8,80)]
    states=trajectory(qs[-50],p,ct)
    vals=np.array([peak(q,s)/peak(q,p) for s in states])
    fit,_=curve_fit(falling,ct,vals,p0=[0,1,.5],bounds=([-1,0,.001],[1,2,10]))
    # Conservation, detailed balance, and independent scipy matrix exponential.
    checks=[]
    for v,g in qs.items():
        eq=equilibrium(g); flow=g*eq[None,:]
        test=trajectory(g,p,np.array([0,.0001,.01,.1,1]))
        ref=np.array([expm(g*dt)@p for dt in [0,.0001,.01,.1,1]])
        off=g.copy(); np.fill_diagonal(off,0)
        checks.append({"voltage_mv":v,"mass_residual":float(np.abs(g.sum(axis=0)).max()),"min_offdiag":float(off.min()),"stationary_probability_error":float(abs(eq.sum()-1)),"stationary_residual":float(abs(g@eq).max()),"detailed_balance_residual":float(abs(flow-flow.T).max()),"spectral_vs_expm":float(abs(test-ref).max()),"min_probability":float(test.min())})
    return {"temperature_c":temp,"peak_time_ms":float(t[peak_idx]*1000),"decay_tau_ms":(coeff[3:6]*1000).tolist(),"decay_amplitudes":coeff[:3].tolist(),"decay_fit_rmse":float(np.sqrt(np.mean((decay(x,*coeff)-y)**2))),"closed_inactivation_tau_ms":float(fit[2]*1000),"recovery":recovery,"at_2500ms":{"closed_inactivated":float(sum(prep[I])),"open":float(prep[O]),"open_inactivated":float(prep[IO]+prep[IS])},"checks":checks,"trace_samples":[[float(t[k]*1000),*trace[k].tolist()] for k in range(0,len(t),100)]}

if __name__=='__main__':
    result={"status":"provisional topology; original figure not independently inspected; no raw data or exact protocol equivalence","source":"https://doi.org/10.1111/j.1469-7793.2001.00065.x","related_topology":"https://rupress.org/jgp/article-pdf/131/5/455/1913183/jgp_200709912.pdf#page=13","published_model_decay_tau_ms":[9,27,544],"published_measured_decay_tau_ms":[11,50,668],"published_model_recovery_minus120_ms":79,"published_model_closed_inactivation_minus50_ms":521,"published_measured_recovery_ms":{"-60":656,"-80":285,"-120":69},"published_measured_closed_inactivation_ms":959,"runs":[run(t) for t in (20,21,22)]}
    Path(__file__).with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    for r in result["runs"]:
        print(r["temperature_c"],r["decay_tau_ms"],r["closed_inactivation_tau_ms"],[(v,x["tau_ms"]) for v,x in r["recovery"].items()],r["at_2500ms"],max(x["spectral_vs_expm"] for x in r["checks"]))