"""No-fit replay of Barghaan et al. 2008 Table 3, using prior 13-state topology.
Only molecular configurations: no whole-cell changes. Protocol duration 1/2.5/5s
and temperature 20/21/22C explored since exact figure conditions not verified.
"""
import json
from pathlib import Path
import importlib.util
import numpy as np
from scipy.optimize import curve_fit
from scipy.linalg import expm
spec=importlib.util.spec_from_file_location("base",Path(__file__).with_name("kv42-markov-replay.py"))
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
C,I,O,IO,IS=base.C,base.I,base.O,base.IO,base.IS
# alpha, za, beta, zb, kco,zco,koc,zoc,kci,kic,koi,kio
P={
"wt":[175,2.7,3.598,1.742,347,.185,1267,.047,23.92,.037,194,36.86],
"KChIP2":[175,2.7,19.47,1.742,347,.185,1670,.047,30.61,.18,43.08,109.9],
"DPPX":[416,1.1,9,1.556,347,0,1267,0,38.07,.11,300,14.24],
"both":[416,1.1,48.6,1.556,347,0,1670,0,48.73,.537,66.9,42.46]}
OBS={"wt":[14,54,682,290,3.9],"KChIP2":[22,53,452,39,1.7],"DPPX":[7,28,933,91,3.0],"both":[21,54,369,19,1.1]}
def generator(v,temp,p,rb=False):
    a,za,b,zb,co,zco,oc,zoc,ci,ic,oi,io=p
    v=v/(1000*8.314462618*(273.15+temp)/96485.33212)
    # Positive z-beta table entries interpreted as backward charge magnitude
    # per original 2001 equation; 2008 printed formula lists +z-beta.
    a*=np.exp(za*v); b*=np.exp(-zb*v)
    co*=np.exp(zco*v); oc*=np.exp(zoc*v)
    if rb: oc*=.37
    q=np.zeros((13,13)); f=.3
    def pair(i,j,x,y):
        q[j,i]+=x;q[i,i]-=x;q[i,j]+=y;q[j,j]-=y
    for j in range(4):
        pair(C[j],C[j+1],(4-j)*a,(j+1)*b)
        pair(I[j],I[j+1],(4-j)*a/f,(j+1)*b*f)
    for j in range(5):pair(C[j],I[j],ci*f**(4-j),ic/f**(4-j))
    pair(C[4],O,co,oc);pair(O,IO,oi,io);pair(IO,IS,30.8,11.52)
    return q
def recfun(x,b,a,t):return b+a*(1-np.exp(-x/t))
def fall(x,a,b,c,t1,t2,t3,d):return a*np.exp(-x/t1)+b*np.exp(-x/t2)+c*np.exp(-x/t3)+d
def tailfun(x,a,b,t1,t2):return a*np.exp(-x/t1)+b*np.exp(-x/t2)
def run(name,temp):
    p=P[name]
    q=generator(40,temp,p);rest=base.equilibrium(generator(-100,temp,p));r=generator(-80,temp,p)
    ts=np.linspace(0,2.5,25001); trace=base.trajectory(q,rest,ts); i=int(trace[:,O].argmax())
    z=trace[i:,O]/trace[i,O]; t=ts[i:]-ts[i]
    coeff,_=curve_fit(fall,t,z,p0=[.6,.3,.1,.012,.055,.6,.001],bounds=([0,0,0,.001,.012,.1,0],[2,2,2,.1,.3,5,.1]),maxfev=10000)
    recovery=[]
    for duration in [1.,2.5,5.]:
        initial=expm(q*duration)@rest
        times=np.r_[0,np.geomspace(.0005,4,80)]
        states=base.trajectory(r,initial,times)
        ratio=np.array([base.peak(q,s)/base.peak(q,rest) for s in states])
        fit,_=curve_fit(recfun,times,ratio,p0=[0,1,.1],bounds=([-1,0,.0001],[1,2,10]))
        recovery.append({"conditioning_s":duration,"tau_ms":float(fit[2]*1000),"samples":[[float(x*1000),float(y)] for x,y in zip(times,ratio)]})
    # Tail current in symmetric Rb: short pulse durations explored, not
    # assumed to be the exact published prepulse.
    rbq=generator(40,temp,p,True); rbr=generator(-80,temp,p,True); rbrest=base.equilibrium(generator(-100,temp,p,True))
    tail=[]
    times=np.linspace(0,.1,5001)
    for dur in [.002,.005,.01]:
        start=expm(rbq*dur)@rbrest
        vals=base.trajectory(rbr,start,times)[:,O]/start[O]
        fit,_=curve_fit(tailfun,times,vals,p0=[.9,.1,.003,.025],bounds=([0,0,.00005,.003],[2,2,.02,.5]),maxfev=10000)
        tail.append({"pulse_ms":dur*1000,"tau_ms":(fit[2:]*1000).tolist(),"fraction_fast":float(fit[0]/sum(fit[:2]))})
    checks=[]
    availability={}
    for v in [-100,-80,-70,-60,-56.82,-39.61,40]:
        g=generator(v,temp,p); eq=base.equilibrium(g)
        test=base.trajectory(g,rest,np.array([.001,.01,.1,1.]))
        ref=np.array([expm(g*t)@rest for t in [.001,.01,.1,1.]])
        off=g.copy();np.fill_diagonal(off,0)
        checks.append({"v":v,"mass":float(abs(g.sum(0)).max()),"min_offdiag":float(off.min()),"max_propagator_diff":float(abs(test-ref).max()),"min_prob":float(test.min())})
        availability[str(v)]=float(base.peak(q,eq)/base.peak(q,rest))
    return {"variant":name,"temp_c":temp,"observed_tau_ms":OBS[name],"decay_tau_ms":(coeff[3:6]*1000).tolist(),"decay_fit_rmse":float(np.sqrt(np.mean((fall(t,*coeff)-z)**2))),"decay_fraction":(coeff[:3]/sum(coeff[:3])).tolist(),"recovery":recovery,"tail":tail,"equilibrium_test_peak_fraction":availability,"checks":checks}
if __name__=="__main__":
    results=[run(name,temp) for name in P for temp in (20,21,22)]
    Path(__file__).with_suffix(".json").write_text(json.dumps({"source":"https://doi.org/10.1529/biophysj.107.111344","status":"provisional protocol; no rate optimization","parameters":P,"results":results},indent=2)+"\n",encoding="utf8")
    for r in results:
        if r["temp_c"]==21:print(r["variant"],"observed",r["observed_tau_ms"],"decay",r["decay_tau_ms"],"rec",[(x['conditioning_s'],round(x['tau_ms'],2)) for x in r["recovery"]],"tail",r["tail"],"avail",r["equilibrium_test_peak_fraction"])
    print("max error",max(c["max_propagator_diff"] for r in results for c in r["checks"]))