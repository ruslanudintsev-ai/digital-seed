"""Check source topology and sensitivity to decay fit window; no rate fitting."""
import importlib.util, json
from pathlib import Path
import numpy as np
from scipy.optimize import curve_fit
def load(file):
    spec=importlib.util.spec_from_file_location(file,Path(__file__).with_name(file+".py"))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
base=load("kv42-markov-replay")
aux=load("kv42-accessory-replay")
def decay(x,a,b,c,t1,t2,t3,d):return a*np.exp(-x/t1)+b*np.exp(-x/t2)+c*np.exp(-x/t3)+d
def recover(x,b,a,t):return b+a*(1-np.exp(-x/t))
def probe(name,gen,expected):
    p=base.equilibrium(gen(-100)); q=gen(40);t=np.linspace(0,2.5,25001)
    y=base.trajectory(q,p,t)[:,base.O];peak=int(y.argmax());y/=y[peak]
    windows=[]
    for skip in [0,1,2,5,10]:
        i=peak+int(skip*10); x=t[i:]-t[i];z=y[i:]
        coeff,_=curve_fit(decay,x,z,p0=[.6,.3,.1,.012,.055,.6,.001],bounds=([0,0,0,.001,.012,.1,0],[2,2,2,.1,.3,5,.1]),maxfev=10000)
        onset=coeff[:3]*np.exp(t[i]/coeff[3:6])
        windows.append({"skip_after_peak_ms":skip,"tau_ms":(coeff[3:6]*1000).tolist(),"onset_amplitude_fraction":(onset/sum(onset)).tolist(),"rmse":float(np.sqrt(np.mean((decay(x,*coeff)-z)**2)))})
    rows=[]
    for dur in [.5,1,1.5,2.5,5,10]:
        init=base.trajectory(q,p,np.array([dur]))[0]
        for v in [-60,-80,-120]:
            times=np.r_[0,np.geomspace(.0005,4,80)]
            vals=np.array([base.peak(q,s)/base.peak(q,p) for s in base.trajectory(gen(v),init,times)])
            a,_=curve_fit(recover,times,vals,p0=[0,1,.15],bounds=([-1,0,.001],[1,2,10]))
            rows.append({"conditioning_s":dur,"recovery_mv":v,"tau_ms":float(a[2]*1000)})
    return {"name":name,"peak_time_ms":float(t[peak]*1000),"reference_decay_tau_ms":expected,"windows":windows,"recovery":rows}
if __name__=="__main__":
    results=[probe("2001",lambda v:base.generator(v,21),[9,27,544])]
    for name in aux.P:
        results.append(probe(name,lambda v:aux.generator(v,21,aux.P[name]),aux.OBS[name][:3]))
    data={"source":"https://ediss.sub.uni-hamburg.de/bitstream/ediss/564/1/Dissertation.pdf","source_sha256":"D5E12758908C317950C849759E1F95F80863BBEBDAFA88B6093BACAAB6A86F92","schema_page":35,"confirmed_topology":True,"temperature_reference_c":[20,22],"results":results}
    Path(__file__).with_suffix(".json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    for r in results:
        print(r["name"],r["peak_time_ms"],[(w["skip_after_peak_ms"],[round(x,2) for x in w["tau_ms"]]) for w in r["windows"]])
        print("recovery",[(x["conditioning_s"],round(x["tau_ms"],2)) for x in r["recovery"] if x["recovery_mv"]==-120])