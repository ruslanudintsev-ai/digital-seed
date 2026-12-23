"""Time-resolved model-only diagnosis after potassium-inactivation ablation."""
import json,numpy as np
from pathlib import Path
path=Path(__file__).parent
exec(compile((path/"k-inactivation-ablation.py").read_text().split("\nrows=[trial",1)[0],"k-inactivation-ablation.py","exec"))
def inspect(mode,variant,dt,amp):
    h.celsius=34;h.dt=dt
    fna,fk=(.25,np.pi*39.50*1.42/AREA) if mode=="Na25" else (.5,.5)
    s,a,b=make(mode,fna,fk)
    for sec in (s,a):enable(sec,p,"joint")
    for name,sec in (("soma",s),("ais",a)):
        if variant in (name,"both"):sec(.5).k_human.prop_inact=0
    start=1000;stop=2000
    pulse=h.IClamp(s(.5));pulse.delay=start;pulse.dur=1000;pulse.amp=amp/1000
    vec={"t":h.Vector().record(h._ref_t)}
    for name,sec in (("soma",s),("ais",a)):
        z=sec(.5)
        for k in ("v","ina","ik"):
            vec[name+"_"+k]=h.Vector().record(getattr(z,"_ref_"+k))
        vec[name+"_h"]=h.Vector().record(z.na_human_slow2._ref_h)
    h.finitialize(-70);h.continuerun(stop+50)
    q={k:np.asarray(v) for k,v in vec.items()};t=q["t"];v=q["soma_v"];av=q["ais_v"];ha=q["ais_h"]
    assert all(np.isfinite(x).all() for x in q.values())
    ix=peak_indices(t,v,start,stop)
    aix=peak_indices(t,av,start,stop)
    candidates=np.flatnonzero((v[1:-1]>=v[:-2])&(v[1:-1]>v[2:])&(t[1:-1]>=start)&(t[1:-1]<stop))+1
    cand=[dict(t_ms=float(t[j]-start),voltage_mv=float(v[j])) for j in candidates if v[j]>-20]
    record=dict(mode=mode,variant=variant,dt_ms=dt,current_pA=amp,peaks=len(ix),late_peaks=int(sum(t[i]>=stop-100 for i in ix)),peak_times_ms=(t[ix]-start).tolist(),ais_peak_times_ms=(t[aix]-start).tolist(),all_local_maxima_above_minus20=cand)
    if not ix:return record
    j=ix[0];area=float(h.area(.5,sec=s))
    def snap(k):
        return dict(time_after_first_ms=float(t[k]-t[j]),soma_mv=float(v[k]),ais_mv=float(av[k]),ais_h=float(ha[k]),soma_k_pA=float(q["soma_ik"][k]*area*10),soma_na_pA=float(q["soma_ina"][k]*area*10))
    record["first_peak"]=snap(j)
    end=min(j+round(15/dt),len(t)-1,ix[1]-1 if len(ix)>1 else len(t)-1)
    k=j+int(np.argmin(v[j:end+1]));l=j+int(np.argmax(ha[j:end+1]))
    record["first_trough_15ms"]=snap(k);record["max_ais_h_before_second_or_15ms"]=snap(l)
    for w in (1,2,5,10,20,50,100):
        k=min(j+round(w/dt),len(t)-1);record[f"after_{w}ms"]=snap(k)
    # Integrate directly over first two ms following first peak; shared absolute window.
    end2=min(j+round(2/dt),len(t)-1)
    record["soma_k_charge_first_2ms_pC"]=float(np.trapz(q["soma_ik"][j:end2+1]*area*10,t[j:end2+1])/1000)
    record["soma_na_charge_first_2ms_pC"]=float(np.trapz(q["soma_ina"][j:end2+1]*area*10,t[j:end2+1])/1000)
    # Troughs and recovery for first five intervals between counted positive peaks.
    record["first_intervals"]=[]
    for i,jj in zip(ix[:5],ix[1:6]):
        jj0=i+int(np.argmin(v[i:jj+1]));kk=i+int(np.argmax(ha[i:jj+1]))
        record["first_intervals"].append(dict(isi_ms=float(t[jj]-t[i]),min_soma_mv=float(v[jj0]),max_ais_h=float(ha[kk]),time_to_min_soma_ms=float(t[jj0]-t[i]),time_to_max_h_ms=float(t[kk]-t[i])))
    return record
rows=[inspect("Na25",v,dt,i) for v in ("baseline","soma") for dt in (.0125,.00625) for i in (100,150,200,350,700)]
rows += [inspect("Na50K50","soma",dt,100) for dt in (.025,.0125,.00625,.003125,.0015625,.00078125,.000390625)]
print(json.dumps(dict(protocol="Same frozen candidate and limiting somatic K ablation as prior study. Time-resolved positive peaks, troughs, local sodium fast-gate availability, integrated outward K charge in first 2ms after first somatic peak. Na50K50 100pA timestep refinement including local maxima (to separate detector threshold crossing from dynamics). All are model-only; no fitted biological replacement.",rows=rows),indent=2,allow_nan=False))