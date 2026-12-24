"""DS-B002 pilot: compare same total area, capacitance and channel budgets.
No claim that redistributed densities constitute measured human AIS kinetics."""
import json,numpy as np
from neuron import h
h.load_file("stdrun.hoc");h.celsius=34
AREA=10000.; NA=114.47654963753565; K=29.045736151752504
def configure(s,na,k):
    s.Ra=200;s.cm=1;s.nseg=1
    s.insert("pas");s.insert("na_human");s.insert("k_human")
    s.g_pas=.0001;s.e_pas=-70;s.ena=68;s.ek=-86
    s.vshift_na_human=-10;s.vshift_k_human=-10
    s.gbar_na_human=na;s.gbar_k_human=k
def make(mode,fna,fk):
    soma=h.Section(name="soma")
    if mode=="lumped":
        soma.L=soma.diam=(AREA/np.pi)**.5
        configure(soma,NA,K)
        return soma,None,{"area_um2":AREA,"na_budget":NA*AREA,"k_budget":K*AREA}
    # Ostos et al. layer III means, cylinder approximation.
    ais=h.Section(name="ais");ais.L=39.50;ais.diam=1.42
    area_a=float(h.area(.5,sec=ais));area_s=AREA-area_a
    soma.L=soma.diam=(area_s/np.pi)**.5
    if mode=="uniform":fna=fk=area_a/AREA
    configure(soma,NA*AREA*(1-fna)/area_s,K*AREA*(1-fk)/area_s)
    configure(ais,NA*AREA*fna/area_a,K*AREA*fk/area_a)
    ais.connect(soma(1),0)
    actual_s=float(h.area(.5,sec=soma));actual_a=float(h.area(.5,sec=ais))
    budgets={"area_um2":actual_s+actual_a,"soma_area_um2":actual_s,"ais_area_um2":actual_a,"ais_length_um":float(ais.L),"ais_diameter_um":float(ais.diam),"na_budget":actual_s*soma.gbar_na_human+actual_a*ais.gbar_na_human,"k_budget":actual_s*soma.gbar_k_human+actual_a*ais.gbar_k_human,"soma_na":float(soma.gbar_na_human),"ais_na":float(ais.gbar_na_human),"soma_k":float(soma.gbar_k_human),"ais_k":float(ais.gbar_k_human)}
    assert abs(budgets["area_um2"]-AREA)<1e-6
    assert abs(budgets["na_budget"]-NA*AREA)<1e-5 and abs(budgets["k_budget"]-K*AREA)<1e-5
    return soma,ais,budgets
def peaks(x,t):
    cand=np.flatnonzero((x[1:-1]>0)&(x[1:-1]>=x[:-2])&(x[1:-1]>x[2:])&(t[1:-1]>=150)&(t[1:-1]<650))+1
    out=[]
    for i in cand:
        if not out or np.min(x[out[-1]:i])<-20:out.append(i)
    return out
def metrics(x,t,dt):
    ix=peaks(x,t);base=float(x[np.argmin(abs(t-149))]);res={"rest_mv":base,"peak_count":len(ix),"peak_times_ms":[float(t[i]-150) for i in ix],"final_mv":float(x[-1]),"late_stim_mv":float(np.mean(x[(t>=600)&(t<650)]))}
    if ix:
        i=ix[0];dv=np.diff(x)/dt;start=max(round(150/dt),i-round(20/dt));c=np.flatnonzero(dv[start:i]>20)
        if len(c):
            k=start+c[0]
            mid=(x[k]+x[i])/2
            l=np.flatnonzero(x[k:i+1]>=mid);r=np.flatnonzero(x[i:min(len(x),i+round(10/dt))]<=mid)
            res["first_AP"]={"threshold_mv":float(x[k]),"amplitude_mv":float(x[i]-x[k]),"halfwidth_ms":float((i+r[0]-k-l[0])*dt) if len(l) and len(r) else None,"up_mv_ms":float(np.max(dv[k:i])),"peak_mv":float(x[i])}
    return res
def trial(mode,fna,fk,dt,amp):
    soma,ais,budgets=make(mode,fna,fk);p=h.IClamp(soma(.5));p.delay=150;p.dur=500;p.amp=amp/1000
    t=h.Vector().record(h._ref_t);v=h.Vector().record(soma(.5)._ref_v)
    va=h.Vector().record(ais(.5)._ref_v) if ais else None
    h.dt=dt;h.finitialize(-70);h.continuerun(2650)
    x=np.array(v);ts=np.array(t);a=np.array(va) if ais else None
    assert np.isfinite(x).all() and (a is None or np.isfinite(a).all())
    res={"mode":mode,"dt_ms":dt,"current_pA":amp,"budget":budgets,"soma":metrics(x,ts,dt)}
    if a is not None:
        res["ais"]=metrics(a,ts,dt)
        if res["soma"]["peak_count"] and res["ais"]["peak_count"]:
            res["first_peak_soma_minus_ais_ms"]=res["soma"]["peak_times_ms"][0]-res["ais"]["peak_times_ms"][0]
        # Sample the internal axial current using NEURON segment axial resistance.
        ra=float(ais(.5).ri());res["ais_center_axial_resistance_Mohm"]=ra
        res["max_abs_center_voltage_diff_mv"]=float(np.max(abs(x-a)))
    return res
configs=[("lumped",0,0),("uniform",0,0),("Na25",.25,0.0),("Na50",.5,0.0),("Na75",.75,0.0),("Na50K50",.5,.5),("Na75K75",.75,.75)]
# For Na-only redistribution preserve uniform potassium (area fraction) rather than place all K on soma.
f_uniform=np.pi*39.50*1.42/AREA
rows=[]
for mode,n,k in configs:
    if mode in ("Na25","Na50","Na75"):k=f_uniform
    for dt in (.025,.0125):
        for amp in (100,350,700):
            rows.append(trial(mode,n,k,dt,amp))
print(json.dumps({"scope":"One cell, same total area/Cm/max Na and K coefficient budgets and kinetics. Layer III AIS cylinder from mean length and diameter; effective soma+dendrite load remains hypothetical. Na/K fractions are predeclared sensitivity, not biologically fitted; no new channels, no morphology reconstruction or network. Stimulus 500ms, 2s recovery; peak detection >0mV with repolarization below -20 between. Peak ordering is not onset ordering.","rows":rows},indent=2,allow_nan=False))