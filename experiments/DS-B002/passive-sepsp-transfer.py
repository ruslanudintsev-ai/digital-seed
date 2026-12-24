"""Passive sEPSP transfer on two human morphologies, compared with Gooch Fig 2."""
import sys,json,math,hashlib
from pathlib import Path
import numpy as np
from neuron import h
h.load_file('stdrun.hoc')
file=Path(sys.argv[1]);h.load_file(str(file))
s=h.soma;api=list(h.apical);dend=list(h.basal)+api
a=h.Section(name='ais_reference');a.L=39.5;a.diam=1.42;a.connect(s(.5))
secs=[s,a]+dend
for sec in secs:
    sec.Ra=200;sec.nseg=1 if sec in (s,a) else max(1,int(math.ceil(sec.L/20))//2*2+1)
    sec.insert('pas');sec.g_pas=.0001;sec.e_pas=-70
h.distance(0,.5,sec=s)
sites=[]
policy=sys.argv[3] if len(sys.argv)>3 else "closest"
assert policy in ("closest","thickest")
for dist in (80,120,160,192,250,350):
    candidates=[x for sec in api for x in sec]
    near=[x for x in candidates if abs(h.distance(x.x,sec=x.sec)-dist)<=10]
    seg=max(near,key=lambda x:x.diam) if policy=="thickest" and near else min(candidates,key=lambda x:(abs(h.distance(x.x,sec=x.sec)-dist),-x.diam))
    sites.append((seg.sec,float(seg.x),float(h.distance(seg.x,sec=seg.sec))))
assert len(set((sec.name(),x) for sec,x,d in sites))==len(sites)
# Peak normalized difference-of-exponentials; published time constants and peak current.
def pulse(inj,obs,dt):
    h.dt=dt; h.celsius=34
    times=np.arange(0,120+dt/2,dt);u=np.maximum(times-20,0)
    tp=.5*5/(5-.5)*math.log(5/.5)
    current=.2*(np.exp(-u/5)-np.exp(-u/.5))/(math.exp(-tp/5)-math.exp(-tp/.5))
    p=h.IClamp(inj);p.delay=0;p.dur=1e9
    tv=h.Vector(times);iv=h.Vector(current);iv.play(p._ref_amp,tv,1)
    recordings=[h.Vector().record(x._ref_v) for x in obs]
    t=h.Vector().record(h._ref_t)
    h.finitialize(-70);h.continuerun(120)
    iv.play_remove()
    t=np.asarray(t);res=[]
    for rec in recordings:
        v=np.asarray(rec)+70;i=int(np.argmax(v));pk=float(v[i])
        assert pk>0 and np.isfinite(v).all()
        t10=np.interp(.1*pk,v[:i+1],t[:i+1]);t90=np.interp(.9*pk,v[:i+1],t[:i+1])
        half1=np.interp(.5*pk,v[:i+1],t[:i+1]);half2=np.interp(.5*pk,v[i:][::-1],t[i:][::-1])
        res.append(dict(peak_mv=pk,rise_ms=float(t90-t10),width_ms=float(half2-half1)))
    return res
rows=[]
for factor in (1,3):
    if factor==3:
        for sec in dend:sec.nseg*=3
    for cm in (.5,1.):
        for sec in secs:sec.cm=cm
        for sec,x,d in sites:
            site=sec(x)
            soma,sd=pulse(s(.5),[s(.5),site],.025)
            ds,den=pulse(site,[s(.5),site],.025)
            rows.append(dict(factor=factor,cm=cm,distance_um=d,site_x=x,diameter_um=site.diam,soma=soma,at_dendrite_from_soma=sd,at_soma_from_dendrite=ds,dendrite=den,DS=ds['peak_mv']/den['peak_mv'],SD=sd['peak_mv']/soma['peak_mv'],impact=ds['peak_mv']/soma['peak_mv']))
out=Path(sys.argv[2]);out.write_text(json.dumps(dict(file=file.name,site_policy=policy,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),reference='Gooch et al 2022 doi:10.1016/j.celrep.2022.111500 Fig2. Human soma rise 3.47ms width21.82ms; 80-192um pooled human sample DS .56 SD .81 impact .80; combined species distance fit DS154 SD623 impact613 um. No fitting, 200pA peak difference of exponentials .5/5ms assumption, passive geometry, added AIS, Ra200 Rm10000.',rows=rows),indent=2,allow_nan=False))
