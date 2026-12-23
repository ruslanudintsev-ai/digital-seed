"""Aggregate AHP targets for sustained superficial human current-clamp sweeps.
Data only; no mechanism attribution. One strongest sustained square per record.
"""
import json,re,sys
from pathlib import Path
import h5py,numpy as np
root=Path(sys.argv[1]);catalog=json.loads((root/'catalog.json').read_text(encoding='utf-8-sig'))['results']
def peaks(v):
    p=[]
    for k in np.flatnonzero((v[1:-1]>0)&(v[1:-1]>=v[:-2])&(v[1:-1]>v[2:]))+1:
        if not p or np.min(v[p[-1]:k])<-20:p.append(k)
    return p
def metrics(v,rate,lo,hi,base,p):
    post=v[hi:];out={}
    for a,b in [(5,20),(20,50),(50,100),(100,200),(200,500),(500,1000)]:
        l,r=round(a*rate/1000),round(b*rate/1000)
        out[f'post_{a}_{b}_mv']=float(np.mean(post[l:r])-base) if len(post)>=r else None
    t=np.array(p)/rate
    out['early_hz']=float(sum(t<.1)*10)
    out['late_hz']=float(sum(t>=(hi-lo)/rate-.1)*10)
    out['spikes']=len(p)
    out['duration_ms']=(hi-lo)*1000/rate
    out['sample_rate_hz']=rate
    return out
def summary(a):
    a=[x for x in a if x is not None]
    return {'n':len(a),'median':float(np.median(a)), 'q05':float(np.quantile(a,.05)), 'q95':float(np.quantile(a,.95)), 'fraction_below_zero':float(np.mean(np.asarray(a)<0))} if a else {'n':0}
records=[];coverage=0
for j,item in enumerate(catalog):
    path=root/('pilot.nwb' if j==0 else f'sample-{j}.nwb')
    if not path.exists() or path.stat().st_size!=item['size']:continue
    with h5py.File(path) as f:
        if f['general/subject/species'][()].decode()!='Homo sapiens':continue
        a={int(x.attrs['sweep_number']):x for x in f['acquisition'].values()};b={int(x.attrs['sweep_number']):x for x in f['stimulus/presentation'].values()}
        desc=str(next(iter(a.values())).attrs.get('description',''))
        if re.search(r'L3c|layer 3c',desc,re.I) or not re.search(r'L2/3|L2[., /;]|layer [23]',desc,re.I):continue
        coverage+=1
        rows=[]
        for k,x in sorted(a.items()):
            if k not in b:continue
            z=b[k];v=x['data'];i=z['data']
            if not (x.attrs['neurodata_type']=='CurrentClampSeries' and z.attrs['neurodata_type']=='CurrentClampStimulusSeries' and v.attrs['unit']=='volts' and i.attrs['unit']=='amperes'):continue
            rate=float(x['starting_time'].attrs['rate'])
            if rate!=float(z['starting_time'].attrs['rate']) or v.shape!=i.shape or float(x['starting_time'][()])!=float(z['starting_time'][()]):continue
            vv=(np.asarray(v,dtype=float)*float(v.attrs['conversion'])+float(v.attrs.get('offset',0)))*1000
            ii=(np.asarray(i,dtype=float)*float(i.attrs['conversion'])+float(i.attrs.get('offset',0)))*1e12
            if not(np.isfinite(vv).all() and np.isfinite(ii).all()):continue
            w=round(.03*rate);base=float(np.median(vv[:w]));bias=float(np.median(ii[:w]))
            if not -110<base<-30:continue
            ix=np.flatnonzero(abs(ii-bias)>10)
            if not len(ix):continue
            lo,hi=int(ix[0]),int(ix[-1])+1
            amp=float(np.median(ii[lo:hi])-bias);dur=(hi-lo)/rate
            if lo<w or hi>=len(ii) or amp<40 or dur<.4 or np.median(abs(ii[lo:hi]-bias-amp))>5:continue
            if np.mean(abs(ii[hi:]-bias)>10)>.01:continue
            p=peaks(vv[lo:hi])
            if not any(q>=hi-lo-round(.1*rate) for q in p):continue
            m=metrics(vv,rate,lo,hi,base,p);m['amp']=amp;rows.append(m)
        if rows:records.append(max(rows,key=lambda x:x['amp']))
assert len(records)==30,len(records)
cols=[k for k in records[0] if k!='amp']
out={'source':'DANDI 000293/0.220708.1652, 121 size-complete local assets; same phase/sweep criteria as sustained matched study, superficial via layer text, strongest sustained positive square per record; no identifier or per-record rows exported.',
     'method':'Mean voltage relative to pre-step 30ms median in fixed windows after stimulus offset. Negative = afterhyperpolarization relative to baseline; does not isolate channel or AHP mechanism. Reject nonquiet post-stimulus current. Incomplete post windows censored. Early/late rate simple count per 100ms, not instantaneous ISI.',
     'records':len(records),'superficial_records_seen':coverage,'summary':{k:summary([r[k] for r in records]) for k in cols}}
Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
print(json.dumps(out['summary'],indent=2))
