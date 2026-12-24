"""Protocol/units audit for seven DANDI 000293 example records.
Reject metadata-inconsistent records; never export donor IDs or raw personal data."""
import json,hashlib,sys,re
from pathlib import Path
import h5py,numpy as np
root=Path(sys.argv[1]);catalog=json.loads((root/"catalog.json").read_text(encoding="utf-8-sig"))["results"]
out=[]
for j in range(7):
    file=root/("pilot.nwb" if j==0 else f"sample-{j}.nwb")
    assert file.stat().st_size==catalog[j]["size"]
    with h5py.File(file) as f:
        a={int(x.attrs["sweep_number"]):x for x in f["acquisition"].values()}
        b={int(x.attrs["sweep_number"]):x for x in f["stimulus/presentation"].values()}
        assert set(a)==set(b)
        desc=str(next(iter(a.values())).attrs.get("description",""))
        layer="L2/3" if re.search(r"L2/3|L2[., ]",desc) else "L5" if "L5" in desc else "unknown"
        species=f["general/subject/species"][()].decode()
        rec=dict(sample=j,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),size=file.stat().st_size,species=species,layer=layer,sweeps=len(a),accepted=0,excluded=0,rows=[])
        for k,x in sorted(a.items()):
            z=b[k]; v=x["data"];i=z["data"]
            valid=(x.attrs["neurodata_type"]=="CurrentClampSeries" and z.attrs["neurodata_type"]=="CurrentClampStimulusSeries" and v.attrs["unit"]=="volts" and i.attrs["unit"]=="amperes")
            if not valid:rec["excluded"]+=1;continue
            rate=float(x["starting_time"].attrs["rate"]);assert rate==z["starting_time"].attrs["rate"] and v.shape==i.shape
            vv=(np.asarray(v)*float(v.attrs["conversion"])+float(v.attrs.get("offset",0)))*1000
            ii=(np.asarray(i)*float(i.attrs["conversion"])+float(i.attrs.get("offset",0)))*1e12
            base=float(np.median(vv[:round(.03*rate)])); bias=float(np.median(ii[:round(.03*rate)]))
            if not -110<base<-30:rec["excluded"]+=1;continue
            ix=np.flatnonzero(abs(ii-bias)>10)
            if not len(ix):rec["excluded"]+=1;continue
            lo,hi=ix[0],ix[-1]+1
            amp=float(np.median(ii[lo:hi])-bias)
            if lo<.03*rate or hi>=len(ii) or amp<40 or (hi-lo)/rate<.4 or np.median(abs(ii[lo:hi]-bias-amp))>5:
                rec["excluded"]+=1;continue
            if np.mean(abs(ii[hi:]-bias)>10)>.01:rec["excluded"]+=1;continue
            rec["accepted"]+=1
            vps=vv[lo:hi];peaks=[]
            for t in np.flatnonzero((vps[1:-1]>0)&(vps[1:-1]>=vps[:-2])&(vps[1:-1]>vps[2:]))+1:
                if not peaks or np.min(vps[peaks[-1]:t])<-20:peaks.append(t)
            w=max(1,round(.1*rate))
            post=vv[hi:]; good=abs(post-base)<2
            cs=np.r_[0,np.cumsum(good,dtype=np.int64)]
            t=np.flatnonzero(cs[w:]-cs[:-w]==w) if len(post)>=w else []
            sustained=float(t[0]/rate*1000) if len(t) else None
            rec["rows"].append(dict(amp_pA=amp,duration_ms=(hi-lo)/rate*1000,post_ms=(len(vv)-hi)/rate*1000,rest_mv=base,peaks=len(peaks),last_100ms=int(sum(t>=len(vps)-w for t in peaks)),late_mv=float(np.mean(vps[-w:])),first_100ms_within_2mv_after_ms=sustained,post_mean_100ms_mv=float(np.mean(post[:w]))))
        out.append(rec)
print(json.dumps(dict(source="DANDI 000293/0.220708.1652, DOI10.1093/gigascience/giac108; first seven catalog files in retrieved order. No population claim. SI conversion applied exactly; exclude mismatched neurodata types, implausible resting baseline, no qualifying square positive pulse. Layer from acquisition description, not verified morphological type. No paired pulse test.",records=out),indent=2,allow_nan=False))
