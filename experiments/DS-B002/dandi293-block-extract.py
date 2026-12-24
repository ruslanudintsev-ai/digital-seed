"""Independent dataset-wide protocol audit; aggregate only, no donor identifiers."""
import json,hashlib,sys,re,collections
from pathlib import Path
import h5py,numpy as np
root=Path(sys.argv[1]);catalog=json.loads((root/"catalog.json").read_text(encoding="utf-8-sig"))["results"]
counts=collections.Counter(); reasons=collections.Counter(); layers=collections.defaultdict(list); blocks=collections.defaultdict(list); coverage=collections.Counter()
def peak_indices(vps):
    peaks=[]
    for k in np.flatnonzero((vps[1:-1]>0)&(vps[1:-1]>=vps[:-2])&(vps[1:-1]>vps[2:]))+1:
        if not peaks or np.min(vps[peaks[-1]:k])<-20:peaks.append(k)
    return peaks
def summary(x):
    return dict(n=len(x),median=float(np.median(x)),q05=float(np.quantile(x,.05)),q95=float(np.quantile(x,.95))) if len(x) else dict(n=0)
for j,item in enumerate(catalog):
    file=root/("pilot.nwb" if j==0 else f"sample-{j}.nwb")
    if not file.exists() or file.stat().st_size!=item["size"]:
        counts["missing_or_partial"]+=1;continue
    counts["size_complete"]+=1
    try:
        with h5py.File(file) as f:
            species=f["general/subject/species"][()].decode()
            if species!="Homo sapiens":counts["nonhuman"]+=1;continue
            counts["human"]+=1
            a={int(x.attrs["sweep_number"]):x for x in f["acquisition"].values()};b={int(x.attrs["sweep_number"]):x for x in f["stimulus/presentation"].values()}
            desc=str(next(iter(a.values())).attrs.get("description",""))
            if re.search(r"L3c|layer 3c",desc,re.I):layer="L3c"
            elif re.search(r"L2/3|L2[., /;]|layer [23]",desc,re.I):layer="L2/3_or_L2"
            elif re.search(r"L5|layer 5",desc,re.I):layer="L5"
            else:layer="unknown"
            coverage[layer]+=1
            cell=[]
            for k,x in sorted(a.items()):
                reasons["sweeps_seen"]+=1
                if k not in b:reasons["unpaired"]+=1;continue
                z=b[k];v=x["data"];i=z["data"]
                if not (x.attrs["neurodata_type"]=="CurrentClampSeries" and z.attrs["neurodata_type"]=="CurrentClampStimulusSeries" and v.attrs["unit"]=="volts" and i.attrs["unit"]=="amperes"):
                    reasons["type_or_unit"]+=1;continue
                rate=float(x["starting_time"].attrs["rate"])
                if rate!=float(z["starting_time"].attrs["rate"]) or v.shape!=i.shape or float(x["starting_time"][()])!=float(z["starting_time"][()]):reasons["alignment"]+=1;continue
                vv=(np.asarray(v,dtype=float)*float(v.attrs["conversion"])+float(v.attrs.get("offset",0)))*1000
                ii=(np.asarray(i,dtype=float)*float(i.attrs["conversion"])+float(i.attrs.get("offset",0)))*1e12
                if not (np.isfinite(vv).all() and np.isfinite(ii).all()):reasons["nonfinite"]+=1;continue
                w0=round(.03*rate);base=float(np.median(vv[:w0]));bias=float(np.median(ii[:w0]))
                if not -110<base<-30:reasons["baseline_scale"]+=1;continue
                ix=np.flatnonzero(abs(ii-bias)>10)
                if not len(ix):reasons["no_step"]+=1;continue
                lo,hi=int(ix[0]),int(ix[-1])+1
                amp=float(np.median(ii[lo:hi])-bias);duration=(hi-lo)/rate
                if lo<w0 or hi>=len(ii) or amp<40 or duration<.4 or np.median(abs(ii[lo:hi]-bias-amp))>5:
                    reasons["not_positive_square"]+=1;continue
                if np.mean(abs(ii[hi:]-bias)>10)>.01:reasons["post_not_quiet"]+=1;continue
                vps=vv[lo:hi];peaks=peak_indices(vps);w=round(.1*rate);post=vv[hi:];good=abs(post-base)<2
                cs=np.r_[0,np.cumsum(good,dtype=np.int64)];hit=np.flatnonzero(cs[w:]-cs[:-w]==w) if len(post)>=w else []
                sustained=float(hit[0]/rate*1000) if len(hit) else None
                late=float(np.mean(vps[-w:]));late_range=float(np.ptp(vps[-w:]));late_n=int(sum(q>=len(vps)-w for q in peaks))
                # Operational flag: positive peak before last 100ms, no late peaks, sustained strongly depolarized and small range.
                # This is not a clinical identification of a physiological mechanism.
                flag=bool(peaks and late_n==0 and late>-25 and late_range<10)
                row=dict(amp=amp,duration=duration,post_ms=len(post)/rate*1000,peaks=len(peaks),late_mv=late,late_range=late_range,late_n=late_n,return_ms=sustained,flag=flag)
                cell.append(row);reasons["accepted"]+=1
            if cell:
                counts["human_with_accepted"]+=1
                layers[layer].append(cell)
                if any(r["flag"] for r in cell):blocks[layer].append(cell)
    except (OSError,KeyError,ValueError,IndexError,TypeError) as e:
        counts["parse_error"]+=1
out={}
protocols=[]
sustained_mode="--sustained" in sys.argv[2:]
for l,cells in layers.items():
    sw=[x for c in cells for x in c]; fl=[x for x in sw if x["flag"]]
    fcell=[min((x["return_ms"] for x in c if x["flag"] and x["return_ms"] is not None),default=None) for c in cells]
    strongest=[max(c,key=lambda x:x["amp"]) for c in cells]
    if l=="L2/3_or_L2":
        for j,c in enumerate(cells if sustained_mode else blocks[l]):
            selected=[max([r for r in c if r["late_n"]>0],key=lambda r:r["amp"],default=None)] if sustained_mode else [r for r in c if r["flag"]]
            for x in selected:
                if x is not None:protocols.append(dict(cell=j,**x))
    out[l]=dict(records=len(cells),sweeps=len(sw),block_like_records=len(blocks[l]),block_like_sweeps=len(fl),return_detected_sweeps=sum(x["return_ms"] is not None for x in fl),return_not_detected_sweeps=sum(x["return_ms"] is None for x in fl),blocked_return_ms=summary([x["return_ms"] for x in fl if x["return_ms"] is not None]),blocked_available_post_ms=summary([x["post_ms"] for x in fl]),cell_min_return_ms=summary([x for x in fcell if x is not None]),strongest_current_pA=summary([x["amp"] for x in strongest]),strongest_current_peaks=summary([x["peaks"] for x in strongest]),block_current_pA=summary([x["amp"] for x in fl]),block_duration_ms=summary([x["duration"]*1000 for x in fl]))
print(json.dumps(dict(source="DANDI 000293/0.220708.1652; all available size-complete assets, no raw or individually linked records exported. Same positive square and SI criteria as pilot. Block-like flag is operational: at least one positive peak, no peak in final 100ms, mean >-25mV and range <10mV. Return = first 100ms continuously within 2mV of pre-step median; no-return is right censored by trace length, not infinite. Layer from text, no morphology; unknown layer retained. All summaries are descriptive, sweeps not independent cells.",catalog_count=len(catalog),counts=dict(counts),reasons=dict(reasons),layer_coverage=dict(coverage),aggregate=out,protocol_selection="strongest_step_with_late_peaks_per_record" if sustained_mode else "all_block_like_sweeps",protocols=protocols),indent=2,allow_nan=False))