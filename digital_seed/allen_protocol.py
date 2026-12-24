"""Protocol-only Allen DANDI pilot audit; no calibration or holdout scores."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

PILOT_SHA = "1dbb96d916233e9971910ac60f378b6d4cfb8fc902820acecba50d4a490b46a8"

def physical(data, unit, factor):
    if data.attrs.get("unit") != unit:
        raise ValueError("Unexpected physical unit")
    conversion = float(data.attrs["conversion"])
    offset = float(data.attrs.get("offset", 0))
    if not np.isfinite(conversion) or conversion <= 0 or not np.isfinite(offset):
        raise ValueError("Invalid scale")
    result = (np.asarray(data[:], dtype=float)*conversion + offset)*factor
    if not np.all(np.isfinite(result)):
        raise ValueError("Nonfinite samples")
    return result

def segments(current, rate, tolerance=.01):
    current = np.asarray(current, dtype=float)
    if current.ndim != 1 or len(current)==0 or not np.all(np.isfinite(current)):
        raise ValueError("Expected finite 1-D current samples")
    if not np.isfinite(rate) or rate <= 0 or tolerance <= 0:
        raise ValueError("Invalid segmentation settings")
    edges = np.r_[0, np.flatnonzero(np.abs(np.diff(current)) > tolerance)+1, len(current)]
    result=[]
    for l,r in zip(edges[:-1],edges[1:]):
        amp=float(np.median(current[l:r]))
        if np.max(np.abs(current[l:r]-amp)) > tolerance:
            raise ValueError("Nonconstant segment")
        result.append(dict(start_ms=1000*int(l)/rate,duration_ms=1000*int(r-l)/rate,
                           current_pA=amp,start_index=int(l),end_index=int(r)))
    return result

def identify(parts, protocol, tolerance_ms=.1):
    """Strict supported Allen pilot sequence; other protocols remain unclassified."""
    long = protocol.startswith(("subthreshold_", "C1LSFINEST"))
    short = protocol.startswith("C1SSFINEST")
    if not (long or short):
        return None
    expected = 1000 if long else 3
    if len(parts)!=5:
        return None
    a,probe,b,main,recovery=parts
    near=lambda x,y: abs(x-y)<=tolerance_ms
    if not (near(probe["start_ms"],5) and near(probe["duration_ms"],10)
            and abs(probe["current_pA"]-50)<.01 and near(main["start_ms"],1020)
            and near(main["duration_ms"],expected)
            and all(abs(x["current_pA"])<.01 for x in (a,b,recovery))
            and abs(main["current_pA"])>.01):
        return None
    return dict(prepulse=probe,main=main,recovery=recovery)

def audit(path):
    import h5py
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != PILOT_SHA:
        raise ValueError("Only the frozen ingestion pilot is authorized for this audit")
    rows=[]
    with h5py.File(path) as f:
        stim={int(g.attrs["sweep_number"]):g for g in f["stimulus/presentation"].values()}
        for g in f["acquisition"].values():
            if g.attrs.get("neurodata_type")!="CurrentClampSeries":
                continue
            i=int(g.attrs["sweep_number"])
            q=stim[i]
            rate=float(g["starting_time"].attrs["rate"])
            if rate!=float(q["starting_time"].attrs["rate"]) or g["data"].shape!=q["data"].shape:
                raise ValueError("Unaligned stimulus")
            if not np.isclose(np.asarray(g["starting_time"][()]).item(),np.asarray(q["starting_time"][()]).item(),atol=1e-9,rtol=0):
                raise ValueError("Unaligned start time")
            protocol=str(q.attrs.get("stimulus_description",""))
            current=physical(q["data"],"amperes",1e12)
            parts=segments(current,rate)
            found=identify(parts,protocol)
            rows.append(dict(sweep=i,protocol=protocol,rate_hz=rate,segment_count=len(parts),
                             classification="recognized" if found else "unsupported",
                             phases=found))
    return dict(source="DANDI 000023 v0.210914.1900",sha256=digest,scope="protocol-only pilot; no response scoring",
                sweeps=sorted(rows,key=lambda r:r["sweep"]))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("file",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    args.output.write_text(json.dumps(audit(args.file),indent=2,allow_nan=False)+"\n",encoding="utf8")

if __name__=="__main__":
    main()
