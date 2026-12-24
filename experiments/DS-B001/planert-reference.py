"""Summarize public processed Planert et al. cell features, no individual records exported."""
import csv, hashlib, io, json, math, sys, zipfile, statistics
from collections import Counter
from pathlib import Path
src=Path(sys.argv[1]); raw=src.read_bytes()
assert hashlib.md5(raw).hexdigest()=="845ef00b5eb3aa15b2d74a619b7e334e"
with zipfile.ZipFile(io.BytesIO(raw)) as z:
    rows=list(csv.DictReader(io.TextIOWrapper(z.open("humandata/data_tables/tcell_all_psdn.csv"),encoding="utf-8-sig")))
core=[r for r in rows if r["saved"]=="0" and r["etype"]!="IntN" and r["etype"] not in ("NA","")]
assert len(core)==901, (len(core),Counter(r["etype"] for r in core))
cols=("V_m","R_in","tau","AP_tamp","AP_amp","AP_hw","AP_up","AP_down","AP_ahp","AP_adp","isi_adapt","freq_700","sag","rheo","f_i_slope")
def quantile(a,q):
    x=(len(a)-1)*q;i=int(x);return a[i]+(a[min(i+1,len(a)-1)]-a[i])*(x-i)
def summary(rs):
    out={}
    for col in cols:
        vals=[]
        for r in rs:
            try: val=float(r[col])
            except ValueError: continue
            if math.isfinite(val):vals.append(val)
        vals.sort()
        if vals:out[col]={"n":len(vals),"median":statistics.median(vals),"q05":quantile(vals,.05),"q25":quantile(vals,.25),"q75":quantile(vals,.75),"q95":quantile(vals,.95)}
    return out
groups={k:[r for r in core if r["etype"]==k] for k in sorted({r["etype"] for r in core})}
out={"source":"Planert et al., doi:10.1038/s41593-025-02134-7; figshare:28184126 file 58515709","archive_sha256":hashlib.sha256(raw).hexdigest(),"source_rows":len(rows),"core_filter":"saved==0 and etype!=IntN, nonmissing etype; reproduces histogram script population","core_cells":len(core),"donors":len({r["patientid"] for r in core}),"feature_names_as_archived":True,"summary":summary(core),"subtypes":{k:{"n":len(rs),"summary":summary(rs)} for k,rs in groups.items()},"limitations":"Processed features, not raw whole-cell recordings or paired refractory assay. Cell-level descriptive quantiles, not independent donor-level uncertainty. No individual records exported or model fitted."}
print(json.dumps(out,indent=2,allow_nan=False))