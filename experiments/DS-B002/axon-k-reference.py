"""Reproduce published processed figure-summary tables without personal metadata."""
import csv, json, sys, hashlib, statistics as st
from pathlib import Path
root=Path(sys.argv[1])
manifest=json.loads((root/"manifest.json").read_text(encoding="utf-8-sig"))
def load(name):
    f=next(f for f in manifest["files"] if f["name"]==name)
    b=(root/name).read_bytes()
    assert hashlib.md5(b).hexdigest()==f["computed_md5"]
    return list(csv.DictReader(b.decode().splitlines()))
def summarize(values):
    return dict(n=len(values),mean=st.mean(values),sem=st.stdev(values)/len(values)**.5 if len(values)>1 else 0)
def normalized(name,voltage,activation):
    rows=load(name)
    groups={}
    for r in rows:
        v=float(r[voltage]);g=float(r["current_amp"])/(v+105 if activation else 145)
        groups.setdefault(r["exp_id"],[]).append((v,g))
    by_v={}
    for exp in groups.values():
        m=max(g for _,g in exp)
        for v,g in exp:by_v.setdefault(v,[]).append(g/m)
    return {"recordings":len(groups),"curve":[dict(voltage_mv=v,**summarize(a)) for v,a in sorted(by_v.items())]}
rec=load("t_Kv_recovery_psd.csv")
recovery=[dict(delay_ms=t,**summarize([float(r["normalized_amp"]) for r in rec if float(r["time_point"])==t])) for t in sorted({float(r["time_point"]) for r in rec})]
toxin=load("t_Kv_toxin_psd.csv")
ap=load("t_axon_AP_psd.csv")
ap+= [r for r in load("t_axon_AP_hyperpol_diff_length_psd.csv") if r["half_duration_depol"]!="NA"]
ap=[r for r in ap if float(r["distance_soma_bleb"])>=50]
shape={}
for field in ("hd_ratio_depol_to_control","hd_ratio_200ms_to_control","overshoot_ratio_depol_to_control","overshoot_ratio_200ms_to_control"):
    shape[field]=summarize([float(r[field]) for r in ap if r[field]!="NA"])
print(json.dumps({"doi":manifest["doi"],"source_figure":"Mittermaier et al. 2024 Fig 1/2/4, processed values; uncorrected source voltage coordinates and published chord normalization. Distance >=50um filter per Methods; no donor metadata exported.","activation":normalized("t_Kv_activation_voltage_psd.csv","activation_pulse_amp",True),"inactivation":normalized("t_Kv_inactivation_voltage_psd.csv","inactivation_pulse_amp",False),"recovery":recovery,"toxin_block":summarize([float(r["toxin_block"]) for r in toxin]),"ap_shape":shape,"file_md5":{f["name"]:f["computed_md5"] for f in manifest["files"] if f["name"].startswith(("t_Kv_","t_axon_")) and f["size"]<1000000}},indent=2))