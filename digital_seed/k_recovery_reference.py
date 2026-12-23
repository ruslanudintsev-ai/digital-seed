"""Descriptive audit of K recovery against Wilbers Fig. 4 processed data.
No fitting, no holdout access, no exact pulse-train simulation.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from math import exp
from .ion_reference import verified_rows, number, summary
from .na_recovery_reference import stable_rate
from .neuron import hh_rates

def human_rates(v):
    return {
        "activation_tau_ms": 1/(stable_rate(v,-29.961798016904638,.018459250585411965,6.590405688881463)+stable_rate(-v,29.961798016904638,.018459250585411965,6.590405688881463)),
        "fast_inactivation_or_recovery_tau_ms": 1/(stable_rate(v,40.5659148938157,.0016901435659310753,26.773929244740913)+stable_rate(-v,75.93822659307075,.0004968791312639546,.40183382749400054)),
        "slow_inactivation_tau_ms":450.,
        "slow_recovery_tau_ms":2789.7929428108187,
        "availability_inf":1/(1+exp((v+52.61)/13.09))
    }

def analyze(rows):
    recovery=defaultdict(list)
    activation=defaultdict(list)
    for row in rows:
        species=row.get("Species")
        if species not in ("Human","Mouse"): continue
        if number(row.get("rec_tau1")) is not None:
            recovery[species].append(row)
        for i in range(1,13):
            v=number(row.get(f"volt_act_{i}"))
            tau=number(row.get(f"tau_act_{i}"))
            q=number(row.get(f"gof_act_{i}"))
            if v is not None and tau is not None and tau>0 and q is not None and q>.9:
                activation[v,species].append(tau)
    ds=[]
    for s,group in sorted(recovery.items()):
        delays=defaultdict(list)
        for row in group:
            for i in range(1,11):
                d=number(row.get(f"recdelay_{i}"))
                a=number(row.get(f"amp1torec_{i}"))
                if d is not None and a is not None: delays[d].append(a)
        ds.append({"species":s,"recordings":len(group),
                   "recovery_fits":{k:summary(number(r.get(k)) for r in group) for k in ("rec_tau1","rec_tau2","rec_ss","rec_fastfract")},
                   "observed_recovery":[{"delay_ms":d,**summary(x)} for d,x in sorted(delays.items())]})
    act=[]
    for v in sorted({v for v,s in activation}):
        a,b=hh_rates(v)[2]
        act.append({"voltage_mv":v,"human_measured_current_fit_tau_ms":summary(activation[v,"Human"]),
                    "mouse_measured_current_fit_tau_ms":summary(activation[v,"Mouse"]),
                    "human_model_gate_tau_ms":human_rates(v)["activation_tau_ms"],
                    "hh_default_gate_tau_ms":1/(a+b)})
    a,b=hh_rates(-80)[2]
    return {"source":"Wilbers et al. 2023 Fig 4, 10.34894/L5J0SD v3, verified data_fig4.xlsx",
            "scope":"descriptive processed measurements; no full stimulus reconstruction; no fitting",
            "temperature_c":34,"recovery_voltage_mv":-80,
            "recovery_selection":"finite rec_tau1; missing components retained as missing; no author exclusions inferred",
            "activation_selection":"positive finite tau with gof_act > .9; current fitted tau not equivalent to m gate tau",
            "recovery":ds,"activation":act,
            "human_published_gate_rates_minus80":human_rates(-80),
            "hh_default_minus80":{"activation_tau_ms":1/(a+b),"inactivation_recovery":"not represented"}}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(analyze(verified_rows(a.directory/"data_fig4.xlsx")),indent=2,allow_nan=False)+"\n",encoding="utf8")
if __name__=="__main__":main()