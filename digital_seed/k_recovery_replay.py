"""Independent ideal-voltage replay of archived K_recovery_ss.
The original simulation uses a single long conditioning pulse, not the recorded train.
"""
import argparse
import json
from math import exp
from pathlib import Path
from .k_recovery_reference import human_rates
from .neuron import hh_rates

def gates(v):
    r=human_rates(v)
    return (1/(1+exp((-18.406163539758502-v)/19.199550273441083)),r["availability_inf"],r["availability_inf"])

def advance(state,v,ms,model):
    if model=="HH":
        a,b=hh_rates(v)[2]
        inf=a/(a+b)
        return (inf+(state[0]-inf)*exp(-ms*(a+b)),)
    inf=gates(v)
    r=human_rates(v)
    recovery=inf[2]>state[2]
    taus=(r["activation_tau_ms"],r["fast_inactivation_or_recovery_tau_ms"],
          r["slow_recovery_tau_ms"] if recovery else r["slow_inactivation_tau_ms"])
    return tuple(i+(x-i)*exp(-ms/t) for x,i,t in zip(state,inf,taus))

def current(state,v,model):
    if model=="HH":return state[0]**4*(v+101)
    m,h1,h2=state
    return m*m*(.51*h1+.34*h2+.15)*(v+101)

def peak(state,v,duration,step,model):
    count=round(duration/step)
    if count<2:raise ValueError("too few samples")
    return max(current(advance(state,v,i*step,model),v,model) for i in range(1,count))

def replay(delays,step,model):
    if model=="HH":
        a,b=hh_rates(-120)[2]
        initial=(a/(a+b),)
    else:initial=gates(-120)
    start=advance(initial,-120,2,model)
    conditioned=advance(start,40,5000,model)
    return [peak(advance(conditioned,-80,d,model),40,5,step,model) for d in delays]

def execute(source):
    # Match the measured timings but not the experimental conditioning train.
    measured=next(r["observed_recovery"] for r in source["recovery"] if r["species"]=="Human")
    delays=[r["delay_ms"] for r in measured]
    original=[(2+10*i)**2 for i in range(10)]
    def block(ds):
        result={}
        for model in ("HH","human"):
            runs={str(dt):replay(ds,dt,model) for dt in (.5,.25,.125)}
            normalized={k:[x/v[-1] for x in v] for k,v in runs.items()}
            result[model]={"current_proxy":runs,"normalized_to_last_delay":normalized,
                "max_refinement_error_pp":100*max(abs(a-b) for a,b in zip(normalized["0.25"],normalized["0.125"]))}
        return {"delay_ms":ds,"model":result}
    aligned=block(delays)
    observed=[r["mean"]/measured[-1]["mean"] for r in measured]
    for m in aligned["model"].values():
        m["descriptive_shape_mae_pp"]=100*sum(abs(a-b) for a,b in zip(observed,m["normalized_to_last_delay"]["0.125"]))/len(observed)
    return {"scope":"ideal voltage reproduction of archive model protocol only; not native NEURON or exact biological protocol; normalized shapes exploratory",
            "source":"Dataverse 326242 channel_tools.py K_recovery_ss, SHA1 615595a270c6170987757cd35743f5d5b2af0e; 318647-k_human.mod",
            "protocol":{"initial_mv":-120,"initial_ms":2,"conditioning_mv":40,"conditioning_ms":5000,"recovery_mv":-80,"test_mv":40,"test_ms":5,"ek_mv":-101,"temperature_c":34},
            "original_simulation_delays":block(original),"measurement_delay_sensitivity":aligned,
            "measured_shape_normalized_to_last_delay":observed}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("source",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    a.output.write_text(json.dumps(execute(json.loads(a.source.read_text())),indent=2,allow_nan=False)+"\n",encoding="utf8")