"""Unfitted classical-HH steady-state reference characterization."""
import argparse
import json
from pathlib import Path
from .neuron import hh_rates

def steady(v):
    return tuple(a/(a+b) for a,b in hh_rates(v))

def half_point(fn, lo=-150., hi=100.):
    left=fn(lo)-.5
    right=fn(hi)-.5
    if left*right>=0:
        raise ValueError("Half-point not bracketed")
    for _ in range(100):
        mid=(lo+hi)/2
        if (fn(mid)-.5)*left>0:
            lo=mid
        else:
            hi=mid
    return (lo+hi)/2

def report(ref):
    s=ref["kinetics_unfiltered"]
    defs=[
        ("Na_activation",lambda v:steady(v)[0]**3,"Na","Vhalf_act"),
        ("Na_inactivation",lambda v:steady(v)[1],"Na","Vhalf_inact"),
        ("K_activation",lambda v:steady(v)[2]**4,"K","Vhalf_act"),
        ("K_inactivation",None,"K","Vhalf_inact"),
    ]
    rows=[]
    for name,fn,ion,metric in defs:
        stats=s[ion]["H"][metric]
        value=half_point(fn) if fn else None
        rows.append(dict(endpoint=name,model_mv=value,human_mv=stats["mean"],
                         human_n=stats["n"],human_sd_mv=stats["sd"],
                         difference_mv=value-stats["mean"] if value is not None else None))
    return dict(scope="descriptive only, mismatched protocols/temperature, no fit",
                source=ref["source"],rows=rows)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("reference",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    ref=json.loads(args.reference.read_text(encoding="utf8"))
    args.output.write_text(json.dumps(report(ref),indent=2,allow_nan=False)+"\n",encoding="utf8")

if __name__=="__main__":
    main()
