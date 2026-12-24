"""Compare Na recovery time constants against verified processed human data.

The published human curve is a same-data fitted reference, not held-out validation.
The classical Digital Seed HH baseline has no explicit temperature correction.
"""
import argparse
import json
from collections import defaultdict
from math import exp, expm1
from pathlib import Path
from .ion_reference import verified_rows, number, summary
from .neuron import hh_rates


def stable_rate(v, center, a, q):
    x=v-center
    return a*q if x==0 else a*x/-expm1(-x/q)


def human_reference(v, temperature=25.):
    # Wilbers et al. v3 archive, 318629-na_human.mod.
    # Continuous intended rate equation, with analytic removable limit;
    # neither NMODL TABLE interpolation nor the published trap0 guard is executed.
    alpha=stable_rate(v,-39.298676911255,.0476391878313753,7.21636386592805)
    beta=stable_rate(-v,77.16674532461128,.011951655023359499,4.749450048393884)
    return dict(tau_ms=1/(2.3**((temperature-25)/10)*(alpha+beta)),
                available_inf=1/(1+exp((v+64.48)/11.02)))


def hh_reference(v):
    alpha,beta=hh_rates(v)[1]
    return dict(tau_ms=1/(alpha+beta),available_inf=alpha/(alpha+beta))


def recovery_fraction(delay_ms,tau_ms):
    if delay_ms<0 or tau_ms<=0:
        raise ValueError("Invalid time or time constant")
    return -expm1(-delay_ms/tau_ms)


def analyze(rows):
    groups=defaultdict(list)
    seen=set()
    for row in rows:
        name=row.get("Filename","")
        if not name: continue
        if name[0] not in "HM" or name in seen:
            raise ValueError("Unexpected or duplicate recording")
        seen.add(name)
        for i in range(1,8):
            v=number(row.get(f"ia_volt_{i}"))
            tau=number(row.get(f"ia_tau_h_rec_{i}"))
            if v is None or tau is None or tau<=0: continue
            quality=(number(row.get("RsComp")) or 0)>50 and (number(row.get(f"ia_gof_h_rec_{i}")) or 0)>.9
            groups[(v,name[0])].append((tau,quality))
    result=[]
    for v in sorted({k[0] for k in groups}):
        measurements={s:dict(all=summary(x for x,_ in groups[(v,s)]),
                             numeric_qc=summary(x for x,ok in groups[(v,s)] if ok)) for s in "HM"}
        hh=hh_reference(v); reference=human_reference(v)
        result.append(dict(voltage_mv=v,within_original_plot_voltage_range=v<=-75,
                           measured=measurements,hh_default=hh,published_human_25c=reference,
                           normalized_recovered_fraction_10ms={k:recovery_fraction(10,t)
                             for k,t in [("human_mean_tau",measurements["H"]["numeric_qc"]["mean"]),
                                         ("hh",hh["tau_ms"]),("published_human",reference["tau_ms"])] if t is not None}))
    return result


def execute(directory):
    rows=analyze(verified_rows(directory/"data_fig3.xlsx"))
    core=[r for r in rows if r["within_original_plot_voltage_range"]]
    mae={k:sum(abs(r[k]["tau_ms"]-r["measured"]["H"]["numeric_qc"]["mean"]) for r in core)/len(core)
         for k in ("hh_default","published_human_25c")}
    return dict(source="10.34894/L5J0SD v3.0; Wilbers et al. 2023 Fig. 3 recovery; measured at 25 C",
                scope="descriptive processed reference; missing author exclude field; same-data human fit, not independent validation",
                numeric_qc="RsComp > 50 and fit goodness > 0.90; unknown author exclusions not applied",
                mean_absolute_tau_error_ms=mae,rows=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(execute(a.directory),indent=2,allow_nan=False)+"\n",encoding="utf8")
