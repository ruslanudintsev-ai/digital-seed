"""Paper-level axonal Kv1 reference, kept separate from soma.
No raw traces, no fitted parameters, no claim of validation.
"""
import argparse,json
from pathlib import Path
from math import exp

def execute():
    # Mittermaier et al Nature Communications 2024, Fig 2b,d.
    # Voltage values as reported, without correction for junction potential.
    voltages=(-75,-65,-55,-45,-35)
    rows=[{"voltage_mv":v,"availability":1/(1+exp((v+43)/13)),
           "activation":1/(1+exp((-7-v)/24))} for v in voltages]
    # Since component weights aren't reported in the text, report bounds for
    # individual components, not an invented mixed-channel recovery curve.
    recovery=[{"delay_ms":t,"fast_fraction":1-exp(-t/111),
               "slow_fraction":1-exp(-t/1000)} for t in (50,200,500,1000,3000)]
    return {"source":"https://doi.org/10.1038/s41467-024-53901-2, Fig 2",
            "scope":"axonal whole-bleb Kv1-enriched current; derived Boltzmann fractions, not raw data or somatic validation",
            "voltage_uncorrected":True,"dt_ms":None,"reported_DTX_I_peak_reduction_mean":.55,
            "reported_DTX_I_peak_reduction_sem":.06,"activation_vhalf_mv":-7,"activation_slope_mv":24,
            "inactivation_vhalf_mv":-43,"inactivation_slope_mv":13,
            "inactivation_tau_ms":[120,1300],"recovery_tau_ms":[111,1000],
            "availability_curve":rows,"recovery_component_fractions":recovery,
            "not_assumed":["relative weight of fast and slow components","absolute current","somatic kinetics","causal effect on Digital Seed memory"],
            "data_access":"public source tables referenced by DOI 10.6084/m9.figshare.24793218.v1; access failed, no raw traces publicly released"}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);a=p.parse_args()
    a.output.write_text(json.dumps(execute(),indent=2,allow_nan=False)+"\n",encoding="utf8")