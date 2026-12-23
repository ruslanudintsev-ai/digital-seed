"""Conservative structural bounds for original K model at constant recovery voltage."""
import json
from math import exp
from pathlib import Path
from .k_recovery_replay import advance,gates,peak
from .k_recovery_reference import human_rates

def bounds(v, delay, width, dt=.0625):
    # Initial after conditioning has all gates in [0,1]. At fixed recovery v,
    # independent exponential trajectories preserve ordering; h2-dependent
    # rates are constant on each side of equilibrium (rate factor=1).
    worst=advance((0.,0.,0.),v,delay,"human")
    best=advance((1.,1.,1.),v,delay,"human")
    # Upper bound on any conditioning-reference test peak at identical voltage
    # from any physically allowed activation/availability state.
    upper=peak((1.,1.,1.),40,width,dt,"human")
    # Tighter comparison assumes activation has relaxed before initial test,
    # but allows full availability. Label separately.
    relaxed_upper=peak((gates(v)[0],1.,1.),40,width,dt,"human")
    return dict(voltage_mv=v,delay_ms=delay,test_width_ms=width,worst_state=worst,best_state=best,
                lower_ratio_any_initial=peak(worst,40,width,dt,"human")/upper,
                lower_ratio_relaxed_activation=peak(worst,40,width,dt,"human")/relaxed_upper,
                equilibrium_ratio_relaxed_activation=peak(gates(v),40,width,dt,"human")/relaxed_upper)

def execute():
    return dict(scope="Mathematical bound under original ideal-voltage equations only. All gates bounded [0,1], no changes to parameters. Relaxed activation assumption separately labelled; actual experiment pulse widths and initial state unspecified.",
                rows=[bounds(v,d,w) for v in (-90,-85,-80,-75,-70) for d in (50,150,300,1000,3000,7538.671875,15000,30000) for w in (2,5,10)])
if __name__=="__main__":
    import sys
    Path(sys.argv[1]).write_text(json.dumps(execute(),indent=2,allow_nan=False)+"\n")