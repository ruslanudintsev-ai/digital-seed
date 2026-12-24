"""Sensitivity of K recovery to the unknown conditioning pulse timing.

Fig. 4F shows 200 square pulses +40/-80 mV, not AP waveforms.
Widths/frequency not given in accessible figure. No selected best fit.
"""
import argparse,json
from pathlib import Path
from digital_seed.k_recovery_replay import advance,gates,peak

def simulate(delays,width,period,dt=.125):
    state=gates(-80)
    initial=peak(state,40,width,dt,"human")
    for i in range(200):
        state=advance(state,40,width,"human")
        if i<199:
            state=advance(state,-80,period-width,"human")
    return [peak(advance(state,-80,d,"human"),40,width,dt,"human")/initial for d in delays]

def run(source):
    measured=source["recovery"][0]["observed_recovery"]
    ds=[r["delay_ms"] for r in measured]
    rows=[]
    for period in (20,25,50):
        for width in (2,5,10):
            a=simulate(ds,width,period)
            b=simulate(ds,width,period,.0625)
            rows.append(dict(period_ms=period,width_ms=width,
                peak_ratios=a,refined_ratios=b,
                max_refinement_pp=100*max(abs(x-y) for x,y in zip(a,b)),
                descriptive_mae_pp=100*sum(abs(x-r["mean"]) for x,r in zip(b,measured))/len(ds)))
    return dict(scope="Declared sensitivity, no parameter fit; Fig4F square-pulse conditioning, exact duration/frequency unknown; comparison is not exact protocol reproduction",delays_ms=ds,observed=[r["mean"] for r in measured],runs=rows)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("source",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    a.out.write_text(json.dumps(run(json.loads(a.source.read_text())),indent=2,allow_nan=False)+"\n")