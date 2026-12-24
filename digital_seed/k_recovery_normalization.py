"""Reference normalization sensitivity of K recovery, no parameter fitting."""
import json
from pathlib import Path
from .k_recovery_replay import advance,gates,peak

def run():
    out=[]
    for v_init in (-120,-100,-90,-80,-70):
        for v_rec in (-90,-80,-70):
            for width in (2,5,10):
                state=gates(v_init)
                denom=peak(state,40,width,.0625,"human")
                for i in range(200):
                    state=advance(state,40,width,"human")
                    if i<199: state=advance(state,v_rec,25-width,"human")
                r=[peak(advance(state,v_rec,d,"human"),40,width,.0625,"human")/denom for d in (50,150,7538.671875,30000)]
                out.append(dict(reference_holding_mv=v_init,recovery_mv=v_rec,width_ms=width,ratios=r))
    return {"scope":"Declared voltage sensitivity (25 ms period, 200 square pulses, same -80 mV nominal recovery protocol not confirmed); not fitting, not a proposed change in voltage convention","delays_ms":[50,150,7538.671875,30000],"rows":out}
if __name__=="__main__":
    import sys
    Path(sys.argv[1]).write_text(json.dumps(run(),indent=2,allow_nan=False)+"\n")