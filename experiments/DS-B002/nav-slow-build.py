"""Build an isolated sodium mechanism with a bounded slow availability state.
Original fast kinetics retained exactly; no production changes."""
import sys,hashlib
from pathlib import Path
src=Path(sys.argv[1]); out=Path(sys.argv[2])
assert hashlib.sha1(src.read_bytes()).hexdigest()=="b199d70c3d0e7a2e991fd8d26c54b1318e3c0970"
s=src.read_text()
def change(old,new):
    global s
    assert s.count(old)==1,old
    s=s.replace(old,new)
change("SUFFIX na_human","SUFFIX na_human_slow")
change("RANGE m, h, gna, gbar, vshift","RANGE m, h, s, gna, gbar, vshift\n    RANGE slow_half, slow_k, slow_floor, tau0, tau120, slow_enabled")
change("PARAMETER {","PARAMETER {\n    slow_half = -48 (mV)\n    slow_k = 9.58 (mV)\n    slow_floor = 0.19\n    tau0 = 1132 (ms)\n    tau120 = 285 (ms)\n    slow_enabled = 1")
change("STATE { m h }","STATE { m h s }")
change("h = hinf","h = hinf\n    s = slowinf(v)")
change("gna = tadj*gbar*m*m*m*h","gna = tadj*gbar*m*m*m*h*s")
change("h' =  (hinf-h)/htau","h' =  (hinf-h)/htau\n    s' = (slowinf(v)-s)/slowtau(v)")
s+="""
FUNCTION slowinf(vm (mV)) {
    slowinf = 1-slow_enabled + slow_enabled*(slow_floor+(1-slow_floor)/(1+exp((vm-slow_half)/slow_k)))
}
FUNCTION slowtau(vm (mV)) (ms) {
    LOCAL f
    f = (vm+120)/120
    if (f<0) { f=0 }
    if (f>1) { f=1 }
    slowtau = tau120*exp(f*log(tau0/tau120))
}
"""
out.write_text(s)