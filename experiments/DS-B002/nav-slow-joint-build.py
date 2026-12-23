"""Generate an explicitly experimental two-population slow Na current."""
import sys
from pathlib import Path
s=Path(sys.argv[1]).read_text()
def sub(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
sub("SUFFIX na_human_slow","SUFFIX na_human_slow2")
sub("RANGE slow_half, slow_k, slow_floor, tau0, tau120, slow_enabled","RANGE slow_half, slow_k, slow_floor, tau0, tau120, slow_enabled\n    RANGE s2, half2, k2, floor2, tau02, tau1202, weight")
sub("PARAMETER {","PARAMETER {\n    half2=-48 (mV)\n    k2=9.58 (mV)\n    floor2=0.19\n    tau02=1132 (ms)\n    tau1202=285 (ms)\n    weight=0.5")
sub("STATE { m h s }","STATE { m h s s2 }")
sub("s = slowinf(v)","s = slowinf(v)\n    s2 = slowinf2(v)")
sub("gna = tadj*gbar*m*m*m*h*s","gna = tadj*gbar*m*m*m*h*(weight*s+(1-weight)*s2)")
sub("s' = (slowinf(v)-s)/slowtau(v)","s' = (slowinf(v)-s)/slowtau(v)\n    s2' = (slowinf2(v)-s2)/slowtau2(v)")
s+="""
FUNCTION slowinf2(vm (mV)) {
    slowinf2 = 1-slow_enabled + slow_enabled*(floor2+(1-floor2)/(1+exp((vm-half2)/k2)))
}
FUNCTION slowtau2(vm (mV)) (ms) {
    LOCAL f
    f=(vm+120)/120
    if (f<0) { f=0 }
    if (f>1) { f=1 }
    slowtau2=tau1202*exp(f*log(tau02/tau1202))
}
"""
Path(sys.argv[2]).write_text(s)