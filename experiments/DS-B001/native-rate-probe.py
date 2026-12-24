import json, math
from neuron import h
h.celsius=34
s=h.Section();s.insert("k_human");s.insert("na_human")
seg=s(.5)
rows=[]
for kind, th, a, q in (("k",-29.961798016904638,.018459250585411965,6.590405688881463),("na",-58.59235606617833,.2139849270413559,9.21455371864071)):
 fn=getattr(h,"trap0_"+kind+"_human")
 for v in (th-1e-6,th,th+1e-6,-th):
  try:
   literal=float(fn(v,th,a,q))
   value=literal if math.isfinite(literal) else str(literal)
  except Exception as e: value=type(e).__name__+":"+str(e)
  x=v-th; expected=a*q if x==0 else a*x/-math.expm1(-x/q)
  rows.append({"kind":kind,"voltage_mv":v,"native_trap0":value,"continuous_limit":expected})
print(json.dumps(rows,indent=2,allow_nan=False))