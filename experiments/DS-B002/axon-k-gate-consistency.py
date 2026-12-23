"""Test whether published voltage dependence and time constants are compatible
with a single monotonic two-population conductance gate under matched
normalization. This is a constrained hypothesis, not a molecular Kv1 model.
"""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
root=Path(__file__).parent
read=lambda n:json.loads((root/n).read_text(encoding="utf-8-sig"))
vol=read("axon-k-voltage-fit.json")["results"]["inactivation"]
kin=read("axon-k-inactivation-fit.json")
ref=read("axon-k-reference.json")
def availability(v):
    b,t=vol["low_voltage_asymptote"],vol["high_voltage_asymptote"]
    return b+(t-b)/(1+np.exp((vol["half_voltage_source_mv"]-v)/vol["slope_mv"]))
# Both populations have the same equilibrium voltage dependence, but distinct
# relaxation rates. Normalize to initial state at -80mV; not a universal model.
a0=availability(-80);a1=availability(20)
td=np.array([120.10563186572547,1330.319645192098])
tr=np.array([110.68471174847912,1013.4853880367172])
t=np.arange(0,2900.01,10);d=np.array([r["delay_ms"] for r in ref["recovery"]])
data=kin["inactivation"]
observed_inact=data["fast_amplitude"]*np.exp(-t/data["tau_fast_ms"])+data["slow_amplitude"]*np.exp(-t/data["tau_slow_ms"])+data["residual"]
observed_recovery=np.array([r["mean"] for r in ref["recovery"]])
def pred(weight):
    w=np.array([weight,1-weight])
    inact=(a1+(a0-a1)*np.exp(-t[:,None]/td))@w/a0
    state=a1+(a0-a1)*np.exp(-3000/td)
    rec=(a0+(state-a0)*np.exp(-d[:,None]/tr))@w/a0
    return inact,rec,state
def res(x):
    i,r,_=pred(x[0]);return np.r_[(i-observed_inact)/np.sqrt(len(i)),(r-observed_recovery)/np.sqrt(len(r))]
fit=least_squares(res,[.5],bounds=(0,1))
i,r,q=pred(fit.x[0])
# More generous upper bound at 2900ms: all current in slowest population,
# all start at one; any steady gate <= inactivation availability at 0mV
# if monotonic, same normalization, and no slower third component.
end_bound=float(availability(0)/a0+(1-availability(0)/a0)*np.exp(-2900/td[1]))
result=dict(hypothesis="Shared monotone availability curve, two parallel relaxation populations with measured time constants, fixed initial -80mV state, normalized current proportional to availability at +20mV; no activation transient or cohort difference accounted for.",availability_minus80=float(a0),availability_plus20=float(a1),weight_fast=float(fit.x[0]),predicted_at_2900=float(i[-1]),observed_at_2900=float(kin["recovery_anchor"]),optimistic_upper_bound_2900=end_bound,rmse_inactivation=float(np.sqrt(np.mean((i-observed_inact)**2))),rmse_recovery=float(np.sqrt(np.mean((r-observed_recovery)**2))),recovery=[dict(delay_ms=float(x),predicted=float(y),observed=float(z)) for x,y,z in zip(d,r,observed_recovery)],limitations="Different protocols and recording cohorts; normalization to peak, finite prepulses, activation dependence and extra slow states can invalidate compatibility assumptions. Failure does not imply source artifact or a specific missing molecular channel.")
print(json.dumps(result,indent=2,allow_nan=False))