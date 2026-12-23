"""Steady-state bound for the native human A-type current; no kinetic model."""
import json,math
def logistic(v,half,slope):return 1/(1+math.exp((half-v)/slope))
# Rueschenschmidt 2004 PMID 14994341: activation conductance, not m gate.
# Reported SEMs, not population ranges or confidence limits.
voltages=[-110,-100,-90,-80,-70,-60,-56.82,-50,-40,-39.61,-20,0,20,40]
rows=[]
for v in voltages:
    act=logistic(v,-14.8,17.)
    avail=logistic(v,-98.9,-6.6)
    # compare archived aggregate K steady gate with vshift=-10 mV
    old_m=logistic(v-10,-18.406163539758502,19.199550273441083)
    old_h=logistic(v-10,-52.61,-13.09)
    old=old_m**2*(.85*old_h+.15)
    # Product is an illustrative equilibrium expression only. Native measured
    # peak G-V and inactivation protocols may not combine as independent gates.
    rows.append(dict(voltage_mv=v,A_activation_chord=act,A_steady_availability=avail,
                     A_independent_gate_product=act*avail,aggregate_K_equilibrium_fraction=old))
print(json.dumps(dict(source="Rueschenschmidt et al. 2004, DOI 10.1002/jnr.20055, n=5 for each fitted curve; acutely dissociated human temporal neocortical cells from epilepsy surgery, delayed K partially suppressed. No claim of L2/3 pyramidal identity or pure Kv4.2. Reported half-activation -14.8+/-1.8 mV and slope17.0+/-0.5; half-inactivation -98.9+/-8.3 and slope magnitude6.6+/-1.9; recovery tau18.2+/-7.5ms but recovery voltage and temperature not established from abstract. No kinetic extrapolation, no conductance density or added cell model. A product assumes independent equilibrium gates only to illustrate constraint, not a fitted native current.",rows=rows),indent=2))