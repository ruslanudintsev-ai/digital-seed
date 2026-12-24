"""Static M-current feasibility bound, not a new physiological model."""
import json, math
def sig(z):return 1/(1+math.exp(z))
def currents(v):
    w=v-10
    m=sig((-42.29145668954657-w)/10.231152896063074)
    na_h=sig((w+64.48)/11.02)
    k_m=sig((-18.406163539758502-w)/19.199550273441083)
    k_h=sig((w+52.61)/13.09)
    na=1e-4*2.3**.9*114.47654963753565*m**3*na_h*(v-68)
    k=1e-4*29.045736151752504*k_m**2*(.85*k_h+.15)*(v+86)
    return na,k,.0001*(v+70)
# Units g in uS/cm^2; factor 1e-6 to convert to S/cm^2, times mV gives mA/cm^2.
def outward_per_g(v,half,slope):return 1e-6*sig((half-v)/slope)*(v+86)
def net(v,g,half,slope):return sum(currents(v))+g*outward_per_g(v,half,slope)
def roots(g,half,slope):
    grid=[-100+i*.05 for i in range(3201)]
    values=[net(v,g,half,slope) for v in grid]
    out=[]
    for a,b,fa,fb in zip(grid[:-1],grid[1:],values[:-1],values[1:]):
        if fa*fb<0:
            for _ in range(40):
                m=(a+b)/2
                if net(a,g,half,slope)*net(m,g,half,slope)<=0:b=m
                else:a=m
            out.append((a+b)/2)
    return out
configs=[(-39.4,9.3,"WT heteromer oocyte 2008"),(-27.4,11.4,"WT heteromer CHO 2024")]
rows=[]
for half,slope,label in configs:
    # Minimum g to make total outward current positive over the original negative-current lobe above -52.696 mV.
    bounds=[(-sum(currents(v))/outward_per_g(v,half,slope),v) for v in [-52.69+i*.01 for i in range(4600)] if sum(currents(v))<0]
    need,at=max(bounds)
    rows.append({"parameter_source":label,"half_mV":half,"slope_mV":slope,"static_bound_uS_cm2":need,"limiting_voltage_mV":at,"roots_by_g_uS_cm2":{str(g):roots(g,half,slope) for g in (0,1,10,50,100,200,400,800)},"original_high_root_currents_mA_cm2":dict(zip(("Na","K","leak"),currents(-6.939849629762465)))})
print(json.dumps({"scope":"Steady state only; hypothetical additive non-inactivating M conductance, two published heterologous activation curves. No kinetic extrapolation, no verified adult human cortical density. Grid bound approximate, no fitted model and no double-counting resolution. Source 2008 model gM=1 uS/cm2, not measured cortical density. Grid larger values are analytical sensitivity, not proposed biological parameters.","rows":rows},indent=2,allow_nan=False))