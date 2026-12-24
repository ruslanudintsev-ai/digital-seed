"""Direct processed current residuals vs algebraic model overlap, protocol caveat."""
import math,json,sys
from pathlib import Path
from collections import defaultdict
from digital_seed.ion_reference import verified_rows,number,summary
def sig(x):return 1/(1+math.exp(x))
rows=verified_rows(Path(sys.argv[1])/"data_fig3.xlsx")
groups=defaultdict(list)
for r in rows:
    if not r.get("Filename","").startswith("H"):continue
    for i in range(1,26):
        v=number(r.get(f"iv_volt_{i}"));pk=number(r.get(f"iv_amp_{i}"));ss=number(r.get(f"iv_ss_{i}"))
        if v is None or pk is None or ss is None or pk>=0:continue
        groups[v].append(100*ss/pk)
result=[]
for v in sorted(groups):
    # No shift in channel-voltage coordinate; the model steady product is normalized to m^3.
    avail=sig((v+64.48)/11.02)
    activation=sig((-42.29145668954657-v)/10.231152896063074)**3
    result.append({"command_mV":v,"measured_signed_steady_over_peak_pct":summary(groups[v]),"model_h_inf_pct":100*avail,"model_m3_h_inf_pct_of_max_conductance":100*activation*avail})
print(json.dumps({"scope":"Processed human Na workbook, signed end/peak ratios, no exclude flag and no measurement time reconstruction; negative ratios retained, not assumed true persistent sodium. Model h_inf is not directly equal to steady/peak ratio because peak gates not fully equilibrated. No fitted inference.","rows":result},indent=2,allow_nan=False))