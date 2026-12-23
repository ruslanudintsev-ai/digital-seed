"""Matched isolated current increments for nine superficial block-like sweeps.
Aggregate output, no identifiers or individual linked features exported."""
import json,numpy as np,sys
from pathlib import Path
path=Path(__file__).parent
exec(compile((path/"dandi293-matched-replay.py").read_text().split("\nparam=[None]",1)[0],"dandi293-matched-replay.py","exec"))
source=json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig"))["protocols"]
tests=[]
for j,r in enumerate(source):
    tests.append((j,dict(amp_pA=r["amp"],duration_ms=r["duration"]*1000,post_ms=r["post_ms"],peaks=r["peaks"],last_100ms=r["late_n"],late_mv=r["late_mv"],first_100ms_within_2mv_after_ms=r["return_ms"])))
param=[None]+[p for p in cal if p["split"]=="all" and p["condition"]=="control"]
rows=[run_compare(m,p,dt,c) for m in ("Na25","Na50K50") for p in param for dt in (.0125,.00625) for c in tests]
summary=[]
for m in ("Na25","Na50K50"):
    for n in (0,1,2):
        a=[r for r in rows if r["mode"]==m and r["populations"]==n and r["dt_ms"]==.0125]
        b=[r for r in rows if r["mode"]==m and r["populations"]==n and r["dt_ms"]==.00625]
        summary.append(dict(mode=m,populations=n,count=len(b),peaks_model_median=float(np.median([r["model_peaks"] for r in b])),peaks_human_median=float(np.median([r["human_peaks"] for r in b])),peak_mae=float(np.mean([abs(r["model_peaks"]-r["human_peaks"]) for r in b])),late_mv_mae=float(np.mean([abs(r["model_late_mv"]-r["human_late_mv"]) for r in b])),late_no_peak_model=sum(r["model_late_peaks"]==0 for r in b),model_return_detected=sum(r["model_return_ms"] is not None for r in b),human_return_detected=sum(r["human_return_ms"] is not None for r in b),count_pair_agreement=sum(x["model_peaks"]==y["model_peaks"] for x,y in zip(a,b)),return_pair_agreement=sum((x["model_return_ms"] is None)==(y["model_return_ms"] is None) for x,y in zip(a,b))))
print(json.dumps(dict(protocol="All nine superficial-layer block-like sweeps from three records under unchanged predeclared criterion; 1s current steps ~200-360pA, observation ~1.027s. Match current increment/duration/window but not holding current, cell geometry or baseline. 108 trajectories, two timesteps. No fit. Aggregate only; source extraction script stored alongside code. Right censoring prohibits recovery time comparisons for seven measured sweeps.",summary=summary),indent=2,allow_nan=False))