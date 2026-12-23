"""Matched human stimulus diagnostic, no fit and only aggregate results."""
import json,sys
from pathlib import Path
import numpy as np
path=Path(__file__).parent
exec(compile((path/'cavbk-whole-cell.py').read_text().split("if __name__=='__main__'",1)[0],'cavbk-whole-cell.py','exec'))
source=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8-sig'))['protocols']
rows=[]
for mode in ('Na25','Na50K50'):
    for den in (.056,.312):
        r=[]
        for rec in source:
            q=trial(mode,.0125,rec['amp'],rec['duration']*1000,den,'soma',1,1)
            q['count_error']=abs(q['spikes']-rec['peaks'])
            q['late_voltage_error']=abs(q['late_mv']-rec['late_mv'])
            r.append(q)
        rows.append(dict(mode=mode,density_per_um2=den,n=len(r),median_spikes=float(np.median([q['spikes'] for q in r])),late_spiking=sum(q['late_spikes']>0 for q in r),count_mae=float(np.mean([q['count_error'] for q in r])),late_mv_mae=float(np.mean([q['late_voltage_error'] for q in r])),median_post_100_200_mv=float(np.median([q['post_100_200_mv'] for q in r])),median_post_500_1000_mv=float(np.median([q['post_500_1000_mv'] for q in r])),recovered_within_2mv=sum(abs(q['post_500_1000_mv'])<2 for q in r)))
        print(rows[-1],file=sys.stderr,flush=True)
print(json.dumps(dict(scope='30 prior held-out human sustained stimuli; rodent somatic density anchors, fixed 1:1 pairing, no changes to Na/K, no individual rows; single dt .0125ms, refinement separate pilot.',rows=rows),indent=2))