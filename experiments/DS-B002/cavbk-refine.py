"""Refine two pilot cases around a timestep-sensitive recovery boundary."""
import json,sys
from pathlib import Path
path=Path(__file__).parent
exec(compile((path/'cavbk-whole-cell.py').read_text().split("if __name__=='__main__'",1)[0],'cavbk-whole-cell.py','exec'))
rows=[]
for mode,amp,density in [('Na25',150,.312),('Na25',200,1.),('Na50K50',150,1.),('Na25',700,.312)]:
    for dt in (.00625,.003125):
        q=trial(mode,dt,amp,1000,density,'soma',1,1)
        rows.append(q)
        print(mode,amp,density,dt,q['spikes'],q['post_500_1000_mv'],file=sys.stderr,flush=True)
print(json.dumps(dict(scope='Refine selected pilot cases only; not an independent validation or fit.',rows=rows),indent=2,allow_nan=False))
