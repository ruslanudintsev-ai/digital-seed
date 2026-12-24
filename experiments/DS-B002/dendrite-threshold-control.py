"""Threshold and blockade-extent control near low-current dendritic excitation."""
import json,sys
from pathlib import Path
import numpy as np
path=Path(__file__).parent
exec(compile((path/'dendrite-local-spike.py').read_text().split('for amp in (.25',1)[0],'dendrite-local-spike.py','exec'))
# Keep original location, use three local blockade extents along the same branch,
# and entire apical tree as a nonlocal diagnostic, not a physical drug model.
all_apical=[x for sec in api for x in sec]
local20=list(local)
rows=[]
out=Path(sys.argv[2])
def trial(amp,control,dt):
    global local
    for x in all_apical:x.na_human_slow2.gbar=density['soma_na_density']
    if control=='local20':local=local20
    elif control=='local50':local=[x for x in site.sec if abs(x.x-site.x)*site.sec.L<=50]
    elif control=='apical':local=all_apical
    else:local=local20
    r=run(amp,control!='intact',dt)
    r['control']=control;r['block_segments']=len(local) if control!='intact' else 0
    r.pop('trace')
    return r
for amp in (.10,.15,.20,.25,.30):
    for control in ('intact','local20','apical'):
        r=trial(amp,control,.0125);rows.append(r)
        tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(dict(file=file.name,distance_um=distance,scope='Threshold sensitivity, 3ms current, previous native frozen parameters, same morphology and sites, local vs total apical Na off. Positive peaks alone not proof of regeneration.',rows=rows),indent=2));tmp.replace(out)
        print(file.name,amp,control,r['positive_peaks_soma_dend_ais'],r['dend_peak_mv'],file=sys.stderr,flush=True)
for control in ('intact','local20','local50','apical'):
    r=trial(.25,control,.00625);rows.append(r)
    tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(dict(file=file.name,distance_um=distance,scope='Threshold sensitivity, 3ms current, previous native frozen parameters, same morphology and sites, local vs total apical Na off. Positive peaks alone not proof of regeneration.',rows=rows),indent=2));tmp.replace(out)
    print(file.name,.25,control,r['positive_peaks_soma_dend_ais'],r['dend_peak_mv'],file=sys.stderr,flush=True)
