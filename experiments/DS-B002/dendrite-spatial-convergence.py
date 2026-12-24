"""Spatial convergence of the dendritic sodium-ablation diagnostic."""
import json,sys,math
from pathlib import Path
import numpy as np
path=Path(__file__).parent
# Load morphology at the original grid; retain exactly the original injection coordinate.
exec(compile((path/'active-full-morphology.py').read_text().split('def run(',1)[0],'active-full-morphology.py','exec'))
h.distance(0,.5,sec=s)
oldsite=min([x for sec in api for x in sec],key=lambda x:(abs(h.distance(x.x,sec=x.sec)-200),-x.diam))
section=oldsite.sec
location=float(oldsite.x)
distance=float(h.distance(location,sec=section))
factor=int(sys.argv[3])
assert factor in (1,3)
for sec in dend:sec.nseg*=factor
site=section(location)
assert abs(site.x-location)<1e-12
# Use same density and all other conditions as prior threshold experiment.
source=(path/'dendrite-local-spike.py').read_text()
density=json.loads((path/f'active-full-morphology-{file.stem}.json').read_text())['rows'][0]
exec(compile(source.split('# Uniform non-AIS distribution',1)[1].split('h.distance(0,.5,sec=s)',1)[0].split('\n',1)[1], 'frozen-channels','exec'))
local=[x for x in section if abs(x.x-location)*section.L<=20]
all_apical=[x for sec in api for x in sec]
exec(compile('def run('+source.split(chr(10)+"def run(",1)[1].split('for amp in (.25',1)[0],'frozen-run','exec'))
rows=[]
out=Path(sys.argv[2])
scope=dict(file=file.name,factor=factor,segments=sum(sec.nseg for sec in secs),site_x=location,distance_um=distance,diameter_um=site.diam,local_segments=len(local),local_area_um2=sum(x.area() for x in local),local_length_um=len(local)*section.L/section.nseg,dt=.00625)
if out.exists():
    previous=json.loads(out.read_text())
    assert previous["scope"]==scope
    rows=previous["rows"]
for amp in (.20,.25,.30):
    for blocked in (False,True):
        if any(r["amp_nA"]==amp and r["local_na_off"]==blocked for r in rows):continue
        r=run(amp,blocked,.00625)
        r.pop('trace');rows.append(r)
        tmp=out.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(scope=scope,rows=rows),indent=2,allow_nan=False));tmp.replace(out)
        print(file.name,factor,amp,blocked,r['dend_peak_mv'],r['positive_peaks_soma_dend_ais'],file=sys.stderr,flush=True)
