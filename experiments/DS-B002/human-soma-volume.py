"""Extract aggregate measured human soma geometry, plus two archived model morphologies.
No per-cell identifiers exported from Planert workbook.
"""
import io,zipfile,xml.etree.ElementTree as ET,json,hashlib,sys,re
from pathlib import Path
import numpy as np
z=zipfile.ZipFile(sys.argv[1])
raw=z.read('humandata/data_tables/morph_ephys.xlsx')
x=zipfile.ZipFile(io.BytesIO(raw))
ns={'x':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
ss=[''.join(t.itertext()) for t in ET.fromstring(x.read('xl/sharedStrings.xml'))]
r=ET.fromstring(x.read('xl/worksheets/sheet12.xml'))
cells={}
for c in r.findall('.//x:c',ns):
    v=c.find('x:v',ns)
    if v is not None:cells[c.get('r')]=ss[int(v.text)] if c.get('t')=='s' else v.text
assert cells['AH2']=='Soma volume'
stats=[]
for col in ('AH','AI','AJ','AK'):
    stats.append(dict(etype=cells[col+'3'],n=int(cells[col+'4']),min_um3=float(cells[col+'6']),max_um3=float(cells[col+'7']),mean_um3=float(cells[col+'10']),sd_um3=float(cells[col+'11'])))
assert sum(s['n'] for s in stats)==70
morph=[]
for f in sorted(Path(sys.argv[2]).rglob('*.hoc')):
    data=f.read_text()
    # HOC exported pt3d data: soma block; successive frusta.
    m=re.search(r'\bsoma\s*\{\s*pt3dclear\(\)(.*?)\}',data,re.S)
    if not m:raise ValueError(f)
    a=np.array([[float(v) for v in q.split(',')] for q in re.findall(r'pt3dadd\((.*?)\)',m[1])])
    rad=a[:,3]/2
    h=np.linalg.norm(np.diff(a[:,:3],axis=0),axis=1)
    surface=np.pi*np.sum((rad[:-1]+rad[1:])*np.sqrt(h*h+np.diff(rad)**2))
    volume=np.pi/3*np.sum(h*(rad[:-1]**2+rad[:-1]*rad[1:]+rad[1:]**2))
    morph.append(dict(file=f.name,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),points=len(a),surface_um2=float(surface),volume_um3=float(volume)))
print(json.dumps(dict(scope='Planert workbook Stats sheet cached published aggregate values, whole soma volumes, not free cytosol. Deitcher two archived hoc soma frusta, not cohort summary; no end caps.',workbook_sha256=hashlib.sha256(raw).hexdigest(),stats=stats,weighted_mean_um3=sum(s['n']*s['mean_um3'] for s in stats)/70,morph=morph),indent=2))
