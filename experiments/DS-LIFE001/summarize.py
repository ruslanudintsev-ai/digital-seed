import json, random, statistics
from pathlib import Path
H=Path(__file__).resolve().parent
NAMES=('mixture','fixed1','flat','decay','factor','gru','transformer')
def ci(values):
    r=random.Random(951999)
    v=sorted(statistics.mean(r.choices(values,k=len(values))) for _ in range(2000))
    return [statistics.mean(values),v[49],v[1949]]
def summarize():
    out={}
    for name in NAMES:
        data=json.loads((H/('raw-'+name+'.json')).read_text(encoding='utf-8'))
        rows=data['rows']
        if len(rows)!=8: raise RuntimeError('Incomplete '+name)
        def get(mode,block,metric): return [r[mode][block][metric] for r in rows]
        def frozen(block,pos,phase): return [r['warm'][block]['probes'][str(pos)][str(phase)]['accuracy'] for r in rows]
        def diff(a,b): return ci([x-y for x,y in zip(a,b)])
        d={'cpu':data['cpu'],'peak':data['peak'],'baseline':data['baseline'],
           'A':ci(frozen(0,1024,0)),'B':ci(frozen(1,1024,1)),
           'retention':diff(frozen(1,1024,0),frozen(0,1024,0))}
        for block,label in ((1,'B'),(3,'C')):
            for metric in ('pre128','prefull'):
                val=lambda mode: [r[mode][block if mode=='warm' else block//2 if block==1 else 1][metric]['accuracy'] for r in rows]
                for mode in ('fresh','unrelated','equal'):
                    d[label+'_'+metric+'_'+mode]=diff(val('warm'),val(mode))
        d['quality']={}
        for r in rows:
            for bi,block in enumerate(r['warm']):
                phase=block['phase']
                points=[(int(p),v[str(phase)]['accuracy']) for p,v in block['probes'].items()]
                points.sort()
                hit=next((points[i][0] for i in range(1,len(points))
                          if points[i-1][1]>=.8 and points[i][1]>=.8),None)
                d['quality'].setdefault(str(bi),[]).append(hit)
        out[name]=d
    mix=out['mixture']
    for label in ('A','B'):
        mix[label+'_minus_flat']=ci([0]) if False else None
    # paired comparisons require the original rows
    def ac(name,block,phase):
        rows=json.loads((H/('raw-'+name+'.json')).read_text(encoding='utf8'))['rows']
        return [r['warm'][block]['probes']['1024'][str(phase)]['accuracy'] for r in rows]
    for label,block,phase in (('A',0,0),('B',1,1)):
        mix[label+'_minus_flat']=ci([x-y for x,y in zip(ac('mixture',block,phase),ac('flat',block,phase))])
    (H/'summary.json').write_text(json.dumps(out,indent=2),encoding='utf8')
    return out
if __name__=='__main__': print(json.dumps(summarize(),indent=2))
