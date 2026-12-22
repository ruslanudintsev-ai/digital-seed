"""Create compact tables and figures from completed, immutable raw results."""
import hashlib,json,subprocess
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
ROOT=Path(__file__).resolve().parents[1]
def load(folder):
    path=ROOT/'.official-runs'/folder
    r=json.loads((path/'results.json').read_text(encoding='utf8'))
    files=[line.split('  ',1) for line in (path/'RAW-SHA256.txt').read_text().splitlines()]
    assert all(hashlib.sha256((path/f).read_bytes()).hexdigest()==sha for sha,f in files)
    r['verified_manifest_entries']=len(files)
    r['npz_count']=sum(f.endswith('.npz') for _,f in files)
    r['raw_mib']=round(sum((path/f).stat().st_size for _,f in files)/2**20,2)
    return r,path
def hits(cp,p):
    return sum(v['exact'] for k,v in cp['probes'].items() if v['pattern']==p and not k.endswith('full'))
def tables(r):
    rows=[]
    for x in r['runs']:
        stages={c['label']:c for c in x['checkpoints']}
        labels=('initial','A','B','rest','C')
        h=['/'.join(str(hits(stages[l],p)) for p in ('A','B','C')) if l in stages else '—' for l in labels]
        rows.append(f"| {x['seed']} | {x['mode']} | {x['dt']} | {' | '.join(h)} | {x['status']} |")
    return '\n'.join(['| Seed | Mode | dt, ms | Init A/B/C | After A | After B | Rest | After C | Status |','|---|---|---:|---|---|---|---|---|---|',*rows])
def draw(r,path,out):
    run=next(x for x in r['runs'] if x['mode']=='hebb' and x['dt']==.05)
    labels=[c['label'] for c in run['checkpoints']]
    im=Image.new('RGB',(1520,625),'#0e1929');d=ImageDraw.Draw(im)
    def font(size):
        for name in ('C:/Windows/Fonts/segoeui.ttf','DejaVuSans.ttf'):
            try:return ImageFont.truetype(name,size)
            except OSError:pass
        return ImageFont.load_default(size=size)
    d.text((32,22),'DS-E005-C: память и влияние нового опыта',font=font(32),fill='white')
    d.text((32,65),f"Seed {run['seed']}, шаг {run['dt']} мс. Матрица весов (пА) и точные восстановления из трёх",font=font(20),fill='#a7c0da')
    pattern=run['patterns'];order=pattern['A']+pattern['B']
    detail=json.loads((path/f"{run['seed']}-{run['mode']}-{run['dt']}"/'detail.json').read_text())
    for j,cp in enumerate(run['checkpoints']):
        x=32+j*295;y=130;s=39
        d.text((x,102),{'initial':'До обучения','A':'После A','B':'После B','rest':'1 с тишины','C':'После C'}[cp['label']],font=font(23),fill='white')
        mat=np.zeros((6,6))
        for e,v in zip(detail['edges'],cp['weights']):
            if e['source']<6 and e['target']<6:mat[order.index(e['source']),order.index(e['target'])]=v
        for a in range(6):
            for b in range(6):
                v=mat[a,b]
                color=(20,int(42+v*.35),int(68+v*.23))
                box=(x+b*s,y+a*s,x+(b+1)*s-2,y+(a+1)*s-2)
                d.rectangle(box,fill=color)
                d.text((box[0]+5,box[1]+9),str(round(v)) if a!=b else '—',font=font(15),fill='white')
        for k,p in enumerate(('A','B','C')):
            v=hits(cp,p);yy=405+k*54
            d.text((x,yy),p,font=font(23),fill='white');d.rectangle((x+35,yy+3,x+225,yy+28),fill='#25364b')
            if v:d.rectangle((x+35,yy+3,x+35+190*v/3,yy+28),fill=['#528edb','#45bf91','#edaa6b'][k])
            d.text((x+230,yy),str(v)+'/3',font=font(19),fill='white')
    d.text((32,588),'Первые три строки/столбца — A, следующие три — B. C пересекается с обоими. Цвет — вычисленный вес.',font=font(20),fill='#a7c0da')
    im.save(out/'recall.png')
    cp=next(x for x in run['checkpoints'] if x['label']=='rest')
    im=Image.new('RGB',(1160,480),'#0e1929');d=ImageDraw.Draw(im)
    d.text((28,20),'Восстановление после секунды тишины',font=font(30),fill='white')
    for k,p in enumerate(('A','B')):
        v=next(v for key,v in cp['probes'].items() if v['pattern']==p and not key.endswith('full'))
        x=30+k*565;top=115
        d.text((x,70),f"{p}: вход "+', '.join(str(i+1) for i in v['cue'])+' · '+('точно' if v['exact'] else 'нет'),font=font(22),fill='white')
        d.rectangle((x+44,top-10,x+44+480*.12,top+7*43),fill='#1b3453')
        for i,ts in enumerate(v['spikes']):
            yy=top+i*43
            d.text((x,yy-10),str(i+1),font=font(18),fill='#b1c5da');d.line((x+44,yy,x+524,yy),fill='#33465b')
            for t in ts:
                xx=x+44+t*4.8
                d.line((xx,yy-11,xx,yy+11),fill='#78a7fa' if i in v['cue'] else '#50d9b2' if i in v['target'] else '#fbbf74',width=4)
        for t in (0,25,50,75,100):d.text((x+44+t*4.8-8,top+7*43),str(t),font=font(14),fill='#b1c5da')
    d.text((30,440),'Синий — внешняя подсказка; зелёный — восстановленная клетка; оранжевый — вне паттерна.',font=font(18),fill='#a7c0da')
    im.save(out/'spikes.png')
def main():
    for prefix in ('DS-E005-dffaf5b2b248','DS-E005-B-05c6f8a6f39f','DS-E005-C-d3bd287fc305'):
        r,path=load(prefix);stage=prefix.rsplit('-',1)[0];out=ROOT/'experiments'/stage;out.mkdir(exist_ok=True)
        (out/'results.json').write_text(json.dumps(r,indent=2,allow_nan=False),encoding='utf8')
        (out/'TABLE.md').write_text(tables(r)+'\n',encoding='utf8')
        (out/'RAW-SHA256.txt').write_bytes((path/'RAW-SHA256.txt').read_bytes())
        if stage.endswith('-C'):draw(r,path,out)
        print(stage,r['hypotheses'],r['verified_manifest_entries'],r['npz_count'],r['raw_mib'],r['wall_s'])
if __name__=='__main__':main()
