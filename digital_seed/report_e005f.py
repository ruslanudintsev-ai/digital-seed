"""Summarize locked run without changing criteria; draw actual neuron population codes."""
import hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=next((ROOT/'.official-runs').glob('DS-E005-F-6358ff4465a5'))
 r=json.loads((p/'results.json').read_text());out=ROOT/'experiments/DS-E005-F'
 entries=[l.split('  ',1) for l in (p/'RAW-SHA256.txt').read_text().splitlines()]
 assert all(hashlib.sha256((p/f).read_bytes()).hexdigest()==h for h,f in entries)
 rows=r['runs'];summ=[]
 for sp in (False,True):
  for dt in ((.1,.05) if sp else (.1,)):
   for mode in ('fixed','hebb','competition','homeostasis','meta'):
    rs=[a for a in rows if a['spiking']==sp and a['dt']==dt and a['mode']==mode]
    s=[a['stages'][-1]['metrics'] for a in rs if a['status']=='OK']
    mean=lambda key:float(np.mean([a[key] for a in s if a[key] is not None])) if any(a[key] is not None for a in s) else None
    summ.append(dict(spiking=sp,dt=dt,mode=mode,n=len(rs),complete=len(s),accuracy=mean('correct')/36 if s else None,old=mean('frozen_old')/24 if s else None,new=mean('c_correct')/12 if s else None,active=mean('active_fraction'),separation=mean('separation'),silent=mean('silent')))
 pairs=[]
 for seed in sorted({a['seed'] for a in rows if a['spiking']}):
  for mode in ('fixed','hebb','competition','homeostasis','meta'):
   a,b=[a for a in rows if a['spiking'] and a['seed']==seed and a['mode']==mode]
   ok=a['status']==b['status']=='OK'
   if ok:
    x,y=a['stages'][-1]['metrics'],b['stages'][-1]['metrics']
    ok=all(x[k]==y[k] for k in ('correct','frozen_old','silent')) and abs(x['active_fraction']-y['active_fraction'])<=.05
   pairs.append(dict(seed=seed,mode=mode,converged=ok))
 valid=all(p['converged'] for p in pairs if p['mode'] in ('meta','fixed'))
 def by(m,d):return next(a for a in summ if a['spiking'] and a['dt']==d and a['mode']==m)
 def verdict(pred):return 'SUPPORTED' if valid and pred else 'NOT SUPPORTED' if valid else 'INCONCLUSIVE'
 h={'F1':verdict(all(by('meta',d)['accuracy']-by('fixed',d)['accuracy']>=.15 for d in (.1,.05))),'F2':verdict(all(by('meta',d)['old']>=.75 and by('meta',d)['new']>=.75 for d in (.1,.05))),'F3':verdict(all(by('meta',d)['separation']>by('fixed',d)['separation'] and by('meta',d)['silent']/36<=.05 and by('meta',d)['active']<=.5 for d in (.1,.05)))}
 r.update(summary=summ,convergence=pairs,hypotheses=h,manifest_entries=len(entries),raw_mib=round(sum((p/f).stat().st_size for _,f in entries)/2**20,2))
 (out/'results.json').write_text(json.dumps(r,indent=2,allow_nan=False),encoding='utf8');(out/'RAW-SHA256.txt').write_bytes((p/'RAW-SHA256.txt').read_bytes())
 lines=['| Model | dt | Rule | Accuracy | Old frozen | New C | Active fraction | Cosine gap | Silent |','|---|---:|---|---:|---:|---:|---:|---:|---:|']
 for a in summ:
  cells=[a[k] for k in ('accuracy','old','new','active','separation','silent')]
  lines.append(f"| {'LIF' if a['spiking'] else 'Rate'} | {a['dt']} | {a['mode']} | "+' | '.join(f'{v:.3f}' if v is not None else '—' for v in cells)+' |')
 (out/'TABLE.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
 # Pairwise actual population activity in selected predeclared seed, all three stages.
 rr=next(a for a in rows if a['spiking'] and a['seed']==20270103 and a['mode']=='meta' and a['dt']==.05)
 im=Image.new('RGB',(1250,630),'#0d1b2b');d=ImageDraw.Draw(im)
 font=lambda sz:ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',sz)
 d.text((32,20),'Самоорганизация: какие нейроны реагируют на похожие сигналы',font=font(29),fill='white')
 d.text((32,65),'LIF · 14 нейронов · seed 20270103 · 0,05 мс · среднее число импульсов',font=font(20),fill='#b7c9dc')
 for k,s in enumerate(rr['stages']):
  x=35+410*k;y=150;d.text((x,y-55),('До обучения','После A/B','После A/B/C')[k],font=font(24),fill='white')
  for j in range(6):
   d.text((x+46+j*50,y-28),str(j+1),font=font(16),fill='#c3d4e4')
  for i,c in enumerate(('0','1','2')):
   d.text((x,y+70*i+18),'ABC'[i],font=font(24),fill='white')
   for j,v in enumerate(s['metrics']['centroids'][c]):
    col=(18,int(40+min(v/2,1)*160),int(65+min(v/2,1)*120))
    box=(x+40+j*50,y+70*i,x+88+j*50,y+70*i+64);d.rectangle(box,fill=col)
    d.text((box[0]+8,box[1]+19),f'{v:.1f}',font=font(18),fill='white')
  a=s['metrics'];d.text((x,y+238),f"Различение: {a['correct']}/36",font=font(22),fill='#6cdbb3')
  d.text((x,y+275),f"Активно: {a['active_fraction']*100:.1f}% выходов",font=font(20),fill='#b7c9dc')
 d.text((32,540),'Группы не назначались: только случайные исходные веса, локальное изменение связей и торможение.',font=font(20),fill='#b7c9dc')
 d.text((32,575),'Это измерение представлений, не готовая память ответов и не доказательство интеллекта.',font=font(20),fill='#b7c9dc')
 im.save(out/'organization.png')
 print(json.dumps(dict(summary=summ,hypotheses=h,converged=sum(x['converged'] for x in pairs),pairs=len(pairs),raw_mib=r['raw_mib'],wall_s=r['wall_s']),ensure_ascii=False))
if __name__=='__main__':main()
