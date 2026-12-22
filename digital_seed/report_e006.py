"""Report DS-E006 held-out context metrics; no retrospective hypothesis changes."""
from pathlib import Path
import hashlib,json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from .generalization import NOISE
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=next((ROOT/'.official-runs').glob('DS-E006-328f081*'));out=ROOT/'experiments/DS-E006'
    r=json.loads((p/'results.json').read_text());entries=[l.split('  ',1) for l in (p/'RAW-SHA256.txt').read_text().splitlines()]
    assert all(hashlib.sha256((p/f).read_bytes()).hexdigest()==h for h,f in entries)
    rows=r['runs'];summary=[]
    for sp in (False,True):
      for dt in ((.1,.05) if sp else (.1,)):
        for m in ('fixed','hebb','competition','homeostasis','meta','adapted'):
          rr=[x for x in rows if x['spiking']==sp and x['dt']==dt and x['mode']==m]
          if not rr:continue
          final=[x['stages'][-1]['metrics'] for x in rr if x['status']=='OK']
          metrics={}
          for stress in NOISE:
            vals=[x[stress] for x in final]
            avg=lambda k:float(np.mean([x[k] for x in vals if x[k] is not None])) if any(x[k] is not None for x in vals) else None
            metrics[stress]=dict(acc=avg('correct')/36 if vals else None,old=avg('old_frozen')/24 if vals else None,new=avg('new_correct')/12 if vals else None,silent=avg('silent'),active=avg('active'),gap=avg('gap'))
          summary.append(dict(spiking=sp,dt=dt,mode=m,complete=len(final),total=len(rr),metrics=metrics))
    pairs=[]
    for seed in sorted({x['seed'] for x in rows if x['spiking']}):
      for mode in ('fixed','competition','homeostasis','meta','adapted'):
        a,b=[x for x in rows if x['spiking'] and x['seed']==seed and x['mode']==mode]
        ok=a['status']==b['status']=='OK'
        if ok:
          x,y=a['stages'][-1]['metrics'],b['stages'][-1]['metrics']
          ok=all(x[s][k]==y[s][k] for s in NOISE for k in ('correct','old_frozen','new_correct','silent'))
        pairs.append(dict(seed=seed,mode=mode,converged=ok))
    valid=all(x['converged'] for x in pairs if x['mode'] in ('fixed','adapted'))
    def by(mode,dt,s):return next(x['metrics'][s] for x in summary if x['spiking'] and x['mode']==mode and x['dt']==dt)
    def verdict(pred):return 'SUPPORTED' if valid and pred else 'NOT SUPPORTED' if valid else 'INCONCLUSIVE'
    h={'G1':verdict(all(by('adapted',d,'clean')['acc']>=.75 and by('adapted',d,'clean')['acc']-by('fixed',d,'clean')['acc']>=.15 for d in (.1,.05))),
       'G2':verdict(all(by('adapted',d,'clean')['old']>=.75 and by('adapted',d,'clean')['new']>=.75 for d in (.1,.05))),
       'G3':verdict(all(by('adapted',d,'noise_missing')['acc']>=.55 and by('adapted',d,'noise_missing')['acc']-by('fixed',d,'noise_missing')['acc']>=.10 for d in (.1,.05))),
       'G4':verdict(all(by('adapted',d,'clean')['gap'] is not None and by('fixed',d,'clean')['gap'] is not None and by('adapted',d,'clean')['gap']>max(0,by('fixed',d,'clean')['gap']) and by('adapted',d,'clean')['silent']/36<=.05 for d in (.1,.05)))}
    r.update(summary=summary,convergence=pairs,hypotheses=h,manifest_entries=len(entries),raw_mib=round(sum((p/f).stat().st_size for _,f in entries)/2**20,2))
    (out/'results.json').write_text(json.dumps(r,indent=2,allow_nan=False),encoding='utf8')
    (out/'RAW-SHA256.txt').write_bytes((p/'RAW-SHA256.txt').read_bytes())
    lines=['| Model | dt | Rule | Clean | Noise | Missing | Both | Frozen old clean | New clean | Gap clean |','|---|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for a in summary:
      m=a['metrics'];v=[m[s]['acc'] for s in NOISE]+[m['clean'][k] for k in ('old','new','gap')]
      lines.append(f"| {'LIF' if a['spiking'] else 'Rate'} | {a['dt']} | {a['mode']} | "+' | '.join(f'{x:.3f}' if x is not None else '—' for x in v)+' |')
    (out/'TABLE.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    im=Image.new('RGB',(1210,640),'#101c2d');d=ImageDraw.Draw(im);font=lambda z:ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',z)
    d.text((30,20),'DS-E006: новые сочетания признаков',font=font(32),fill='white')
    d.text((30,65),'Импульсная сеть · 3 инициализации · dt = 0,05 мс · независимые тестовые контексты',font=font(20),fill='#b9cadd')
    colors=('#77a9f0','#4dccac','#e7b364','#c58af0')
    names=('Чистый','Шум','Пропуск','Шум + пропуск')
    for j,name in enumerate(names):
      x=275+j*226;d.rectangle((x,110,x+18,128),fill=colors[j]);d.text((x+25,106),name,font=font(18),fill='white')
    for i,(mode,label) in enumerate((('fixed','Без обучения'),('competition','Конкуренция'),('homeostasis','Гомеостаз'),('meta','Метапластичность'),('adapted','Локальный след'))):
      y=155+i*86;d.text((30,y+20),label,font=font(22),fill='white')
      for j,s in enumerate(NOISE):
        x=275+j*226;v=by(mode,.05,s)['acc'];d.rectangle((x,y+18,x+175,y+45),fill='#29394d')
        if v:d.rectangle((x,y+18,x+175*v,y+45),fill=colors[j])
        d.text((x,y+49),f'{v*100:.1f}%',font=font(18),fill='#eeeeee')
    d.text((30,600),'Результат: измерена отделимость кодов внешним анализатором; метки не передавались сети.',font=font(20),fill='#b9cadd')
    im.save(out/'generalization.png')
    print(json.dumps(dict(summary=summary,hypotheses=h,converged=sum(x['converged'] for x in pairs),pairs=len(pairs),raw_mib=r['raw_mib'],wall_s=r['wall_s']),ensure_ascii=False))
if __name__=='__main__':main()
