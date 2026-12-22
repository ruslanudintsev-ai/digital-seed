"""Aggregate scale/depth, sparse speed and fixed-budget reuse measurements."""
import json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1]
def load(prefix):
    p=next(x for x in (ROOT/'.official-runs').glob(prefix+'-*') if len(x.name.rsplit('-',1)[-1])==12 and x.name.rsplit('-',1)[0]==prefix);out=ROOT/'experiments'/prefix;out.mkdir(exist_ok=True)
    r=json.loads((p/'results.json').read_text());entries=[v.split('  ',1) for v in (p/'RAW-SHA256.txt').read_text().splitlines()]
    assert all(hashlib.sha256((p/f).read_bytes()).hexdigest()==h for h,f in entries)
    r['manifest_entries']=len(entries);r['raw_mib']=round(sum((p/f).stat().st_size for _,f in entries)/2**20,2)
    (out/'RAW-SHA256.txt').write_bytes((p/'RAW-SHA256.txt').read_bytes())
    return r,out
def main():
 a,oa=load('DS-E007')
 # select exact run (glob may include B/C); load uses sorted explicit prefix below in script.
 b,ob=load('DS-E007-B');c,oc=load('DS-E007-C')
 sizes=(32,64,128,256,512);ss=[]
 for dt in (1.,.5):
  for n in sizes:
   for depth in (1,2):
    for mode in ('fixed','learn'):
     rr=[x for x in a['learning'] if x['dt']==dt and x['size']==n and x['depth']==depth and x['mode']==mode]
     ok=[x['stages'][-1] for x in rr if x['status']=='OK']
     mean=lambda s,k:float(np.mean([x[s][k] for x in ok])) if ok else None
     ss.append(dict(dt=dt,size=n,depth=depth,mode=mode,n=len(rr),ok=len(ok),edges=rr[0]['edges'],clean=mean('clean','correct')/48,both=mean('both','correct')/48,old=mean('clean','old')/36,new=mean('clean','new')/12,silent=mean('clean','silent')/48,wall=float(np.mean([x['wall_s'] for x in rr]))))
 def get(dt,n,d,m):return next(x for x in ss if (x['dt'],x['size'],x['depth'],x['mode'])==(dt,n,d,m))
 # paired numerical comparison: .5ms shares only first two seeds; do not present it as six independent.
 a['summary']=ss
 a['hypotheses']={'H1':any(all(get(dt,n,d,'learn')['clean']-get(dt,32,d,'learn')['clean']>=.10 and get(dt,n,d,'learn')['old']>=get(dt,32,d,'learn')['old'] for dt in (1.,.5)) for n in (256,512) for d in (1,2)),
 'H2':any(all(get(dt,n,2,'learn')['both']-get(dt,n,1,'learn')['both']>=.10 for dt in (1.,.5)) for n in (128,256,512)),
 'H3':any(all(get(dt,n,d,'learn')['clean']-get(dt,n,d,'fixed')['clean']>=.10 for dt in (1.,.5)) for n in (128,256,512) for d in (1,2))}
 bs=[]
 for dt in (1.,.5):
  for mode in ('fixed','static','rewire'):
   rr=[x['stages'][-1] for x in b['rows'] if x['dt']==dt and x['mode']==mode];n=len(rr)
   bs.append(dict(dt=dt,mode=mode,n=n,clean=sum(x['metrics']['clean']['correct'] for x in rr)/(48*n),both=sum(x['metrics']['both']['correct'] for x in rr)/(48*n),old=sum(x['metrics']['clean']['old'] for x in rr)/(36*n),new=sum(x['metrics']['clean']['new'] for x in rr)/(12*n),births=sum(x['births'] for x in rr),deaths=sum(x['deaths'] for x in rr)))
 b['summary']=bs
 csum=[]
 for dt in (1.,.5):
  for mode in ('fixed','static','rewire'):
   rr=[x['stages'] for x in c['rows'] if x['dt']==dt and x['mode']==mode]
   for i,n in enumerate((3,6,9,12)):
    a1=[s[i] for s in rr]
    csum.append(dict(dt=dt,mode=mode,patterns=n,accuracy=float(np.mean([x['correct']/x['total'] for x in a1])),old=float(np.mean([x['old_correct']/x['old_total'] for x in a1])),shared=float(np.mean([sum(k>1 for k in x['groups_per_neuron']) for x in a1])),edges=a1[0]['edges']))
 c['summary']=csum
 for r,o in ((a,oa),(b,ob),(c,oc)):(o/'results.json').write_text(json.dumps(r,indent=2,allow_nan=False),encoding='utf8')
 # visual: scale vs learned clean and interference plus reuse
 im=Image.new('RGB',(1240,720),'#101c2d');d=ImageDraw.Draw(im)
 font=lambda z:ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',z)
 d.text((28,20),'Digital Seed: размер сети и повторное использование',font=font(30),fill='white')
 d.text((28,64),'Слева: чистые новые контексты · 6 seed · 1 мс. Справа: растущий опыт, 128 нейронов · 4 seed.',font=font(18),fill='#b9cce0')
 def plot(x0,x1,vals,lines,title,ymax=1):
  y0=130;y1=465;d.text((x0,y0-32),title,font=font(21),fill='white')
  for j in range(5):
   yy=y1-(y1-y0)*j/4;d.line((x0+35,yy,x1,yy),fill='#34465b');d.text((x0,yy-8),str(round(ymax*j*25))+'%',font=font(14),fill='#b9cce0')
  points=[x0+45+i*(x1-x0-55)/(len(vals)-1) for i in range(len(vals))]
  for x,v in zip(points,vals):d.text((x-12,y1+12),str(v),font=font(15),fill='white')
  for k,(label,color,ys) in enumerate(lines):
   xy=[(x,y1-(y1-y0)*v/ymax) for x,v in zip(points,ys)];d.line(xy,fill=color,width=3)
   for x,y in xy:d.ellipse((x-4,y-4,x+4,y+4),fill=color)
   y=y1+45+k*26;d.line((x0+12,y+10,x0+35,y+10),fill=color,width=3);d.text((x0+42,y),label,font=font(17),fill='white')
 plot(30,600,sizes,[(f'{dep} слой · {mode}',color,[get(1.,n,dep,mode)['clean'] for n in sizes]) for dep,mode,color in [(1,'learn','#4bcca3'),(1,'fixed','#7da9f0'),(2,'learn','#e9b267'),(2,'fixed','#b48af0')]],'Точность от количества нейронов')
 plot(650,1210,(3,6,9,12),[(m,col,[next(x['accuracy'] for x in csum if x['dt']==1 and x['mode']==m and x['patterns']==n) for n in (3,6,9,12)]) for m,col in [('static','#4bcca3'),('fixed','#7da9f0'),('rewire','#e9b267')]],'Новые паттерны при фиксированном бюджете')
 d.text((28,680),'Отдельно: вычислительный benchmark до 1 млн клеток не является измерением интеллекта.',font=font(18),fill='#b9cce0')
 im.save(oa/'scaling.png')
 print(json.dumps(dict(scale=ss,hypotheses=a['hypotheses'],benchmark=a['benchmark'],structural=bs,reuse=csum),ensure_ascii=False))
if __name__=='__main__':main()
