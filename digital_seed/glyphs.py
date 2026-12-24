"""Unlabelled raster-to-spike lessons; labels confined to experiment scoring."""
from pathlib import Path
import hashlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .scale_learning import predict
from .structural import RewireLayer

LETTERS=('\u0410','\u0411','\u0412')
TRAIN_FONTS=('arial.ttf','times.ttf','cour.ttf')
TEST_FONTS=('calibri.ttf','georgia.ttf','verdana.ttf')
SEEDS=(20270301,20270302,20270303,20270304)
NPIX=256
NOUT=128
MODES=('fixed','static')
STRESSES=('clean','stress')

def render(letter,font,sz,dx,dy,stress,rng):
    im=Image.new('L',(64,64));f=ImageFont.truetype(str(font),sz)
    a,b,c,d=f.getbbox(letter)
    ImageDraw.Draw(im).text(((64-(c-a))/2-a+dx,(64-(d-b))/2-b+dy),letter,font=f,fill=255)
    x=np.asarray(im.resize((16,16),Image.Resampling.BOX),dtype=np.float32)/255
    if stress:
        x=x.copy(); row,col=rng.integers(0,14,2); x[row:row+3,col:col+3]=0
        x=np.clip(x+rng.normal(0,.10,x.shape),0,1)
    return x.astype(np.float32).reshape(-1)

def corpus(seed,fontdir):
    rng=np.random.default_rng(seed)
    fontdir=Path(fontdir)
    def rows(fonts,count,sizes,shift,stress):
        out=[]
        for c in range(3):
            for name in fonts:
                for _ in range(count):
                    size=int(rng.choice(sizes));dx,dy=map(int,rng.integers(-shift,shift+1,2))
                    x=render(LETTERS[c],fontdir/name,size,dx,dy,stress,rng)
                    out.append((c,name,x))
        return out
    train=rows(TRAIN_FONTS,16,(40,44,48),4,False)
    refs=rows(TRAIN_FONTS,4,(42,46),3,False)
    tests={s:rows(TEST_FONTS,8,(36,42,50),7,s=='stress') for s in STRESSES}
    stage1=[x for x in train if x[0]<2];stage2=[x for x in train if x[0]==2]
    rng.shuffle(stage1);rng.shuffle(stage2)
    return (stage1,stage2),refs,tests

class GlyphNet:
    """Fixed input raster, random sparse synapses, LIF response and local plasticity."""
    def __init__(self,seed,mode):
        self.layer=RewireLayer(NPIX,NOUT,np.random.default_rng(seed+1001),mode,k=32)
        self.layer.gain=28.
        self.phase=np.random.default_rng(seed+1002).uniform(0,.9,NPIX).astype(np.float32)
    def run(self,x,dt=1.,learn=False):
        # No letter, font, stage or class information enters this method.
        if x.shape!=(NPIX,):raise ValueError('expected raster')
        T=round(100/dt);pre=np.zeros((T,NPIX),np.float32)
        v=self.phase.copy();ref=np.zeros(NPIX,np.int16);a=np.exp(-dt/20)
        for t in range(T):
            v=v*a+(1-a)*x*(2.7 if t*dt<60 else 0)
            v[ref>0]=0;np.maximum(ref-1,0,out=ref)
            fire=v>=1;pre[t]=fire;v[fire]=0;ref[fire]=max(1,round(2/dt))
        post=self.layer.respond(pre,dt)
        if learn:self.layer.learn(pre,post)
        return post.sum(axis=0),post
    def state(self):
        l=self.layer
        return dict(w=l.w.tolist(),adapt=l.adapt.tolist(),meta=l.meta.tolist(),mask=l.mask.tolist())

def centroids(rows,classes,encode):
    return {c:np.mean([encode(x) for k,_,x in rows if k==c],axis=0) for c in classes}

def trial(seed,mode,dt,fontdir):
    batches,refs,tests=corpus(seed,fontdir)
    n=GlyphNet(seed,mode)
    old=None;stages=[];training=[]
    for stage,batch in enumerate(batches):
        for _,_,x in batch:
            a,sp=n.run(x,dt,learn=True)
            training.append(dict(input=x.tolist(),response=a.tolist(),spikes=np.argwhere(sp).tolist()))
        classes=tuple(range(stage+2))
        cent=centroids(refs,classes,lambda x:n.run(x,dt)[0])
        pix=centroids(refs,classes,lambda x:x)
        if stage==0:old={k:v.copy() for k,v in cent.items()}
        old_with_new={**old,**({2:cent[2]} if stage==1 else {})}
        raw=[]
        for stress,rows in tests.items():
            for c,font,x in rows:
                if c not in classes:continue
                a,sp=n.run(x,dt)
                raw.append(dict(label=c,font=font,stress=stress,input=x.tolist(),response=a.tolist(),spikes=np.argwhere(sp).tolist(),pred=predict(a,cent),pixel=predict(x,pix),frozen=predict(a,old_with_new) if c<2 else None))
        scores={}
        for stress in STRESSES:
            rr=[r for r in raw if r['stress']==stress];o=[r for r in rr if r['label']<2];new=[r for r in rr if r['label']==2]
            scores[stress]=dict(correct=sum(r['pred']==r['label'] for r in rr),total=len(rr),pixel=sum(r['pixel']==r['label'] for r in rr),old=sum(r['frozen']==r['label'] for r in o),old_total=len(o),new=sum(r['pred']==2 for r in new),new_total=len(new),silent=sum(not any(r['response']) for r in rr))
        reuse=(np.array(list(cent.values()))>.5).sum(axis=0)
        stages.append(dict(stage=stage,metrics=scores,shared=int(sum(reuse>1)),active=int(sum(reuse>0)),edges=int(n.layer.mask.sum()),centroids={str(k):v.tolist() for k,v in cent.items()},reference=[dict(label=c,font=f,input=x.tolist()) for c,f,x in refs if c in classes],raw=raw,state=n.state()))
    return dict(seed=seed,mode=mode,dt=dt,stages=stages,training=training)

def font_hashes(fontdir):
    return {n:hashlib.sha256((Path(fontdir)/n).read_bytes()).hexdigest() for n in TRAIN_FONTS+TEST_FONTS}

