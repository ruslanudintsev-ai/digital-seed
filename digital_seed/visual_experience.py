"""Long visual experience on the exact DS-E008-B circuit; evaluator isolated."""
import numpy as np
from PIL import Image,ImageDraw
from .vision import VisualNet,tuning
from .glyphs import corpus,centroids,STRESSES
from .scale_learning import predict
from copy import deepcopy
SEEDS=(20270321,20270322,20270323,20270324)
POINTS=(0,144,512,2048,4096)
MODES=('fixed','plastic')
FAMILIES=('line','ellipse','rectangle','triangle','mixed')

def scene(rng,family=None,stress=False):
    family=family or FAMILIES[int(rng.integers(len(FAMILIES)))]
    im=Image.new('L',(64,64));d=ImageDraw.Draw(im)
    def draw(which):
        cx,cy=rng.integers(13,52,2);size=int(rng.integers(7,26));width=int(rng.integers(2,7));val=int(rng.integers(185,256));angle=float(rng.uniform(0,2*np.pi))
        pts=lambda n:[(float(cx+size*np.cos(angle+2*np.pi*i/n)),float(cy+size*np.sin(angle+2*np.pi*i/n))) for i in range(n)]
        if which=='line':
            q=pts(2);d.line(q,fill=val,width=width)
        elif which=='ellipse':
            sy=int(rng.integers(5,size+1));d.ellipse((cx-size,cy-sy,cx+size,cy+sy),outline=val,width=width)
        elif which=='rectangle':
            q=pts(4);d.line(q+[q[0]],fill=val,width=width,joint='curve')
        elif which=='triangle':
            q=pts(3);d.line(q+[q[0]],fill=val,width=width,joint='curve')
    if family=='mixed':
        for _ in range(int(rng.integers(2,5))):draw(FAMILIES[int(rng.integers(4))])
    else:draw(family)
    x=np.asarray(im.resize((16,16),Image.Resampling.BOX),dtype=np.float32)/255
    if stress:
        x=x.copy();i,j=rng.integers(0,14,2);x[i:i+3,j:j+3]=0;x=np.clip(x+rng.normal(0,.10,x.shape),0,1)
    return x.astype(np.float32).reshape(-1)

def shape_probes(seed):
    r=np.random.default_rng(seed+8000)
    refs=[(c,str(c),scene(r,f)) for c,f in enumerate(FAMILIES) for _ in range(16)]
    tests=[(c,str(c),s,scene(r,f,s=='stress')) for c,f in enumerate(FAMILIES) for s in STRESSES for _ in range(24)]
    return refs,tests

def measurements(net,refs,tests,dt,old=None):
    cent=centroids(refs,range(len(set(c for c,_,_ in refs))),lambda x:net.run(x,dt)[0])
    if old is None:old={k:v.copy() for k,v in cent.items()}
    raw=[]
    for c,ctx,s,x in tests:
        a,sp=net.run(x,dt)
        raw.append(dict(label=c,context=ctx,stress=s,input=x.tolist(),response=a.tolist(),spikes=np.argwhere(sp).tolist(),pred=predict(a,cent),frozen=predict(a,old)))
    metrics={}
    for s in STRESSES:
        rr=[r for r in raw if r['stress']==s];a=np.array([v['response'] for v in rr])
        metrics[s]=dict(correct=sum(v['pred']==v['label'] for v in rr),frozen=sum(v['frozen']==v['label'] for v in rr),total=len(rr),active=float(np.mean(a>0)),silent=sum(not any(v['response']) for v in rr))
    return metrics,raw,old,{str(k):v.tolist() for k,v in cent.items()}

def glyph_lesson(net,seed,dt,fontdir):
    batches,refs,tests=corpus(seed,fontdir);old=None;out=[]
    for stage,batch in enumerate(batches):
        for _,_,x in batch:net.run(x,dt,True)
        classes=tuple(range(stage+2));r=[x for x in refs if x[0] in classes]
        cent=centroids(r,classes,lambda x:net.run(x,dt)[0])
        if old is None:old={k:v.copy() for k,v in cent.items()}
        oldnew={**old,**({2:cent[2]} if stage else {})};raw=[]
        for s,rows in tests.items():
            for c,f,x in rows:
                if c not in classes:continue
                a,sp=net.run(x,dt);raw.append(dict(label=c,font=f,stress=s,input=x.tolist(),response=a.tolist(),spikes=np.argwhere(sp).tolist(),pred=predict(a,cent),frozen=predict(a,oldnew) if c<2 else None))
        metrics={}
        for s in STRESSES:
            rr=[v for v in raw if v['stress']==s];oo=[v for v in rr if v['label']<2]
            metrics[s]=dict(correct=sum(v['pred']==v['label'] for v in rr),total=len(rr),old=sum(v['frozen']==v['label'] for v in oo),old_total=len(oo),new=sum(v['label']==2 and v['pred']==2 for v in rr),new_total=sum(v['label']==2 for v in rr))
        out.append(dict(stage=stage,metrics=metrics,raw=raw,state=net.state()))
    return out

def trial(seed,mode,dt,fontdir):
    net=VisualNet(seed,'local-inhibit')
    naive=deepcopy(net);refs,tests=shape_probes(seed)
    _,grefs,gtests=corpus(seed,fontdir)
    gt=[(c,f,s,x) for s,rows in gtests.items() for c,f,x in rows]
    rng=np.random.default_rng(seed+6000);old=None;gold=None;checkpoints=[];inputs=[];spike_counts=[]
    for e in range(POINTS[-1]+1):
        if e in POINTS:
            m,raw,old,cent=measurements(net,refs,tests,dt,old)
            gm,graw,gold,gcent=measurements(net,grefs,gt,dt,gold)
            checkpoints.append(dict(experience=e,shape=m,glyph=gm,tuning=tuning(net,dt),state=net.state(),shape_raw=raw,glyph_raw=graw,shape_centroids=cent,glyph_centroids=gcent))
        if e==POINTS[-1]:break
        x=scene(rng);a,sp=net.run(x,dt,mode=='plastic');inputs.append(x);spike_counts.append(a)
    # Independent copy for the same letter curriculum; neither lesson feeds the long visual stream.
    lesson=glyph_lesson(deepcopy(net),seed,dt,fontdir)
    return dict(seed=seed,mode=mode,dt=dt,checkpoints=checkpoints,lesson=lesson,training_inputs=np.asarray(inputs,dtype=np.float32),training_response=np.asarray(spike_counts,dtype=np.uint16))

