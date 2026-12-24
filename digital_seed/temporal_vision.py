"""Matched ordered and permuted sensory streams. No identity enters the learner."""
import numpy as np
from PIL import Image,ImageDraw
from .vision_accel import FastVisualNet
from .vision import tuning
from .visual_experience import shape_probes,measurements,glyph_lesson
from .glyphs import corpus
from copy import deepcopy
SEEDS=(20270331,20270332)
POINTS=(0,4096,16384,65536)
MODES=('ordered','shuffled')
BLOCK=4096
FAMILIES=('line','ellipse','square','triangle')

def trajectory(rng,frames=16):
    # Environmental rendering only. Continuous translation, rotation, scale and occlusion.
    which=int(rng.integers(4));cx,cy=rng.uniform(18,46,2);vx,vy=rng.uniform(-16,16,2)
    base=rng.uniform(8,18);delta=rng.uniform(-5,5);theta=rng.uniform(0,2*np.pi);omega=rng.uniform(-2,2)
    width=int(rng.integers(2,6));ink=int(rng.integers(195,256));out=[]
    for i in range(frames):
        u=i/(frames-1);x=cx+vx*(u-.5);y=cy+vy*(u-.5);radius=base+delta*(u-.5);ang=theta+omega*(u-.5)
        im=Image.new('L',(64,64));d=ImageDraw.Draw(im)
        pts=lambda n:[(float(x+radius*np.cos(ang+2*np.pi*j/n)),float(y+radius*np.sin(ang+2*np.pi*j/n))) for j in range(n)]
        if which==0:d.line(pts(2),fill=ink,width=width)
        elif which==1:
            pts2=[(x+radius*np.cos(a)*np.cos(ang)-.65*radius*np.sin(a)*np.sin(ang),y+radius*np.cos(a)*np.sin(ang)+.65*radius*np.sin(a)*np.cos(ang)) for a in np.linspace(0,2*np.pi,40)]
            d.line(pts2,fill=ink,width=width)
        else:
            q=pts(4 if which==2 else 3);d.line(q+[q[0]],fill=ink,width=width,joint='curve')
        if 5<=i<=10:
            oc=x-15+5*(i-5);d.rectangle((oc,y-8,oc+6,y+8),fill=0)
        out.append((np.asarray(im.resize((16,16),Image.Resampling.BOX),dtype=np.float32)/255).reshape(-1))
    return np.asarray(out),which

def stream_block(seed,b):
    rng=np.random.default_rng(seed+6000+b)
    x=np.concatenate([trajectory(rng)[0] for _ in range(BLOCK//16)])
    perm=np.random.default_rng(seed+12000+b).permutation(BLOCK)
    return x,perm

def object_probes(seed):
    rng=np.random.default_rng(seed+23000)
    groups=[trajectory(rng) for _ in range(48)]
    return groups

def stability(net,groups,dt):
    # Compare within-trajectory distant endpoints to unrelated and same-family distractors.
    a=np.array([[net.run(x,dt)[0] for x in g[0][[0,5,10,15]]] for g in groups])
    def cos(x,y):
        z=np.linalg.norm(x)*np.linalg.norm(y);return float(x@y/z) if z else 0.
    same=[];diff=[];hard=[]
    for i,g in enumerate(groups):
        j=(i+1)%len(groups);k=next(k for k,h in enumerate(groups) if k!=i and h[1]==g[1])
        same.append(cos(a[i,0],a[i,3]));diff.append(cos(a[i,0],a[j,3]));hard.append(cos(a[i,0],a[k,3]))
    return dict(same=float(np.mean(same)),different=float(np.mean(diff)),same_family=float(np.mean(hard)),margin=float(np.mean(np.array(same)-hard)),responses=a.tolist(),families=[g[1] for g in groups],inputs=[g[0][[0,5,10,15]].tolist() for g in groups])

def trial(seed,mode,dt,fontdir,out):
    net=FastVisualNet(seed);refs,tests=shape_probes(seed);groups=object_probes(seed)
    _,gr,gt=corpus(seed,fontdir);gt=[(c,f,s,x) for s,rr in gt.items() for c,f,x in rr]
    old=None;gold=None;results=[];counts=[];hashes=[]
    def checkpoint(n):
        nonlocal old,gold
        m,raw,old,cent=measurements(net,refs,tests,dt,old)
        gm,graw,gold,gcent=measurements(net,gr,gt,dt,gold)
        z=dict(experience=n,shape=m,glyph=gm,stability=stability(net,groups,dt),tuning=tuning(net,dt),state=net.state(),shape_raw=raw,glyph_raw=graw,shape_centroids=cent,glyph_centroids=gcent)
        results.append(z);print(seed,mode,n,m['clean']['correct'],gm['clean']['correct'],z['stability']['margin'],flush=True)
        # Durable partial checkpoints; all are retained, even if interrupted.
        import json
        (out/f'{seed}-{mode}-{dt}-checkpoint-{n}.json').write_text(json.dumps(z,allow_nan=False,separators=(',',':')),encoding='utf8')
    checkpoint(0)
    for b in range(POINTS[-1]//BLOCK):
        x,perm=stream_block(seed,b);order=np.arange(BLOCK) if mode=='ordered' else perm
        import hashlib
        hashes.append(hashlib.sha256(x.tobytes()).hexdigest())
        for i in order:
            a,_=net.run(x[i],dt,True);counts.append(a.astype(np.uint16))
        np.savez_compressed(out/f'{seed}-{mode}-{dt}-block-{b:02}.npz',input_digest=np.array(hashes[-1]),order=order,responses=np.asarray(counts[-BLOCK:]))
        n=(b+1)*BLOCK
        if n in POINTS:checkpoint(n)
    # Explicit later glyph learning test for transfer.
    lesson=glyph_lesson(deepcopy(net),seed,dt,fontdir)
    return dict(seed=seed,mode=mode,dt=dt,stream_sha256=hashes,checkpoints=[dict(experience=s['experience'],shape=s['shape'],glyph=s['glyph'],stability={k:s['stability'][k] for k in ('same','different','same_family','margin')},tuning={k:s['tuning'][k] for k in ('responsive','selective','mean_osi')}) for s in results],lesson=lesson)

