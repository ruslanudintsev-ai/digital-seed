"""Local retinotopic circuit; no glyph or orientation labels enter the learner."""
import numpy as np
from PIL import Image,ImageDraw
from .glyphs import NPIX,NOUT,corpus,centroids,STRESSES
from .scale_learning import predict
MODES=('diffuse-fixed','local-fixed','local-hebb','local-inhibit','local-adapt')
SEEDS=(20270311,20270312,20270313,20270314)
FANIN=24
LATERAL=8

class VisualNet:
    def __init__(self,seed,mode):
        assert mode in MODES
        rng=np.random.default_rng(seed+1001);self.mode=mode
        self.centers=np.array([(2*y+1,x) for y in range(8) for x in range(16)])
        pixels=np.array([(y,x) for y in range(16) for x in range(16)])
        self.inputs=np.zeros((NOUT,FANIN),np.int64)
        self.nbr=np.zeros((NOUT,LATERAL),np.int64)
        for j,pos in enumerate(self.centers):
            dist=np.sum((pixels-pos)**2,axis=1)
            pool=np.argsort(dist,kind='stable')[:49] if mode!='diffuse-fixed' else np.arange(NPIX)
            self.inputs[j]=rng.choice(pool,FANIN,replace=False)
            dist2=np.sum((self.centers-pos)**2,axis=1);dist2[j]=999
            self.nbr[j]=np.argsort(dist2,kind='stable')[:LATERAL]
        self.w=rng.uniform(.5,1.5,(NOUT,FANIN)).astype(np.float32)
        self.w/=self.w.sum(axis=1,keepdims=True)
        self.theta=np.zeros(NOUT,np.float32)
        self.meta=np.zeros_like(self.w)
        self.phase=np.random.default_rng(seed+1002).uniform(0,.9,NPIX).astype(np.float32)
        self.inhibit=mode in ('local-inhibit','local-adapt')
        self.plastic=mode not in ('diffuse-fixed','local-fixed')
    def run(self,x,dt=1.,learn=False):
        if x.shape!=(NPIX,):raise ValueError('raster')
        T=round(100/dt);pre=np.zeros((T,NPIX),np.float32);v=self.phase.copy()
        ref=np.zeros(NPIX,np.int16);a=np.exp(-dt/20);b=np.exp(-dt/8);bi=np.exp(-dt/12)
        for t in range(T):
            v=v*a+(1-a)*x*(2.7 if t*dt<60 else 0)
            v[ref>0]=0;np.maximum(ref-1,0,out=ref);f=v>=1;pre[t]=f;v[f]=0;ref[f]=max(1,round(2/dt))
        drive=(pre[:,self.inputs]*self.w[None,:,:]).sum(axis=2)*28.
        v=np.zeros(NOUT,np.float32);cur=np.zeros_like(v);inh=np.zeros_like(v);ref=np.zeros(NOUT,np.int16)
        post=np.zeros((T,NOUT),np.float32)
        for t in range(1,T):
            cur=cur*b+drive[t-1]
            if self.inhibit:inh=inh*bi+2.2*post[t-1,self.nbr].sum(axis=1)
            v=v*a+(1-a)*(cur-inh);v[ref>0]=0;np.maximum(ref-1,0,out=ref)
            fire=v>=1+self.theta;post[t]=fire;v[fire]=0;ref[fire]=max(1,round(2/dt))
        if learn and self.plastic:
            # Fixed local scales, no class labels or population error gradients.
            p=np.clip(pre.sum(axis=0)[self.inputs]/4,0,1)
            z=np.clip(post.sum(axis=0)/4,0,1)
            self.w+=.035/(1+2*self.meta)*z[:,None]*(p-4*self.w)
            self.w=np.maximum(self.w,1e-5);self.w/=self.w.sum(axis=1,keepdims=True)
            self.meta=np.minimum(2,.985*self.meta+.05*z[:,None]*p)
            if self.mode=='local-adapt':
                self.theta=np.clip(.995*self.theta+.07*(post.sum(axis=0)-1.5),0,3)
        return post.sum(axis=0),post
    def state(self):
        return dict(w=self.w.tolist(),theta=self.theta.tolist(),meta=self.meta.tolist(),inputs=self.inputs.tolist(),nbr=self.nbr.tolist())
    @property
    def edges(self):return self.inputs.size+self.nbr.size

def line_probe(theta,offset=0):
    # Evaluator-only: global stripes through full field at eight orientations,
    # offset is a phase shift; not an input during weight updates.
    y,x=np.mgrid[:64,:64];rad=theta*np.pi/180
    s=(x-31.5)*np.cos(rad)+(y-31.5)*np.sin(rad)
    a=(np.abs((s+offset+8)%16-8)<2.2).astype(np.uint8)*255
    return (np.asarray(Image.fromarray(a).resize((16,16),Image.Resampling.BOX),dtype=np.float32)/255).reshape(-1)

def tuning(net,dt):
    angles=np.arange(0,180,22.5)
    rs=np.array([[net.run(line_probe(a,o),dt)[0] for o in (0,4,8,12)] for a in angles])
    rates=rs.mean(axis=1);den=rates.sum(axis=0)
    osi=np.abs((rates*np.exp(2j*np.deg2rad(angles))[:,None]).sum(axis=0))/np.maximum(den,1e-9)
    responsive=den>=4
    return dict(rates=rates.tolist(),raw=rs.tolist(),osi=osi.tolist(),responsive=int(responsive.sum()),selective=int(((osi>=.35)&responsive).sum()),mean_osi=float(osi[responsive].mean()) if responsive.any() else 0.)

def trial(seed,mode,dt,fontdir):
    batches,refs,tests=corpus(seed,fontdir);net=VisualNet(seed,mode);old=None;stages=[];training=[]
    initial=net.state();before=tuning(net,dt)
    for stage,batch in enumerate(batches):
        for _,_,x in batch:
            a,sp=net.run(x,dt,True);training.append(dict(input=x.tolist(),response=a.tolist(),spikes=np.argwhere(sp).tolist()))
        classes=tuple(range(stage+2));cent=centroids(refs,classes,lambda x:net.run(x,dt)[0])
        if stage==0:old={k:v.copy() for k,v in cent.items()}
        oldnew={**old,**({2:cent[2]} if stage else {})};raw=[];metrics={}
        for stress,rows in tests.items():
            for c,font,x in rows:
                if c not in classes:continue
                a,sp=net.run(x,dt);raw.append(dict(label=c,font=font,stress=stress,input=x.tolist(),response=a.tolist(),spikes=np.argwhere(sp).tolist(),pred=predict(a,cent),frozen=predict(a,oldnew) if c<2 else None))
            rr=[r for r in raw if r['stress']==stress];o=[r for r in rr if r['label']<2];new=[r for r in rr if r['label']==2]
            metrics[stress]=dict(correct=sum(r['pred']==r['label'] for r in rr),total=len(rr),old=sum(r['frozen']==r['label'] for r in o),old_total=len(o),new=sum(r['pred']==2 for r in new),new_total=len(new),silent=sum(not any(r['response']) for r in rr),active=float(np.mean(np.array([r['response'] for r in rr])>0)))
        stages.append(dict(stage=stage,metrics=metrics,tuning=tuning(net,dt),state=net.state(),raw=raw,edges=net.edges,centroids={str(k):v.tolist() for k,v in cent.items()}))
    return dict(seed=seed,mode=mode,dt=dt,initial=initial,initial_tuning=before,training=training,stages=stages)

