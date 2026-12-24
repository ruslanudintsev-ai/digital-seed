"""Continuous recurrent extension: no episode resets during training, no stored replay cues."""
import numpy as np
from numba import njit
from .context_stability import P,H,N,Stable
from .context_sequence import choose
SEEDS=tuple(range(20270651,20270663))
MODES=('continuous','rest_frozen','rest_plastic','rest_no_noise')
GAPS=(25.,30.,40.,50.,55.)

@njit(cache=True,fastmath=False)
def stream(x,noise,mask,wi,wo,wr,theta,dt):
    T=len(x);sp=np.zeros((T,N),np.uint8)
    tr=np.zeros(P,np.float32);elig=np.zeros(H,np.float32);ht=np.zeros(H,np.float32)
    v=np.zeros(N,np.float32);r=np.zeros(N,np.int16);cur=np.zeros(P,np.float32)
    ring=np.zeros((round(35/dt)+1,H),np.float32)
    a=np.exp(-dt/12);b=np.exp(-dt/6);d=np.exp(-dt/75);e=np.exp(-dt/40);hdec=np.exp(-dt/20)
    prev=np.zeros(H,np.float32)
    for t in range(T):
        arr=ring[t%len(ring)].copy();ring[t%len(ring)]=0;tr*=d;elig*=e;ht*=hdec
        for j in range(P):
            drive=np.float32(0)
            for h in range(H):drive+=wo[j,h]*arr[h]
            cur[j]=cur[j]*b+drive;v[j]=v[j]*a+(1-a)*(cur[j]+x[t,j])
            if r[j]>0:v[j]=0;r[j]-=1
            if v[j]>=1:sp[t,j]=1;v[j]=0;r[j]=round(8/dt)
        for h in range(H):
            drive=noise[t,h]
            for k in range(H):drive+=wr[h,k]*prev[k]
            for j in range(P):
                if sp[t,j] and x[t,j]>0:
                    residual=np.float32(0)
                    for i in range(P):
                        if i!=j:residual+=wi[h,i]*tr[i]
                    drive+=wi[h,j]*residual
            v[P+h]=v[P+h]*a+drive
            if r[P+h]>0:v[P+h]=0;r[P+h]-=1
        win=-1;best=0.
        for h in range(H):
            margin=v[P+h]-(.7+theta[h])
            if r[P+h]==0 and margin>best:best=margin;win=h
        for h in range(H):
            if h==win:sp[t,P+h]=1;v[P+h]=0;r[P+h]=round(8/dt)
            elif win>=0:v[P+h]=max(0.,v[P+h]-1.2)
        if mask[t]:
            for j in range(P):
                for h in range(H):
                    if sp[t,j]:wo[j,h]=min(5.,max(0.,wo[j,h]+.10*elig[h]*(5-wo[j,h])))
                    elif arr[h]:wo[j,h]=max(0.,wo[j,h]-.001*wo[j,h])
            # All hidden contacts use the same local bounded timing rule.
            for j in range(H):
                for i in range(H):
                    if i!=j:
                        plus=sp[t,P+j]*ht[i];minus=sp[t,P+i]*ht[j]
                        wr[j,i]=min(.35,max(0.,wr[j,i]+.002*(plus*(.35-wr[j,i])-.75*minus*wr[j,i])))
        for j in range(P):
            if sp[t,j] and x[t,j]>0:tr[j]=1
        for h in range(H):
            prev[h]=sp[t,P+h];ht[h]+=prev[h];elig[h]+=prev[h]
        ring[(t+round(35/dt))%len(ring)]+=prev
    return sp

def make_schedule(seed,mode,dt=1.):
    rng=np.random.default_rng(seed);p=rng.permutation(P)
    g=[(p[0],p[1],p[2]),(p[0],p[3],p[4]),(p[5],p[1],p[4]),(p[5],p[3],p[2])]
    seq=[a for a in g for _ in range(128)];rng.shuffle(seq)
    gaps=rng.choice((35,40,45),len(seq));block=round(250/dt);blank=round(1000/dt)
    x=np.zeros((len(seq)*block+16*blank,P),np.float32);mask=np.ones(len(x),np.uint8)
    rests=[];stim=[];pos=0
    # Internal stochastic activity is independent from stimulus identities.
    noise=(rng.random((len(x),H))<.002*dt).astype(np.float32)*.8
    for k,((a,b,c),gap) in enumerate(zip(seq,gaps)):
        for d,j in ((0,a),(gap,b),(2*gap,c)):
            start=pos+round(d/dt);x[start:start+round(5/dt),j]=8
        stim.append((pos,pos+block))
        pos+=block
        if mode!='continuous' and (k+1)%32==0:
            rests.append((pos,pos+blank));pos+=blank
    if mode=='continuous':
        for _ in range(16):rests.append((pos,pos+blank));pos+=blank
    for l,h in rests:
        if mode in ('rest_frozen','continuous'):mask[l:h]=0
        if mode=='rest_no_noise':noise[l:h]=0
    assert pos==len(x)
    return x,noise,mask,g,rests,stim

def trial(seed,mode,dt):
    x,noise,mask,g,rests,stim=make_schedule(seed,mode,dt)
    n=Stable(seed,'threshold');rng=np.random.default_rng(seed+9001)
    wr=rng.uniform(.015,.06,(H,H)).astype(np.float32);np.fill_diagonal(wr,0)
    before=wr.copy()
    def evaluate():
        raw=[];ports=np.unique([z[2] for z in g])
        for gap in GAPS:
            for a,b,c in g:
                for kind,seq in [('both',[(0,a),(gap,b)]),('first',[(0,a)]),('middle',[(gap,b)])]:
                    q=np.zeros((round(250/dt),P),np.float32)
                    for t,j in seq:q[round(t/dt):round(t/dt)+round(5/dt),j]=8
                    s=stream(q,np.zeros((len(q),H),np.float32),np.zeros(len(q),np.uint8),n.wi,n.wo,wr,n.theta,dt)
                    lo=gap+15;hi=2*gap+30;pr=choose(s,ports,dt,lo,hi);early=bool(s[:round(lo/dt),ports].any())
                    raw.append(dict(kind=kind,a=int(a),b=int(b),c=int(c),gap=gap,pred=int(pr),early=early,spikes=np.argwhere(s).tolist()))
        return raw
    initial=evaluate()
    s=stream(x,noise,mask,n.wi,n.wo,wr,n.theta,dt)
    after=evaluate()
    # Compare rest-window pairs of hidden spikes with immediately preceding
    # experienced hidden patterns vs a fixed permutation of hidden labels.
    # No pattern information is ever fed back to stream.
    patterns={}
    for a,b,c in g:patterns[(int(a),int(b))]=[]
    for l,h in stim:
        events=np.argwhere(np.diff(np.pad(x[l:h],((1,0),(0,0))),axis=0)>0)
        a,b=map(int,events[:2,1]);t=int(events[1,0]);pat=(s[l+t:l+t+round(15/dt),P:].sum(axis=0)>0)
        patterns[(a,b)].append(pat)
    templates=np.array([np.mean(v,axis=0)>=.25 for v in patterns.values()])
    rng=np.random.default_rng(seed+6001);permuted=templates[:,rng.permutation(H)]
    rest_events=0;wins=[];null=[];rest_spikes=[]
    width=round(15/dt)
    for l,h in rests:
        rest_spikes.append(np.argwhere(s[l:h]).tolist())
        for t in range(l,h-width+1,width):
            v=s[t:t+width,P:].sum(axis=0)>0
            if not v.any():continue
            rest_events+=1
            def similarity(templates):
                return max((np.logical_and(v,z).sum()/max(1,np.logical_or(v,z).sum()) for z in templates),default=0.)
            wins.append(float(similarity(templates)));null.append(float(similarity(permuted)))
    return dict(seed=seed,mode=mode,dt=dt,initial=initial,after=after,rest_events=rest_events,rest_similarity=wins,shuffled_similarity=null,rest_spikes=rest_spikes,training_spikes=np.argwhere(s).tolist(),templates=templates.tolist(),recurrent_initial=before.tolist(),recurrent_final=wr.tolist(),wo=n.wo.tolist(),stimulus_count=len(stim),steps=len(x),noise_events=int(np.count_nonzero(noise)),rest_intervals=rests)

