"""Sparse recurrent LIF scalability benchmark: event-triggered synaptic transmission and STDP."""
import time,os,platform,json
import numpy as np
import psutil

def simulate(n,k=32,steps=120,seed=20261222,dt=1.,plastic=True):
    if n<2 or n>1_000_000 or not 1<=k<=min(64,n-1):raise ValueError('bounds')
    rng=np.random.default_rng(seed);proc=psutil.Process()
    before=proc.memory_info().rss
    started=time.perf_counter();cpu0=proc.cpu_times()
    # Fixed degree with cyclic offsets sampled without replacement per source.
    # Construction is blockwise to limit temporary allocations.
    to=np.empty((n,k),np.int32)
    offsets=rng.choice(n-1,k,replace=False)+1
    for lo in range(0,n,65536):
        hi=min(n,lo+65536);to[lo:hi]=(np.arange(lo,hi,dtype=np.int64)[:,None]+offsets)%n
    # Incoming transpose implicit: same offsets for every source, no duplicate edges.
    w=np.full((n,k),15.,np.float32)
    v=rng.uniform(-65,-51,n).astype(np.float32);cur=np.zeros(n,np.float32);trace=np.zeros(n,np.float32)
    refractory=np.zeros(n,np.int8);external=rng.uniform(155.,175.,n).astype(np.float32)
    delay=np.empty(0,np.int32);decay=np.float32(np.exp(-dt/20));syn_decay=np.float32(np.exp(-dt/5))
    a=np.float32(np.exp(-dt/20));spikes=events=updates=0;peak=proc.memory_info().rss;delta=0.
    init_s=time.perf_counter()-started;model_start=time.perf_counter()
    for _ in range(steps):
        cur*=syn_decay;trace*=decay
        if delay.size:
            ids=to[delay];values=w[delay]
            np.add.at(cur,ids.ravel(),values.ravel())
            events+=ids.size
            if plastic:
                new=np.maximum(1.,values-.04*trace[ids])
                updates+=int(np.count_nonzero(new!=values));delta+=float(np.abs(new-values).sum());w[delay]=new
        v[:]=-65+(v+65)*a+0.1*(external+cur)*(1-a)
        v[refractory>0]=-65
        np.maximum(refractory-1,0,out=refractory)
        fired=np.flatnonzero(v>=-50).astype(np.int32)
        spikes+=len(fired)
        if plastic and fired.size:
            # each post event touches its k incoming edges; local pre trace only
            src=(fired[:,None].astype(np.int64)-offsets)%n
            cols=np.broadcast_to(np.arange(k),(len(fired),k))
            old=w[src,cols];new=np.minimum(30.,old+.05*trace[src])
            updates+=int(np.count_nonzero(new!=old));delta+=float(np.abs(new-old).sum());w[src,cols]=new
        trace[fired]+=1;v[fired]=-65;refractory[fired]=2
        delay=fired
        peak=max(peak,proc.memory_info().rss)
        if not np.isfinite(v).all() or np.max(cur)>3000:raise ArithmeticError('safety bound')
    elapsed=time.perf_counter()-model_start;cpu1=proc.cpu_times()
    return dict(n=n,k=k,edges=n*k,dt_ms=dt,steps=steps,sim_ms=steps*dt,wall_s=elapsed,init_s=init_s,cpu_s=(cpu1.user+cpu1.system)-(cpu0.user+cpu0.system),
        cpu_percent_one_core=100*((cpu1.user+cpu1.system)-(cpu0.user+cpu0.system))/(elapsed+init_s),rss_before=before,rss_peak_sampled=peak,
        array_bytes=sum(x.nbytes for x in (to,w,v,cur,trace,refractory,external,offsets)),spikes=spikes,deliveries=events,changed_updates=updates,
        abs_update_pa=delta,weight_min=float(w.min()),weight_max=float(w.max()),weight_mean=float(w.mean()),real_seconds_per_sim_second=elapsed/(steps*dt/1000),gpu_used=False)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,required=True);p.add_argument('--k',type=int,default=32);p.add_argument('--steps',type=int,default=120);p.add_argument('--fixed',action='store_true');a=p.parse_args()
    print(json.dumps(simulate(a.n,a.k,a.steps,plastic=not a.fixed)),flush=True)
