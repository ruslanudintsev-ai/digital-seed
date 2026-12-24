"""Paired synthetic rank/SNR diagnostic. No private state."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[k]="1"
import sys
from pathlib import Path
import importlib.util
import hashlib
import json
import time
import pickle
import subprocess
import platform
import ctypes
import numpy as np
import psutil

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"experiments/DS-NIGHT-PARAMETER-SEARCH"))
import model as old
SEEDS=range(125100,125108)
METHODS=("nn","ridge","oracle_nn","oracle_ridge")
D=32
CPU=300
MEM=512*1024**2

def digest(b):
    return hashlib.sha256(b).hexdigest()

def source_hash(p):
    return digest(p.read_bytes().replace(b"\r\n",b"\n").lstrip(b"\xef\xbb\xbf"))

def rng(s,k):
    return np.random.default_rng(np.random.SeedSequence([s,k]))

def generate(seed,rank,sm,nm):
    # Shared full-dimensional draws keep latent labels, ordering and innovations paired.
    q,_=np.linalg.qr(rng(seed,10).normal(size=(D,D)))
    latent=rng(seed,11).normal(size=(28,D))[:,:rank]
    latent=latent/np.linalg.norm(latent,axis=1,keepdims=True)*np.sqrt(rank)
    bg=rng(seed,12).normal(size=(6,D))
    bg[:4]-=bg[:4].mean(axis=0)
    tilt=rng(seed,13).normal(size=(D,D))
    def matrices(r):
        s=q[:,:r]
        n=q[:,r:]+.65*s@tilt[:r,r:]/np.sqrt(D-r)
        sp=r*(1+.12**2)
        npow=1.8**2*np.mean(np.sum((bg[:4,r:]@n.T)**2,axis=1))+1.4**2*np.sum(n*n)
        return s,n,sp,npow
    s,n,sp,npow=matrices(rank)
    _,_,sp6,np6=matrices(6)
    a=np.sqrt(sp6/sp) if sm else 1.
    b=np.sqrt(np6/npow) if nm else 1.
    labels=np.empty(28,dtype=int)
    lab=rng(seed,502)
    for group in old.GROUPS:
        labels[list(group)]=lab.permutation(np.tile(np.arange(4),len(group)//4))
    order=rng(seed,503)
    sensor=rng(seed,20)
    def frame(i,bgindex,g):
        e=g.normal(size=D)
        f=g.normal(size=D)
        return a*s@(latent[i]+.12*e[:rank])+b*n@(1.8*bg[bgindex,rank:]+1.4*f[rank:])
    def pair(i,group,ordering,g):
        other=int(ordering.choice([v for v in group if v!=i]))
        left=other if ordering.random()<.5 else i
        return frame(left,int(g.integers(4)),g),frame(i,int(g.integers(4)),g)
    passive=[]
    po,pg=rng(seed,506),rng(seed,507)
    for _ in range(512):
        passive.append(pair(int(po.integers(28)),range(28),po,pg))
    phases=[]
    for group in old.GROUPS:
        rows=[]
        for _ in range(128):
            for v in order.permutation(group):
                i=int(v)
                rows.append((*pair(i,group,order,sensor),int(labels[i])))
        phases.append(rows)
    rows=[]
    for _ in range(128):
        for group in old.GROUPS[:2]:
            for v in order.permutation(group):
                i=int(v)
                rows.append((*pair(i,group,order,sensor),int(labels[i])))
    phases.append(rows)
    pr=rng(seed,504)
    probes=[[(frame(i,int(pr.integers(4,6)),pr),int(labels[i]))
              for i in group for _ in range(16)] for group in old.GROUPS]
    # Population over uniform causes, training backgrounds 0..3 and Gaussian innovations.
    # Signal/nuisance powers are squared Euclidean norms of the two additive terms.
    powers=dict(signal=float(a*a*sp),nuisance=float(b*b*npow),
        original_signal=float(sp),original_nuisance=float(npow),
        signal_scale=float(a),nuisance_scale=float(b))
        # Independent population Monte Carlo, never passed to learners.
    mc=rng(seed,900)
    idx=mc.integers(28,size=4096)
    bi=mc.integers(4,size=4096)
    ss=a*(latent[idx]+.12*mc.normal(size=(4096,rank)))@s.T
    nn=b*(1.8*bg[bi,rank:]+1.4*mc.normal(size=(4096,D-rank)))@n.T
    powers.update(empirical_signal=float(np.mean(np.sum(ss*ss,axis=1))),
        empirical_nuisance=float(np.mean(np.sum(nn*nn,axis=1))),
        empirical_cross=float(2*np.mean(np.sum(ss*nn,axis=1))))
    # Oracle uses the dual of the full mixing matrix, removing nuisance exactly.
    dual=np.linalg.inv(np.column_stack((s,n)))[:rank,:].T
    h=hashlib.sha256()
    for x,y in passive:
        h.update(x.tobytes()); h.update(y.tobytes())
    for phase in phases:
        for x,y,l in phase:
            h.update(x.tobytes()); h.update(y.tobytes()); h.update(bytes([l]))
    for group in probes:
        for x,l in group:
            h.update(x.tobytes()); h.update(bytes([l]))
    return (passive,phases,probes,h.hexdigest()),dual,powers

class Oracle(old.Learner):
    def __init__(self,config,dual):
        super().__init__(config)
        self.basis=dual.copy()
    def encode(self,x):
        return x@self.basis
    def observe(self,a,b,outcome=None):
        self.temporal=False
        try:
            return super().observe(a,b,outcome)
        finally:
            self.temporal=True

def run_life(seed,rank,sm,nm,birth,method):
    data,dual,powers=generate(seed,rank,sm,nm)
    config=(rank if method.startswith("oracle") else birth,.1,16,512,128,"temporal_ridge" if "ridge" in method else "temporal")
    original=old.Learner
    if method.startswith("oracle"):
        # Oracle dimension is privileged and equals true rank; birth is a matched output dimension.
        old.Learner=lambda cfg: Oracle(cfg,dual)
    try:
        row=old.life(seed,rank,config,data)
    finally:
        old.Learner=original
    row.update(signal_match=sm,nuisance_match=nm,birth=birth,method=method,powers=powers)
    return row


