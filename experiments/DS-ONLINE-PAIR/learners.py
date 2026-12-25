"""Bounded online learners. No evaluator metadata in predict/observe."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import copy
import hashlib
import importlib.util
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
HISTDIR = ROOT / "experiments/DS-EXPOSURE-FRONTIER"
spec = importlib.util.spec_from_file_location("pair_historical_models", HISTDIR / "models.py")
historical = importlib.util.module_from_spec(spec)
spec.loader.exec_module(historical)
MAX = 2**31-1
I = np.eye(32)

def sym(a):
    return (a+a.T)*.5

def finite(a):
    if not np.all(np.isfinite(a)):
        raise FloatingPointError("nonfinite state")
    return a

def increment(n):
    if n >= MAX:
        raise OverflowError("counter exhausted")
    return n+1

class Moments:
    def __init__(self, d):
        self.n=0
        self.s=np.zeros(d)
        self.q=0.
        self.M=np.zeros((d,d))
        self.v=np.zeros(d)
        self.cache=None
    def add(self,x,y,sign=1):
        self.n=increment(self.n) if sign==1 else self.n-1
        self.s += sign*x
        self.q = float(self.q + sign*y)
        self.M += sign*np.outer(x,x)
        self.v += sign*x*y
        self.cache=None
    def score(self,x,B,lam=1.,token=None):
        if not self.n:
            return 1.
        key=(lam,token)
        if self.cache is None or self.cache[0]!=key:
            g=sym(self.M-np.outer(self.s,self.s)/self.n)
            h=self.v-self.s*(self.q/self.n)
            A=sym(B.T@g@B)+lam*np.eye(B.shape[1])
            finite(A)
            cond=np.linalg.cond(A)
            if not np.isfinite(cond) or cond>1e14:
                raise FloatingPointError("ill-conditioned ridge")
            w=finite(B@np.linalg.solve(A,B.T@h))
            c=self.q/self.n-self.s@w/self.n
            self.cache=(key,w,c)
        return float(finite(x@self.cache[1]+self.cache[2]))

class Basis:
    def __init__(self):
        self.n=0
        self.C=np.zeros((32,32))
        self.T=np.zeros((32,32))
        self.B=I[:,:6].copy()
    def add(self,a,b):
        self.n=increment(self.n)
        self.C+=.5*(np.outer(a,a)+np.outer(b,b))
        self.T+=.5*(np.outer(a,b)+np.outer(b,a))
        if self.n%16==0:
            e,v=np.linalg.eigh(sym(self.C/self.n))
            W=(v*(np.maximum(e,0)+.1)**-.5)@v.T
            _,v=np.linalg.eigh(sym(W@(self.T/self.n)@W))
            self.B=finite(W@v[:,-6:])
            return True
        return False

class Linear:
    def __init__(self, mode, view, seed):
        self.mode,self.view=mode,view
        self.basis=Basis() if mode.startswith("r6") else None
        self.m=Moments(64 if view=="ab" else 32)
        self.rng=np.random.default_rng(np.random.SeedSequence([seed,30]))
        self.labels=0
        self.x=np.zeros((512,32)) if mode.endswith("res") or mode=="r6native" else None
        self.y=np.zeros(512) if self.x is not None else None
    def feature(self,a,b):
        return b if self.view in ("b","half") else (a+b)*.5 if self.view=="m" else np.concatenate((a,b))
    def score(self,a,b,diagnostic=None):
        B=self.basis.B if self.basis else np.eye(len(self.m.s))
        token=self.basis.n if self.basis else 0
        lam=1.
        if diagnostic in ("scaled","scaled_u"):
            lam=self.m.n/min(self.m.n,512) if self.m.n else 1.
        if diagnostic in ("u","scaled_u"):
            B=np.linalg.qr(B,mode="reduced")[0]
        # Diagnostics must never replace the primary cache.
        m=copy.copy(self.m) if diagnostic else self.m
        if diagnostic:
            m.cache=None
        return m.score(self.feature(a,b),B,lam,(token,diagnostic))
    def predict(self,a,b):
        return 1 if self.score(a,b)>=0 else -1
    def observe(self,a,b,y):
        if self.basis and self.basis.add(a,b):
            self.m.cache=None
        self.labels=increment(self.labels)
        x=self.feature(a,b)
        if self.x is not None:
            if self.m.n<512:
                idx=self.m.n
            else:
                idx=int(self.rng.integers(self.labels))
                if idx>=512:
                    return
                self.m.add(self.x[idx],self.y[idx],-1)
            self.x[idx],self.y[idx]=x,y
        self.m.add(x,y)

class Net:
    def __init__(self,kind,view,seed):
        self.view=view
        with torch.random.fork_rng(devices=[]):
            self.obj=historical.Neural(kind,seed)
        self.n=0
    def frames(self,a,b):
        m=(a+b)*.5
        return (b,b) if self.view=="bb" else (m,m) if self.view=="mm" else (a,b)
    def predict(self,a,b):
        return 1 if not self.n else self.obj.predict(*self.frames(a,b))
    def observe(self,a,b,y):
        self.n=increment(self.n)
        self.obj.observe(*self.frames(a,b),y)

def configure():
    historical.configure()

class Models:
    def __init__(self,seed):
        self.items={}
        for mode in ("r6native","r6cum","rawcum","rawres"):
            for view in ("b","m"):
                self.items[mode+"_"+view]=Linear(mode,view,seed)
        self.items["rawcum_ab"]=Linear("rawcum","ab",seed)
        self.items["rawcum_half"]=Linear("rawcum","half",seed)
        for kind in ("gru","transformer"):
            for view in ("bb","mm","ab"):
                self.items[kind+"_"+view]=Net(kind,view,seed)
    def predict(self,a,b,half):
        return {k: v.predict(half,half) if k=="rawcum_half" else v.predict(a,b)
                for k,v in self.items.items()}
    def observe(self,a,b,y,half):
        for k,v in self.items.items():
            v.observe(half,half,y) if k=="rawcum_half" else v.observe(a,b,y)

