"""Checksummed local checkpoints. Load only trusted files produced by this program."""
import copy
import hashlib
import os
import pickle
from pathlib import Path
import numpy as np
import torch
from learners import Linear, Net, Models, MAX

VERSION=1

def model_state(models):
    out={}
    for name,obj in models.items.items():
        if isinstance(obj,Linear):
            s=copy.deepcopy(vars(obj))
            s["rng"]=copy.deepcopy(obj.rng.bit_generator.state)
            s["basis"]=None if obj.basis is None else copy.deepcopy(vars(obj.basis))
            s["m"]=copy.deepcopy(vars(obj.m))
            s["m"]["cache"]=None
        else:
            s={"view":obj.view,"n":obj.n,"neural":copy.deepcopy(obj.obj.state())}
        out[name]=s
    return out

def checked(template,value):
    if isinstance(template,np.ndarray):
        if not isinstance(value,np.ndarray) or value.shape!=template.shape or value.dtype!=template.dtype:
            raise ValueError("array shape or dtype")
        if not np.all(np.isfinite(value)):
            raise ValueError("nonfinite array")
    elif isinstance(template,dict):
        if not isinstance(value,dict) or set(template)!=set(value):
            raise ValueError("state fields")
        for k in template:
            checked(template[k],value[k])
    elif isinstance(template,np.random.Generator):
        if not isinstance(value,np.random.Generator) or type(template.bit_generator)!=type(value.bit_generator):
            raise ValueError("generator type")
    elif type(template)!=type(value):
        raise ValueError("state type")

def load_models(models,state):
    if set(state)!=set(models.items):
        raise ValueError("method set")
    for name,obj in models.items.items():
        s=state[name]
        if isinstance(obj,Linear):
            if set(s)!=set(vars(obj)) or s["mode"]!=obj.mode or s["view"]!=obj.view:
                raise ValueError("linear identity")
            checked(vars(obj.m),s["m"])
            if s["m"]["cache"] is not None or not 0<=s["m"]["n"]<=s["labels"]<=MAX:
                raise ValueError("moment count")
            for k in ("x","y"):
                checked(getattr(obj,k),s[k])
            if obj.basis is None:
                if s["basis"] is not None: raise ValueError("unexpected basis")
            else:
                checked(vars(obj.basis),s["basis"])
                if s["basis"]["n"]!=s["labels"]: raise ValueError("basis count")
                vars(obj.basis).update(s["basis"])
            vars(obj.m).update(s["m"])
            obj.rng.bit_generator.state=s["rng"]
            obj.labels=s["labels"]
        else:
            if set(s)!={"view","n","neural"} or s["view"]!=obj.view or not 0<=s["n"]<=MAX:
                raise ValueError("network identity")
            if s["neural"]["updates"]!=s["n"]: raise ValueError("network count")
            obj.obj.load(s["neural"])
            obj.n=s["n"]

def save(path,models,stream,half_rng,registration):
    body=pickle.dumps({"version":VERSION,"registration":registration,
        "models":model_state(models),"stream":copy.deepcopy(vars(stream)),
        "half_rng":copy.deepcopy(half_rng.bit_generator.state),
        "torch_rng":torch.get_rng_state()},protocol=5)
    envelope=pickle.dumps((hashlib.sha256(body).hexdigest(),body),protocol=5)
    p=Path(path)
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_bytes(envelope)
    os.replace(tmp,p)
    return len(envelope)

def load(path,models,stream,half_rng,registration):
    digest,body=pickle.loads(Path(path).read_bytes())
    if hashlib.sha256(body).hexdigest()!=digest: raise ValueError("checksum")
    s=pickle.loads(body)
    if set(s)!={"version","registration","models","stream","half_rng","torch_rng"} or s["version"]!=VERSION or s["registration"]!=registration:
        raise ValueError("checkpoint identity")
    if s["stream"].get("seed")!=stream.seed or not 0<=s["stream"]["pos"]<=10000:
        raise ValueError("stream identity")
    if set(s["stream"])!=set(vars(stream)): raise ValueError("stream fields")
    for k,v in vars(stream).items():
        if isinstance(v,(np.ndarray,np.random.Generator)): checked(v,s["stream"][k])
    if len(s["stream"].get("prefix_keys",[]))>1000: raise ValueError("stream bound")
    load_models(models,s["models"])
    vars(stream).update(s["stream"])
    half_rng.bit_generator.state=s["half_rng"]
    torch.set_rng_state(s["torch_rng"])

