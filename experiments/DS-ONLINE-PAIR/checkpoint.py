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
    elif isinstance(value,float) and not np.isfinite(value):
        raise ValueError("nonfinite scalar")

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
            expected=min(s["labels"],512) if obj.x is not None else s["labels"]
            if s["m"]["n"]!=expected: raise ValueError("moment capacity")
            for k in ("x","y"):
                checked(getattr(obj,k),s[k])
                setattr(obj,k,s[k])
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
            neural=s["neural"]
            template=obj.obj.net.state_dict()
            if set(neural["net"])!=set(template): raise ValueError("network fields")
            for k,v in neural["net"].items():
                t=template[k]
                if not isinstance(v,torch.Tensor) or v.shape!=t.shape or v.dtype!=t.dtype:
                    raise ValueError("network tensor")
                # The causal mask legitimately contains negative infinity.
                if k=="mask":
                    if not torch.equal(v,t): raise ValueError("network mask")
                elif not torch.isfinite(v).all(): raise ValueError("nonfinite network")
            groups=neural["opt"]["param_groups"]
            if groups!=obj.obj.opt.state_dict()["param_groups"]:
                raise ValueError("optimizer configuration")
            for slot in neural["opt"]["state"].values():
                if any(not isinstance(v,torch.Tensor) or not torch.isfinite(v).all()
                       for v in slot.values()):
                    raise ValueError("optimizer tensor")
                if slot["step"].shape!=torch.Size([]) or slot["step"].dtype!=torch.float32:
                    raise ValueError("optimizer step type")
                if float(slot["step"])!=s["n"]: raise ValueError("optimizer step")
            ids=neural["opt"]["param_groups"][0]["params"]
            for idx,param in zip(ids,obj.obj.net.parameters()):
                if s["n"]:
                    slot=neural["opt"]["state"][idx]
                    if any(slot[k].shape!=param.shape or slot[k].dtype!=param.dtype
                           for k in ("exp_avg","exp_avg_sq")):
                        raise ValueError("optimizer tensor shape or dtype")
            obj.obj.load(s["neural"])
            obj.n=s["n"]

def save(path,models,stream,half_rng,registration):
    if any((v.labels if isinstance(v,Linear) else v.n)!=stream.pos
           for v in models.items.values()):
        raise ValueError("stream and model counts differ")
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
        if isinstance(v,(np.ndarray,np.random.Generator,int,float)):
            checked(v,s["stream"][k])
    if len(s["stream"].get("prefix_keys",[]))>1000: raise ValueError("stream bound")
    def key_ok(key):
        return (isinstance(key,tuple) and 1<=len(key)<=3 and
                all(isinstance(p,tuple) and len(p)==2 and
                    all(type(v) is int for v in p) and 0<=p[0]<3 and 0<=p[1]<128
                    for p in key))
    if "prefix_keys" in s["stream"]:
        keys=s["stream"]["prefix_keys"]
        if not isinstance(keys,list) or not all(key_ok(k) for k in keys):
            raise ValueError("stream keys")
    if "early" in s["stream"]:
        early=s["stream"]["early"]
        if (not isinstance(early,dict) or set(early)!={1,2} or
            any(not isinstance(v,set) or len(v)>300 or not all(key_ok(k) for k in v)
                for v in early.values())): raise ValueError("early keys")
    checked(torch.get_rng_state().numpy(),s["torch_rng"].numpy())
    for name,obj in models.items.items():
        count=(s["models"][name]["labels"] if isinstance(obj,Linear)
               else s["models"][name]["n"])
        if count!=s["stream"]["pos"]: raise ValueError("stream and model counts differ")
    load_models(models,s["models"])
    vars(stream).update(s["stream"])
    half_rng.bit_generator.state=s["half_rng"]
    torch.set_rng_state(s["torch_rng"])

