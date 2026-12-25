"""Atomic local snapshots using JSON trees and numeric NPZ arrays, never pickle."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import numpy as np
import torch
from models import Models
from world import World


def pack(value):
    arrays = {}

    def visit(x):
        if isinstance(x, (np.ndarray, torch.Tensor)):
            a = x.detach().cpu().numpy().copy() if isinstance(x, torch.Tensor) else x.copy()
            if a.dtype.hasobject:
                raise ValueError("object array")
            name = "a" + str(len(arrays))
            arrays[name] = a
            return ["tensor" if isinstance(x, torch.Tensor) else "array", name]
        if isinstance(x, np.generic):
            return visit(x.item())
        if isinstance(x, dict):
            return ["dict", [[visit(k), visit(v)] for k, v in x.items()]]
        if isinstance(x, (tuple, list, set)):
            items = sorted(x) if isinstance(x, set) else x
            return [type(x).__name__, [visit(v) for v in items]]
        if x is None or isinstance(x, (str, int, float, bool)):
            return ["scalar", x]
        raise TypeError(type(x))

    return visit(value), arrays


def unpack(tree, arrays):
    used = set()

    def visit(node):
        if not isinstance(node, list) or len(node) != 2:
            raise ValueError("invalid node")
        tag, val = node
        if tag in ("array", "tensor"):
            if val in used or val not in arrays:
                raise ValueError("missing or repeated array")
            used.add(val)
            a = arrays[val].copy()
            return torch.from_numpy(a) if tag == "tensor" else a
        if tag == "dict":
            out = {}
            for k, v in val:
                key = visit(k)
                if key in out:
                    raise ValueError("duplicate key")
                out[key] = visit(v)
            return out
        if tag in ("tuple", "list", "set"):
            seq = [visit(v) for v in val]
            return tuple(seq) if tag == "tuple" else set(seq) if tag == "set" else seq
        if tag == "scalar" and (val is None or isinstance(val, (str, int, float, bool))):
            return val
        raise ValueError("invalid tag")

    result = visit(tree)
    if used != set(arrays):
        raise ValueError("unused arrays")
    return result


def fingerprint(tree, arrays):
    h = hashlib.sha256(json.dumps(tree, separators=(",", ":"), allow_nan=False).encode())
    for k, a in arrays.items():
        h.update(k.encode())
        h.update(a.dtype.str.encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def digest(value):
    return fingerprint(*pack(value))


def state(world, models):
    w = {k: (v.bit_generator.state if isinstance(v, np.random.Generator) else v)
         for k, v in vars(world).items()}
    return {"version": 1, "world": w, "models": models.state(), "torch_rng": torch.get_rng_state()}


def restore(s):
    if set(s) != {"version", "world", "models", "torch_rng"} or s["version"] != 1:
        raise ValueError("invalid snapshot schema")
    w = s["world"]
    world = World(w["seed"])
    if set(w) != set(vars(world)):
        raise ValueError("incomplete world")
    for k, old in vars(world).copy().items():
        if isinstance(old, np.random.Generator):
            old.bit_generator.state = w[k]
        else:
            if isinstance(old, np.ndarray) and old.shape != w[k].shape:
                raise ValueError("invalid world array")
            setattr(world, k, w[k])
    models = Models(world.seed)
    models.load(s["models"])
    torch.set_rng_state(s["torch_rng"])
    return world, models


def save(path, world, models):
    path = Path(path)
    tree, arrays = pack(state(world, models))
    meta = {"tree": tree, "sha256": fingerprint(tree, arrays)}
    encoded = np.frombuffer(json.dumps(meta, separators=(",", ":"), allow_nan=False).encode(), dtype=np.uint8)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez(f, metadata=encoded, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def load(path):
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(f["metadata"].tobytes())
        arrays = {k: f[k] for k in f.files if k != "metadata"}
    if fingerprint(meta["tree"], arrays) != meta["sha256"]:
        raise ValueError("snapshot digest mismatch")
    return restore(unpack(meta["tree"], arrays))


def advance(world, models):
    (_, first), _ = world.step()
    a, b, y, _, _ = first
    p = [models.predict(m, a, b) for m in models.models]
    for m in models.models:
        models.observe(m, a, b, y)
    return p, digest(state(world, models))

