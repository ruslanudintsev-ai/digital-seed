"""Post-run strict two-arm checkpoint adapter for synthetic continuation checks."""
import json
import os
from pathlib import Path
import tempfile
import numpy as np
import torch
import checkpoint
import checkpoint_strict as strict
from models import Models


def state(world, arms):
    s = checkpoint.state(world, arms[0])
    s["version"] = 2
    s["models"] = [m.state() for m in arms]
    return s


def validate(s):
    strict.require(set(s) == {"version", "world", "models", "torch_rng"} and s["version"] == 2,
                   "two-arm schema")
    expected = 2 if s["world"]["pos"] >= 1000 else 1
    strict.require(isinstance(s["models"], list) and len(s["models"]) == expected, "missing arm")
    for model in s["models"]:
        strict.validate({"version": 1, "world": s["world"], "models": model, "torch_rng": s["torch_rng"]})


def save(path, world, arms):
    s = state(world, arms)
    validate(s)
    tree, arrays = checkpoint.pack(s)
    meta = {"tree": tree, "sha256": checkpoint.fingerprint(tree, arrays)}
    encoded = np.frombuffer(json.dumps(meta, separators=(",", ":"), allow_nan=False).encode(), dtype=np.uint8)
    path = Path(path)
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
    strict.require(set(meta) == {"tree", "sha256"} and
                   checkpoint.fingerprint(meta["tree"], arrays) == meta["sha256"], "two-arm digest")
    s = checkpoint.unpack(meta["tree"], arrays)
    validate(s)
    first = {"version": 1, "world": s["world"], "models": s["models"][0], "torch_rng": s["torch_rng"]}
    world, model = checkpoint.restore(first)
    arms = [model]
    for value in s["models"][1:]:
        model = Models(world.seed)
        model.load(value)
        arms.append(model)
    torch.set_rng_state(s["torch_rng"])
    return world, arms


def advance(world, arms):
    streams = world.step()
    predictions = []
    for i, model in enumerate(arms):
        _, (a, b, y, _, _) = streams[i]
        p = [model.predict(m, a, b) for m in model.models]
        predictions.append(p)
        for m in model.models:
            model.observe(m, a, b, y)
    if world.pos == 1000:
        arms.append(arms[0].frozen())
    return predictions, checkpoint.digest(state(world, arms))
