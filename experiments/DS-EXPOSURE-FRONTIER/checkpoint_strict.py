"""Post-run strict checkpoint adapter. Registered learner and training code remain unchanged."""
import json
from pathlib import Path
import numpy as np
import torch
import checkpoint
from models import Models
from world import World


def require(ok, message):
    if not ok:
        raise ValueError(message)


def array_like(value, example, name):
    require(isinstance(value, type(example)) and value.shape == example.shape
            and value.dtype == example.dtype, "invalid array " + name)
    if isinstance(value, np.ndarray):
        require(np.isfinite(value).all(), "nonfinite array " + name)
    elif value.is_floating_point() and name != "mask":
        require(bool(torch.isfinite(value).all()), "nonfinite tensor " + name)


def rng_state(value, example):
    require(isinstance(value, dict) and set(value) == set(example), "incomplete RNG")
    require(value["bit_generator"] == example["bit_generator"], "wrong bit generator")
    require(set(value["state"]) == set(example["state"]), "incomplete RNG core")
    for v in [*value["state"].values(), value["has_uint32"], value["uinteger"]]:
        require(type(v) is int and v >= 0, "invalid RNG integer")
    g = np.random.default_rng()
    g.bit_generator.state = value


def valid_key(k, size):
    return (isinstance(k, tuple) and len(k) == size
            and all(isinstance(p, tuple) and len(p) == 2 and
                    type(p[0]) is int and type(p[1]) is int and 0 <= p[0] < 3
                    and 0 <= p[1] < 96 for p in k)
            and [p[0] for p in k] == sorted(set(p[0] for p in k)))


def validate(s):
    require(isinstance(s, dict) and set(s) == {"version", "world", "models", "torch_rng"}
            and s["version"] == 1, "snapshot schema")
    w = s["world"]
    require(type(w.get("seed")) is int and type(w.get("pos")) is int and w["pos"] >= 0,
            "world cursor")
    template = World(w["seed"])
    require(set(w) == set(vars(template)), "incomplete world")
    for k in ("q", "primitive", "w", "u"):
        array_like(w[k], getattr(template, k), k)
        require(np.array_equal(w[k], getattr(template, k)), "world seed mismatch " + k)
    for k in ("keys", "signs", "noise", "limited"):
        rng_state(w[k], getattr(template, k).bit_generator.state)
    prefix = w["prefix_keys"]
    require(isinstance(prefix, list) and len(prefix) == min(w["pos"], 1000), "prefix length")
    for i, k in enumerate(prefix, 1):
        require(valid_key(k, 1 if i <= 100 else 2 if i <= 300 else 3), "invalid prefix key")
    early = w["early"]
    require(isinstance(early, dict) and set(early) == {1, 2}, "incomplete early keys")
    for k, selected in ((1, prefix[:100]), (2, prefix[100:300])):
        require(isinstance(early[k], set) and early[k] == set(selected), "early key mismatch")
    # Constructing a reference model must leave the caller's RNG untouched.
    with torch.random.fork_rng(devices=[]):
        reference = Models(w["seed"])
    base = reference.state()
    models = s["models"]
    require(isinstance(models, dict) and set(models) == set(base), "missing model")
    n = w["pos"]
    for name in ("r6", "ridge"):
        value, ref = models[name], base[name]
        required = set(ref)
        if name == "r6" and n >= 2:
            required.add("bias")
        require(set(value) == required, "incomplete " + name)
        for k, example in ref.items():
            if isinstance(example, np.ndarray):
                array_like(value[k], example, name+"/"+k)
        if name == "r6":
            rng_state(value["rng"], ref["rng"])
            require(value["method"] == "r6" and value["temporal"] is True and value["window"] is None,
                    "invalid R6 configuration")
            require(value["pairs"] == value["labels"] == n and value["n"] == min(n, 512),
                    "R6 cursor")
            require(value["basis"].shape == (32, 6), "R6 basis")
        else:
            require(value["n"] == n, "ridge cursor")
        weight = value["weight"]
        if weight is not None:
            array_like(weight, np.zeros(32), name+"/weight")
            require("bias" in value, "missing bias")
        if "bias" in value:
            require(isinstance(value["bias"], (float, int, np.floating)) and np.isfinite(value["bias"]),
                    "invalid bias")
    for name in ("gru", "transformer"):
        value, ref = models[name], base[name]
        require(set(value) == {"net", "opt", "updates"} and value["updates"] == n, "neural cursor")
        require(set(value["net"]) == set(ref["net"]), "incomplete network")
        for k, ex in ref["net"].items():
            array_like(value["net"][k], ex, k)
            if k == "mask":
                require(torch.equal(value["net"][k], ex), "invalid mask")
        opt, initial = value["opt"], ref["opt"]
        require(set(opt) == {"state", "param_groups"} and len(opt["param_groups"]) == 1,
                "optimizer schema")
        group, expected = opt["param_groups"][0], initial["param_groups"][0]
        require(set(group) == set(expected), "incomplete optimizer group")
        require(group == expected, "optimizer configuration changed")
        ids = group["params"]
        require(set(opt["state"]) == (set(ids) if n else set()), "incomplete optimizer state")
        for idx, param in zip(ids, reference.models[name].net.parameters()):
            if n:
                slot = opt["state"][idx]
                require(set(slot) == {"step", "exp_avg", "exp_avg_sq"}, "incomplete Adam slot")
                require(isinstance(slot["step"], torch.Tensor) and slot["step"].numel() == 1
                        and slot["step"].item() == n, "invalid Adam step")
                for k in ("exp_avg", "exp_avg_sq"):
                    array_like(slot[k], torch.zeros_like(param), name+"/"+k)
    array_like(s["torch_rng"], torch.get_rng_state(), "torch_rng")


def save(path, world, models):
    validate(checkpoint.state(world, models))
    checkpoint.save(path, world, models)


def load(path):
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(f["metadata"].tobytes())
        arrays = {k: f[k] for k in f.files if k != "metadata"}
    require(set(meta) == {"tree", "sha256"}, "snapshot metadata")
    require(checkpoint.fingerprint(meta["tree"], arrays) == meta["sha256"], "snapshot digest")
    s = checkpoint.unpack(meta["tree"], arrays)
    validate(s)
    return checkpoint.restore(s)
