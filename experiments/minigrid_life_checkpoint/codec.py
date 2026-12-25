"""Strict, non-executable checkpoint primitives."""
import hashlib
import json
import math
import platform
import random
import sys

import numpy as np

from experiments.minigrid_seed_bridge.policy import ACTIONS, FEATURES, MAX_EPISODE_STEPS, PixelEligibilityPolicy


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fields(obj, names):
    require(type(obj) is dict and set(obj) == set(names.split()), "invalid fields: " + names)


def integer(x, lo=0, hi=2**53):
    require(type(x) is int and lo <= x <= hi, "invalid integer")
    return x


def number(x, lo, hi):
    require(type(x) in (int, float) and lo <= x <= hi and math.isfinite(x), "invalid number")
    return x


def sha(data):
    return hashlib.sha256(data).hexdigest()


def hash_string(x):
    require(type(x) is str and len(x) == 64 and all(c in "0123456789abcdef" for c in x),
            "invalid SHA256")
    return x


def canonical(obj):
    try:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False,
                          ensure_ascii=True).encode("ascii")
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise ValueError("invalid JSON value") from exc


def parse(raw):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, "duplicate JSON key")
            result[key] = value
        return result

    def reject(_):
        raise ValueError("non-finite JSON")

    try:
        return json.loads(raw, object_pairs_hook=unique, parse_constant=reject)
    except (UnicodeError, RecursionError, OverflowError) as exc:
        raise ValueError("invalid JSON") from exc


def rng_state(rng):
    version, state, gaussian = rng.getstate()
    return [version, list(state), gaussian]


def restore_rng(data):
    require(type(data) is list and len(data) == 3 and type(data[0]) is int and data[0] == 3,
            "unsupported RNG")
    state, gaussian = data[1:]
    require(type(state) is list and len(state) == 625, "invalid RNG state length")
    for x in state[:-1]:
        integer(x, 0, 2**32 - 1)
    integer(state[-1], 0, 624)
    require(any(state[:-1]), "invalid zero RNG state")
    if gaussian is not None:
        number(gaussian, -1e100, 1e100)
    rng = random.Random()
    rng.setstate((3, tuple(state), gaussian))
    return rng


def policy_state(policy):
    require(type(policy) is PixelEligibilityPolicy and policy._pending is None,
            "checkpoint requires completed observe")
    state = {"weights": policy.weights.tolist(), "trace": policy.trace.tolist(),
             "baseline": policy.baseline, "return_sum": policy.return_sum,
             "episode_steps": policy.episode_steps, "episodes": policy.episodes,
             "updates": policy.updates, "pending": None, "rng": rng_state(policy.rng)}
    restore_policy(state)
    return state


def restore_policy(data):
    fields(data, "weights trace baseline return_sum episode_steps episodes updates pending rng")
    require(data["pending"] is None, "pending action is not a safe boundary")
    steps = integer(data["episode_steps"], 0, MAX_EPISODE_STEPS - 1)
    episodes = integer(data["episodes"])
    require(integer(data["updates"]) == episodes, "inconsistent policy updates")
    number(data["baseline"], -1, 1)
    number(data["return_sum"], -steps, steps)
    arrays = {}
    for key, bound in (("weights", 6.0), ("trace", 10.0000001)):
        rows = data[key]
        require(type(rows) is list and len(rows) == ACTIONS, "invalid matrix rows")
        for row in rows:
            require(type(row) is list and len(row) == FEATURES, "invalid matrix columns")
            for x in row:
                number(x, -bound, bound)
        arrays[key] = np.array(rows, dtype=np.float64)
    require(steps != 0 or not arrays["trace"].any(), "nonzero trace at episode boundary")
    obj = PixelEligibilityPolicy(0)
    obj.weights, obj.trace = arrays["weights"], arrays["trace"]
    obj.baseline, obj.return_sum = data["baseline"], data["return_sum"]
    obj.episode_steps, obj.episodes, obj.updates = steps, episodes, episodes
    obj.rng = restore_rng(data["rng"])
    return obj


def runtime_identity():
    import importlib.metadata
    names = ("numpy", "gymnasium", "minigrid", "pygame", "cloudpickle",
             "Farama-Notifications", "typing_extensions")
    return {"python": platform.python_version(), "implementation": platform.python_implementation(),
            "system": platform.system(), "machine": platform.machine(), "byteorder": sys.byteorder,
            "packages": {n: importlib.metadata.version(n) for n in names}}
