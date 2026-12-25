"""Atomic, non-pickle snapshots of isolated lives; replay verifies the active episode."""
import base64
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from .policy import ACTIONS, FEATURES, HORIZON, Policy

MAX_BYTES = 8 * 1024**2


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def tuples(value):
    return tuple(map(tuples, value)) if isinstance(value, list) else value


def array_bytes(array):
    return base64.b64encode(array.astype("<f8", copy=False).tobytes()).decode("ascii")


def read_array(value):
    raw = base64.b64decode(value, validate=True)
    if len(raw) != ACTIONS * FEATURES * 8:
        raise ValueError("invalid array size")
    array = np.frombuffer(raw, dtype="<f8").reshape(ACTIONS, FEATURES).copy()
    if not np.isfinite(array).all():
        raise ValueError("nonfinite state")
    return array


def policy_state(policy):
    if policy._pending is not None:
        raise ValueError("snapshot only between transitions")
    return {"weights": array_bytes(policy.weights), "trace": array_bytes(policy.trace),
            "baseline": policy.baseline, "return_sum": policy.return_sum,
            "episode_steps": policy.episode_steps, "episodes": policy.episodes,
            "updates": policy.updates, "rng": policy.rng.getstate()}


def restore_policy(data):
    policy = Policy(0)
    policy.weights = read_array(data["weights"])
    policy.trace = read_array(data["trace"])
    if np.max(np.abs(policy.weights)) > 6:
        raise ValueError("weights outside clipping bounds")
    for name in ("baseline", "return_sum"):
        value = data[name]
        if type(value) not in (int, float) or not np.isfinite(value):
            raise ValueError("invalid scalar")
        setattr(policy, name, value)
    for name in ("episode_steps", "episodes", "updates"):
        value = data[name]
        if type(value) is not int or value < 0:
            raise ValueError("invalid counter")
        setattr(policy, name, value)
    if policy.episode_steps >= HORIZON or policy.episodes != policy.updates:
        raise ValueError("invalid policy counters")
    policy.rng.setstate(tuples(data["rng"]))
    return policy


def local_root(path):
    path = Path(path).resolve()
    repo = Path(__file__).resolve().parents[2]
    if path == repo or repo in path.parents or any((p / ".git").exists() for p in (path, *path.parents)):
        raise ValueError("state must be outside Git repositories")
    return path


def atomic_write(path, value):
    path = Path(path)
    local_root(path.parent)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical(value)
    if len(payload) > MAX_BYTES:
        raise ValueError("snapshot size limit")
    envelope = canonical({"version": 1, "sha256": hashlib.sha256(payload).hexdigest(),
                          "payload": value})
    if len(envelope) > MAX_BYTES:
        raise ValueError("snapshot envelope size limit")
    fd, temp = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(envelope)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
        if os.name == "posix":
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def read_snapshot(path):
    local_root(Path(path).parent)
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("snapshot size limit")
    envelope = json.loads(raw)
    if (set(envelope) != {"version", "sha256", "payload"} or envelope["version"] != 1
            or hashlib.sha256(canonical(envelope["payload"])).hexdigest() != envelope["sha256"]):
        raise ValueError("snapshot integrity failure")
    return envelope["payload"]
