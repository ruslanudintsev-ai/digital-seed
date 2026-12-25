"""Local synthetic Life checkpoints, v2. No pickle or legacy checkpoint import."""
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import uuid

# Reuse the frozen model only; its sources and runner remain unchanged.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "DS-ADAPTIVE-REPRESENTATION"))
from model import D, METHODS, SIZES, EqualOutcomes, Learner, Life, Stream
import numpy as np

VERSION = 2
MAX_BYTES = 16 * 1024 * 1024
# Generous bound for this finite synthetic run, including accumulated moments.
# Reject extreme finite values before they can overflow during the next step.
MAX_MAGNITUDE = 1_000_000
END = 512 + 6 * 1024
TYPES = {c.__name__: c for c in (Life, Stream, Learner, EqualOutcomes)}
SHAPES = {(D,), (D, D), (D, 6), (512, D), (512,), (256, 2, D),
          (1,), (2,), (4,), (5,)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(x, low, high):
    return type(x) is int and low <= x <= high


def number(x):
    return (type(x) in (float, int, np.float64) and abs(x) <= MAX_MAGNITUDE
            and math.isfinite(x))


def keys(x, expected):
    require(type(x) is dict and set(x) == set(expected), "invalid fields")


def rng_state(state):
    keys(state, ("bit_generator", "state", "has_uint32", "uinteger"))
    require(state["bit_generator"] == "PCG64", "unsupported RNG")
    keys(state["state"], ("state", "inc"))
    require(integer(state["state"]["state"], 0, 2**128-1)
            and integer(state["state"]["inc"], 1, 2**128-1)
            and state["state"]["inc"] % 2 == 1
            and integer(state["has_uint32"], 0, 1)
            and integer(state["uinteger"], 0, 2**32-1), "invalid RNG state")
    gen = np.random.Generator(np.random.PCG64(0))
    gen.bit_generator.state = state
    return gen


def pack(x):
    if type(x) is np.ndarray:
        require(x.dtype == np.dtype("float64") and x.shape in SHAPES
                and np.isfinite(x).all(), "invalid array")
        return {"$": "array", "shape": list(x.shape),
                "data": base64.b64encode(x.astype("<f8", copy=False).tobytes()).decode("ascii")}
    if type(x) is np.random.Generator:
        return {"$": "rng", "state": x.bit_generator.state}
    if type(x) in TYPES.values():
        return {"$": type(x).__name__, "fields": pack(vars(x))}
    if type(x) is dict:
        require(all(type(k) is str and k != "$" for k in x), "invalid keys")
        return {k: pack(v) for k, v in x.items()}
    if type(x) is list:
        return [pack(v) for v in x]
    if type(x) is np.float64:
        require(math.isfinite(x), "nonfinite scalar")
        return {"$": "float64", "value": float(x)}
    if isinstance(x, np.generic):
        x = x.item()
    require(x is None or type(x) in (str, bool, int, float), "invalid value")
    require(type(x) is not float or math.isfinite(x), "nonfinite number")
    return x


def unpack(x):
    if type(x) is list:
        return [unpack(v) for v in x]
    if type(x) is not dict:
        require(type(x) is not float or math.isfinite(x), "nonfinite number")
        return x
    if "$" not in x:
        return {k: unpack(v) for k, v in x.items()}
    tag = x["$"]
    if tag == "float64":
        keys(x, ("$", "value"))
        require(type(x["value"]) is float and math.isfinite(x["value"]), "invalid scalar")
        return np.float64(x["value"])
    if tag == "array":
        keys(x, ("$", "shape", "data"))
        require(type(x["shape"]) is list and all(type(n) is int for n in x["shape"]), "invalid shape")
        shape = tuple(x["shape"])
        require(shape in SHAPES and type(x["data"]) is str, "invalid array shape")
        raw = base64.b64decode(x["data"], validate=True)
        require(len(raw) == math.prod(shape)*8, "invalid array length")
        a = np.frombuffer(raw, dtype="<f8").astype(np.float64, copy=True).reshape(shape)
        require(np.isfinite(a).all(), "nonfinite array")
        return a
    if tag == "rng":
        keys(x, ("$", "state"))
        return rng_state(x["state"])
    require(type(tag) is str and tag in TYPES, "unknown object")
    keys(x, ("$", "fields"))
    fields = unpack(x["fields"])
    require(type(fields) is dict, "invalid object fields")
    obj = TYPES[tag].__new__(TYPES[tag])
    vars(obj).update(fields)
    return obj


def array(x, shape):
    require(type(x) is np.ndarray and x.dtype == np.dtype("float64")
            and x.shape == shape and np.isfinite(x).all()
            and np.max(np.abs(x)) <= MAX_MAGNITUDE, "invalid array " + str(shape))


def close(a, b):
    return np.allclose(a, b, rtol=1e-8, atol=1e-8)


def validate_learner(m, method, pairs, labels, bias_expected):
    require(type(m) is Learner, "invalid learner")
    fields = {"method", "rng", "pairs", "labels", "n", "x", "y", "sx", "sy", "xx", "xy",
              "basis", "temporal", "c", "t", "window", "weight"}
    require(("bias" in vars(m)) == bias_expected, "missing or unexpected bias")
    if "bias" in vars(m):
        fields.add("bias")
    keys(vars(m), fields)
    require(m.method == method and type(m.rng) is np.random.Generator
            and type(m.rng.bit_generator) is np.random.PCG64, "invalid learner identity/RNG")
    require(integer(m.pairs, 0, END) and m.pairs == pairs
            and integer(m.labels, 0, pairs) and m.labels == labels
            and integer(m.n, 0, 512) and m.n == min(labels, 512), "invalid learner counters")
    for a, shape in ((m.x, (512, D)), (m.y, (512,)), (m.sx, (D,)),
                     (m.xx, (D, D)), (m.xy, (D,)), (m.basis, (D, 6 if method == "r6" else D))):
        array(a, shape)
    require(number(m.sy), "invalid label sum")
    x, y = m.x[:m.n], m.y[:m.n]
    require(np.isin(y, (-1., 1.)).all() and not np.any(m.x[m.n:]) and not np.any(m.y[m.n:])
            and close(m.sx, x.sum(axis=0)) and close(m.sy, y.sum())
            and close(m.xx, x.T @ x) and close(m.xy, x.T @ y), "inconsistent reservoir moments")
    temporal = method != "raw"
    require(type(m.temporal) is bool and m.temporal == temporal, "invalid temporal flag")
    if temporal:
        array(m.c, (D, D))
        array(m.t, (D, D))
        require(close(m.c, m.c.T) and close(m.t, m.t.T), "asymmetric temporal moments")
        for moment in (m.c + m.t, m.c - m.t):
            scale = max(1., float(np.linalg.norm(moment, ord=2)))
            require(np.linalg.eigvalsh(moment).min() >= -1e-8 * scale,
                    "invalid temporal moments")
    else:
        require(m.c is None and m.t is None, "unexpected temporal moments")
    if method == "raw" or pairs < 16:
        require(close(m.basis, np.eye(D)[:, :6] if method == "r6" else np.eye(D)),
                "invalid initial basis")
    else:
        require(np.linalg.matrix_rank(m.basis) == m.basis.shape[1], "singular basis")
    if temporal and pairs and pairs % 16 == 0:
        # At refresh boundaries the basis must agree with the current moments.
        check = Learner.__new__(Learner)
        check.method, check.pairs, check.window = method, pairs, m.window
        check.c, check.t = m.c, m.t
        check.refresh()
        require(close(m.basis @ m.basis.T, check.basis @ check.basis.T),
                "inconsistent refreshed basis")
    if method in ("candidate", "white"):
        array(m.window, (256, 2, D))
        w = m.window[:min(pairs, 256)]
        require(not np.any(m.window[min(pairs, 256):]), "invalid unused window")
        a, b = w[:, 0], w[:, 1]
        cross = a.T @ b
        require(close(m.c, (a.T @ a + b.T @ b)*.5)
                and close(m.t, (cross + cross.T)*.5), "inconsistent window moments")
    else:
        require(m.window is None, "unexpected window")
    if "bias" in vars(m):
        require(number(m.bias) and m.n > 0, "invalid bias")
    if m.weight is not None:
        array(m.weight, (D,))
        require(m.n > 0 and "bias" in vars(m), "incomplete readout cache")
        b = m.basis
        g = m.xx - np.outer(m.sx, m.sx)/m.n
        h = m.xy - m.sx*(m.sy/m.n)
        expected = b @ np.linalg.solve(b.T @ g @ b + np.eye(b.shape[1]), b.T @ h)
        require(close(m.weight, expected) and close(m.bias, m.sy/m.n - m.sx @ expected/m.n),
                "inconsistent readout cache")


def validate(life):
    require(type(life) is Life, "invalid life")
    keys(vars(life), ("uuid", "stream", "models", "pos", "seed", "equal_rng", "equal", "fresh", "diagnostics"))
    require(type(life.uuid) is str and str(uuid.UUID(life.uuid)) == life.uuid
            and integer(life.pos, 0, END) and integer(life.seed, 0, 2**64-1)
            and type(life.diagnostics) is bool, "invalid life metadata")
    s = life.stream
    require(type(s) is Stream, "invalid stream")
    keys(vars(s), ("seed", "stress", "probe", "q", "srng", "brng", "nrng", "s", "blocks", "frames"))
    require(type(s.seed) is int and s.seed == life.seed and type(s.stress) is bool and s.probe is None
            and number(s.s) and integer(s.frames, 0, END*2) and s.frames == 2*life.pos,
            "invalid stream metadata")
    array(s.q, (D, D))
    require(close(s.q.T @ s.q, np.eye(D)), "invalid stream mapping")
    require(type(s.blocks) is list and len(s.blocks) == len(SIZES)
            and type(s.brng) is list and len(s.brng) == len(SIZES), "invalid stream lists")
    for a, size in zip(s.blocks, SIZES):
        array(a, (size,))
    for gen in [s.srng, s.nrng, *s.brng]:
        require(type(gen) is np.random.Generator and type(gen.bit_generator) is np.random.PCG64,
                "invalid stream RNG")
        rng_state(gen.bit_generator.state)
    require(type(life.models) is dict and life.models and set(life.models) <= set(METHODS), "invalid methods")
    for method, m in life.models.items():
        validate_learner(m, method, life.pos, max(0, life.pos-512), life.pos >= 514)
        rng_state(m.rng.bit_generator.state)
    expected = set(life.models) & set(METHODS[:2]) if life.diagnostics else set()
    require(type(life.equal) is dict and set(life.equal) == expected
            and type(life.fresh) is dict and set(life.fresh) == (expected if life.pos > 2560 else set()),
            "invalid diagnostic models")
    if life.diagnostics:
        require(type(life.equal_rng) is EqualOutcomes, "invalid equal stream")
        keys(vars(life.equal_rng), ("rng", "s"))
        require(type(life.equal_rng.rng) is np.random.Generator and number(life.equal_rng.s), "invalid equal state")
        rng_state(life.equal_rng.rng.bit_generator.state)
    else:
        require(life.equal_rng is None, "unexpected equal stream")
    for method, m in life.equal.items():
        validate_learner(m, method, min(life.pos, 3584), min(max(0, life.pos-512), 3072),
                         life.pos >= 2561)
        rng_state(m.rng.bit_generator.state)
    for method, m in life.fresh.items():
        n = min(max(0, life.pos-2560), 1024)
        validate_learner(m, method, n, n, life.pos >= 2562)
        rng_state(m.rng.bit_generator.state)


def dumps(x):
    return json.dumps(x, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def unique(pairs):
    result = {}
    for k, v in pairs:
        require(k not in result, "duplicate JSON key")
        result[k] = v
    return result


def parse(s):
    return json.loads(s, object_pairs_hook=unique,
                      parse_constant=lambda _: require(False, "invalid JSON number"))


def configuration(life):
    return {"seed": life.seed, "stress": life.stream.stress, "diagnostics": life.diagnostics,
            "methods": list(life.models)}


def encode(life, lock):
    require(type(lock) is str and 0 < len(lock) <= 256, "invalid lock")
    payload = dumps(pack(life))
    # Validate the exact serialized representation before replacing any file.
    validate(unpack(parse(payload)))
    data = dumps({"version": VERSION, "lock": lock, "config": configuration(life),
                  "sha256": hashlib.sha256(payload.encode()).hexdigest(),
                  "payload": payload}).encode()
    require(len(data) <= MAX_BYTES, "checkpoint too large")
    return data


def decode(data, lock):
    try:
        require(type(data) is bytes and len(data) <= MAX_BYTES, "checkpoint too large")
        env = parse(data)
        keys(env, ("version", "lock", "config", "sha256", "payload"))
        require(type(env["version"]) is int and env["version"] == VERSION
                and type(lock) is str and 0 < len(lock) <= 256 and env["lock"] == lock
                and type(env["payload"]) is str
                and hashlib.sha256(env["payload"].encode()).hexdigest() == env["sha256"],
                "invalid checkpoint envelope")
        life = unpack(parse(env["payload"]))
        validate(life)
        require(dumps(env["config"]) == dumps(configuration(life)), "inconsistent configuration")
        return life
    except (TypeError, AttributeError, KeyError, OverflowError, RecursionError, np.linalg.LinAlgError) as exc:
        raise ValueError("invalid checkpoint structure") from exc


def save_checkpoint(path, life, lock):
    """Atomically replace a local synthetic checkpoint after full validation."""
    path = Path(path)
    data = encode(life, lock)
    pending = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as f:
            pending = Path(f.name)
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(pending, path)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def load_checkpoint(path, lock):
    """Read only the bounded v2 local format. A checksum is not authentication."""
    with Path(path).open("rb") as f:
        data = f.read(MAX_BYTES + 1)
    return decode(data, lock)
