"""Synthetic stream and fixed, label-blind representations. No experiment on import."""
import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = "1"

import hashlib
import uuid
import numpy as np

D = 32
METHODS = ("candidate", "full", "r6", "raw", "white")
PHASES = ("A", "B", "C", "D", "A", "B")
SIZES = (1, 4, 2, 5)
RHOS = (.3, .5, .6, .4)
STREAMS = {"map": 1, "s_initial": 2, "s": 3, "blocks": [10, 11, 12, 13],
           "sensor": 20, "reservoir": 30, "equal_initial": 40, "equal": 41,
           "probes": [100, 101]}


def rng(seed, stream):
    return np.random.default_rng(np.random.SeedSequence([seed, stream]))


def sign(x):
    return 1 if x >= 0 else -1


class Stream:
    """Evaluator-owned generator. Learners receive arrays and outcomes only."""
    def __init__(self, seed, stress=False, probe=None, mapping=None):
        self.seed, self.stress, self.probe = seed, stress, probe
        if mapping is None:
            q, r = np.linalg.qr(rng(seed, 1).normal(size=(D, D)))
            self.q = q * np.where(np.diag(r) < 0, -1., 1.)
        else:
            self.q = mapping.copy()
        if probe is None:
            self.srng = rng(seed, 3)
            self.brng = [rng(seed, i) for i in STREAMS["blocks"]]
            self.nrng = rng(seed, 20)
            initial = rng(seed, 2)
        else:
            # Independent probe streams, separated from the life and each other.
            root = 100 + probe
            self.srng = rng(seed, root * 10 + 1)
            self.brng = [rng(seed, root * 10 + 2 + i) for i in range(4)]
            self.nrng = rng(seed, root * 10 + 6)
            initial = rng(seed, root * 10)
        self.s = float(initial.normal())
        self.blocks = [np.zeros(n) for n in SIZES]
        for _ in range(256):
            self._blocks_step()
        self.frames = 0

    def _blocks_step(self):
        for i, (n, rho, gen) in enumerate(zip(SIZES, RHOS, self.brng)):
            e = (gen.normal(size=n) if i == 0 else
                 gen.laplace(size=n) / np.sqrt(2) if i == 1 else
                 gen.uniform(-np.sqrt(3), np.sqrt(3), size=n) if i == 2 else
                 2 * gen.integers(0, 2, size=n) - 1)
            # Stress changes only the first C coordinate, retaining its variance.
            if self.stress and i == 2:
                self.blocks[i][0] = .95 * self.blocks[i][0] + np.sqrt(1-.95**2) * e[0]
                self.blocks[i][1:] = rho * self.blocks[i][1:] + np.sqrt(1-rho**2) * e[1:]
            else:
                self.blocks[i] = rho * self.blocks[i] + np.sqrt(1-rho**2) * e

    def frame(self, family):
        self.s = .85 * self.s + np.sqrt(1-.85**2) * self.srng.normal()
        self._blocks_step()
        offset = 1 + sum(SIZES[:family])
        x = self.q[:, 0] * self.s + self.q[:, offset:offset+SIZES[family]] @ self.blocks[family]
        x += np.sqrt(.1) * self.nrng.normal(size=D)
        self.frames += 1
        return x, sign(self.s)

    def pair(self, family):
        a, _ = self.frame(family)
        b, y = self.frame(family)
        return a, b, y


class EqualOutcomes:
    def __init__(self, seed):
        self.rng = rng(seed, 41)
        self.s = float(rng(seed, 40).normal())

    def pair(self):
        for _ in range(2):
            self.s = .85 * self.s + np.sqrt(1-.85**2) * self.rng.normal()
        return sign(self.s)


class Learner:
    """Exact ridge in current coordinates, using raw reservoir moments."""
    def __init__(self, method, seed):
        self.method = method
        self.rng = rng(seed, 30)
        self.pairs = self.labels = self.n = 0
        self.x = np.zeros((512, D))
        self.y = np.zeros(512)
        self.sx = np.zeros(D)
        self.sy = 0.
        self.xx = np.zeros((D, D))
        self.xy = np.zeros(D)
        self.basis = (np.eye(D)[:, :6].copy() if method == "r6" else np.eye(D))
        self.temporal = method in ("candidate", "full", "r6", "white")
        self.c = np.zeros((D, D)) if self.temporal else None
        self.t = np.zeros((D, D)) if self.temporal else None
        self.window = np.zeros((256, 2, D)) if method in ("candidate", "white") else None
        self.weight = None

    def refresh(self):
        count = min(self.pairs, 256) if self.window is not None else self.pairs
        c, t = self.c / count, self.t / count
        e, v = np.linalg.eigh((c + c.T) * .5)
        w = (v * (np.maximum(e, 0) + .1)**-.5) @ v.T
        if self.method == "white":
            self.basis = w
        else:
            e, v = np.linalg.eigh(w @ t @ w)
            if self.method == "r6":
                self.basis = w @ v[:, -6:]
            else:
                self.basis = (w @ v) * np.sqrt(.05 + .95 * np.clip(e, 0, 1))
        self.weight = None

    def predict(self, x):
        if not self.n:
            return 1
        if self.weight is None:
            b = self.basis
            # Centering eliminates the unpenalized intercept exactly.
            g = self.xx - np.outer(self.sx, self.sx) / self.n
            h = self.xy - self.sx * (self.sy / self.n)
            coef = np.linalg.solve(b.T @ g @ b + np.eye(b.shape[1]), b.T @ h)
            self.weight = b @ coef
            self.bias = self.sy / self.n - self.sx @ self.weight / self.n
        return sign(x @ self.weight + self.bias)

    def observe(self, a, b, y=None):
        if self.temporal:
            if self.window is not None:
                slot = self.pairs % 256
                if self.pairs >= 256:
                    p, q = self.window[slot]
                    self.c -= .5 * (np.outer(p, p) + np.outer(q, q))
                    cross = np.outer(p, q)
                    self.t -= .5 * (cross + cross.T)
                self.window[slot, 0], self.window[slot, 1] = a, b
            self.c += .5 * (np.outer(a, a) + np.outer(b, b))
            cross = np.outer(a, b)
            self.t += .5 * (cross + cross.T)
        self.pairs += 1
        if self.temporal and self.pairs % 16 == 0:
            self.refresh()
        if y is None:
            return
        self.labels += 1
        if self.n < 512:
            idx = self.n
            self.n += 1
        else:
            idx = int(self.rng.integers(self.labels))
            if idx >= 512:
                return
            old, oy = self.x[idx].copy(), self.y[idx]
            self.sx -= old
            self.sy -= oy
            self.xx -= np.outer(old, old)
            self.xy -= old * oy
        self.x[idx], self.y[idx] = b, y
        self.sx += b
        self.sy += y
        self.xx += np.outer(b, b)
        self.xy += b * y
        self.weight = None


class Life:
    def __init__(self, seed, stress=False, diagnostics=False, methods=METHODS):
        self.uuid = str(uuid.uuid4())
        self.stream = Stream(seed, stress)
        self.models = {m: Learner(m, seed) for m in methods}
        self.pos = 0
        self.seed = seed
        self.equal_rng = EqualOutcomes(seed) if diagnostics else None
        self.equal = ({m: Learner(m, seed) for m in methods if m in METHODS[:2]} if diagnostics else {})
        self.fresh = {}
        self.diagnostics = diagnostics

    def phase(self):
        return -1 if self.pos < 512 else min(5, (self.pos - 512) // 1024)

    def step(self, meter=None):
        def call(kind, model, function, *args):
            if meter is None:
                return function(*args)
            return meter(kind, model, function, *args)
        phase = self.phase()
        family = 0 if phase < 0 else "ABCD".index(PHASES[phase])
        a, b, hidden = self.stream.pair(family)
        predictions = {m: call("main", m, l.predict, b) for m, l in self.models.items()} if phase >= 0 else {}
        if phase == 2 and self.diagnostics and not self.fresh:
            self.fresh = {m: Learner(m, self.seed) for m in self.equal}
        branch = {}
        if phase == 2 and self.diagnostics:
            for m in self.equal:
                branch[m] = (call("diag", m, self.fresh[m].predict, b),
                             call("diag", m, self.equal[m].predict, b))
        # Outcomes are revealed only after all predictions.
        y = hidden if phase >= 0 else None
        for m, l in self.models.items():
            call("main", m, l.observe, a, b, y)
        if self.diagnostics:
            if phase < 0:
                for m, l in self.equal.items():
                    call("diag", m, l.observe, a, b)
            elif phase < 2:
                unrelated = self.equal_rng.pair()
                for m, l in self.equal.items():
                    call("diag", m, l.observe, a, b, unrelated)
            elif phase == 2:
                for m in self.equal:
                    call("diag", m, self.fresh[m].observe, a, b, y)
                    call("diag", m, self.equal[m].observe, a, b, y)
        self.pos += 1
        return phase, predictions, y, branch, a, b


def digest(obj):
    """Canonical state hash, independent of pickle memoization."""
    h = hashlib.sha256()
    def visit(x):
        if isinstance(x, np.ndarray):
            h.update(b"array" + str(x.dtype).encode() + repr(x.shape).encode() + x.tobytes())
        elif isinstance(x, np.random.Generator):
            visit(x.bit_generator.state)
        elif isinstance(x, dict):
            h.update(b"dict")
            for k in sorted(x):
                visit(k)
                visit(x[k])
        elif isinstance(x, (tuple, list)):
            h.update(b"seq")
            for item in x:
                visit(item)
        elif hasattr(x, "__dict__"):
            h.update(type(x).__name__.encode())
            visit(vars(x))
        else:
            h.update(repr(x).encode() + b";")
    visit(obj)
    return h.hexdigest()
