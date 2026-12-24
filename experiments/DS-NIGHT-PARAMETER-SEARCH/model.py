"""Frozen-life temporal covariance learners and synthetic DEV worlds."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import hashlib
import pickle
import time
import numpy as np

D = 32
GROUPS = (tuple(range(4)), tuple(range(4, 12)), tuple(range(12, 28)))
POINTS = (0, 1, 2, 4, 8, 16, 32, 64, 128)
CAPACITY = 8192
RANKS = (3, 6, 9, 12)
DEV = (124100, 124101)
VALID = (124200, 124201, 124202, 124203)
BASE = (6, .1, 16, 0, 128, "temporal")


def rng(seed, stream):
    return np.random.default_rng(np.random.SeedSequence([seed, stream]))


def world(seed, rank):
    # Generalization of E016-C's sensor law. At rank 6 the training and
    # probes reproduce the exposure-feasibility generator.
    r = np.random.default_rng(seed)
    q, _ = np.linalg.qr(r.normal(size=(D, D)))
    signal, noise = q[:, :rank], q[:, rank:]
    z = r.normal(size=(24, rank))
    z = z / np.linalg.norm(z, axis=1, keepdims=True) * np.sqrt(rank)
    bg = r.normal(size=(6, D-rank))
    bg[:4] -= bg[:4].mean(axis=0)
    r.permutation(24)  # E016-B's initial label draw
    tilt = rng(seed, 201).normal(size=(rank, D-rank)) / np.sqrt(D-rank)
    noise = noise + .65 * signal @ tilt
    z = rng(seed, 501).normal(size=(28, rank))
    z = z / np.linalg.norm(z, axis=1, keepdims=True) * np.sqrt(rank)
    labels = np.empty(28, dtype=int)
    lab = rng(seed, 502)
    for group in GROUPS:
        labels[list(group)] = lab.permutation(np.tile(np.arange(4), len(group)//4))
    order = rng(seed, 503)

    def frame(a, background, gen):
        zz = z[a] + gen.normal(0, .12, rank)
        nuisance = 1.8 * bg[background] + gen.normal(0, 1.4, D-rank)
        return signal @ zz + noise @ nuisance

    def pair(a, group, ordering, gen):
        other = int(ordering.choice([v for v in group if v != a]))
        left = other if ordering.random() < .5 else a
        return (frame(left, int(gen.integers(0, 4)), gen),
                frame(a, int(gen.integers(0, 4)), gen))

    # E016-C World uses its original sensor RNG after construction.
    # E016-B consumed q, z, bg, and labels from that same RNG above.
    phases = []
    for group in GROUPS:
        rows = []
        for _ in range(128):
            for v in order.permutation(group):
                a = int(v)
                rows.append((*pair(a, group, order, r), int(labels[a])))
        phases.append(rows)
    rows = []
    for _ in range(128):
        for group in GROUPS[:2]:
            for v in order.permutation(group):
                a = int(v)
                rows.append((*pair(a, group, order, r), int(labels[a])))
    phases.append(rows)
    pr = rng(seed, 504)
    probes = [[(frame(a, int(pr.integers(4, 6)), pr), int(labels[a]))
               for a in group for _ in range(16)] for group in GROUPS]
    passive_order, passive_sensor = rng(seed, 506), rng(seed, 507)
    passive = [pair(int(passive_order.integers(28)), range(28), passive_order, passive_sensor)
               for _ in range(10000)]
    h = hashlib.sha256()
    for a, b in passive:
        h.update(a.tobytes()); h.update(b.tobytes())
    for phase in phases:
        for a, b, y in phase:
            h.update(a.tobytes()); h.update(b.tobytes()); h.update(bytes((y,)))
    for group in probes:
        for x, y in group:
            h.update(x.tobytes()); h.update(bytes((y,)))
    return passive, phases, probes, h.hexdigest()


class Learner:
    """Birth parameters are fixed. Only sensor pairs and optional outcomes enter."""
    def __init__(self, config):
        self.rank, self.reg, self.refresh, _, _, self.method = config
        self.pairs = self.n = 0
        self.temporal = self.method in ("temporal", "temporal_ridge")
        self.ridge = self.method in ("raw_ridge", "temporal_ridge")
        self.d = self.rank if self.temporal else D
        self.stat = np.zeros((D, D)) if self.temporal else None
        self.cov = np.zeros((D, D)) if self.temporal else None
        self.basis = np.eye(D)[:, :self.rank].copy() if self.temporal else None
        self.raw = np.zeros((CAPACITY, D))
        self.labels = np.zeros(CAPACITY, dtype=np.int64)
        self.z = np.zeros((CAPACITY, self.d)) if not self.ridge else None
        self.norm = np.zeros(CAPACITY) if not self.ridge else None
        self.xx = np.eye(self.d) if self.ridge else None
        self.xy = np.zeros((self.d, 4)) if self.ridge else None
        self.weights = None

    def encode(self, x):
        return x @ self.basis if self.temporal else x

    def rebuild(self):
        z = self.encode(self.raw[:self.n])
        if self.ridge:
            self.xx = np.eye(self.d) + z.T @ z
            self.xy = z.T @ np.eye(4)[self.labels[:self.n]]
            self.weights = None
        else:
            self.z[:self.n] = z
            self.norm[:self.n] = np.einsum("ij,ij->i", z, z)

    def observe(self, first, second, outcome=None):
        if self.temporal:
            self.cov += (np.outer(first, first) + np.outer(second, second)) * .5
            cross = np.outer(first, second)
            self.stat += (cross + cross.T) * .5
        self.pairs += 1
        changed = self.temporal and self.pairs % self.refresh == 0
        if changed:
            values, vectors = np.linalg.eigh(self.cov / self.pairs)
            white = (vectors * (values.clip(0) + self.reg) ** -.5) @ vectors.T
            _, directions = np.linalg.eigh(white @ self.stat @ white)
            self.basis = white @ directions[:, -self.rank:]
            self.rebuild()
        if outcome is None:
            return
        if self.n >= CAPACITY:
            raise RuntimeError("label capacity exceeded")
        self.raw[self.n] = second
        self.labels[self.n] = outcome
        z = self.encode(second)
        if self.ridge:
            self.xx += np.outer(z, z)
            self.xy[:, outcome] += z
            self.weights = None
        else:
            self.z[self.n] = z
            self.norm[self.n] = z @ z
        self.n += 1

    def predict(self, xs):
        if not self.n:
            return np.full(len(xs), -1)
        q = self.encode(xs)
        if self.ridge:
            if self.weights is None:
                self.weights = np.linalg.solve(self.xx, self.xy)
            return np.argmax(q @ self.weights, axis=1)
        # Squared Euclidean distance with query norm omitted.
        distances = self.norm[:self.n][None, :] - 2 * (q @ self.z[:self.n].T)
        return self.labels[np.argmin(distances, axis=1)]

    def state_bytes(self):
        # Capacity and allocated arrays are included, even unused slots.
        return len(pickle.dumps(self.__dict__, protocol=5))


def life(seed, rank, config, data):
    passive, phases, probes, stream_hash = data
    _, _, _, budget, level, method = config
    start, wall = time.process_time(), time.perf_counter()
    model = Learner(config)
    for a, b in passive[:budget]:
        model.observe(a, b)
    train_cpu = time.process_time() - start
    arrays = [np.asarray([x for x, _ in group]) for group in probes]
    targets = [np.asarray([y for _, y in group]) for group in probes]
    checkpoints = []
    pairs = budget
    eval_cpu = 0.
    for phase in range(4):
        unit = len(GROUPS[phase]) if phase < 3 else 12
        rows = phases[phase][:level*unit]
        for pos in range(len(rows)+1):
            if pos % unit == 0 and pos//unit in POINTS:
                t = time.process_time()
                counts = []
                for g in range(min(phase+1, 3)):
                    counts.append(int(np.count_nonzero(model.predict(arrays[g]) == targets[g])))
                eval_cpu += time.process_time()-t
                checkpoints.append(dict(phase=phase, point=pos//unit, pairs=pairs+pos,
                    correct=counts, cpu=time.process_time()-start))
            if pos < len(rows):
                a, b, y = rows[pos]
                model.observe(a, b, y)
        pairs += len(rows)
    size = model.state_bytes()
    elapsed = time.process_time()-start
    return dict(seed=seed, rank=rank, config=config, stream_sha256=stream_hash,
                checkpoints=checkpoints, probe_sizes=[len(x) for x in probes],
                pairs=pairs, frames=2*pairs, labels=pairs-budget, state_bytes=size,
                cpu=elapsed, wall=time.perf_counter()-wall, eval_cpu=eval_cpu,
                passive_cpu=train_cpu, training_and_state_cpu=elapsed-eval_cpu)

