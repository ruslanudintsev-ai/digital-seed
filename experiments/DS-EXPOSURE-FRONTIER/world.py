"""Evaluator-owned deterministic world. Learners receive only (a,b,y)."""
import hashlib
import itertools
import json
import numpy as np


def rng(seed, tag):
    return np.random.default_rng(np.random.SeedSequence([seed, tag]))


def key_bytes(seed, key):
    return json.dumps([seed, [list(p) for p in key]], separators=(",", ":")).encode("ascii")


def residue(seed, key):
    return int.from_bytes(hashlib.sha256(key_bytes(seed, key)).digest(), "big") % 10


def norm(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(n == 0):
        raise ValueError("zero norm")
    return x / n


def hash_arrays(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.asarray(a)
        h.update(str(a.dtype.newbyteorder("<")).encode("ascii"))
        h.update(str(a.shape).encode("ascii"))
        h.update(a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes())
    return h.hexdigest()


class World:
    def __init__(self, seed):
        self.seed = seed
        q, r = np.linalg.qr(rng(seed, 1).normal(size=(32, 32)))
        self.q = q * np.where(np.diag(r) < 0, -1., 1.)
        self.primitive = norm(rng(seed, 2).normal(size=(3, 128, 6)))
        g = rng(seed, 3)
        self.w, self.u = norm(g.normal(size=(2, 6)))
        self.keys = rng(seed, 4)
        self.signs = rng(seed, 5)
        self.noise = rng(seed, 6)
        self.limited = rng(seed, 7)
        self.pos = 0
        self.prefix_keys = []
        self.early = {1: set(), 2: set()}

    def choose(self, g, k, allowed=None, lo=0, hi=96):
        subsets = tuple(itertools.combinations(range(3), k))
        while True:
            slots = subsets[int(g.integers(len(subsets)))]
            key = tuple((s, int(g.integers(lo, hi))) for s in slots)
            if allowed is None or k == 1 or residue(self.seed, key) in allowed:
                return key

    def z_for(self, key, signs):
        return sum((v * self.primitive[s, i] for (s, i), v in zip(key, signs)),
                   start=np.zeros(6)) / np.sqrt(len(key))

    def law(self, z):
        return float(self.w @ z + .5 * np.sin(self.u @ z))

    def draw_signs(self, g, k):
        return 2 * g.integers(0, 2, size=k) - 1

    def draw_noise(self, g):
        return [(g.normal(size=26), g.normal(size=32)) for _ in range(2)]

    def realize(self, key, signs, noise):
        z = self.z_for(key, signs)
        margin = self.law(z)
        frames = [self.q[:, :6] @ z + self.q[:, 6:] @ (.35 * bg) + .10 * eps
                  for bg, eps in noise]
        return (frames[0], frames[1], 1 if margin >= 0 else -1, z, margin)

    def step(self):
        t = self.pos + 1
        k = 1 if t <= 100 else 2 if t <= 300 else 3
        key = self.choose(self.keys, k, range(8))
        if t <= 1000:
            self.prefix_keys.append(key)
        if k < 3:
            self.early[k].add(key)
        other = key if t <= 1000 else self.prefix_keys[int(self.limited.integers(301, 1001)) - 1]
        signs = self.draw_signs(self.signs, k)
        noise = self.draw_noise(self.noise)
        first = self.realize(key, signs, noise)
        second = first if t <= 1000 else self.realize(other, signs, noise)
        self.pos = t
        return (key, first), (other, second)

    def probes(self, test):
        # Preview keys only with an independent generator. The live stream and
        # its RNG remain untouched, including when probing at step 100.
        preview = rng(self.seed, 4)
        early = {1: set(), 2: set()}
        for t in range(1, 301):
            k = 1 if t <= 100 else 2
            early[k].add(self.choose(preview, k, range(8)))
        result = {}
        for j, name in enumerate(("combination", "primitive", "k1", "k2")):
            kg, sg, ng = rng(self.seed, 100+j), rng(self.seed, 110+j), rng(self.seed, 120+j)
            keys, examples = [], []
            for _ in range(512 if j < 2 else 256):
                if j == 0:
                    key = self.choose(kg, 3, [9 if test else 8])
                elif j == 1:
                    key = self.choose(kg, 3, None, 112 if test else 96, 128 if test else 112)
                else:
                    ordered = sorted(early[j-1])
                    key = ordered[int(kg.integers(len(ordered)))]
                keys.append(key)
                examples.append(self.realize(key, self.draw_signs(sg, len(key)), self.draw_noise(ng)))
            result[name] = (keys, examples)
        return result

