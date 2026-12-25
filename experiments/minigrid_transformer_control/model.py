"""One pre-LN Transformer block, analytic NumPy gradients and Adam."""
import hashlib
import pickle
import random

import numpy as np


def patches(image):
    if image.shape != (56, 56, 3) or image.dtype != np.uint8:
        raise ValueError("expected 56x56 uint8 RGB")
    return (image.reshape(7, 8, 7, 8, 3).mean(axis=(1, 3)).reshape(49, 3)
            / 127.5 - 1).astype(np.float32)


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def norm(x, gain, bias):
    centered = x - x.mean(axis=-1, keepdims=True)
    inv = 1 / np.sqrt((centered * centered).mean(axis=-1, keepdims=True) + 1e-5)
    z = centered * inv
    return z * gain + bias, (z, inv, gain)


def norm_back(g, cache):
    z, inv, gain = cache
    axes = tuple(range(g.ndim - 1))
    h = g * gain
    dx = inv * (h - h.mean(axis=-1, keepdims=True)
                - z * (h * z).mean(axis=-1, keepdims=True))
    return dx, (g * z).sum(axis=axes), g.sum(axis=axes)


class Transformer:
    def __init__(self, seed, width=16, heads=2):
        if width % heads or width % 2:
            raise ValueError("invalid attention dimensions")
        self.width, self.heads = width, heads
        self.rng = random.Random(seed)
        r = np.random.default_rng(seed)
        self.p = {}
        def weight(name, a, b):
            self.p[name] = r.normal(0, np.sqrt(2 / (a + b)), (a, b)).astype(np.float32)
        def bias(name, n):
            self.p[name] = np.zeros(n, np.float32)
        def layer_norm(name):
            self.p[name + "g"] = np.ones(width, np.float32)
            bias(name + "b", width)
        weight("embed", 3, width)
        bias("eb", width)
        for name in ("q", "k", "v", "o"):
            weight(name, width, width)
        layer_norm("n1")
        layer_norm("n2")
        weight("f1", width, 2 * width)
        bias("f1b", 2 * width)
        weight("f2", 2 * width, width)
        bias("f2b", width)
        weight("head", 49 * width, 7)
        bias("hb", 7)
        pos = np.arange(49)[:, None]
        freq = np.exp(np.arange(0, width, 2) * (-np.log(10000.0) / width))
        self.pos = np.zeros((49, width), np.float32)
        self.pos[:, 0::2] = np.sin(pos * freq)
        self.pos[:, 1::2] = np.cos(pos * freq)
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.updates = 0
        self.baseline = 0.0

    def split(self, x):
        b, n, d = x.shape
        return x.reshape(b, n, self.heads, d // self.heads).transpose(0, 2, 1, 3)

    @staticmethod
    def join(x):
        b, h, n, d = x.shape
        return x.transpose(0, 2, 1, 3).reshape(b, n, h * d)

    def forward(self, x, cache=False):
        p = self.p
        a = x @ p["embed"] + p["eb"] + self.pos
        n, c1 = norm(a, p["n1g"], p["n1b"])
        q, k, v = (self.split(n @ p[t]) for t in ("q", "k", "v"))
        scale = (self.width // self.heads) ** -0.5
        att = softmax((q @ k.swapaxes(-1, -2)) * scale)
        context = self.join(att @ v)
        residual = a + context @ p["o"]
        n2, c2 = norm(residual, p["n2g"], p["n2b"])
        z = n2 @ p["f1"] + p["f1b"]
        hidden = np.tanh(z)
        out = residual + hidden @ p["f2"] + p["f2b"]
        flat = out.reshape(len(x), -1)
        probs = softmax(flat @ p["head"] + p["hb"])
        if not cache:
            return probs
        return probs, (x, a, n, c1, q, k, v, att, context, n2, c2, hidden, flat, scale)

    def gradients(self, x, actions, advantages):
        probs, c = self.forward(x, True)
        x, a, n, c1, q, k, v, att, ctx, n2, c2, hidden, flat, scale = c
        p, g = self.p, {}
        d = probs.copy()
        d[np.arange(len(d)), actions] -= 1
        d *= np.asarray(advantages, np.float32)[:, None] / len(d)
        g["head"], g["hb"] = flat.T @ d, d.sum(axis=0)
        d = (d @ p["head"].T).reshape(len(x), 49, self.width)
        g["f2"] = hidden.reshape(-1, 2*self.width).T @ d.reshape(-1, self.width)
        g["f2b"] = d.sum(axis=(0, 1))
        dz = (d @ p["f2"].T) * (1 - hidden * hidden)
        g["f1"] = n2.reshape(-1, self.width).T @ dz.reshape(-1, 2*self.width)
        g["f1b"] = dz.sum(axis=(0, 1))
        dn, g["n2g"], g["n2b"] = norm_back(dz @ p["f1"].T, c2)
        dr = d + dn
        g["o"] = ctx.reshape(-1, self.width).T @ dr.reshape(-1, self.width)
        dc = self.split(dr @ p["o"].T)
        dv = att.swapaxes(-1, -2) @ dc
        da = dc @ v.swapaxes(-1, -2)
        ds = att * (da - (da * att).sum(axis=-1, keepdims=True))
        dq = (ds @ k) * scale
        dk = (ds.swapaxes(-1, -2) @ q) * scale
        dn = np.zeros_like(n)
        for name, part in zip(("q", "k", "v"), (dq, dk, dv)):
            part = self.join(part)
            g[name] = n.reshape(-1, self.width).T @ part.reshape(-1, self.width)
            dn += part @ p[name].T
        dx, g["n1g"], g["n1b"] = norm_back(dn, c1)
        dx += dr
        g["embed"] = x.reshape(-1, 3).T @ dx.reshape(-1, self.width)
        g["eb"] = dx.sum(axis=(0, 1))
        return g

    def update(self, images, actions, terminal_reward):
        # REINFORCE with discounted terminal returns and a past-episode baseline.
        n = len(actions)
        returns = terminal_reward * np.power(0.99, np.arange(n-1, -1, -1))
        tokens = np.stack([patches(image) for image in images])
        g = self.gradients(tokens, np.array(actions), returns - self.baseline)
        self.baseline = 0.95 * self.baseline + 0.05 * terminal_reward
        size = np.sqrt(sum(float((v*v).sum()) for v in g.values()))
        if not np.isfinite(size):
            raise ValueError("nonfinite gradient")
        self.updates += 1
        for k, grad in g.items():
            grad = grad * min(1.0, 1.0 / max(size, 1e-12))
            self.m[k] = 0.9*self.m[k] + 0.1*grad
            self.v[k] = 0.999*self.v[k] + 0.001*grad*grad
            self.p[k] -= 0.0003 * (self.m[k] / (1-0.9**self.updates)) / (
                np.sqrt(self.v[k] / (1-0.999**self.updates)) + 1e-8)

    def probabilities(self, image):
        return self.forward(patches(image)[None])[0]

    def sample(self, probabilities, rng=None):
        rng = self.rng if rng is None else rng
        return min(int(np.searchsorted(np.cumsum(probabilities), rng.random(), side="right")), 6)

    def state_hash(self):
        return hashlib.sha256(pickle.dumps(self, protocol=5)).hexdigest()

    @property
    def parameters(self):
        return sum(v.size for v in self.p.values())
