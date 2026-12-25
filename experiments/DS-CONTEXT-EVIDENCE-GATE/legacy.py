"""Fixed-size, causal experimental learners. No evaluator metadata is accepted."""
import pickle
import sys


def deep_bytes(value, seen=None):
    """Reachable instance storage; excludes interpreter, classes and allocator slack."""
    if seen is None:
        seen = set()
    if id(value) in seen:
        return 0
    seen.add(id(value))
    size = sys.getsizeof(value)
    if isinstance(value, dict):
        size += sum(deep_bytes(k, seen) + deep_bytes(v, seen) for k, v in value.items())
    elif isinstance(value, (list, tuple)):
        size += sum(deep_bytes(v, seen) for v in value)
    elif hasattr(value, "__dict__"):
        size += deep_bytes(vars(value), seen)
    return size


def solve(matrix, rhs, penalty):
    """Small positive-definite ridge system, solved by elimination."""
    n = len(rhs)
    a = [list(row) + [v] for row, v in zip(matrix, rhs)]
    for i in range(n):
        a[i][i] += penalty
    for i in range(n):
        pivot = a[i][i]
        for j in range(i + 1, n):
            ratio = a[j][i] / pivot
            for k in range(i + 1, n + 1):
                a[j][k] -= ratio * a[i][k]
    w = [0.0] * n
    for i in range(n - 1, -1, -1):
        w[i] = (a[i][n] - sum(a[i][j] * w[j] for j in range(i + 1, n))) / a[i][i]
    return w


class Bank:
    def __init__(self, dim, penalty):
        self.gram = [[0.0] * dim for _ in range(dim)]
        self.rhs = [0.0] * dim
        self.weights = [0.0] * dim
        self.penalty = penalty
        self.mass = 0.0
        self.cue = 0.0
        self.error = 0.25

    def predict(self, x):
        return sum(a * b for a, b in zip(self.weights, x))

    def update(self, x, y, decay):
        for i, xi in enumerate(x):
            self.rhs[i] = decay * self.rhs[i] + xi * y
            for j, xj in enumerate(x):
                self.gram[i][j] = decay * self.gram[i][j] + xi * xj
        self.weights = solve(self.gram, self.rhs, self.penalty)
        self.mass = decay * self.mass + 1.0
        self.cue += (x[2] - self.cue) / self.mass


class Learner:
    """Input is exactly (u, v, ambient measurement, constant); feedback follows predict."""
    def __init__(self, kind, config):
        if kind not in ("cumulative", "forget", "equal", "sign", "select"):
            raise ValueError("unknown learner")
        self.kind = kind
        self.banks = [Bank(4, config["ridge"]) for _ in range(2 if kind in ("equal", "sign", "select") else 1)]
        self.decay = config["decay"] if kind == "forget" else 1.0
        self.ema = config["error_decay"]
        self.birth_error = config["birth_error"]
        self.birth_run = config["birth_run"]
        self.birth_min_mass = config["birth_min_mass"]
        self.bad = 0
        self.live = 1
        self.turn = 0

    def route(self, x):
        if self.kind == "sign":
            return int(x[2] >= 0.0)
        if self.kind != "select" or self.live == 1:
            return 0
        # Both terms use only past feedback and the current observable cue.
        scores = [min(9.0, (x[2] - b.cue) ** 2) + 0.5 * min(9.0, b.error)
                  for b in self.banks]
        return min(range(2), key=lambda i: scores[i])

    def predict(self, x):
        if self.kind == "equal":
            return sum(b.predict(x) for b in self.banks) / 2
        return self.banks[self.route(x)].predict(x)

    def observe(self, x, y):
        if self.kind == "sign":
            self.banks[self.route(x)].update(x, y, 1.0)
            return
        if self.kind == "equal":
            self.banks[self.turn].update(x, y, 1.0)
            self.turn ^= 1
            return
        if self.kind != "select":
            self.banks[0].update(x, y, self.decay)
            return
        chosen = self.route(x)
        errors = [(b.predict(x) - y) ** 2 for b in self.banks[:self.live]]
        for b, error in zip(self.banks, errors):
            b.error = self.ema * b.error + (1 - self.ema) * min(9.0, error)
        eligible = self.banks[0].mass >= self.birth_min_mass
        self.bad = min(self.birth_run, self.bad + 1) if eligible and errors[chosen] > self.birth_error else 0
        if self.live == 1 and self.bad >= self.birth_run:
            self.live = 2
            chosen = 1
            self.banks[1].error = 0.25
            self.bad = 0
        self.banks[chosen].update(x, y, 1.0)

    def state_bytes(self):
        # Complete serialized learner, including scalar fields and inactive bank.
        return max(len(pickle.dumps(self, protocol=5)), deep_bytes(self))
