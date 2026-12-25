"""Causal fixed-size banks. Detector choice changes only the trigger."""
from copy import deepcopy
import pickle

from legacy import Bank, Learner, deep_bytes


class Evidence:
    def __init__(self, detector):
        if detector not in ("gate", "cusum"):
            raise ValueError("unknown detector")
        self.detector = detector
        self.active = Bank(4, 1.0)
        self.saved = None
        self.fast = Bank(4, 1.0)
        self.saved_enabled = True
        self.age = self.fast_seen = 0
        self.runs = [0, 0]
        self.adv = [0.0, 0.0]
        self.cusum = 0.0

    def predict(self, x):
        return self.active.predict(x)

    def forecast(self, x):
        # Even the disabled control computes saved forecasts for equal work.
        return (self.active.predict(x), self.fast.predict(x),
                self.saved.predict(x) if self.saved is not None else None)

    def observe(self, x, y, forecast):
        active_loss = min(9.0, (forecast[0] - y) ** 2)
        banks = (self.fast, self.saved)
        present = [0] + ([1] if self.saved is not None else [])
        for i in present:
            loss = min(9.0, (forecast[i + 1] - y) ** 2)
            self.adv[i] = 0.9 * self.adv[i] + 0.1 * (active_loss - loss)
            self.runs[i] = min(8, self.runs[i] + 1) if self.adv[i] > 0.15 else 0
        available = [i for i in present if i == 0 or self.saved_enabled]
        eligible = [i for i in available if self.runs[i] >= 8]
        # Shared ranking, including fallback and fast-first ties.
        best = max(eligible or available, key=lambda i: self.adv[i])
        self.age = min(16, self.age + 1)
        self.cusum = min(6.0, max(0.0, self.cusum + active_loss - 0.20))
        trigger = bool(eligible) if self.detector == "gate" else self.cusum >= 6.0
        source = None
        if self.age >= 16 and self.fast_seen >= 16 and trigger:
            source = ("fast", "saved")[best]
            old = self.active
            self.active = deepcopy(banks[best])
            self.saved = old
            self.age = 0
            self.runs = [0, 0]
            self.adv = [0.0, 0.0]
            self.cusum = 0.0
        self.active.update(x, y, 1.0)
        self.fast.update(x, y, 0.90)
        self.fast_seen = min(16, self.fast_seen + 1)
        return source

    def state_bytes(self):
        return max(len(pickle.dumps(self, protocol=5)), deep_bytes(self))


def create(kind, config):
    if kind in ("gate", "cusum", "saved_off", "fresh"):
        return Evidence("cusum" if kind == "cusum" else "gate")
    if kind in ("sign", "forget"):
        return Learner(kind, config)
    raise ValueError("unknown method")
