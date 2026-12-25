"""Causal two-slot memory with a continuously trained, bounded fast challenger."""
from copy import deepcopy
from legacy import Bank, Learner, deep_bytes
import pickle


class Evidence:
    def __init__(self, detector):
        if detector not in ("gate", "cusum"):
            raise ValueError("unknown detector")
        self.detector = detector
        self.active = Bank(4, 1.0)
        self.saved = None
        self.fast = Bank(4, 1.0)
        self.age = 0
        self.fast_seen = 0
        self.runs = [0, 0]
        self.adv = [0.0, 0.0]
        self.cusum = 0.0

    def predict(self, x):
        return self.active.predict(x)

    def forecast(self, x):
        return (self.active.predict(x), self.fast.predict(x),
                self.saved.predict(x) if self.saved is not None else None)

    def observe(self, x, y, forecast):
        # Forecasts were captured before y was revealed.
        active_loss = min(9.0, (forecast[0] - y) ** 2)
        alternatives = (self.fast, self.saved)
        for i, bank in enumerate(alternatives):
            if bank is not None:
                loss = min(9.0, (forecast[i + 1] - y) ** 2)
                self.adv[i] = 0.9 * self.adv[i] + 0.1 * (active_loss - loss)
                self.runs[i] = min(8, self.runs[i] + 1) if self.adv[i] > 0.15 else 0
        best = max((i for i, b in enumerate(alternatives) if b is not None),
                   key=lambda i: self.adv[i])  # ties prefer fast
        self.age = min(16, self.age + 1)
        self.cusum = min(6.0, max(0.0, self.cusum + active_loss - 0.20))
        if self.detector == "gate":
            eligible = [i for i, b in enumerate(alternatives) if b is not None and self.runs[i] >= 8]
            trigger = bool(eligible)
            if eligible:
                best = max(eligible, key=lambda i: self.adv[i])
        else:
            trigger = self.cusum >= 6.0
        switched = self.age >= 16 and self.fast_seen >= 16 and trigger
        if switched:
            old = self.active
            self.active = deepcopy(alternatives[best])
            self.saved = old
            self.age = 0
            self.runs = [0, 0]
            self.adv = [0.0, 0.0]
            self.cusum = 0.0
        self.active.update(x, y, 1.0)
        self.fast.update(x, y, 0.90)
        self.fast_seen = min(16, self.fast_seen + 1)
        return switched

    def state_bytes(self):
        return max(len(pickle.dumps(self, protocol=5)), deep_bytes(self))

    def stored_predictions(self, x):
        # Evaluation only. No oracle selection is exposed to the learner.
        return [b.predict(x) for b in (self.active, self.saved) if b is not None]


def create(kind, config):
    if kind in ("gate", "cusum"):
        return Evidence(kind)
    if kind in ("select", "sign", "forget"):
        return Learner(kind, config)
    raise ValueError("unknown method")
