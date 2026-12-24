"""Online local mixture of categorical predictors. No world or evaluator imports."""
import copy
import json

from .lifelong import atomic_write, digest, encode, read_json


def distribution(table, key, size):
    row = table.get(str(key), [0.5] * size)
    total = sum(row)
    return [v / total for v in row]


def normalize(values):
    total = sum(values)
    return [v / total for v in values]


def expert():
    return {"transition": {}, "cue": {}, "outcome": {}}


def increment(table, key, value, size):
    table.setdefault(str(key), [0.5] * size)[value] += 1


def update(component, event):
    prev, x, z1, z2, y = event
    if prev is not None:
        increment(component["transition"], prev, x, 9)
    increment(component["cue"], z1, z2, 3)
    increment(component["outcome"], x, y, 3)


class LocalMixture:
    """One pending prediction at a time; only observable signals enter this API."""
    def __init__(self):
        self.components = [expert()]
        self.belief = [1.0]
        self.prev = None
        self.buffer = []
        self.streak = 0
        self.updates = 0
        self.pending = None

    def predict(self, obs):
        if self.pending is not None:
            raise ValueError("Feedback required before next prediction")
        x = 3 * obs.a + obs.b
        weights, rows = [], []
        n = len(self.components)
        for i, component in enumerate(self.components):
            prior = 0.97 * self.belief[i] + 0.03 / n
            tx = (1 / 9 if self.prev is None else
                  distribution(component["transition"], self.prev, 9)[x])
            tz = distribution(component["cue"], obs.z1, 3)[obs.z2]
            weights.append(prior * tx * tz)
            rows.append(distribution(component["outcome"], x, 3))
        weights = normalize(weights)
        self.pending = (x, obs.z1, obs.z2, weights, rows)
        return [sum(w * row[y] for w, row in zip(weights, rows)) for y in range(3)]

    def feedback(self, y, learn=True):
        if self.pending is None or type(y) is not int or not 0 <= y < 3:
            raise ValueError("Expected pending prediction and observable outcome")
        x, z1, z2, weights, rows = self.pending
        probability = sum(w * row[y] for w, row in zip(weights, rows))
        posterior = normalize([w * row[y] for w, row in zip(weights, rows)])
        event = [self.prev, x, z1, z2, y]
        if learn:
            if probability < 0.4:
                self.streak += 1
                self.buffer = (self.buffer + [event])[-4:]
            else:
                self.streak = 0
                self.buffer = []
            if self.streak >= 4 and len(self.components) < 12:
                component = expert()
                for old in self.buffer:
                    update(component, old)
                    self.updates += 1
                self.components.append(component)
                posterior = [0.0] * (len(self.components) - 1) + [1.0]
                self.streak = 0
                self.buffer = []
            else:
                winner = max(range(len(posterior)), key=posterior.__getitem__)
                update(self.components[winner], event)
                self.updates += 1
                if self.streak >= 4:
                    self.streak = 0
                    self.buffer = []
        self.belief = posterior
        self.prev = x
        self.pending = None

    def state(self):
        if self.pending is not None:
            raise ValueError("Checkpoint only at feedback boundaries")
        return copy.deepcopy({"version": 1, "components": self.components,
                              "belief": self.belief, "prev": self.prev,
                              "buffer": self.buffer, "streak": self.streak,
                              "updates": self.updates})

    @classmethod
    def restore(cls, state):
        if state["version"] != 1 or not 1 <= len(state["components"]) <= 12:
            raise ValueError("Unsupported synthetic learner state")
        obj = cls()
        for key in ("components", "belief", "prev", "buffer", "streak", "updates"):
            setattr(obj, key, copy.deepcopy(state[key]))
        if len(obj.belief) != len(obj.components):
            raise ValueError("Inconsistent component weights")
        return obj

    def save(self, path):
        state = self.state()
        atomic_write(path, encode({"state": state, "sha256": digest(state)}))

    @classmethod
    def load(cls, path):
        envelope = read_json(path)
        if digest(envelope["state"]) != envelope["sha256"]:
            raise ValueError("Checkpoint checksum mismatch")
        return cls.restore(envelope["state"])
