"""Experimental sparse generalization of LocalMixture. No production changes."""
import copy


def row_probability(table, key, value, size):
    total, counts = table.get(key, (0, {}))
    return (counts.get(value, 0) + 0.5) / (total + 0.5 * size)


def increment(table, key, value):
    if key not in table:
        table[key] = [0, {}]
    row = table[key]
    row[0] += 1
    row[1][value] = row[1].get(value, 0) + 1


def expert():
    return {"transition": {}, "cue": {}, "outcome": {}}


class SparseMixture:
    """Same Bayesian mixture, threshold, growth and buffer rule as LocalMixture."""
    def __init__(self, keys, classes):
        self.keys, self.classes = keys, classes
        self.components = [expert()]
        self.belief = [1.0]
        self.prev = self.pending = None
        self.buffer = []
        self.streak = self.updates = 0

    def predict(self, x, z1=0, z2=0):
        if self.pending is not None:
            raise ValueError("Feedback required")
        weights = []
        n = len(self.components)
        for i, c in enumerate(self.components):
            prior = 0.97 * self.belief[i] + 0.03 / n
            tx = 1 / self.keys if self.prev is None else row_probability(
                c["transition"], self.prev, x, self.keys)
            tz = row_probability(c["cue"], z1, z2, 3)
            weights.append(prior * tx * tz)
        total = sum(weights)
        weights = [w / total for w in weights]
        self.pending = (x, z1, z2, weights)
        return weights

    def probability(self, y):
        x, _, _, weights = self.pending
        return sum(w * row_probability(c["outcome"], x, y, self.classes)
                   for w, c in zip(weights, self.components))

    def candidates(self, x):
        seen = set()
        for c in self.components:
            seen.update(c["outcome"].get(x, (0, {}))[1])
        # All unseen classes have the same probability. Include the first for ties.
        for y in range(self.classes):
            if y not in seen:
                seen.add(y)
                break
        return sorted(seen)

    def prediction(self):
        x = self.pending[0]
        return max(self.candidates(x), key=self.probability)

    @staticmethod
    def update(c, event):
        prev, x, z1, z2, y = event
        if prev is not None:
            increment(c["transition"], prev, x)
        increment(c["cue"], z1, z2)
        increment(c["outcome"], x, y)

    def feedback(self, y):
        if self.pending is None or not 0 <= y < self.classes:
            raise ValueError("Invalid feedback")
        x, z1, z2, weights = self.pending
        terms = [w * row_probability(c["outcome"], x, y, self.classes)
                 for w, c in zip(weights, self.components)]
        probability = sum(terms)
        posterior = [v / probability for v in terms]
        event = [self.prev, x, z1, z2, y]
        if probability < 0.4:
            self.streak += 1
            self.buffer = (self.buffer + [event])[-4:]
        else:
            self.streak = 0
            self.buffer = []
        if self.streak >= 4 and len(self.components) < 12:
            c = expert()
            for old in self.buffer:
                self.update(c, old)
                self.updates += 1
            self.components.append(c)
            posterior = [0.0] * (len(self.components) - 1) + [1.0]
            self.streak = 0
            self.buffer = []
        else:
            winner = max(range(len(posterior)), key=posterior.__getitem__)
            self.update(self.components[winner], event)
            self.updates += 1
            if self.streak >= 4:
                self.streak = 0
                self.buffer = []
        self.belief, self.prev, self.pending = posterior, x, None

    def dense_state(self):
        """Parity diagnostics only; never used in scaled training."""
        sizes = {"transition": self.keys, "cue": 3, "outcome": self.classes}
        components = []
        for c in self.components:
            components.append({name: {
                str(k): [0.5 + counts.get(i, 0) for i in range(sizes[name])]
                for k, (_, counts) in table.items()}
                for name, table in c.items()})
        return copy.deepcopy(dict(version=1, components=components,
            belief=self.belief, prev=self.prev, buffer=self.buffer,
            streak=self.streak, updates=self.updates))
