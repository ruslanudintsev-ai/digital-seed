"""Learners receive only observations, chosen actions and observed consequences."""
import random

ALPHA, GAMMA, EPSILON = 0.2, 0.95, 0.1


class Policy:
    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.updates = 0
        self.lookups = 0

    def values(self, obs):
        raise NotImplementedError

    def act(self, obs, explore=True):
        if explore and self.rng.random() < EPSILON:
            return self.rng.randrange(2)
        values = self.values(obs)
        if values[0] == values[1]:
            return self.rng.randrange(2)
        return int(values[1] > values[0])

    def observe(self, obs, action, reward, nxt):
        self.updates += 1


class Q(Policy):
    def __init__(self, seed):
        super().__init__(seed)
        self.table = {}

    def values(self, obs):
        self.lookups += 1
        return self.table.get(obs, (0.0, 0.0))

    def observe(self, obs, action, reward, nxt):
        super().observe(obs, action, reward, nxt)
        target = reward if nxt is None else reward + GAMMA * max(self.values(nxt))
        row = self.table.setdefault(obs, [0.0, 0.0])
        row[action] += ALPHA * (target - row[action])


class Model(Policy):
    """Empirical joint (next observation, reward) counts. No world access."""
    def __init__(self, seed, nearest=False):
        super().__init__(seed)
        self.counts = {}
        self.nearest = nearest

    def observe(self, obs, action, reward, nxt):
        super().observe(obs, action, reward, nxt)
        outcomes = self.counts.setdefault((obs, action), {})
        key = (nxt, reward)
        outcomes[key] = outcomes.get(key, 0) + 1

    def estimate(self, obs, action, continuation):
        self.lookups += 1
        outcomes = self.counts.get((obs, action), {})
        total = sum(outcomes.values())
        if not total:
            return 0.0
        value = 0.0
        for (nxt, reward), count in outcomes.items():
            future = 0.0
            if continuation and not self.nearest and nxt is not None:
                future = max(self.estimate(nxt, a, False) for a in range(2))
            value += count * (reward + GAMMA * future)
        return value / total

    def values(self, obs):
        return tuple(self.estimate(obs, a, True) for a in range(2))


class RandomPolicy(Policy):
    def act(self, obs, explore=True):
        return self.rng.randrange(2)

    def observe(self, obs, action, reward, nxt):
        pass


def make_policy(name, seed):
    if name == "q":
        return Q(seed)
    if name == "model":
        return Model(seed)
    if name == "nearest":
        return Model(seed, nearest=True)
    if name == "random":
        return RandomPolicy(seed)
    raise ValueError(name)
