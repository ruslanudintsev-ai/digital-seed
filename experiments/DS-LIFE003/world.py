"""Synthetic evaluator. Only the runner may inspect maps or optimal paths."""
import hashlib
import random


def seed_for(seed, label):
    return int.from_bytes(hashlib.sha256(f"{seed}:{label}".encode()).digest()[:16], "big")


class World:
    def __init__(self, seed, symbols=None):
        rng = random.Random(seed)
        symbols = symbols if symbols is not None else rng.sample(range(2**31), 16 * 3 + 4 + 4)
        self.symbols = symbols
        self.starts = {p: symbols[i * 16:(i + 1) * 16] for i, p in enumerate("ABC")}
        shared, new = symbols[48:52], symbols[52:56]
        self.reward = {}
        self.maps = {}
        self.mids = {"A": shared, "B": shared, "C": shared, "I": new}
        for group, mids in (("shared", shared), ("independent", new)):
            good = set(rng.sample(mids, 2))
            for m in mids:
                a = rng.randrange(2) if m in good else -1
                self.reward[m] = tuple(int(i == a) for i in range(2))
        for phase in "ABCI":
            mids = self.mids[phase]
            good = [m for m in mids if sum(self.reward[m])]
            bad = [m for m in mids if not sum(self.reward[m])]
            self.maps[phase] = {}
            for start in self.starts["C" if phase == "I" else phase]:
                pair = [rng.choice(good), rng.choice(bad)]
                rng.shuffle(pair)
                self.maps[phase][start] = tuple(pair)

    def transition(self, phase, obs, action):
        if action not in (0, 1):
            raise ValueError("action")
        if obs in self.maps[phase]:
            return self.maps[phase][obs][action], 0
        return None, self.reward[obs][action]

    def good_path(self, phase, start, action):
        return int(sum(self.reward[self.maps[phase][start][action]]) > 0)


class Stream:
    """Persistent shuffled full cycles; RNG and unfinished bag are checkpointed."""
    def __init__(self, world, phase, seed, label):
        self.world, self.phase = world, phase
        self.rng = random.Random(seed_for(seed, "order:" + label))
        self.starts = world.starts["C" if phase == "I" else phase]
        self.bag = []
        self.position = 0

    def next(self):
        if not self.bag:
            self.bag = list(self.starts)
            self.rng.shuffle(self.bag)
        self.position += 1
        return self.bag.pop()
