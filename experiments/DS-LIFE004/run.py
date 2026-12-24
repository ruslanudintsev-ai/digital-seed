"""Frozen goal change experiment. Standard library; see PROTOCOL.md."""
import argparse
import copy
import hashlib
import json
import pickle
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEPTH, ACTIONS, STARTS, WIDTH = 4, 3, 8, 12
CHECKS = (16, 64, 256, 512)
GOALS = (0, 1, 2)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n', encoding='utf-8')


class World:
    def __init__(self, seed):
        symbols = random.Random(4004).sample(range(100, 1000000), STARTS + 3 * WIDTH)
        self.layers = [symbols[:STARTS]] + [symbols[STARTS+i*WIDTH:STARTS+(i+1)*WIDTH] for i in range(3)]
        rng = random.Random(seed)
        self.edges = {(d, s, a): rng.choice(self.layers[d+1] if d < 3 else GOALS)
                      for d in range(DEPTH) for s in self.layers[d] for a in range(ACTIONS)}

    def step(self, d, s, a):
        return self.edges[d, s, a]

    def feasible(self):
        for s in self.layers[0]:
            reach = {s}
            for d in range(DEPTH):
                reach = {self.step(d, x, a) for x in reach for a in range(ACTIONS)}
            if reach != set(GOALS):
                return False
        return True


def reserved(i):
    return tuple((i // (3**d) + d) % ACTIONS for d in range(DEPTH))


def stream(world, seed):
    rng = random.Random(seed ^ 0xabc123)
    for episode in range(128):
        i = episode % STARTS
        actions = tuple(rng.randrange(ACTIONS) for _ in range(DEPTH))
        while actions == reserved(i):
            actions = tuple(rng.randrange(ACTIONS) for _ in range(DEPTH))
        s = world.layers[0][i]
        for d, a in enumerate(actions):
            n = world.step(d, s, a)
            yield d, s, a, n
            s = n


def counts(records):
    table = defaultdict(Counter)
    for d, s, a, n in records:
        table[d, s, a][n] += 1
    return dict(table)


class Planner:
    def __init__(self, records):
        self.table = counts(records)
        self.ops = len(records)

    def value(self, d, s, goal, forced=None):
        if d == DEPTH:
            return float(s == goal)
        actions = range(ACTIONS) if forced is None else (forced[d],)
        return max(self.action(d, s, a, goal, forced) for a in actions)

    def action(self, d, s, a, goal, forced=None):
        self.ops += 1
        row = self.table.get((d, s, a), {})
        total = sum(row.values())
        return sum(c * self.value(d+1, n, goal, forced) for n, c in row.items()) / total if total else 0.0

    def choose(self, d, s, goal):
        vals = [self.action(d, s, a, goal) for a in range(ACTIONS)]
        return max(range(ACTIONS), key=lambda a: vals[a]), max(vals)

    def predict_path(self, s, actions, goal):
        return self.value(0, s, goal, actions)


class Q:
    """Finite horizon fitted tabular Q, with all observed outcomes relabeled."""
    def __init__(self, records):
        self.q = {}
        self.ops = len(records)
        self.rows = counts(records)
        for d in reversed(range(DEPTH)):
            for (depth, s, a), row in self.rows.items():
                if depth != d:
                    continue
                for g in {n for (level, _, _), r in self.rows.items() if level == 3 for n in r}:
                    self.ops += 1 + len(row)
                    self.q[d, s, a, g] = sum(c * (float(n == g) if d == 3 else
                        max(self.q.get((d+1, n, b, g), 0.0) for b in range(ACTIONS)))
                        for n, c in row.items()) / sum(row.values())

    def choose(self, d, s, goal):
        self.ops += ACTIONS
        vals = [self.q.get((d, s, a, goal), 0.0) for a in range(ACTIONS)]
        return max(range(ACTIONS), key=lambda a: vals[a]), max(vals)

    def predict_path(self, s, actions, goal):
        # Policy evaluation by backward fitted Q for this fixed action sequence.
        v = {}
        for d in reversed(range(DEPTH)):
            new = {}
            for (depth, x, a), row in self.rows.items():
                if depth != d or a != actions[d]:
                    continue
                self.ops += 1 + len(row)
                new[x] = sum(c * (float(n == goal) if d == 3 else v.get(n, 0.0))
                             for n, c in row.items()) / sum(row.values())
            v = new
        return v.get(s, 0.0)


def shuffled(records, seed):
    rng = random.Random(seed)
    result = []
    for d in range(DEPTH):
        part = [r for r in records if r[0] == d]
        ns = [r[3] for r in part]
        rng.shuffle(ns)
        result.extend((d, s, a, n) for (_, s, a, _), n in zip(part, ns))
    return result


def evaluate(model, world):
    before = pickle.dumps(model, protocol=5)
    paths, trials = [], []
    for i, start in enumerate(world.layers[0]):
        actions = reserved(i)
        s = start
        for d, a in enumerate(actions):
            s = world.step(d, s, a)
        pred = [model.predict_path(start, actions, g) for g in GOALS]
        paths.append({'actual': s, 'prediction': pred, 'correct': int(max(range(3), key=pred.__getitem__) == s)})
        for a in GOALS:
            for b in GOALS:
                if a == b:
                    continue
                for goal in (a, b, a):
                    s, actions, forecast = start, [], None
                    for d in range(DEPTH):
                        act, val = model.choose(d, s, goal)
                        if forecast is None:
                            forecast = val
                        actions.append(act)
                        s = world.step(d, s, act)
                    trials.append({'start': i, 'pair': [a,b], 'goal': goal, 'outcome': s,
                                   'actions': actions, 'forecast': forecast, 'success': int(s == goal)})
    # Operation counters are instrumentation, not learned state.
    after = pickle.loads(pickle.dumps(model, protocol=5))
    after.ops = pickle.loads(before).ops
    assert pickle.dumps(after, protocol=5) == before, 'frozen state changed'
    return {'paths': paths, 'trials': trials}


def run(split):
    lock = json.loads((HERE / 'lock.json').read_text())
    for file, sha in lock['sha256'].items():
        assert digest(HERE / file) == sha, 'protocol hash mismatch: ' + file
    out = HERE / split
    out.mkdir(exist_ok=False)
    seeds = range(740000, 740004) if split == 'dev' else range(741000, 741016)
    raw = []
    costs = defaultdict(float)
    import sys, ctypes, os
    def rss():
        if os.name == 'nt':
            from ctypes import wintypes
            class C(ctypes.Structure):
                _fields_ = [('cb', wintypes.DWORD), ('faults', wintypes.DWORD)] + [(str(i), ctypes.c_size_t) for i in range(8)]
            c = C(); c.cb = ctypes.sizeof(c)
            k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = wintypes.HANDLE
            f = ctypes.windll.psapi.GetProcessMemoryInfo
            f.argtypes = (wintypes.HANDLE, ctypes.POINTER(C), wintypes.DWORD)
            if not f(k.GetCurrentProcess(), ctypes.byref(c), c.cb): raise RuntimeError('RSS failed')
            return getattr(c, '0')
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)
    for seed in seeds:
        world, other = World(seed), World(seed + 100000)
        if not world.feasible():
            raise RuntimeError('oracle feasibility failed: ' + str(seed))
        records, unrelated = list(stream(world, seed)), list(stream(other, seed))
        for check in CHECKS:
            for method in ('planner', 'q', 'shuffle', 'fresh', 'unrelated'):
                t = time.process_time()
                data = records[:check]
                if method == 'shuffle': data = shuffled(data, seed)
                if method == 'fresh': data = []
                if method == 'unrelated': data = unrelated[:check]
                model = Q(data) if method == 'q' else Planner(data)
                size = len(pickle.dumps(model, protocol=5))
                result = evaluate(model, world)
                costs[method] += time.process_time() - t
                if costs[method] > 300 or size > 64*1024**2 or rss() > 512*1024**2:
                    raise RuntimeError('resource budget exceeded')
                raw.append(dict(seed=seed, checkpoint=check, method=method, bytes=size, ops=model.ops, **result))
        dump(out / 'raw.json', raw)
    dump(out / 'resources.json', {'cpu_seconds': dict(costs), 'peak_rss_bytes': rss(), 'energy': 'NOT_MEASURED'})


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('split', choices=('dev','test'))
    run(p.parse_args().split)
