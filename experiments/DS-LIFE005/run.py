"""LIFE005: vary layer width only; reuse LIFE004 learners without modification."""
import argparse
import ctypes
import gzip
import hashlib
import importlib.util
import json
import os
import pickle
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'DS-LIFE004' / 'run.py'
spec = importlib.util.spec_from_file_location('life004', BASE)
life = importlib.util.module_from_spec(spec)
sys.modules['life004'] = life
spec.loader.exec_module(life)
WIDTHS = (12, 24, 48)
CHECKS = (16, 64, 256, 512)
METHODS = ('planner', 'q', 'fresh', 'unrelated', 'random')
GOALS = life.GOALS


def sha(path):
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


class World:
    def __init__(self, seed, width):
        labels = random.Random(4004).sample(range(100, 1000000), 8 + 3 * width)
        self.layers = [labels[:8]] + [labels[8+i*width:8+(i+1)*width] for i in range(3)]
        rng = random.Random(seed)
        self.edges = {(d, s, a): rng.choice(self.layers[d+1] if d < 3 else GOALS)
                      for d in range(4) for s in self.layers[d] for a in range(3)}

    def step(self, d, s, a):
        return self.edges[d, s, a]

    def reachable(self, start):
        states = {start}
        for d in range(4):
            states = {self.step(d, s, a) for s in states for a in range(3)}
        return states


def rss():
    if os.name == 'nt':
        from ctypes import wintypes
        class Info(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('faults', wintypes.DWORD)] + [
                (str(i), ctypes.c_size_t) for i in range(8)]
        info = Info()
        info.cb = ctypes.sizeof(info)
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        fn = ctypes.windll.psapi.GetProcessMemoryInfo
        fn.argtypes = (wintypes.HANDLE, ctypes.POINTER(Info), wintypes.DWORD)
        if not fn(kernel.GetCurrentProcess(), ctypes.byref(info), info.cb):
            raise RuntimeError('RSS unavailable')
        return getattr(info, '0')
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)


def values(model, d, s, goal):
    if isinstance(model, life.Q):
        return [model.q.get((d, s, a, goal), 0.0) for a in range(3)]
    return [model.action(d, s, a, goal) for a in range(3)]


def evaluate(model, world, seen):
    before = pickle.dumps(model, protocol=5)
    paths, trials = [], []
    for i, start in enumerate(world.layers[0]):
        acts = life.reserved(i)
        s = start
        covered = 0
        for d, a in enumerate(acts):
            covered += (d, s, a) in seen
            s = world.step(d, s, a)
        pred = [model.predict_path(start, acts, g) for g in GOALS]
        paths.append([s, covered, pred])
        for a in GOALS:
            for b in GOALS:
                if a == b:
                    continue
                for goal in (a, b, a):
                    s, actions, ties, zeros, forecast = start, [], 0, 0, None
                    for d in range(4):
                        act, val = model.choose(d, s, goal)
                        vals = values(model, d, s, goal)
                        ties += vals.count(max(vals)) > 1
                        zeros += max(vals) == 0
                        if forecast is None:
                            forecast = val
                        actions.append(act)
                        s = world.step(d, s, act)
                    trials.append([i, a, b, goal, s, actions, forecast, ties, zeros])
    after = pickle.loads(pickle.dumps(model, protocol=5))
    after.ops = pickle.loads(before).ops
    if pickle.dumps(after, protocol=5) != before:
        raise RuntimeError('assessment changed learned state')
    return {'paths': paths, 'trials': trials}


def random_control(world, seed):
    rng = random.Random(seed ^ 0x771abc)
    paths, trials = [], []
    for i, start in enumerate(world.layers[0]):
        s = start
        for d, a in enumerate(life.reserved(i)):
            s = world.step(d, s, a)
        guess = rng.randrange(3)
        paths.append([s, None, [float(g == guess) for g in GOALS]])
        for a in GOALS:
            for b in GOALS:
                if a == b:
                    continue
                for goal in (a, b, a):
                    s, actions = start, []
                    for d in range(4):
                        act = rng.randrange(3)
                        actions.append(act)
                        s = world.step(d, s, act)
                    trials.append([i, a, b, goal, s, actions, 1/3, None, None])
    return {'paths': paths, 'trials': trials}


def run(split):
    lock = json.loads((HERE / 'lock.json').read_text(encoding='utf-8'))
    for file, expected in lock['sha256'].items():
        if sha(HERE / file) != expected:
            raise RuntimeError('hash mismatch: ' + file)
    if sha(BASE) != lock['life004_sha256']:
        raise RuntimeError('LIFE004 source changed')
    if (life.DEPTH, life.ACTIONS, life.STARTS, life.GOALS) != (4, 3, 8, (0, 1, 2)):
        raise RuntimeError('LIFE004 birth configuration changed')
    out = HERE / split
    out.mkdir(exist_ok=False)
    seeds = range(750000, 750004) if split == 'dev' else range(751000, 751016)
    cpu = defaultdict(float)
    width_cpu = {str(w): defaultdict(float) for w in WIDTHS}
    sizes = defaultdict(int)
    with gzip.open(out / 'raw.jsonl.gz', 'wt', encoding='utf-8') as f:
        for width in WIDTHS:
            for seed in seeds:
                world, other = World(seed, width), World(seed + 100000, width)
                records = list(life.stream(world, seed))
                unrelated = list(life.stream(other, seed))
                oracle = [sorted(world.reachable(s)) for s in world.layers[0]]
                entry = {'width': width, 'seed': seed, 'oracle': oracle,
                         'edges': [[*k, v] for k, v in world.edges.items()],
                         'stream': records, 'unrelated_stream': unrelated, 'checks': []}
                for check in CHECKS:
                    seen = {tuple(r[:3]) for r in records[:check]}
                    item = {'exposure': check, 'observed_rows': len(seen),
                            'total_rows': len(world.edges), 'methods': {}}
                    for method in METHODS:
                        t = time.process_time()
                        if method == 'random':
                            result = random_control(world, seed + check)
                            size, ops = 0, 0
                        else:
                            data = unrelated[:check] if method == 'unrelated' else records[:check]
                            model = life.Q(data) if method == 'q' else life.Planner(data)
                            size = len(pickle.dumps(model, protocol=5))
                            result = evaluate(model, world, seen)
                            ops = model.ops
                        elapsed = time.process_time() - t
                        cpu[method] += elapsed
                        width_cpu[str(width)][method] += elapsed
                        sizes[method] = max(sizes[method], size)
                        if cpu[method] > 300 or size > 64*1024**2 or rss() > 512*1024**2:
                            raise RuntimeError('resource budget exceeded')
                        item['methods'][method] = dict(result, bytes=size, ops=ops)
                    entry['checks'].append(item)
                f.write(json.dumps(entry, separators=(',', ':')) + '\n')
    (out / 'resources.json').write_text(json.dumps({
        'cpu_seconds': dict(cpu), 'cpu_seconds_by_width': width_cpu, 'max_state_bytes': dict(sizes),
        'peak_rss_bytes': rss(), 'energy': 'NOT_MEASURED'}, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('split', choices=('dev', 'test'))
    run(parser.parse_args().split)
