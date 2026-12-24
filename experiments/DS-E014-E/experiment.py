"""DS-E014-E: fixed-context and shared-structure transfer diagnostics."""
import argparse
import copy
import importlib.util
import json
import math
import pickle
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location('e014d', ROOT / 'experiments/DS-E014-D/experiment.py')
d = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = d
spec.loader.exec_module(d)

DEV = (71000, 71001)
TEST = tuple(range(72000, 72012))
POINTS = (0, 32, 128, 512, 1024)
DIAGNOSTIC = ('local', 'linear', 'interaction', 'oracle', 'uniform', 'majority')
SHARED = ('local', 'linear', 'interaction', 'uniform')


def diagnostic(seed, fixed):
    world = d.worlds.World('C', seed)
    train, probes = [], {}
    for n in range(1025):
        if n in POINTS:
            fork = copy.deepcopy(world)
            fork.rng = random.Random(seed ^ (n << 20) ^ 0xD0D0)
            probes[n] = [fork.step(context=0 if fixed else None, held=True) for _ in range(192)]
        if n < 1024:
            train.append(world.step(context=0 if fixed else None))
    return [], train, {'held': probes}


class SharedWorld:
    """Evaluator-only additive class scores, independent of model parameters.

    Both environments share coordinate semantics. Pair frequencies and nuisance
    sensory distributions change. The unrelated target has independently drawn scores.
    """
    def __init__(self, seed, unrelated):
        r = random.Random(seed ^ 0xA41C)
        def factors():
            return [[r.gauss(0, 1) for _ in range(3)] for _ in range(3)]
        self.target_u, self.target_v = factors(), factors()
        other_u, other_v = factors(), factors()
        self.u, self.v = (other_u, other_v) if unrelated else (self.target_u, self.target_v)
        b = list(range(3))
        r.shuffle(b)
        self.held = {(a, b[a]) for a in range(3)}
        self.seen = [(a, b) for a in range(3) for b in range(3) if (a, b) not in self.held]
        self.rng = random.Random(seed ^ 0xBD31)

    def step(self, target=False, pairs=None):
        r = self.rng
        if pairs is None:
            a, b = r.choices(self.seen, weights=(1, 2, 3, 4, 5, 6) if target else None)[0]
        else:
            a, b = r.choice(pairs)
        # Nuisance observations change distribution across environments.
        z1 = r.choices(range(3), weights=(6, 2, 1) if target else (1, 2, 6))[0]
        z2 = r.choices(range(3), weights=(1, 6, 2) if target else (6, 1, 2))[0]
        u, v = (self.target_u, self.target_v) if target else (self.u, self.v)
        mode = max(range(3), key=lambda y: u[a][y] + v[b][y])
        outcome = mode if r.random() >= 0.1 else r.choice([y for y in range(3) if y != mode])
        return d.worlds.Trial(d.worlds.Observation(a, b, z1, z2), outcome, mode, 0)


def shared(seed, unrelated):
    w = SharedWorld(seed, unrelated)
    prior = [w.step() for _ in range(512)]
    train, probes = [], {'reuse': {}, 'held': {}}
    for n in range(1025):
        if n in POINTS:
            for kind, pairs in (('reuse', w.seen), ('held', sorted(w.held))):
                fork = copy.deepcopy(w)
                fork.rng = random.Random(seed ^ (n << 20) ^ (0xC100 if kind == 'reuse' else 0xC200))
                probes[kind][n] = [fork.step(target=True, pairs=pairs) for _ in range(192)]
        if n < 1024:
            train.append(w.step(target=True))
    return prior, train, probes


def evaluate(name, condition, seed):
    if condition in ('fixed', 'dynamic'):
        prior, train, probes = diagnostic(seed, condition == 'fixed')
    else:
        prior, train, probes = shared(seed, condition == 'unrelated')
    warm, fresh = d.factory(name), d.factory(name)
    if prior:
        d.run(warm, prior)
    curves, acquisition, state = {}, {}, {}
    branches = [('fresh', fresh)] if condition in ('fixed', 'dynamic') else [('warm', warm), ('fresh', fresh)]
    for branch, model in branches:
        curves[branch] = {kind: {} for kind in probes}
        scores = []
        last = 0
        for n in POINTS:
            for t in train[last:n]:
                p = model.predict(t.obs)
                scores.append((int(max(range(3), key=p.__getitem__) == t.outcome),
                               -math.log(max(p[t.outcome], 1e-15)), t.outcome))
                d.finish(model, t.obs, t.outcome, True)
            for kind, points in probes.items():
                curves[branch][kind][str(n)] = d.run(copy.deepcopy(model), points[n], learn=False, labels=False)
            last = n
        acquisition[branch] = {str(n): {'accuracy': statistics.fmean(v[0] for v in scores[:n]),
                                       'log_loss': statistics.fmean(v[1] for v in scores[:n]),
                                       'balanced_accuracy': statistics.fmean(
                                           statistics.fmean(v[0] for v in scores[:n] if v[2] == y)
                                           for y in range(3) if any(v[2] == y for v in scores[:n]))}
                               for n in (32, 1024)}
        state[branch] = dict(d.snapshot(model), updates=getattr(model, 'updates', None))
    return dict(curves=curves, acquisition=acquisition, state=state)


def worker(condition, name, seeds):
    cpu, wall = time.process_time(), time.perf_counter()
    lives = [dict(seed=s, **evaluate(name, condition, s)) for s in seeds]
    return dict(lives=lives, resources=dict(cpu_seconds=time.process_time()-cpu,
                wall_seconds=time.perf_counter()-wall, peak_rss_bytes=d.peak_working_set(), joules=None))


def summarize(results):
    out = {}
    for condition, methods in results.items():
        out[condition] = {}
        for name, result in methods.items():
            lives = result['lives']
            first = lives[0]
            avg = lambda f: statistics.fmean(f(l) for l in lives)
            out[condition][name] = dict(
                curves={b: {k: {n: {metric: avg(lambda l: l['curves'][b][k][n][metric])
                                   for metric in ('accuracy', 'balanced_accuracy', 'log_loss')}
                                for n in points} for k, points in kinds.items()}
                        for b, kinds in first['curves'].items()},
                acquisition={b: {n: {m: avg(lambda l: l['acquisition'][b][n][m])
                                      for m in ('accuracy', 'balanced_accuracy', 'log_loss')} for n in ('32', '1024')}
                             for b in first['acquisition']},
                state={b: {k: (avg(lambda l: l['state'][b][k]) if first['state'][b][k] is not None else None)
                           for k in ('bytes', 'updates')} for b in first['state']})
    def values(c, name, branch, kind, n, metric):
        return [l['curves'][branch][kind][str(n)][metric] for l in results[c][name]['lives']]
    contrasts = {}
    for name in DIAGNOSTIC:
        contrasts['fixed_minus_chance_' + name] = {
            'balanced_accuracy': d.interval(values('fixed', name, 'fresh', 'held', 1024, 'balanced_accuracy'),
                                           [1 / 3] * len(TEST)),
            'log_loss': d.interval(values('fixed', name, 'fresh', 'held', 1024, 'log_loss'),
                                  [math.log(3)] * len(TEST))}
        contrasts['fixed_minus_dynamic_' + name] = {
            metric: d.interval(values('fixed', name, 'fresh', 'held', 1024, metric),
                               values('dynamic', name, 'fresh', 'held', 1024, metric))
            for metric in ('accuracy', 'balanced_accuracy', 'log_loss')}
    for name in SHARED:
        for kind in ('reuse', 'held'):
            for n in POINTS:
                for condition in ('shared', 'unrelated'):
                    contrasts[f'{condition}_{name}_{kind}_{n}'] = {
                        metric: d.interval(values(condition, name, 'warm', kind, n, metric),
                                           values(condition, name, 'fresh', kind, n, metric))
                        for metric in ('accuracy', 'balanced_accuracy', 'log_loss')}
            # Difference-in-differences at zero target updates isolates source benefit.
            for metric in ('accuracy', 'balanced_accuracy', 'log_loss'):
                def gain(c):
                    return [a-b for a, b in zip(values(c, name, 'warm', kind, 0, metric),
                                               values(c, name, 'fresh', kind, 0, metric))]
                contrasts[f'shared_minus_unrelated_gain_{name}_{kind}_{metric}'] = d.interval(gain('shared'), gain('unrelated'))
    return dict(methods=out, contrasts=contrasts)


def sanity():
    for s in DEV:
        for fixed in (True, False):
            _, train, probes = diagnostic(s, fixed)
            held = d.worlds.World('C', s).held
            assert all((t.obs.a, t.obs.b) not in held for t in train)
            assert all((t.obs.a, t.obs.b) in held for ts in probes['held'].values() for t in ts)
            if fixed:
                assert all(t.context == 0 for t in train)
        for unrelated in (False, True):
            prior, train, probes = shared(s, unrelated)
            w = SharedWorld(s, unrelated)
            assert all((t.obs.a, t.obs.b) not in w.held for t in prior + train)
            for kind, points in probes.items():
                assert all(((t.obs.a, t.obs.b) in w.held) == (kind == 'held')
                           for ts in points.values() for t in ts)
        assert diagnostic(s, True) == diagnostic(s, True)
        assert shared(s, False) == shared(s, False)
    assert set(DEV).isdisjoint(TEST)


def main():
    p = argparse.ArgumentParser()
    modes = p.add_mutually_exclusive_group(required=True)
    for flag in ('dev', 'test', 'worker'):
        modes.add_argument('--' + flag, action='store_true')
    p.add_argument('--split', choices=('dev', 'test'))
    p.add_argument('--condition', choices=('fixed', 'dynamic', 'shared', 'unrelated'))
    p.add_argument('--method', choices=d.METHODS)
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    if args.dev:
        sanity()
        for condition in ('fixed', 'dynamic', 'shared', 'unrelated'):
            for name in DIAGNOSTIC if condition in ('fixed', 'dynamic') else SHARED:
                result = evaluate(name, condition, DEV[0])
                for kinds in result['curves'].values():
                    for points in kinds.values():
                        for metrics in points.values():
                            assert all(math.isfinite(metrics[k]) for k in ('accuracy', 'balanced_accuracy', 'log_loss'))
        print('Dev structural sanity PASS')
        return
    if args.worker:
        if not all((args.split, args.condition, args.method)):
            p.error('worker requires split, condition and method')
        print(json.dumps(worker(args.condition, args.method, DEV if args.split == 'dev' else TEST), allow_nan=False))
        return
    if not args.out:
        p.error('--test requires --out')
    if args.out.exists():
        p.error('output already exists; preserve the original test result')
    results = {}
    for condition in ('fixed', 'dynamic', 'shared', 'unrelated'):
        results[condition] = {}
        for name in DIAGNOSTIC if condition in ('fixed', 'dynamic') else SHARED:
            proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--worker', '--split', 'test',
                                   '--condition', condition, '--method', name], capture_output=True, text=True, check=True)
            results[condition][name] = json.loads(proc.stdout)
    output = dict(seeds=TEST, results=results, summary=summarize(results))
    with args.out.open('x', encoding='utf-8') as f:
        json.dump(output, f, indent=2, allow_nan=False)
        f.write('\n')
    print('Test complete:', args.out)


if __name__ == '__main__':
    main()
