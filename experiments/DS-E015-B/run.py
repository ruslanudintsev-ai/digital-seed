"""Bounded synthetic selective recall experiment. Test requires a committed start record."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import subprocess
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location('e015a', HERE.parent / 'DS-E015-A/run.py')
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)
D, K, P = A.D, A.K, A.P
DEV = tuple(range(91200, 91204))
TEST = tuple(range(91300, 91308))
COUNTS = (6, 16, 32, 48)
NOISE = (0.0, 0.05, 0.10)
METHODS = ('matrix', 'matrix_gate', 'willshaw', 'nn', 'nn_gate', 'exact')


def utc():
    return datetime.now(timezone.utc).isoformat()


def dump(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n', encoding='utf-8')


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def worlds(seed):
    """Evaluator only. Paired memories deliberately share five active coordinates."""
    rng = random.Random(seed)
    patterns = []
    while len(patterns) < 24:
        core = set(rng.sample(range(D), K-1))
        options = rng.sample(sorted(set(range(D)) - core), 2)
        pair = [core | {i} for i in options]
        pair = [[int(i in s) for i in range(D)] for s in pair]
        if all(p not in patterns for p in pair):
            patterns.extend(pair)
    near, unrelated = [], []
    while len(near) < 24:
        base = patterns[len(near)]
        on = [i for i, v in enumerate(base) if v]
        off = [i for i, v in enumerate(base) if not v]
        swaps = 1 if len(near) % 2 == 0 else 2
        p = base.copy()
        for i in rng.sample(on, swaps):
            p[i] = 0
        for i in rng.sample(off, swaps):
            p[i] = 1
        if p not in patterns and p not in near:
            near.append(p)
    while len(unrelated) < 24:
        p = A.pattern(rng)
        if p not in patterns and p not in near and p not in unrelated:
            unrelated.append(p)
    return patterns, near, unrelated


def cues(seed, patterns, near, unrelated):
    rng = random.Random(seed ^ 0x5EED)
    out = []
    for group, bank in (('known', patterns), ('near', near), ('unrelated', unrelated)):
        for index, p in enumerate(bank):
            for count in COUNTS:
                for _ in range(2):
                    visible = set(rng.sample(range(D), count))
                    mask = [i in visible for i in range(D)]
                    flips = [rng.random() for _ in range(D)]
                    for noise in NOISE:
                        values = [int(p[i] ^ (flips[i] < noise)) if mask[i] else 0 for i in range(D)]
                        out.append((group, index, count, noise, p, values, mask))
    return out


def matrix_prediction(model, values, mask, n, gated):
    # Same scores and completion rule as E015-A. Gate uses observed values only.
    visible = [i for i in range(D) if mask[i]]
    scores = [sum(row[j] * (values[j] - P) for j in visible) for row in model.weights]
    pred = A.complete(scores, values, mask)
    if not gated or pred is None:
        return pred, None
    active = [i for i in visible if values[i]]
    if len(active) < 2:
        return None, None
    pair = sum(model.weights[i][j] for i in active for j in active if i != j) / (len(active)*(len(active)-1)*n)
    missing = sorted((i for i in range(D) if not mask[i]), key=lambda i: -scores[i])
    need = max(0, min(len(missing), K - sum(values[i] for i in visible)))
    margin = (scores[missing[need-1]] - scores[missing[need]]) if 0 < need < len(missing) else 0.0
    return pred, pair + margin / (n * len(visible))


def nn_prediction(bank, values, mask, gated):
    if not gated:
        return A.search(bank, values, mask), None
    candidates = []
    visible = [i for i in range(D) if mask[i]]
    for p in bank:
        overlap = sum(p[i]*values[i] for i in visible)
        mismatch = sum(p[i] != values[i] for i in visible)
        if overlap >= 2:
            candidates.append((overlap - P*mismatch, p))
    candidates.sort(key=lambda item: -item[0])
    if not candidates or (len(candidates) > 1 and candidates[0][0] == candidates[1][0]):
        return None, None
    best, p = candidates[0]
    margin = best - candidates[1][0] if len(candidates) > 1 else best
    return {i for i in range(D) if not mask[i] and p[i]}, (best + margin) / K


class Willshaw:
    """Binary co-occurrence (OR) memory, zero diagonal, one pass."""
    def __init__(self):
        self.w = [[0]*D for _ in range(D)]

    def learn(self, p):
        on = [i for i, v in enumerate(p) if v]
        for i in on:
            for j in on:
                if i != j:
                    self.w[i][j] = 1

    def recall(self, values, mask):
        on = [i for i in range(D) if mask[i] and values[i]]
        scores = [sum(row[j] for j in on) for row in self.w]
        return A.complete(scores, values, mask)


def calibrate(records):
    """Per count, pooled stages/noise. Maximize correct known coverage at FAR <= .20.

    records contain (count, group, score, exact). None scores cannot be accepted.
    Equal objectives prefer lower FAR, then the higher threshold.
    """
    thresholds = {}
    for count in COUNTS:
        rows = [r for r in records if r[0] == count]
        nk = sum(r[1] == 'known' for r in rows)
        nu = len(rows) - nk
        if not nk or not nu:
            raise ValueError('calibration requires known and unknown examples')
        buckets = defaultdict(lambda: [0, 0])
        for _, group, score, exact in rows:
            if score is not None:
                if group == 'known':
                    buckets[score][0] += int(exact)
                else:
                    buckets[score][1] += 1
        best, threshold, good, false = (0, 0, math.inf), None, 0, 0
        for score in sorted(buckets, reverse=True):
            good += buckets[score][0]
            false += buckets[score][1]
            key = (good, -false, score)
            if false / nu <= .20 and key > best:
                best, threshold = key, score
        thresholds[str(count)] = threshold
    return thresholds


def apply_gate(pred, score, threshold):
    return pred if pred is not None and score is not None and threshold is not None and score >= threshold else None


def new_stats():
    return dict(n=0, accepted=0, exact=0, tp=0, fp=0, positives=0, negatives=0)


def add_stats(s, pred, truth, hidden, known):
    accepted = pred is not None
    answer = pred if accepted else set()
    s['n'] += 1
    s['accepted'] += int(accepted)
    s['exact'] += int(known and accepted and answer == truth)
    s['tp'] += len(answer & truth)
    s['fp'] += len(answer - truth)
    s['positives'] += len(truth)
    s['negatives'] += len(hidden - truth)


def auc(known, unknown):
    """Mann–Whitney AUC, ties half credit; absent scores rank below all scores."""
    a = [float('-inf') if x is None else x for x in known]
    b = sorted(float('-inf') if x is None else x for x in unknown)
    if not a or not b:
        return None
    from bisect import bisect_left, bisect_right
    return sum((bisect_left(b, x) + bisect_right(b, x))/2 for x in a) / (len(a)*len(b))


def run_life(seed, thresholds=None):
    patterns, near, unrelated = worlds(seed)
    examples = cues(seed, patterns, near, unrelated)
    matrix, willshaw, bank = A.Correlation(), Willshaw(), []
    stats, scores, calibration = {}, defaultdict(lambda: defaultdict(list)), defaultdict(list)
    resources = {m: dict(cpu_s=0.0, wall_s=0.0, state_json_bytes=[]) for m in METHODS}

    def timed(method, fn, *args):
        cpu, wall = time.process_time(), time.perf_counter()
        result = fn(*args)
        resources[method]['cpu_s'] += time.process_time() - cpu
        resources[method]['wall_s'] += time.perf_counter() - wall
        return result

    for stage, start, end in (('A', 0, 12), ('AB', 12, 24)):
        before = {m: (resources[m]['cpu_s'], resources[m]['wall_s']) for m in ('matrix', 'nn')}
        for p in patterns[start:end]:
            timed('matrix', matrix.learn, p)
            timed('willshaw', willshaw.learn, p)
            timed('nn', bank.append, p)
        # Charge shared acquisition to each method that uses the state.
        for method, base in (('matrix_gate', 'matrix'), ('nn_gate', 'nn'), ('exact', 'nn')):
            for i, field in enumerate(('cpu_s', 'wall_s')):
                resources[method][field] += resources[base][field] - before[base][i]
        for method, state in (('matrix', matrix.weights), ('matrix_gate', matrix.weights),
                              ('willshaw', willshaw.w), ('nn', bank), ('nn_gate', bank), ('exact', bank)):
            resources[method]['state_json_bytes'].append(len(json.dumps(state, separators=(',', ':')).encode()))
        for group, index, count, noise, target, values, mask in examples:
            if group == 'known' and index >= end:
                continue
            label = ('old' if index < 12 else 'new') if group == 'known' else group
            # Ambiguity is evaluator-only, never supplied to any method.
            compatible = sum(all(p[i] == values[i] for i in range(D) if mask[i]) for p in bank)
            ambiguity = str(min(2, compatible))
            hidden = {i for i in range(D) if not mask[i]}
            truth = {i for i in hidden if target[i]}
            preds = {}
            for method in METHODS:
                score = None
                if method in ('matrix', 'matrix_gate'):
                    pred, score = timed(method, matrix_prediction, matrix, values, mask, end, method == 'matrix_gate')
                elif method in ('nn', 'nn_gate'):
                    pred, score = timed(method, nn_prediction, bank, values, mask, method == 'nn_gate')
                elif method == 'willshaw':
                    pred = timed(method, willshaw.recall, values, mask)
                else:
                    pred = timed(method, A.search, bank, values, mask, True)
                if method.endswith('_gate'):
                    calibration[method].append((count, group, score, pred is not None and pred == truth))
                    scores[(stage, count, noise, method)][group].append(score)
                    if thresholds is not None:
                        pred = apply_gate(pred, score, thresholds[method][str(count)])
                preds[method] = pred
            if thresholds is not None:
                for method, pred in preds.items():
                    key = '|'.join(map(str, (stage, label, count, noise, ambiguity, method)))
                    add_stats(stats.setdefault(key, new_stats()), pred, truth, hidden, group == 'known')
        # Memory is accumulated in place, with no reset between stages.
    aucs = {}
    for key, groups in scores.items():
        for unknown in ('near', 'unrelated'):
            aucs['|'.join(map(str, (*key, unknown)))] = auc(groups['known'], groups[unknown])
    # Shared training work is reported explicitly; gated variants reuse the same state.
    return dict(seed=seed, stats=stats, auc=aucs, resources=resources), calibration


def prereg_hashes():
    # Normalize text line endings across Git checkouts.
    return {str(p.relative_to(ROOT)).replace('\\', '/'): hashlib.sha256(p.read_text(encoding='utf-8').encode()).hexdigest() for p in
            (HERE/'run.py', HERE/'analyze.py', HERE/'PROTOCOL.md', HERE/'thresholds.json',
             HERE.parent/'DS-E015-A/run.py', ROOT/'tests/test_ds_e015_b.py')}


def clean_head():
    if git('status', '--porcelain'):
        raise RuntimeError('test requires clean committed worktree')
    return git('rev-parse', 'HEAD')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('calibrate', 'mark-start', 'test'))
    args = parser.parse_args()
    if args.mode == 'calibrate':
        records = defaultdict(list)
        for seed in DEV:
            _, cal = run_life(seed)
            for method, rows in cal.items():
                records[method].extend(rows)
        dump(HERE/'thresholds.json', dict(dev_seeds=DEV, thresholds={m: calibrate(r) for m, r in records.items()}))
    elif args.mode == 'mark-start':
        head = clean_head()
        if any((HERE/f).exists() for f in ('start.json', 'execution-start.json', 'end.json', 'results.json')):
            raise RuntimeError('run artifacts already exist')
        dump(HERE/'start.json', dict(utc=utc(), prereg_sha=head, hashes=prereg_hashes(), test_seeds=TEST))
    else:
        head = clean_head()
        start = load(HERE/'start.json')
        if start['hashes'] != prereg_hashes() or start['test_seeds'] != list(TEST):
            raise RuntimeError('preregistration changed')
        subprocess.run(['git', 'merge-base', '--is-ancestor', start['prereg_sha'], head], cwd=ROOT, check=True)
        if any((HERE/f).exists() for f in ('execution-start.json', 'end.json', 'results.json')):
            raise RuntimeError('refusing to overwrite a test')
        dump(HERE/'execution-start.json', dict(utc=utc(), execution_sha=head, prereg_sha=start['prereg_sha']))
        cpu, wall = time.process_time(), time.perf_counter()
        status = 'failed'
        try:
            thresholds = load(HERE/'thresholds.json')['thresholds']
            lives = [run_life(seed, thresholds)[0] for seed in TEST]
            dump(HERE/'results.json', dict(lives=lives, resources=dict(cpu_s=time.process_time()-cpu,
                 wall_s=time.perf_counter()-wall, peak_process_rss_bytes=A.peak_rss(), energy='not measured')))
            status = 'complete'
        finally:
            dump(HERE/'end.json', dict(utc=utc(), execution_sha=head, status=status,
                 results_sha256=digest(HERE/'results.json') if (HERE/'results.json').exists() else None))


if __name__ == '__main__':
    main()
