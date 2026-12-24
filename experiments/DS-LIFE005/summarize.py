"""Aggregate saved synthetic traces. No training or environment access."""
import gzip
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
METHODS = ('planner', 'q', 'fresh', 'unrelated', 'random')


def ratio(n, d):
    return n / d if d else None


def metrics(entries, index, method):
    successes = trials = path_ok = path_n = full_ok = full_n = missing_ok = missing_n = 0
    path_ties = path_zero = action_ties = action_zero = decisions = 0
    aba = [[0, 0] for _ in range(3)]
    brier = 0.0
    seen = total = oracle = 0
    world_success = []
    world_path = []
    for e in entries:
        check = e['checks'][index]
        seen += check['observed_rows']
        total += check['total_rows']
        oracle += sum(map(len, e['oracle']))
        result = check['methods'][method]
        reference = check['methods']['planner']['paths']
        ws = wp = 0
        for p, ref in zip(result['paths'], reference):
            actual, _, pred = p
            covered = ref[1]
            correct = int(max(range(3), key=pred.__getitem__) == actual)
            path_ok += correct
            path_n += 1
            wp += correct
            if covered == 4:
                full_ok += correct
                full_n += 1
            else:
                missing_ok += correct
                missing_n += 1
            path_ties += pred.count(max(pred)) > 1
            path_zero += max(pred) == 0
        for j, t in enumerate(result['trials']):
            _, _, _, goal, outcome, actions, forecast, ties, zeros = t
            correct = int(goal == outcome)
            successes += correct
            trials += 1
            ws += correct
            brier += (forecast - correct) ** 2
            aba[j % 3][0] += correct
            aba[j % 3][1] += 1
            if ties is not None:
                action_ties += ties
                action_zero += zeros
                decisions += len(actions)
        world_success.append(ws / len(result['trials']))
        world_path.append(wp / len(result['paths']))
    return {
        'success': ratio(successes, trials), 'oracle_ceiling': ratio(oracle, len(entries)*8*3),
        'row_coverage': ratio(seen, total), 'path_accuracy': ratio(path_ok, path_n),
        'fully_observed': {'correct': full_ok, 'n': full_n, 'accuracy': ratio(full_ok, full_n)},
        'missing_edge': {'correct': missing_ok, 'n': missing_n, 'accuracy': ratio(missing_ok, missing_n)},
        'path_ties': ratio(path_ties, path_n), 'path_zero': ratio(path_zero, path_n),
        'action_ties': ratio(action_ties, decisions), 'action_zero': ratio(action_zero, decisions),
        'abstentions': 0 if decisions else None, 'brier': ratio(brier, trials),
        'ABA': [ratio(n, d) for n, d in aba],
        'world_success': world_success, 'world_path': world_path,
    }


def paired(a, b):
    diff = [x-y for x, y in zip(a, b)]
    rng = random.Random(751999)
    boot = sorted(statistics.mean(rng.choices(diff, k=len(diff))) for _ in range(2000))
    return {'mean': statistics.mean(diff), 'ci95': [boot[49], boot[1949]]}


def summarize(split):
    with gzip.open(HERE / split / 'raw.jsonl.gz', 'rt', encoding='utf-8') as f:
        entries = [json.loads(line) for line in f]
    groups = defaultdict(list)
    for e in entries:
        groups[e['width']].append(e)
    result = {}
    for width, worlds in sorted(groups.items()):
        result[str(width)] = {}
        for i, check in enumerate(worlds[0]['checks']):
            methods = {m: metrics(worlds, i, m) for m in METHODS}
            comparison = {m: {key: paired(methods['planner'][key], methods[m][key])
                              for key in ('world_success', 'world_path')}
                          for m in METHODS if m != 'planner'}
            result[str(width)][str(check['exposure'])] = {'methods': methods, 'planner_minus': comparison}
    return result


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('split', choices=('dev', 'test'))
    split = p.parse_args().split
    target = HERE / split / 'summary.json'
    with target.open('x', encoding='utf-8') as f:
        json.dump(summarize(split), f, separators=(',', ':'))
        f.write('\n')
