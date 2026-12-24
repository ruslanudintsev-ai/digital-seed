"""Recompute the preregistered verdict from saved counters."""
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent


def rate(life, stage, group, kind, method, field='correct'):
    rows = [r for r in life['rows'] if (r['stage'], r['group'], r['kind'], r['method'])
            == (stage, group, kind, method)]
    if not rows:
        raise ValueError(f'Empty stratum {(stage, group, kind, method)}')
    return sum(r[field] for r in rows) / len(rows)


def mean(values):
    return sum(values) / len(values)


def interval(values):
    rng = random.Random(91698)
    samples = sorted(mean(rng.choices(values, k=len(values))) for _ in range(10000))
    return [samples[249], samples[9749]]


def summarize(data):
    lives = data['lives']
    methods = ('indexed', 'shared_nn', 'isolated')
    stages = ('A', 'AB', 'C1', 'C8', 'C16', 'C32', 'interleave', 'stream')
    strata = {}
    for method in (*methods, 'fresh'):
        keys = sorted({(r['stage'], r['group'], r['kind']) for life in lives
                       for r in life['rows'] if r['method'] == method})
        strata[method] = {}
        for stage, group, kind in keys:
            rows = [r for life in lives for r in life['rows'] if
                    (r['method'], r['stage'], r['group'], r['kind']) == (method, stage, group, kind)]
            strata[method]['|'.join((stage, group, kind))] = dict(
                n=len(rows), accepted=sum(r['accepted'] for r in rows),
                correct=sum(r['correct'] for r in rows))
    def avg(stage, group, kind, field='correct', method='indexed'):
        return mean([rate(l, stage, group, kind, method, field) for l in lives])
    acquisition = {g: avg(s, g, 'full') for g, s in (('A', 'A'), ('B', 'AB'), ('C', 'C32'))}
    retention = {g: avg(s, g, 'full') - avg('C32', g, 'full')
                 for g, s in (('A', 'A'), ('B', 'AB'))}
    partial = {g: avg('C32', g, '48') for g in 'ABC'}
    rejection = {g: avg('C32', g, g, 'accepted') for g in ('random', 'near', 'ambiguous')}
    transfer_lives = [mean([rate(l, s, 'C', '48', 'indexed') - rate(l, s, 'C', '48', 'fresh')
                            for s in ('C8', 'C16')]) for l in lives]
    ci = interval(transfer_lives)
    checks = dict(acquisition=min(acquisition.values()) >= .99,
                  retention=max(retention.values()) <= .01,
                  partial=min(partial.values()) >= .80,
                  rejection=max(rejection.values()) <= .05,
                  checkpoint=all(l['checkpoint_equal'] for l in lives))
    # Aggregate parity is additional to the runner's per-query assertion.
    checks['index_parity'] = strata['indexed'] == strata['shared_nn']
    return dict(coexistence_pass=all(checks.values()), checks=checks, acquisition=acquisition,
                retention_drop=retention, partial48=partial, false_acceptance=rejection,
                transfer=dict(pass_=mean(transfer_lives) > .02 and ci[0] > 0,
                              mean=mean(transfer_lives), ci95=ci, by_life=transfer_lives),
                strata=strata)


if __name__ == '__main__':
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'results.json'
    output = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / 'summary.json'
    result = summarize(json.loads(source.read_text(encoding='utf-8')))
    output.write_text(json.dumps(result, sort_keys=True, separators=(',', ':')) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'strata'}, indent=2))
