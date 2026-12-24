"""Analyze saved DS-E015-A results without training or querying a learner."""
import argparse
import json
from pathlib import Path


def summarize(rows):
    n = len(rows)
    tp, fp = sum(r['tp'] for r in rows), sum(r['fp'] for r in rows)
    pos, neg = sum(r['positives'] for r in rows), sum(r['negatives'] for r in rows)
    return dict(n=n, balanced_accuracy=(tp / max(1, pos) + 1 - fp / max(1, neg))/2,
                acceptance=sum(r['accepted'] for r in rows)/n,
                exact=sum(r['exact'] for r in rows)/n, false_positives=fp,
                positives=pos, negatives=neg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding='utf-8'))
    rows = [r for life in data['lives'] for r in life['rows']]
    def select(**kwargs):
        return [r for r in rows if all(r[k] == v for k, v in kwargs.items())]
    def metric(**kwargs):
        return summarize(select(**kwargs))
    methods = ('correlation', 'nearest', 'exact', 'chance')
    primary = {}
    for method in methods:
        subset = [r for r in select(stage='AB', count=32, noise=0, method=method)
                  if r['group'] in ('old', 'new')]
        primary[method] = summarize(subset)
    old_before = metric(stage='A', group='old', count=32, noise=0, method='correlation')
    old_after = metric(stage='AB', group='old', count=32, noise=0, method='correlation')
    loss = old_before['balanced_accuracy'] - old_after['balanced_accuracy']
    a = primary['correlation']['balanced_accuracy']
    criterion = a >= .85 and a - primary['chance']['balanced_accuracy'] >= .15 and loss <= .10
    strata = {}
    for r in rows:
        if r['stage'] != 'AB' or r['group'] not in ('old', 'new'):
            continue
        key = '/'.join(map(str, (r['method'], r['count'], r['noise'],
                                r['observed'], min(2, r['compatible']))))
        strata.setdefault(key, []).append(r)
    summary = dict(primary=primary, old_before=old_before, old_after=old_after,
                   retention_loss=loss, criterion_pass=criterion,
                   unknown={m: metric(stage='AB', group='unknown', method=m) for m in methods},
                   empty={m: metric(stage='AB', group='empty', method=m) for m in methods},
                   information_strata={k: summarize(v) for k, v in strata.items()},
                   resources=data['resources'],
                   state_json_bytes=[life['state_json_bytes'] for life in data['lives']])
    args.output.write_text(json.dumps(summary, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
