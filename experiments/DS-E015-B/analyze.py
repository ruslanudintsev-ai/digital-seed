"""Summarize saved E015-B counts without rerunning learners."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIELDS = ('n', 'accepted', 'exact', 'tp', 'fp', 'positives', 'negatives')


def merge(dst, src):
    for field in FIELDS:
        dst[field] = dst.get(field, 0) + src[field]


def metrics(s):
    n, a, p, q = (s.get(k, 0) for k in ('n', 'accepted', 'positives', 'negatives'))
    return dict(**s, coverage=a/n if n else None,
                selective_risk=(a-s.get('exact', 0))/a if a else None,
                exact_rate=s.get('exact', 0)/n if n else None,
                recall=s.get('tp', 0)/p if p else None,
                balanced=(s.get('tp', 0)/p + 1-s.get('fp', 0)/q)/2 if p and q else None)


def summarize(data):
    cells, primary, retention, strata = {}, {}, {}, {}
    aucs = {}
    for life in data['lives']:
        for key, s in life['stats'].items():
            stage, group, count, noise, ambiguity, method = key.split('|')
            cell = '|'.join((stage, group, count, noise, method))
            merge(cells.setdefault(cell, {}), s)
            if stage == 'AB' and count in ('32', '48'):
                category = 'known' if group in ('old', 'new') else 'unknown'
                merge(primary.setdefault((method, category), {}), s)
            if group == 'old' and count == '32' and noise == '0.0':
                merge(retention.setdefault((method, stage), {}), s)
            if stage == 'AB':
                merge(strata.setdefault('|'.join((group, ambiguity, method)), {}), s)
        for key, value in life['auc'].items():
            if value is not None:
                aucs.setdefault(key, []).append(value)
    primary = {'|'.join(k): metrics(v) for k, v in primary.items()}
    retention = {'|'.join(k): metrics(v) for k, v in retention.items()}
    b, g = primary['matrix|unknown'], primary['matrix_gate|unknown']
    bk, gk = primary['matrix|known'], primary['matrix_gate|known']
    before = retention['matrix_gate|A']['balanced']
    after = retention['matrix_gate|AB']['balanced']
    checks = dict(far_half=g['coverage'] <= .5*b['coverage'],
                  coverage=gk['coverage'] >= .65*bk['coverage'],
                  recall=gk['recall'] >= .65*bk['recall'],
                  accepted_exact=(gk['selective_risk'] is not None and bk['selective_risk'] is not None
                                  and gk['selective_risk'] <= bk['selective_risk']+.05),
                  retention=before-after <= .10)
    resources = {}
    for life in data['lives']:
        for m, r in life['resources'].items():
            out = resources.setdefault(m, dict(cpu_s=0., wall_s=0., state_json_bytes=[]))
            out['cpu_s'] += r['cpu_s']
            out['wall_s'] += r['wall_s']
            out['state_json_bytes'].extend(r['state_json_bytes'])
    return dict(primary=primary, checks=checks, criterion_pass=all(checks.values()), retention=retention,
                cells={k: metrics(v) for k, v in cells.items()},
                ambiguity_strata={k: metrics(v) for k, v in strata.items()},
                auc_seed_mean={k: sum(v)/len(v) for k, v in aucs.items()},
                methods_resources=resources, resources=data['resources'])


if __name__ == '__main__':
    result = summarize(json.loads((HERE/'results.json').read_text(encoding='utf-8')))
    (HERE/'summary.json').write_text(json.dumps(result, sort_keys=True, separators=(',', ':'))+'\n', encoding='utf-8')
