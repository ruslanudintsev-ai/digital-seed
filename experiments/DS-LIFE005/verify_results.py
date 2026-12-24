"""Post-run trace consistency checks. Does not train or evaluate learners."""
import gzip
import hashlib
import json
from pathlib import Path

from summarize import summarize

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def verify(split):
    with gzip.open(HERE / split / 'raw.jsonl.gz', 'rt', encoding='utf-8') as f:
        entries = [json.loads(line) for line in f]
    seeds = range(750000, 750004) if split == 'dev' else range(751000, 751016)
    assert {(e['width'], e['seed']) for e in entries} == {
        (w, s) for w in (12, 24, 48) for s in seeds}
    assert len(entries) == 3 * len(seeds)
    for e in entries:
        edges = {tuple(r[:3]): r[3] for r in e['edges']}
        starts = list(dict.fromkeys(s for d, s, a in edges if d == 0))
        for d, s, a, n in e['stream']:
            assert edges[d, s, a] == n
        for i, start in enumerate(starts):
            reachable = {start}
            for d in range(4):
                reachable = {edges[d, s, a] for s in reachable for a in range(3)}
            assert sorted(reachable) == e['oracle'][i]
        for check in e['checks']:
            seen = {tuple(r[:3]) for r in e['stream'][:check['exposure']]}
            assert len(seen) == check['observed_rows']
            methods = check['methods']
            for field in ('paths', 'trials'):
                assert methods['planner'][field] == methods['q'][field] == methods['fresh'][field]
            for method, result in methods.items():
                for i, (end, covered, pred) in enumerate(result['paths']):
                    s, count = starts[i], 0
                    for d in range(4):
                        a = (i // (3**d) + d) % 3
                        count += (d, s, a) in seen
                        s = edges[d, s, a]
                    assert s == end
                    if method in ('planner', 'q', 'fresh'):
                        assert covered == count
                        if count < 4:
                            assert max(pred) == 0
                for i, a, b, goal, end, actions, forecast, ties, zeros in result['trials']:
                    assert a != b and goal in (a, b)
                    s = starts[i]
                    for d, action in enumerate(actions):
                        s = edges[d, s, action]
                    assert s == end
    saved = json.loads((HERE / split / 'summary.json').read_text(encoding='utf-8'))
    assert summarize(split) == saved
    resources = json.loads((HERE / split / 'resources.json').read_text(encoding='utf-8'))
    assert resources['peak_rss_bytes'] <= 512 * 1024**2
    assert max(resources['max_state_bytes'].values()) <= 64 * 1024**2
    return resources


if __name__ == '__main__':
    lock = json.loads((HERE / 'lock.json').read_text(encoding='utf-8'))
    assert all(sha(HERE / name) == value for name, value in lock['sha256'].items())
    assert sha(HERE.parent / 'DS-LIFE004' / 'run.py') == lock['life004_sha256']
    dev, test = verify('dev'), verify('test')
    for method in dev['cpu_seconds']:
        assert dev['cpu_seconds'][method] + test['cpu_seconds'][method] <= 300
    print('PASS: hashes, trace outcomes, coverage, equivalence, summaries and budgets')
