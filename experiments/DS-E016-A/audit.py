"""Fresh-seed supplementary masked-unknown audit. See AUDIT-PROTOCOL.md."""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import random
import subprocess
import time

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('e016', HERE / 'run.py')
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
SEEDS = tuple(range(91800, 91806))


def inputs():
    files = ('audit.py', 'AUDIT-PROTOCOL.md')
    return dict(primary=R.inputs(), audit={
        f: hashlib.sha256((HERE / f).read_text(encoding='utf-8').encode()).hexdigest()
        for f in files})


def life(seed):
    groups, _, challenges = R.world(seed)
    indexed, nn = R.ExperienceMemory(), R.SharedNN()
    known = []
    for group in groups:
        for _ in range(2):
            for key, value in group:
                for model in (indexed, nn):
                    model.predict(key)
                    model.feedback(value)
        known.extend(k for k, _ in group)
    rng = random.Random(seed ^ 0xA016)
    counts = {}
    for kind, key, _ in challenges:
        if kind not in ('random', 'near'):
            continue
        for count in (32, 48, 64):
            for _ in range(1 if count == 64 else 3):
                mask = R.ALL if count == 64 else R.bits(rng.sample(range(64), count))
                visible = key & mask
                a, b = indexed.recall(visible, mask), nn.recall(visible, mask)
                if a != b:
                    raise AssertionError('Index and NN disagree')
                compatible = sum(k & mask == visible for k in known)
                row = counts.setdefault(f'{kind}|{count}', dict(n=0, accepted=0,
                    compatible=0, unique_compatible=0, accepted_unique=0))
                row['n'] += 1
                row['accepted'] += a is not None
                row['compatible'] += compatible > 0
                row['unique_compatible'] += compatible == 1
                row['accepted_unique'] += a is not None and compatible == 1
    return dict(seed=seed, counts=counts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('mark-start', 'test'))
    mode = parser.parse_args().mode
    head = R.clean()
    paths = [HERE / f for f in ('audit-start.json', 'audit-execution-start.json',
                                'audit-end.json', 'audit-results.json')]
    start, execution, end, result = paths
    if mode == 'mark-start':
        if any(p.exists() for p in paths):
            raise RuntimeError('Audit already registered')
        R.dump(start, dict(utc=R.utc(), head=head, inputs=inputs(), seeds=SEEDS))
        return
    registration = R.load(start)
    if registration['inputs'] != inputs() or registration['seeds'] != list(SEEDS):
        raise RuntimeError('Audit preregistration mismatch')
    subprocess.run(['git', 'merge-base', '--is-ancestor', registration['head'], head],
                   cwd=R.ROOT, check=True)
    if any(p.exists() for p in (execution, end, result)):
        raise RuntimeError('Audit already attempted')
    R.dump(execution, dict(utc=R.utc(), head=head, inputs=inputs()))
    cpu, wall, status = time.process_time(), time.perf_counter(), 'failed'
    try:
        lives = [life(seed) for seed in SEEDS]
        totals = {}
        for life_result in lives:
            for key, row in life_result['counts'].items():
                total = totals.setdefault(key, dict.fromkeys(row, 0))
                for field, value in row.items():
                    total[field] += value
        verdict = all(row['accepted'] / row['n'] <= .05 for row in totals.values())
        R.dump(result, dict(lives=lives, totals=totals, rejection_pass=verdict,
            cpu_s=time.process_time()-cpu, wall_s=time.perf_counter()-wall,
            peak_process_rss_bytes=R.peak_working_set(), joules=None))
        status = 'complete'
    finally:
        R.dump(end, dict(utc=R.utc(), head=head, status=status,
                         results_sha256=R.sha(result) if result.exists() else None))


if __name__ == '__main__':
    main()
