"""Bounded synthetic unified-memory experiment. See PROTOCOL.md."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent / 'DS-BENCH002'))
from digital_seed.experience_memory import ALL, ExperienceMemory
from digital_seed.lifelong import peak_working_set, secure_directory
from mixture import SparseMixture

spec = importlib.util.spec_from_file_location('e015a', HERE.parent / 'DS-E015-A/run.py')
E015 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E015)

DEV = (91600, 91601)
TEST = tuple(range(91700, 91706))
METHODS = ('indexed', 'shared_nn', 'isolated')
CHECKS = ('A', 'AB', 'C1', 'C8', 'C16', 'C32')


def utc():
    return datetime.now(timezone.utc).isoformat()


def dump(path, value):
    path.write_text(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n',
                    encoding='utf-8')


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def bits(indices):
    return sum(1 << i for i in indices)


def world(seed):
    """Evaluator only. Paired keys share four active bits; outputs are arbitrary."""
    rng = random.Random(seed)
    pairs, keys, outputs = [], set(), set()
    while len(pairs) < 24:
        core = set(rng.sample(range(64), 4))
        extra = rng.sample(sorted(set(range(64)) - core), 4)
        pair = [bits(core | set(extra[:2])), bits(core | set(extra[2:]))]
        if any(k in keys for k in pair):
            continue
        pairs.append(pair)
        keys.update(pair)
    records = []
    for pair in pairs:
        for key in pair:
            value = rng.randrange(65536)
            while value in outputs:
                value = rng.randrange(65536)
            outputs.add(value)
            records.append((key, value))
    # Keep pairs together for the ambiguity challenge. No phase enters a learner.
    groups = [records[i:i+16] for i in (0, 16, 32)]
    probes = {}
    for key, value in records:
        q = [('full', key, ALL)]
        for count in (32, 48):
            for _ in range(3):
                mask = bits(rng.sample(range(64), count))
                q.append((str(count), key & mask, mask))
        probes[key] = q
    unknown = []
    for _ in range(16):
        key = bits(rng.sample(range(64), 6))
        while key in keys:
            key = bits(rng.sample(range(64), 6))
        unknown.append(('random', key, ALL))
    for key, _ in records:
        active = [i for i in range(64) if key >> i & 1]
        inactive = [i for i in range(64) if not key >> i & 1]
        near = key ^ (1 << rng.choice(active)) ^ (1 << rng.choice(inactive))
        while near in keys:
            near = key ^ (1 << rng.choice(active)) ^ (1 << rng.choice(inactive))
        unknown.append(('near', near, ALL))
    ambiguous = []
    for left, right in pairs:
        equal = [i for i in range(64) if (left >> i & 1) == (right >> i & 1)]
        mask = bits(rng.sample(equal, 32))
        # Ensure the common active evidence is visible.
        common = left & right
        chosen = [i for i in equal if mask >> i & 1 and not common >> i & 1]
        mask = (mask | common)
        for i in chosen[:mask.bit_count()-32]:
            mask ^= 1 << i
        ambiguous.append(('ambiguous', left & mask, mask))
    return groups, probes, unknown + ambiguous


class SharedNN:
    """Independent linear scan of the same experience, with zero-distance rejection."""
    def __init__(self):
        self.rows = {}
        self.pending = None

    def recall(self, visible, mask=ALL):
        if mask != ALL and visible.bit_count() < 2:
            return None
        matches = [k for k in self.rows if (k & mask) == visible]
        if len(matches) != 1:
            return None
        counts = self.rows[matches[0]]
        winners = [v for v in counts if counts[v] == max(counts.values())]
        return winners[0] if len(winners) == 1 else None

    def predict(self, key):
        self.pending = key
        return self.recall(key)

    def feedback(self, value):
        row = self.rows.setdefault(self.pending, {})
        row[value] = row.get(value, 0) + 1
        self.pending = None

    def size(self):
        return len(json.dumps(self.rows, separators=(',', ':')).encode())


class Isolated:
    """BENCH002 categorical mixture plus E015-A masked NN, in a control cascade."""
    def __init__(self):
        self.m = SparseMixture(1 << 64, 1 << 16)
        self.bank = []
        self.known = set()

    def predict(self, key):
        self.m.predict(key)
        return self.m.prediction()

    def feedback(self, value):
        key = self.m.pending[0]
        self.m.feedback(value)
        if key not in self.known:
            self.known.add(key)
            self.bank.append([(key >> i) & 1 for i in range(64)])

    def recall(self, visible, mask=ALL):
        if mask == ALL:
            key = visible
        else:
            values = [(visible >> i) & 1 for i in range(64)]
            observed = [bool(mask >> i & 1) for i in range(64)]
            missing = E015.search(self.bank, values, observed)
            if missing is None:
                return None
            key = visible | bits(missing)
        if key not in self.known:
            return None
        self.m.predict(key)
        result = self.m.prediction()
        self.m.pending = None
        return result

    def size(self):
        return len(json.dumps(dict(m=vars(self.m), bank=self.bank, known=sorted(self.known)),
                              separators=(',', ':')).encode())


def size(model):
    if isinstance(model, ExperienceMemory):
        return len(json.dumps(model.state(), separators=(',', ':')).encode())
    return model.size()

def python_size(obj, visited=None):
    """Approximate reachable Python object bytes, including derived indexes."""
    if visited is None:
        visited = set()
    if id(obj) in visited:
        return 0
    visited.add(id(obj))
    total = sys.getsizeof(obj)
    if isinstance(obj, dict):
        total += sum(python_size(k, visited) + python_size(v, visited) for k, v in obj.items())
    elif isinstance(obj, (list, tuple, set)):
        total += sum(python_size(v, visited) for v in obj)
    elif hasattr(obj, '__dict__'):
        total += python_size(vars(obj), visited)
    return total


def run_life(seed):
    groups, probes, challenges = world(seed)
    models = dict(indexed=ExperienceMemory(), shared_nn=SharedNN(), isolated=Isolated())
    fresh = ExperienceMemory()
    timings = {m: {} for m in (*METHODS, 'fresh')}
    rows, snapshots, seen = [], {}, set()
    def timed(name, fn, *args):
        cpu, wall = time.process_time(), time.perf_counter()
        result = fn(*args)
        t = timings[name].setdefault(fn.__name__, dict(cpu_s=0., wall_s=0., calls=0))
        t['cpu_s'] += time.process_time() - cpu
        t['wall_s'] += time.perf_counter() - wall
        t['calls'] += 1
        return result

    def record(stage, group, kind, key, value, mask):
        answers = {}
        for name, model in models.items():
            answers[name] = timed(name, model.recall, key, mask)
        for name, answer in answers.items():
            rows.append(dict(stage=stage, group=group, kind=kind, method=name,
                             accepted=answer is not None, correct=value is not None and answer == value))
        if answers['indexed'] != answers['shared_nn']:
            raise AssertionError('Indexed and shared NN disagree')
        if group == 'C' and stage.startswith('C'):
            answer = timed('fresh', fresh.recall, key, mask)
            rows.append(dict(stage=stage, group=group, kind=kind, method='fresh',
                             accepted=answer is not None, correct=answer == value))

    def evaluate(stage):
        for group, records in zip('ABC', groups):
            for key, value in records:
                if key in seen:
                    for kind, visible, mask in probes[key]:
                        record(stage, group, kind, visible, value, mask)
        for kind, visible, mask in challenges:
            if kind == 'ambiguous' and sum((k & mask) == visible for k in seen) < 2:
                continue
            record(stage, kind, kind, visible, None, mask)
        snapshots[stage] = {name: dict(json_bytes=size(model), python_bytes=python_size(model))
                            for name, model in {**models, 'fresh': fresh}.items()}

    def learn(key, value, is_c=False):
        for name, model in models.items():
            prediction = timed(name, model.predict, key)
            rows.append(dict(stage='stream', group='C' if is_c else 'AB', kind='prequential',
                             method=name, accepted=prediction is not None, correct=prediction == value))
            timed(name, model.feedback, value)
        if is_c:
            prediction = timed('fresh', fresh.predict, key)
            rows.append(dict(stage='stream', group='C', kind='prequential', method='fresh',
                             accepted=prediction is not None, correct=prediction == value))
            timed('fresh', fresh.feedback, value)
        seen.add(key)

    # Two passes each for A and B. Frozen probes are interleaved every eight events.
    for index, records in enumerate(groups[:2]):
        for _ in range(2):
            for j, (key, value) in enumerate(records, 1):
                learn(key, value)
                if j % 8 == 0:
                    group = 'AB'[index]
                    for kind, visible, mask in probes[key][:2]:
                        record('interleave', group, kind, visible, value, mask)
        evaluate(('A', 'AB')[index])
    # Real atomic write/read of the same synthetic instance at the midpoint.
    with tempfile.TemporaryDirectory(prefix='ds-e016-') as tmp:
        directory = Path(tmp) / 'state'
        secure_directory(directory, create=True)
        path = directory / 'synthetic.json'
        before = models['indexed'].state()
        timed('indexed', models['indexed'].save, path)
        restored = timed('indexed', ExperienceMemory.load, path)
        if restored.state() != before:
            raise AssertionError('Checkpoint changed state')
        models['indexed'] = restored
    order = groups[2].copy()
    random.Random(seed ^ 0xC016).shuffle(order)
    for j, (key, value) in enumerate(order + order, 1):
        learn(key, value, True)
        if j % 4 == 0:
            for kind, visible, mask in probes[key][:2]:
                record('interleave', 'C', kind, visible, value, mask)
        if j in (1, 8, 16, 32):
            evaluate('C' + str(j))
    return dict(seed=seed, rows=rows, state_bytes=snapshots, timings=timings,
                checkpoint_equal=True)


def inputs():
    paths = [HERE / 'run.py', HERE / 'analyze.py', HERE / 'PROTOCOL.md', ROOT / 'digital_seed/experience_memory.py',
             ROOT / 'digital_seed/lifelong.py', ROOT / 'digital_seed/plasticity.py',
             HERE.parent / 'DS-BENCH002/mixture.py', HERE.parent / 'DS-E015-A/run.py',
             ROOT / 'tests/test_ds_e016_a.py']
    return {str(p.relative_to(ROOT)).replace('\\', '/'):
            hashlib.sha256(p.read_text(encoding='utf-8').encode()).hexdigest() for p in paths}


def clean():
    if git('status', '--porcelain'):
        raise RuntimeError('A clean committed worktree is required')
    return git('rev-parse', 'HEAD')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('dev', 'mark-start', 'test'))
    args = parser.parse_args()
    if args.mode == 'dev':
        with tempfile.TemporaryDirectory(prefix='ds-e016-dev-') as tmp:
            dump(Path(tmp) / 'dev.json', [run_life(s) for s in DEV])
        print('Dev complete')
        return
    if args.mode == 'mark-start':
        head = clean()
        if any((HERE / p).exists() for p in ('start.json', 'execution-start.json', 'end.json', 'results.json')):
            raise RuntimeError('Run artifacts already exist')
        dump(HERE / 'start.json', dict(utc=utc(), head=head, inputs=inputs(), seeds=TEST))
        return
    head = clean()
    start = load(HERE / 'start.json')
    if start['inputs'] != inputs() or start['seeds'] != list(TEST):
        raise RuntimeError('Preregistration mismatch')
    subprocess.run(['git', 'merge-base', '--is-ancestor', start['head'], head], cwd=ROOT, check=True)
    if any((HERE / p).exists() for p in ('execution-start.json', 'end.json', 'results.json')):
        raise RuntimeError('Test already attempted')
    dump(HERE / 'execution-start.json', dict(utc=utc(), head=head, inputs=inputs()))
    cpu, wall = time.process_time(), time.perf_counter()
    status = 'failed'
    try:
        lives = [run_life(seed) for seed in TEST]
        dump(HERE / 'results.json', dict(lives=lives, resources=dict(
            cpu_s=time.process_time()-cpu, wall_s=time.perf_counter()-wall,
            peak_process_rss_bytes=peak_working_set(), joules=None)))
        status = 'complete'
    finally:
        dump(HERE / 'end.json', dict(utc=utc(), head=head, status=status,
             results_sha256=sha(HERE / 'results.json') if (HERE / 'results.json').exists() else None))


if __name__ == '__main__':
    main()
