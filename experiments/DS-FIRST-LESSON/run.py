"""One locked synthetic run. Use --resume-child only via the parent runner."""
import argparse
from collections import Counter
import ctypes
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

from adapter import Adapter, canonical, pack, read_state, unpack

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEEDS = list(range(93200, 93206))


def peak_rss():
    if os.name == 'nt':
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('faults', wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ('peak', 'working', 'pool_peak', 'pool',
                'nonpool_peak', 'nonpool', 'page', 'page_peak')]
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL('psapi', use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise OSError(ctypes.get_last_error())
        return counters.peak
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == 'darwin' else rss * 1024


def measured(fn):
    wall, cpu = time.perf_counter(), time.process_time()
    value = fn()
    return value, dict(wall_s=time.perf_counter()-wall, cpu_s=time.process_time()-cpu)


def world(seed):
    rng = random.Random(seed)
    keys = rng.sample(range(65536), 20)
    labels = [f'{rng.getrandbits(128):032x}' for _ in keys]
    if len(set(labels)) != 20:
        raise ValueError('Random label collision')
    used = set(keys)
    unknowns = []
    for phase in (keys[:8], keys[8:16], keys[16:]):
        near = []
        for key in phase:
            for bit in rng.sample(range(16), 16):
                candidate = key ^ (1 << bit)
                if candidate not in used:
                    near.append(candidate)
                    used.add(candidate)
                    break
            if len(near) == 4:
                break
        if len(near) != 4:
            raise ValueError('Cannot construct near unknowns')
        far = []
        while len(far) < 4:
            key = rng.randrange(65536)
            if key not in used:
                far.append(key)
                used.add(key)
        unknowns.append(near + far)
    lessons = list(zip(keys, labels))
    return [lessons[:8], lessons[8:16], lessons[16:]], unknowns


def teach(adapter, pairs):
    trace = []
    for key, label in pairs:
        prediction = adapter.predict(unpack(key))
        trace.append([key, prediction])
        adapter.feedback(label)
    return trace


def dictionary_recall(table, key):
    counts = table.get(key)
    if not counts:
        return None
    best = max(counts.values())
    winners = [label for label, count in counts.items() if count == best]
    return winners[0] if len(winners) == 1 else None


def probe(adapter, table, keys):
    before = adapter.serialize()
    rows = []
    for key in keys:
        answer = adapter.recall(unpack(key))
        rows.append([key, answer, dictionary_recall(table, key)])
    if adapter.serialize() != before:
        raise AssertionError('Recall mutated state')
    return rows


def child(checkpoint, lesson):
    adapter, load_cost = measured(lambda: read_state(Path(checkpoint).read_bytes()))
    pairs = json.loads(Path(lesson).read_text(encoding='utf-8'))
    trace = teach(adapter, pairs)
    result = dict(trace=trace, state=adapter.serialize().decode('ascii'), load_cost=load_cost,
                  cpu_s=time.process_time(), peak_rss=peak_rss())
    sys.stdout.buffer.write(canonical(result))


def life(seed, directory):
    lessons, unknowns = world(seed)
    adapter, table = Adapter(), {}
    phases = []
    for index, pairs in enumerate(lessons):
        fresh = Adapter()
        fresh_trace = teach(fresh, pairs)
        trace = teach(adapter, pairs)
        for key, label in pairs:
            table.setdefault(key, Counter())[label] += 1
        known = [key for group in lessons[:index+1] for key, _ in group]
        phases.append(dict(trace=trace, fresh_trace=fresh_trace,
                           known=probe(adapter, table, known),
                           unknown=probe(adapter, table, unknowns[index]),
                           fresh_known=[[k, fresh.recall(unpack(k))] for k in known]))
        if index == 1:
            checkpoint = Path(directory) / 'ab.json'
            _, save_cost = measured(lambda: checkpoint.write_bytes(adapter.serialize()))
            lesson = Path(directory) / 'c.json'
            lesson.write_bytes(canonical(lessons[2]))
    # The original object continued through C. The child restored only the AB checkpoint.
    proc = subprocess.run([sys.executable, str(HERE / 'run.py'), '--resume-child',
                           str(checkpoint), str(lesson)], capture_output=True, timeout=30, check=True)
    resumed = json.loads(proc.stdout)
    final = adapter.serialize().decode('ascii')
    continuation_equal = resumed['trace'] == phases[2]['trace'] and resumed['state'] == final
    # Separate synthetic clone for the conflict test, leaving the measured life intact.
    conflict = read_state(final)
    key = next(k for k in range(65536) if k not in table)
    first, second = f'conflict-{seed}-a', f'conflict-{seed}-b'
    while first in conflict.ids or second in conflict.ids:
        first += '-'
        second += '-'
    conflict_trace = teach(conflict, [(key, first), (key, second)])
    tie = conflict.recall(unpack(key))
    truth = dict(pair for group in lessons for pair in group)
    metrics = []
    for index, phase in enumerate(phases):
        current = {k for k, _ in lessons[index]}
        old = {k for group in lessons[:index] for k, _ in group}
        metrics.append(dict(
            known_correct=sum(answer == truth[k] for k, answer, _ in phase['known']),
            known_total=len(phase['known']),
            old_correct=sum(answer == truth[k] for k, answer, _ in phase['known'] if k in old),
            old_total=len(old),
            unknown_abstain=sum(answer is None for _, answer, _ in phase['unknown']),
            near_abstain=sum(answer is None for _, answer, _ in phase['unknown'][:4]),
            dictionary_equal=all(a == b for _, a, b in phase['known'] + phase['unknown']),
            pre_feedback_abstain=sum(a is None for _, a in phase['trace']),
            fresh_current_correct=sum(a == truth[k] for k, a in phase['fresh_known'] if k in current),
            fresh_old_abstain=sum(a is None for k, a in phase['fresh_known'] if k in old)))
    passed = (continuation_equal and tie is None and conflict_trace[0][1] is None
              and all(m['known_correct'] == m['known_total'] and m['old_correct'] == m['old_total']
                      and m['unknown_abstain'] == 8 and m['near_abstain'] == 4
                      and m['dictionary_equal'] and m['pre_feedback_abstain'] == len(lessons[i])
                      and m['fresh_current_correct'] == len(lessons[i])
                      and m['fresh_old_abstain'] == m['old_total'] for i, m in enumerate(metrics)))
    return dict(seed=seed, lessons=lessons, phases=phases, continuation_equal=continuation_equal,
                metrics=metrics, passed=passed,
                uuid=adapter.memory.id, state_bytes=len(final.encode('ascii')),
                checkpoint_bytes=checkpoint.stat().st_size, save_cost=save_cost,
                load_cost=resumed['load_cost'], child_cpu_s=resumed['cpu_s'],
                child_peak_rss=resumed['peak_rss'], conflict_trace=conflict_trace, tie=tie,
                final_sha256=hashlib.sha256(final.encode('ascii')).hexdigest())


def normalized_hash(path):
    return hashlib.sha256(path.read_text(encoding='utf-8').encode('utf-8')).hexdigest()


def verify_lock():
    lock_path = HERE / 'lock.json'
    lock = json.loads(lock_path.read_text(encoding='utf-8'))
    if lock['seeds'] != SEEDS:
        raise ValueError('Seed lock mismatch')
    for name, expected in lock['sha256'].items():
        if normalized_hash(ROOT / name) != expected:
            raise ValueError(f'Input changed: {name}')
    for path in [lock_path, *(ROOT / name for name in lock['sha256'])]:
        rel = path.relative_to(ROOT).as_posix()
        committed = subprocess.check_output(['git', 'show', f'HEAD:{rel}'])
        if committed.decode('utf-8').replace('\r\n', '\n') != path.read_text(encoding='utf-8'):
            raise ValueError(f'Uncommitted protocol input: {rel}')
    return lock


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume-child', nargs=2)
    parser.add_argument('--output')
    args = parser.parse_args()
    if args.resume_child:
        child(*args.resume_child)
        return
    if not args.output:
        parser.error('--output is required')
    verify_lock()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    start, cpu = time.perf_counter(), time.process_time()
    results = []
    error = None
    total_cpu = 0
    memory_bound = peak_rss()
    try:
        for seed in SEEDS:
            with tempfile.TemporaryDirectory(prefix='ds-synthetic-') as directory:
                results.append(life(seed, directory))
            total_cpu = time.process_time()-cpu + sum(r['child_cpu_s'] for r in results)
            # Sum of per-process peaks is a conservative bound for sequential children.
            memory_bound = peak_rss() + max(r['child_peak_rss'] for r in results)
            if total_cpu > 60 or memory_bound > 128 * 1024**2:
                raise RuntimeError('Resource budget exceeded')
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
        total_cpu = time.process_time()-cpu + sum(r['child_cpu_s'] for r in results)
    report = dict(seeds=SEEDS, lives=results, cpu_s=total_cpu, wall_s=time.perf_counter()-start,
                  passed=error is None and len(results) == len(SEEDS) and all(r['passed'] for r in results),
                  error=error,
                  peak_rss_bound_bytes=memory_bound, energy='NOT_MEASURED',
                  python=sys.version, platform=sys.platform)
    with output.open('xb') as stream:
        stream.write(canonical(report) + b'\n')
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
