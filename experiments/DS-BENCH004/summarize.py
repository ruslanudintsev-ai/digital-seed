"""Read-only aggregation of registered BENCH004 results."""
import json
from pathlib import Path
from statistics import mean

data = json.loads(Path(__file__).with_name('results.json').read_text(encoding='utf-8'))
if data['status'] != 'COMPLETE':
    raise SystemExit('Incomplete run')

print('# DS-BENCH004 results\n')
print('Means over eight independent synthetic worlds. Loss in bits/output.\n')
print('| Method / mode | Loss | Accuracy | Goal success | Goal regret | Quality hits |')
print('|---|---:|---:|---:|---:|---:|')
rows = []
for name, worker in data['methods'].items():
    for mode in worker['worlds'][0]['modes']:
        ms = [w['modes'][mode] for w in worker['worlds']]
        primary = [m['primary'] for m in ms]
        scores = [p['snapshots']['256']['scores']['held'] for p in primary]
        avg = lambda key: mean(s[key] for s in scores)
        hits = [p for p in primary if p['first_held_quality_n'] is not None]
        label = name + ' / ' + mode
        print(f"| {label} | {avg('loss_bits'):.3f} | {avg('accuracy'):.1%} | {avg('goal_success'):.1%} | {avg('goal_regret'):.1%} | {len(hits)}/8 |")
        rows.append((label, worker, primary, hits, ms))

print('\n## Continual A→B→A\n')
print('Each block has 128 observations. A and B are disjoint input supports of the same mapping. Loss is measured on all keys in each support.\n')
print('| Method / mode | A after A | A after B | A after return | B after A→B | Fresh B | B transfer gain |')
print('|---|---:|---:|---:|---:|---:|---:|')
for label, _, _, _, ms in rows:
    def loss(n, group):
        return mean(m['continual']['snapshots'][str(n)]['scores'][group]['loss_bits'] for m in ms)
    fresh = mean(m['fresh_B']['loss_bits'] for m in ms)
    b = loss(256, 'B')
    print(f'| {label} | {loss(128,"A"):.3f} | {loss(256,"A"):.3f} | {loss(384,"A"):.3f} | {b:.3f} | {fresh:.3f} | {fresh-b:+.3f} |')

print('\n| Method / mode | A accuracy after A | A after B | A after return | B accuracy after A | B after A→B |')
print('|---|---:|---:|---:|---:|---:|')
for label, _, _, _, ms in rows:
    def accuracy(n, group):
        return mean(m['continual']['snapshots'][str(n)]['scores'][group]['accuracy'] for m in ms)
    print(f'| {label} | {accuracy(128,"A"):.1%} | {accuracy(256,"A"):.1%} | {accuracy(384,"A"):.1%} | {accuracy(128,"B"):.1%} | {accuracy(256,"B"):.1%} |')

print('\n## Resources\n')
print('Mean primary training and scoring seconds per world, CPU / wall. Peak RSS is per worker across all worlds and modes, including imports. State and optimizer are logical bytes.\n')
print('| Method / mode | Train CPU/wall | Score CPU/wall | Params | State B | Adam B | Replay B | Peak MiB |')
print('|---|---:|---:|---:|---:|---:|---:|---:|')
for label, worker, ps, hits, _ in rows:
    train = [p['snapshots']['256']['train_cpu_wall'] for p in ps]
    infer = [p['snapshots']['256']['infer_cpu_wall'] for p in ps]
    size = ps[0]['size']
    pair = lambda xs: '/'.join(f'{mean(x[i] for x in xs):.4f}' for i in range(2))
    print(f"| {label} | {pair(train)} | {pair(infer)} | {size['parameters']} | {size['state_bytes']} | {size['optimizer_bytes']} | {size['replay_bytes']} | {worker['peak_rss']/2**20:.1f} |")
print('\n## Time to quality\n')
print('First observed checkpoint meeting loss ≤ 0.5 and accuracy ≥ 80%. Means among hits only, training time excludes initialization and scoring.\n')
for label, _, ps, hits, _ in rows:
    if hits:
        n = mean(p['first_held_quality_n'] for p in hits)
        t = mean(p['first_held_quality_train_cpu_wall'][1] for p in hits)
        print(f'- {label} — {len(hits)}/8, mean {n:.1f} observations, {t:.4f} s wall.')
    else:
        print(f'- {label} — 0/8, unreached.')
print(f"\nWorker CPU total {data['worker_cpu_seconds']:.3f} s, elapsed wall {data['wall_seconds']:.3f} s. Energy NOT_MEASURED.")
print('\nEach primary trajectory uses 256 draws with replacement. Neural methods use 128 optimizer steps and 2048 example presentations (8 effective epochs). Statistical methods use one pass, with 11520 pair-row updates for mixture and 768 count updates for flat. Continual trajectories use 384 observations, and the fresh-B control uses 128. See results.json for per-world scores, initialization times, checkpoint timings and all counts.')
