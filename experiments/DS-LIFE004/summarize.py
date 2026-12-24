"""Descriptive paired world summaries; no learner changes."""
import json, random, statistics
from pathlib import Path

p = Path(__file__).resolve().parent
rows = json.loads((p/'test/raw.json').read_text())
def mean(x): return statistics.mean(x)
def metrics(r):
    t = r['trials']
    return {'success': mean(x['success'] for x in t),
            'path_accuracy': mean(x['correct'] for x in r['paths']),
            'brier': mean((x['forecast']-x['success'])**2 for x in t),
            'ABA': [mean(x['success'] for i,x in enumerate(t) if i%3 == j) for j in range(3)]}
out = {}
for c in (16,64,256,512):
    group = {}
    for m in ('planner','q','shuffle','fresh','unrelated'):
        per = [metrics(r) for r in rows if r['checkpoint']==c and r['method']==m]
        group[m] = {k: ([mean(v[k][j] for v in per) for j in range(3)] if k=='ABA' else mean(v[k] for v in per)) for k in per[0]}
    out[str(c)] = group
paired = []
for seed in range(741000,741016):
    vals = {r['method']:metrics(r)['success'] for r in rows if r['seed']==seed and r['checkpoint']==512}
    paired.append(vals['planner']-vals['q'])
rng = random.Random(741999)
boot = sorted(mean(rng.choices(paired,k=len(paired))) for _ in range(2000))
out['paired_planner_minus_q'] = {'mean':mean(paired),'ci95':[boot[49],boot[1949]],'worlds':paired}
(p/'test/summary.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out['512'],indent=2)); print(out['paired_planner_minus_q'])
