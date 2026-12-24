# POPPER · LIFE004 independent review

## Independent audit

**Verdict — PASS for the bounded comparison; STOP planner advantage, tuning and integration.** No evidence of novelty or of superiority over fitted Q. Consolidate the result. Another equivalent tabular test would not distinguish the mechanisms.

The capability under test is reuse of observed consequences when the terminal goal changes. The preregistered advantage requires a success difference of at least 0.05 and a positive lower paired 95% bound. Neither condition holds. The independent replay used approximately one CPU second, with no new training runs or external resources.

The text below was committed with the results in `3717c3f`. It was the worker's self-review and was not an independent audit. It is preserved below for provenance. This section records the separate POPPER verification of the preregistration, source and raw records.

### Verification

- `2cb7a5e` contains the protocol, executable and lock before the results commit. SHA-256 of `run.py` and `PROTOCOL.md` match `lock.json`. The commit order establishes repository provenance, not proof of when any unrecorded runs occurred.
- Independently reconstructed both splits' graphs and exploration streams from the specified seeds, without importing the experiment implementation. Checked reachability for every start in all 20 worlds, every reserved path's actual terminal, every trial's actions and terminal, and the A/B/A ordering. Reimplemented backward dynamic programming on empirical counts and checked all forecasts and path predictions against raw records. Verified 57,600 trials across 400 method/checkpoint/world records. Planner and Q raw paths and trials agree at every checkpoint. No raw files were changed.
- Recomputed all test summary metrics by world and checkpoint, including Brier and A/B/A, and the 2,000 world-level bootstrap draws with seed 741999. At 512, both methods have success 1, path accuracy 0.96875 and Brier 0. The paired difference is 0 with interval [0, 0]. Shuffle success is 0.2864583, fresh and unrelated are each 0.3333333. At 16/64/256, both methods' success is 0.5989583/0.953125/1 and path accuracy is 0.453125/0.5234375/0.90625.
- The reserved sequence for start index `i` is `((i // 3**d + d) % 3 for d in range(4))`. Exploration rejects that complete action sequence for that start. Prefixes and individual edges may occur in other episodes. At 512, 117/128 test paths have all four edges observed, seven have three and four have two. All 11 incomplete paths have zero prediction for every goal. Lowest-symbol tie breaking gets seven of these correct, giving 124/128 overall. This accuracy does not show inference of unseen edges. At 16/64/256, fully covered paths number 1/14/93 out of 128.
- Learners receive the same observed `(depth, state, action, successor)` stream. Goal symbols are defined in advance and observed terminal symbols supply hindsight rewards. The graph and reachability oracle stay in the environment/evaluator. Both policies use the same first-action tie rule and zero value for missing rows. Shuffling successors within depth breaks their association with states and actions together. The unrelated history uses the same symbols with a different graph and can conflict with the test world. Fresh has no observations.
- The frozen-state assertion compares serialized model state before and after evaluation, excluding the operation counter. A/B/A repeats the same deterministic policy with no updates. It tests goal selection under frozen state, with no evidence of adaptation or of retention across learning on B.

### Why the comparison cannot show a planner advantage

For a goal `g`, let `V_4(s) = 1[s=g]`. Both methods compute `Q_d(s,a,g) = sum_n P_hat(n|d,s,a) V_(d+1)(n)` and `V_d(s) = max_a Q_d(s,a,g)`, with zero for an unobserved row. Planner evaluates this recursively and fitted Q stores the same backward backups. Induction from depth four gives identical values and, with identical tie breaking, identical policies. Missing terminal goals in Q's stored keys also have zero value. Reserved-path forecasts use the analogous fixed-action recursion in both implementations. The experiment supplies evidence of observed-edge reuse in this world and validates the implementation comparison. It cannot separate these equivalent computations. A new experiment needs a distinct, falsifiable capability before spending further resources.

### Resources and limits

The recorded dev+test CPU totals are 1.484375 s for planner and 0.359375 s for Q, within the 300 s per-method budget. Shuffle totals 31.859375 s. Recorded peak process RSS is 141,901,824 B and the largest serialized model in the raw records is 12,047 B, below 512 MiB and 64 MiB respectively. The runner checks CPU per split, while the protocol states a combined budget; the recorded combined totals pass. Timing includes construction, control transformation and evaluation, excludes shared world/stream generation and oracle work, and is quantized. These are recorded timings, not independently reproduced performance measurements. Energy is NOT_MEASURED. The deterministic layered world, one reserved sequence per start and repeated frozen trials limit generalization. No private state or core integration was used.

### Reproduce the metric and coverage checks

Run the following Python from the repository root. It reads the saved results and reconstructs the exploration stream without writing files. The independent replay also checked policies and forecasts by backward recursion on the reconstructed empirical rows.

```python
import json, random, statistics, math
from pathlib import Path

p = Path('experiments/DS-LIFE004/test')
raw = json.loads((p / 'raw.json').read_text())
summary = json.loads((p / 'summary.json').read_text())
idx = {(r['seed'], r['checkpoint'], r['method']): r for r in raw}
seeds = range(741000, 741016)
mean = statistics.mean
def metrics(r):
    t, paths = r['trials'], r['paths']
    return [mean(x['success'] for x in t), mean(x['correct'] for x in paths),
            mean((x['forecast'] - x['success'])**2 for x in t),
            *(mean(x['success'] for x in t[j::3]) for j in range(3))]
for c in (16, 64, 256, 512):
    for m in ('planner', 'q', 'shuffle', 'fresh', 'unrelated'):
        v = [metrics(idx[s, c, m]) for s in seeds]
        ref = summary[str(c)][m]
        expected = [ref['success'], ref['path_accuracy'], ref['brier'], *ref['ABA']]
        assert all(math.isclose(mean(x[j] for x in v), expected[j], abs_tol=1e-12)
                   for j in range(6))
    covered = 0
    for seed in seeds:
        labels = random.Random(4004).sample(range(100, 1000000), 44)
        layers = [labels[:8]] + [labels[8+12*d:20+12*d] for d in range(3)]
        g = random.Random(seed)
        edges = {(d, s, a): g.choice(layers[d+1] if d < 3 else range(3))
                 for d in range(4) for s in layers[d] for a in range(3)}
        reserve = lambda i: tuple((i // 3**d + d) % 3 for d in range(4))
        rng, seen = random.Random(seed ^ 0xabc123), set()
        for e in range(c // 4):
            i = e % 8
            while True:
                acts = tuple(rng.randrange(3) for _ in range(4))
                if acts != reserve(i):
                    break
            s = layers[0][i]
            for d, a in enumerate(acts):
                seen.add((d, s, a))
                s = edges[d, s, a]
        for i, s in enumerate(layers[0]):
            complete = True
            for d, a in enumerate(reserve(i)):
                complete &= (d, s, a) in seen
                s = edges[d, s, a]
            covered += complete
    print(c, 'fully observed paths', covered, '/ 128')
diff = [metrics(idx[s, 512, 'planner'])[0] - metrics(idx[s, 512, 'q'])[0]
        for s in seeds]
rng = random.Random(741999)
boot = sorted(mean(rng.choices(diff, k=16)) for _ in range(2000))
assert diff == summary['paired_planner_minus_q']['worlds']
assert [boot[49], boot[1949]] == summary['paired_planner_minus_q']['ci95']
print('paired mean and interval', mean(diff), [boot[49], boot[1949]])
```

## Archived worker self-review — not independent

PASS for the bounded comparison design. STOP the claim of a planner advantage. The empirical planner and fitted Q implement the same finite-horizon Bellman optimum on the observed deterministic transitions. Equal results are expected; this experiment cannot establish an architectural advantage.

I inspected the executable, protocol and complete raw records. Independent recomputation over 16 test worlds gave 100% goal success for both methods at 512 transitions, 96.875% reserved sequence accuracy for both, and paired success difference 0 with bootstrap interval [0,0]. Shuffle 28.6458%, fresh 33.3333%, unrelated 33.3333%. At 16/64/256 transitions both methods achieved 59.8958/95.3125/100% success and 45.3125/52.3438/90.625% reserved sequence accuracy. Test peak RSS 141901824 bytes. Test CPU seconds were 1.21875 for planner and 0.296875 for Q.

The same transition stream and target symbols reach both methods. Q relabels all observed terminal outcomes and uses backward backups. The evaluator alone accesses the graph. Reserved complete sequences are excluded from exploration, although their edges can be observed elsewhere. This is recombination of observed edges. Goal changes repeat frozen policies, so A/B/A measures selection and retention under frozen state, without adaptation. The source checks serialized state before and after evaluation, excluding instrumentation.

Limitations include deterministic layered dynamics, first-action tie breaking, and a single reserved sequence per start. The shuffled control destroys state and action relationships together. CPU timing includes evaluation and is subject to clock resolution. No measured energy or evidence of novelty. The unrelated control can conflict with the test map. No core integration is justified.
