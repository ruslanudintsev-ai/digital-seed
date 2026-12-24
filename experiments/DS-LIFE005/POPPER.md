# POPPER · LIFE005 independent audit

**PASS for the bounded coverage result. STOP equivalent benchmarks, tuning and integration.** The evidence supports reuse of observed transitions for goal selection. It does not establish inference of unseen edges, learning during goal changes, architectural advantage, novelty or intelligence.

## Scope and provenance

The capability examined is selecting a terminal goal using experience in a deterministic four-step world. The falsifiable comparison is the fixed planner against fitted Q on identical transition prefixes, with coverage and missing-edge predictions checked separately. The audit used about 1.55 CPU seconds for the trace replay and 0.17 CPU seconds for a separate six-world sample, excluding interpreter startup. No raw results were rewritten.

- `de932ee` records the protocol, lock and executable before the results in `766785b`. Commit order does not establish when unrecorded runs occurred.
- All normalized SHA-256 hashes in `lock.json` match. The imported `DS-LIFE004/run.py` matches the locked hash `7e28f0da665e1bd39b47b76bd691e5f9c3a4dd4b482dc53e0f7ea65634aed35b` at both commits and now. Its `Planner` and `Q` are imported directly with their original configuration, updates and first-action tie rule. Depth 4, eight starts, three actions and three terminal goals remain fixed. Only intermediate width is configured as 12, 24 or 48. Width changes graph generation and symbol assignment, so paired seeds do not produce nested graphs.
- SHA-256 of the compressed traces is `00c023adf66b622fd614f6282ee664fbf8b8e2feb9c7dcd25d879057d3aac8da` for dev and `39adb14678c70ea5c00261f0d7eed955d2c1cbde53385536aed3f2ccff11e46d` for test.

## Independent checks

I reconstructed the graphs and exploration streams from the specified seeds without importing the LIFE005 runner or summarizer. I checked every saved edge, both streams, all reachable terminal sets and the exclusion of the reserved complete sequence. A separate backward calculation on deterministic observed rows reproduced every learned method's actions, terminal outcomes, forecasts, ties, zero maxima and fixed-path predictions. I also replayed the random control's RNG. This covers 60 width/world records, 138,240 learned trials and 34,560 random trials across dev and test. All summary fields, world-level values and 2,000-resample paired intervals matched independent aggregation from gzip to numerical tolerance.

At 512 transitions, the test results are as follows. Each width has 16 worlds and 128 reserved paths.

| Width | Row coverage | Success | Path accuracy | Fully observed correct / n | Missing edge correct / n | Path zero / tie |
|---:|---:|---:|---:|---:|---:|---:|
| 12 | 87.12% | 100% | 94.53% | 115/115 | 6/13 | 10.16% |
| 24 | 68.72% | 100% | 71.88% | 81/81 | 11/47 | 36.72% |
| 48 | 46.98% | 100% | 63.28% | 59/59 | 22/69 | 53.91% |

All 1,152 test start/goal pairs and all 288 dev pairs are reachable across widths. At 256 transitions both methods already reach the success ceiling at every width. At 512, action tie rates are 78.45%, 73.44% and 66.86% respectively, with no zero action maxima or abstentions. Brier is zero and A/B/A success is 100/100/100% for both methods. Across all widths and checkpoints, planner-minus-Q success and path differences and their bootstrap intervals are zero.

The reserved action sequence is excluded as a whole for its start, while individual edges may be observed in other episodes. For a missing edge all three path scores are zero. The lowest-symbol tie rule can still yield a correct terminal by chance. Fully observed paths are correct by deterministic lookup. These scores do not show inference of missing transitions. Success measures actual terminal matches over all start/goal pairs and repeated trials, separately from reserved-path accuracy.

The `fresh` control constructs a new planner on the same current-world prefix, giving the same predictions and actions as the planner. It is not a zero-exposure learner. The `unrelated` control uses the same transition count from an independently generated graph with the same symbols and exploration seed. Its rows can conflict with the current world. At 512 its success is 35.68%, 34.38%, 29.69% for widths 12, 24, 48. Random actions give 33.20%, 31.81%, 32.20%. A/B/A repeats ordered goal pairs on frozen state. The runner checks serialized state before and after assessment, excluding the operation counter. There is no learning on B, so this does not measure retention after learning B.

For a second check I generated seeds 752000 and 752001 at each width, independently built their streams and backward values, then compared the unchanged imported learners at all four checkpoints. All 6,624 state/goal decisions and 576 path/goal predictions matched the independent calculation, including missing-row ties. Learned state remained unchanged after excluding counters. This sample is a sanity check, not a new preregistered test or a tuning set.

## Equivalence and resources

For observed rows, both methods back up the same empirical successor distribution from terminal reward `1[s == goal]`, with zero for an absent row. The planner evaluates recursively and Q stores backward backups. Induction from the terminal layer gives equal values and, with the same tie rule, equal choices. Q only stores goals present in observed terminal outcomes. An absent goal has zero value under the same empirical model. Fixed-action path prediction has the same recursion without maximization. Equality cannot establish a planner advantage.

Recorded dev+test CPU is 7.15625 s for planner, 1.1875 s for Q, 7.109375 s for fresh, 6.59375 s for unrelated and 0.046875 s for random. Peak process RSS is 33,431,552 B and the largest initial serialized model is 23,013 B. The budgets of 300 CPU s per method, 512 MiB RSS and 64 MiB serialized state pass. Timing includes construction and assessment, excludes shared generation and aggregation, and is quantized. These are recorded timings and process peaks, not independently reproduced performance measurements. Energy is NOT_MEASURED.

## Next capability

Increasing width again cannot distinguish the equivalent Bellman computations. The next useful question is whether a fixed learner can acquire a predictive regularity from experience and use it on an unseen transition in a new world. Anonymous independent random edges in LIFE005 provide no observable regularity for that inference.

For a proposed next protocol, expose observable features with a shared, learnable transition rule across worlds, and hold out combinations and edges. Include an otherwise matched world with the rule broken, an equal-experience fresh learner and an unrelated-history control. Measure held-out prediction and goal success, acquisition cost, retention after learning a second world, and CPU and memory at matched experience. Predefine the split, decision thresholds and budget before test seeds are used. Failure to beat fresh on held-out worlds, or success on the broken-rule control without a valid explanation, would undermine the transfer claim. Keep this as a proposal until a distinct learner capability and fair controls are specified.

## Read-only metric reproduction

Run from the repository root with Python. This short check recomputes the main test metrics from gzip without importing experiment code. The independent replay above additionally checked the full traces and all summary fields.

```python
import gzip, json
from pathlib import Path

p = Path('experiments/DS-LIFE005/test')
with gzip.open(p / 'raw.jsonl.gz', 'rt', encoding='utf-8') as f:
    worlds = [json.loads(line) for line in f]
summary = json.loads((p / 'summary.json').read_text(encoding='utf-8'))
for width in (12, 24, 48):
    group = [e for e in worlds if e['width'] == width]
    for k, exposure in enumerate((16, 64, 256, 512)):
        rows = successes = trials = correct = paths = full = missing_ok = missing = zero = 0
        total = reachable = 0
        for e in group:
            edges = {tuple(r[:3]): r[3] for r in e['edges']}
            starts = list(dict.fromkeys(s for d, s, a in edges if d == 0))
            seen = {tuple(r[:3]) for r in e['stream'][:exposure]}
            rows += len(seen)
            total += len(edges)
            c = e['checks'][k]
            p0, q = c['methods']['planner'], c['methods']['q']
            assert p0['paths'] == q['paths'] and p0['trials'] == q['trials']
            for i, start in enumerate(starts):
                reach = {start}
                for d in range(4):
                    reach = {edges[d, s, a] for s in reach for a in range(3)}
                assert sorted(reach) == e['oracle'][i]
                reachable += len(reach)
                s, covered = start, 0
                for d in range(4):
                    a = (i // 3**d + d) % 3
                    covered += (d, s, a) in seen
                    s = edges[d, s, a]
                end, n, pred = p0['paths'][i]
                assert (end, n) == (s, covered)
                if covered < 4:
                    assert pred == [0, 0, 0]
                ok = int(pred.index(max(pred)) == end)
                correct += ok
                paths += 1
                zero += max(pred) == 0
                full += covered == 4
                if covered < 4:
                    missing += 1
                    missing_ok += ok
            for _, a, b, goal, end, *_ in p0['trials']:
                successes += goal == end
                trials += 1
        ref = summary[str(width)][str(exposure)]['methods']['planner']
        assert abs(rows / total - ref['row_coverage']) < 1e-12
        assert abs(successes / trials - ref['success']) < 1e-12
        assert abs(correct / paths - ref['path_accuracy']) < 1e-12
        assert full == ref['fully_observed']['n']
        assert (missing_ok, missing) == (ref['missing_edge']['correct'], ref['missing_edge']['n'])
        assert abs(zero / paths - ref['path_zero']) < 1e-12
        assert abs(reachable / (len(group) * 24) - ref['oracle_ceiling']) < 1e-12
        print(width, exposure, rows / total, successes / trials, correct / paths)
```
