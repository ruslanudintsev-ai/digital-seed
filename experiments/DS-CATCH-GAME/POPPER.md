# DS-CATCH-GAME · independent POPPER audit

Reviewed preregistration `81cda1b` and results `345c432`. **PASS** for the
registered, bounded acquisition and mean-return criteria. **REVISE** the
resource-accounting qualification before claiming a fully measured end-to-end
budget. No learner, settings, results or thresholds were changed.

## Evidence and controls

- All six LF-normalized locked files match the hashes at both commits,
  including `DS-LIFE003/learners.py`. The lock itself is unchanged. The
  result commit adds outputs and the summarizer without modifying the
  registered runner, game, audit or protocol.
- The learner receives only (ball column, paddle column, row), its action,
  reward and next observation. Width, phase, starts and oracle are held by
  the runner/evaluator. The game moves one cell with clipping, has five
  actions and rewards only terminal catches. The registered exhaustive
  check passed for all 1,952 sequences. Evaluator-only dynamic programming
  gives a feasible catch from every start at both widths.
- Training starts are shared by seed and phase; methods select their own
  actions. Each gets 10,000 A and 2,000 B training episodes and the same
  256 episodes per frozen probe. The random control does not learn.
  Probes use deep copies, a fixed probe RNG and no `observe` calls.
  Recorded frozen updates are zero. A probes and return share starts and
  policy RNG seeds. The original replay checked every action, transition,
  reward, start stream, block count and serialized size in all three traces.
  Replay uses the original learner implementation and an independent
  transition calculation.

## Results and interpretation

All 168,576 recorded episodes replayed successfully. The summary regenerated
from the raw metrics and audit files matches `REPORT.md` exactly.

| Frozen A success | Model | Q | Random |
|---|---:|---:|---:|
| Before training | 20.70% | 20.70% | 20.70% |
| After 100 | 50.88% | 62.79% | 20.70% |
| After 500 | 60.74% | 99.51% | 20.70% |
| After 2,000 | 60.84% | 100.00% | 20.70% |
| After 10,000 | 59.77% | 100.00% | 20.70% |
| Return after B | 59.77% | 100.00% | 20.70% |

Acquisition is +39.06 pp for Model and +79.30 pp for Q versus Random,
positive in 4/4 paired seeds for each. Both pass the registered retention
criterion with 0.00 pp mean change. Model's per-seed A wins change from
148/154/146/164 to 157/155/142/158 out of 256. Across paired episodes
270 rewards changed despite the equal mean. Q has 256/256 in every seed
before and after B. Thus retention is a mean performance result over
this short return probe, with no claim of unchanged policy or long-term
retention.

Model improves substantially over random and then plateaus well below Q.
Its unchanged estimator uses immediate reward and one further transition.
With terminal-only reward, the first three action rows have zero estimated
values and random tie breaking. This code-level horizon limitation is
consistent with the plateau; no ablation establishes its causal share.
Q's sampled A performance reaches the feasible oracle ceiling. B frozen
success is 43.46% to 50.88% for Model and 64.84% to 96.68% for Q.
There is no fresh-B learner control, so positive transfer is unestablished.
Width is absent from observations. For example, at (4, 4, 4), right
ends at paddle 4 with reward 1 at width 5 and paddle 5 with reward 0
at width 6. Shared table keys alias these different dynamics. No hidden
context solution or language, core, pixel, temporal-learning or general
intelligence capability follows from these results.

## Reproduction and cost

With Python 3.12.10, BLAS thread environment variables set to 1, the
original `run.run` was invoked with only seed 910100 selected and separate
temporary output directories. For Model, Q and Random, all 14,048 trace
rows per method and all non-timing block metrics, including updates,
lookups and pickle sizes, matched the archived seed exactly. The temporary
outputs were outside the repository. The original replay was also run
against all three complete archived traces. Combined audit/reproduction
process CPU was 5.906 s, under the 120 s cap. Process CPU excludes the
Git subprocesses used for hash verification.

| Method | Episodes | Steps | Updates | Lookups | Runner + audit CPU | Max state |
|---|---:|---:|---:|---:|---:|---:|
| Model | 56,192 | 280,960 | 240,000 | 1,316,962 | 4.859 s | 13,467 B |
| Q | 56,192 | 280,960 | 240,000 | 448,948 | 2.188 s | 9,299 B |
| Random | 56,192 | 280,960 | 0 | 0 | 1.766 s | 3,900 B |

Archived runner CPU includes probes and trace writing. Reported RSS is
the maximum runner/audit process peak, and state is protocol-5 pickle
size including RNG and counters. Equal episode budgets do not imply equal
CPU or lookup cost. The runner timer starts after lock verification and
does not cover final trace hashing or metrics writing. The audit timer
starts after its exhaustive validation. Archived dev costs are not
included in these totals and no dev timing artifacts were available
to independently verify the full dev-plus-test limit. These omissions
do not change the replayed success metrics. Energy is NOT_MEASURED.

Next step: retain the bounded finding and the negative Model-versus-Q
comparison. Any further mechanism or transfer claim needs a separately
registered experiment. No tuning or integration is authorized by this audit.
