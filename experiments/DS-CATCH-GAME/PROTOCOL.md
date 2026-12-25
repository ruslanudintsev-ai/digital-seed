# DS-CATCH-GAME · bounded playable Catch

Roles MENDEL and CODEX. Capability under test is acquiring a terminal-reward
paddle control policy from self-selected actions. This is an isolated tabular
candidate comparison, not a complete Digital Seed. LIFE003 Model, Q and
RandomPolicy are imported unchanged. No temporal learner is evaluated.

## Game

A ball falls vertically for five ticks onto a one-cell paddle. At each tick
left or right moves the paddle one cell, clipped at the boundary. The ball
stays in its visible column. Reward is zero until the final tick, then one
for a catch and zero for a miss. There is no stay action. Observation is
(ball column, paddle column, visible row), with no board ID, target action,
map, or pixel input. The learner gets only its own action consequences.
A has width 5 and B width 6. Starts independently sample both columns
uniformly. All starts are reachable in five moves, verified exhaustively by
an evaluator-only dynamic program and all 1,952 action sequences. The
privileged oracle is a feasibility ceiling, never a training policy.

Play locally with `python experiments/DS-CATCH-GAME/game.py`. Use a/d and q.

## Registration

Dev seed 910001 checks wiring and mechanics only. Test seeds 910100–910103
are fixed before execution. Each method begins blank for each seed and
continues the same policy through A training at 100, 500, 2,000 and 10,000
episodes, then B training for 2,000 episodes and an A return probe. Each
checkpoint has 256 frozen random-start probes. B is probed before and after
training. Probe policy copies use fixed probe RNG and receive no updates.
A probes reuse the same starts and action RNG seed for paired comparisons.
Training starts are shared across methods, with separate deterministic
streams for A and B. Training actions are chosen by the policy itself.
LIFE003 defaults are unchanged, including epsilon for training and random
tie breaking. There is no tuning on test.

Primary acquisition criterion per learner is at least 10 percentage points
higher mean A success at 10,000 than RandomPolicy, with positive paired
difference in at least 3 of 4 seeds. Retention criterion is mean A-return
success no more than 5 points below A-probe-10000. Report each seed and
all checkpoints regardless of outcome. B before/after is descriptive, with
no fresh B learner control, so it cannot establish positive transfer.
No significance or architectural advantage claim is planned.

Record episodes, steps, updates, lookups, process CPU and wall time,
peak process RSS, and serialized policy size. CPU includes training and
probes; audit cost is reported separately and added to method totals.
Limit 300 CPU seconds per method including dev and audit, 512 MiB peak
RSS per process, one process at a time. Standard library only, no BLAS
threads or external compute. Energy is NOT_MEASURED. No private state,
core or UI changes. A limit violation stops the run and preserves partial
output. No rerun on test to tune the policy or thresholds.

## Reproduction

Python 3.12, standard library. From repository root, after checking the
source hashes and the preregistration commit:

```text
python experiments/DS-CATCH-GAME/check_game.py
python experiments/DS-CATCH-GAME/run.py dev model .lab-runs/catch-dev-model
python experiments/DS-CATCH-GAME/audit.py .lab-runs/catch-dev-model
python experiments/DS-CATCH-GAME/run.py test model experiments/DS-CATCH-GAME/raw/model
python experiments/DS-CATCH-GAME/audit.py experiments/DS-CATCH-GAME/raw/model --output experiments/DS-CATCH-GAME/raw/model/audit.json
```

Repeat for q and random. Output directories must not exist. Audit independently
replays transitions and policy actions, checks start streams, aggregate
counts and state sizes. Source hashes use LF-normalized bytes. The test
uses the registered source revision; subsequent changes require a new
registration. Independent POPPER review remains pending.

Dev validation found that the audit rebuilt observation tuples instead of
preserving their references, which changed pickle size through memoization.
The audit now carries each next observation forward. All three dev audits
passed after this audit-only correction. No learner or test settings changed.
