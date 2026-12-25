# MiniGrid pilot · preregistration

Status **NOT_RUN**. Independent POPPER review required before either registered
phase. No claim of intelligence, novelty, or energy savings. This is an isolated
pixel-to-action acquisition test, separate from the lifelong core.

## Question and choices

Can an initially empty exact-frame Q table learn to reach the goal in fixed
Empty from raw partial RGB, actions and scalar rewards? The primary test is
final frozen success on fixed Empty against the initial uniform policy. Require
mean success >= 0.50, paired gain >= 0.15 and a positive lower 95% paired
bootstrap bound. Lives are equally weighted. Resample lives 2,000 times with
seed 77191. Small samples and repeated fixed layouts limit inference.
Apply the same criterion as the DEV gate. Report all contrasts even on failure.

E020 and LIFE003 operate on compact synthetic observations, Catch on explicit
positions, and R6 on a specified prediction family. Their results do not
establish pixel learning. The table is an intentionally simple bridge from
LIFE003's Q update, not a port of the lifelong learner. No core state is used.

The table hashes the entire uint8 RGB raster and initializes all action values
to zero. It assumes exact visual recurrence and a Markov approximation from one
frame. The linear control uses 7x7 spatial mean RGB values divided by 255,
zero weights and a normalized semi-gradient Q update. It assumes spatial
smoothness and has no bias term. Both use alpha 0.2, gamma 0.95, one online
update plus one reverse replay update per observed transition. Replay occurs
at episode end or the final training boundary, bootstrapping across a
nonterminal boundary. Timeouts are terminal for learning. Neither receives
missions, coordinates, object IDs, directions, seeds or simulator internals.
The upstream seven action indices are the only action representation. No
action-specific rules, teacher, pretrained weights or external model are used.

## Exposure and measurements

For each seed create both learners once. A separate uniform random behavior
policy supplies exactly 4,096 shared transitions in fixed Empty, including
identical actions, rewards and episode boundaries. Only the environment resets.
Both learners receive two updates per transition by the end. The random
behavior is independent of learner decisions. This tests off-policy learning,
not autonomous exploration. Evaluation uses independent copies and greedy
actions with uniform random ties. At step zero both policies equal uniform
random, which is the fresh and random control. Evaluation never updates the
training object. Each policy gets eight episodes per environment and
checkpoint, capped at 24 actions per episode. Actual evaluation steps can
differ by policy and are recorded. Checkpoints are 0, 1024 and 4096 training
transitions. Record per-episode success, reward and length, causal trace
digests, state hashes, update counts and serialized state sizes including
pending replay. Training trace digests cover each observation, action, reward,
flags and next observation in order.
Record per-method update and probe CPU/wall times and probe steps. Shared
environment, encoding, replay orchestration and instrumentation costs are
included in total process time. Short per-call timings may be noisy.

Evaluate fixed Empty and upstream Empty-Random-5x5. The latter varies initial
pose within the same small map. It is a limited start-pose generalization
probe, with possible overlap in visual states, not evidence of new layouts.
Fixed Empty seeds do not create independent layouts. Report table versus linear
and fresh/random paired contrasts and bootstrap intervals for both probes.
No claim of transfer from fixed success alone. DoorKey and return are deferred
until acquisition is demonstrated and a separate protocol establishes
identifiability and feasible exploration. Retention across tasks and active
transfer against fresh are NOT_RUN.

## Exact schedule and budget

The fixed seed lists are in spec.json. For life s, training reset e uses
s*10000+e, starting at e=0. Evaluation uses s*10000+5000+i for fixed Empty
and s*10000+6000+i for random-start Empty, i=0..7. The same evaluation seeds
and tie RNG (seed XOR 0x5A17) are reused across methods and checkpoints.
Training actions use Python Random(s). No evaluation feedback enters training.
Python 3.12.10 and the exact adapter requirements are checked at runtime.

DEV and TEST each have a separate 150 CPU-second and 150 wall-second limit,
for a combined maximum of 300 each. One process, one BLAS thread. Peak RSS
limit 512 MiB and serialized learner plus pending replay limit 1 MiB per
learner. This serialization size is not resident memory. Resource checks
are cooperative at each step for time and every 64 checks for RSS, with
a final RSS check. A single operation can overrun a limit. CPU is process
CPU including imports, wall time starts at runner import. No child processes
are used for a registered run. Limit/error results are retained as incomplete
and cannot pass the gate. Energy NOT_MEASURED.

## Registration and gates

lock.json binds source, adapter, dependencies, protocol and schedule using
SHA-256 of LF-normalized text. Receipts bind the exact lock file bytes.
The lock does not include itself. Independent POPPER supplies a separate
review JSON per phase with reviewer=POPPER, decision=PASS, lock_sha256,
phases=["dev"] or ["test"], and nonempty evidence. This is an attestation
checked for binding, not a cryptographic identity check. The TEST invocation
also requires the exact passing DEV results and receipt and its DEV review.
Each phase writes its own result and receipt bound to the lock, review and
results; TEST additionally binds the DEV receipt bytes. Failed DEV stops TEST.
Exit codes are 0 for a passed gate, 2 for a complete failed gate and 1 for an
incomplete run. Invalid invocation or review fails before starting a run.
Changing any bound file requires a new lock and independent review. No
registered run has been performed. Never tune on TEST.

From repository root, with the existing isolated MiniGrid Python:

```powershell
& $python -m unittest experiments.minigrid_pilot.test_pilot -v
& $python -m experiments.minigrid_pilot.runner fixture
& $python -m experiments.minigrid_pilot.runner lock
# Only after independent POPPER review, using new output directories outside Git
& $python -m experiments.minigrid_pilot.runner run --phase dev --review $devReview --out $devOut
# Only after passing DEV and separate TEST review
& $python -m experiments.minigrid_pilot.runner run --phase test --review $testReview --dev-review $devReview --dev-dir $devOut --out $testOut
```

Results and reviews belong in isolated local directories until reviewed.
The runner does not authenticate reviewers or prevent manual execution outside
the CLI. It does not implement private-instance persistence. The next step is
independent protocol and implementation review, then DEV if approved.
