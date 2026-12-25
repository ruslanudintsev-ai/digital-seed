# MiniGrid Empty v2 — own-action pilot

Status **NOT_RUN** for registered DEV and TEST. V1 at 45b0458 remains
byte-for-byte unchanged and NOT_RUN. Its shared random behavior is a useful
off-policy comparison. V2 addresses a different question.

## Capability and falsification

Can a zero-initialized exact-pixel Q learner improve its own actions after
chance discovery of a goal? Compare with an independently trained linear
pixel Q control and independent uniform random evaluation. No novel
architecture or intelligence claim is made.

The primary gate is final frozen fixed-Empty success at least 0.50,
gain over random at least 0.15 and positive lower 95% paired bootstrap
bound across lives. Use 2,000 resamples, seed 77191. Report failures,
all methods and checkpoints regardless of gate. Few lives and the same
fixed layout limit inference. The random-start Empty probe varies initial
pose within the same map and may overlap training images. It is a limited
pose probe. No new-layout transfer or cross-task retention is established.

## Mechanism and exposure

Only partial 56×56 uint8 RGB, chosen action, scalar reward and termination
enter learning. The table hashes exact frames with SHA-256; unseen values
start at zero. The linear control uses 7×7 spatial RGB means, zero weights
and normalized semi-gradient updates. Both use alpha 0.2, gamma 0.95,
one online update and one reverse replay per transition. Replay occurs at
episode end and the final budget boundary. Timeouts are terminal. The
nonterminal final boundary bootstraps from the next frame. Neither learner
gets maps, object labels, missions, seeds, policy, or evaluator outcomes.
No pretrained weights, preload, core integration or private instance.

Each learned method chooses its own epsilon-greedy training actions, with
uniform ties. Epsilon decays linearly from 1.0 to 0.1 over 3,072 actions
and stays at 0.1. Each receives 4,096 actions in fixed Empty. Learners
persist across environment resets. The same reset-seed schedule is used
but episode boundaries and experienced transitions can differ. Compare
equal action budgets and schedules, not identical streams. No matched
off-policy diagnostic is required for this question.

Fresh disjoint DEV and TEST life seeds and the complete schedule are in
spec.json. Training episode e uses life*10000+e. Evaluation uses offsets
5000..5007 for fixed Empty and 6000..6007 for random-start Empty, with
independent RNG seed reset_seed XOR 0x5A17. The random control uses its own
evaluation RNG and no training stream. At 0, 1024 and 4096 actions evaluate
frozen copies with greedy uniform ties. The evaluator never updates them.
The final checkpoint flushes replay; intermediate checkpoints preserve
pending replay in the state hash. Hashes describe learner and pending
buffer, not a resumable environment/RNG checkpoint. Persistence here means
across episodes in one process.

## Evidence and cost

Raw rows include every training episode, first success index (zero-based or
null), success count, steps, reward, completion and exploration counts.
The last episode may be partial. All probe episodes include success, reward,
steps and seed. Curves include success, mean steps on success and mean
capped steps with failures charged horizon+1. Compare these together to
avoid interpreting success-conditioned lengths in isolation.

Evaluator-only silent traces capture the first episode, the episodes
containing zero-based action 2048 and action 4095, and the first actual
success if any. Overlapping selections share a recording. The final
partial episode is marked incomplete. Probe episode zero is captured for
every method, checkpoint and environment, including failures. Each trace
contains identity, pixels before and after each action, reward and flags.
Frames are zlib-compressed RGB bytes encoded as base64. Training action
mode distinguishes exploration from greedy selection. No full view is
captured. The trace digest covers all training transitions, and each probe
digest covers all its episodes. No result selection follows performance.

To view a completed or partial trace offline, create a separate silent
player outside Git with
`& $python -m experiments.minigrid_pilot_v2.viewer $trace $html`.
The derived HTML has a 128 MiB output cap and is outside the run receipt.
The original trace and receipt remain the evidence.

Per phase limits are 150 CPU seconds, 150 wall seconds, 512 MiB peak RSS,
1 MiB serialized learner plus pending replay, 64 MiB trace and 8 MiB
results. DEV plus TEST can cost 300 CPU and wall seconds each in total.
One process and one BLAS thread. Checks are cooperative at each action,
RSS every 64 checks and at completion; a single operation can overrun.
Action/update, replay and probe costs are recorded separately. Total
process cost includes instrumentation, encoding, imports and output
preparation up to measurement. Output write and process exit are excluded.
Energy NOT_MEASURED. A limit or error cannot pass.

## Registration and review

lock.json binds LF-normalized source, protocol, schedule, tests, v1
dependencies, adapter and dependency pins. The receipt binds the exact
lock bytes, phase review bytes, results bytes and trace bytes; TEST also
binds the exact passing DEV receipt. Review is an external JSON attestation
with reviewer POPPER, decision PASS, lock_sha256, phases containing only
the requested phase, and nonempty evidence. This checks binding, not
reviewer identity. Independent POPPER must review before any registered
world is run. A failed DEV prevents TEST. No registered output belongs
in Git. Output must be a new directory outside Git worktrees.

From the repository root with the existing isolated MiniGrid Python

```powershell
& $python -m unittest experiments.minigrid_pilot_v2.test_pilot -v
& $python -m experiments.minigrid_pilot_v2.runner fixture
& $python -m experiments.minigrid_pilot_v2.runner lock
# Only after independent POPPER PASS for the exact lock
& $python -m experiments.minigrid_pilot_v2.runner run --phase dev --review $devReview --out $devOut
# Only after passing DEV and separate TEST review
& $python -m experiments.minigrid_pilot_v2.runner run --phase test --review $testReview --dev-review $devReview --dev-dir $devOut --out $testOut
```

Exit 0 means gate PASS, 2 means complete gate FAIL, 1 means incomplete
or invalid invocation. The fixture is synthetic and does not run MiniGrid.
Next step is independent POPPER review of this exact lock. No DEV/TEST
or scientific conclusion is available yet.
