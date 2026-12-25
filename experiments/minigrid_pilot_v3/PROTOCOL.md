# MiniGrid Empty v3 — own-action pilot

Status **NOT_RUN** for registered DEV and TEST. This is a new registration
for the receipt-binding correction requested by [POPPER](../../research/POPPER-MINIGRID-PILOT-V2-TEST.ru.md)
at be2e731. No V2 result is reused as a V3 gate. No real environments were
created during this correction.

## Capability and fixed test

Can a zero-initialized exact-pixel Q learner improve its own actions after
chance discovery of a goal? Compare with an independently trained linear
pixel Q control and independent uniform random evaluation. The final frozen
fixed-Empty gate remains table success >= 0.50, gain over random >= 0.15,
and positive lower 95% paired bootstrap bound across lives. Use 2,000
resamples, seed 77191. Report all methods and checkpoints, including failures.
Random-start Empty varies pose on the same map and can overlap training
images. New layouts and cross-task retention remain untested.

## Exposure and resources

The V2 learner, action selection, evaluator and constants are unchanged.
Only partial 56x56 uint8 RGB, chosen action, reward and termination enter
learning. Table keys are exact frame hashes. Linear features are 7x7 spatial
RGB means. Both start at zero, use alpha 0.2 and gamma 0.95, and perform one
online update plus one reverse replay per transition. Replay flushes at
episode end and the final budget boundary. Timeouts are terminal. A
nonterminal final boundary bootstraps from the next frame.

Each learner chooses its own epsilon-greedy actions with uniform ties.
Epsilon decays from 1.0 to 0.1 over 3,072 actions. Each gets exactly 4,096
training actions per life on fixed Empty. Reset schedules match; experienced
streams and episode boundaries can differ. Learners persist across resets.
Frozen copies are evaluated at 0, 1024 and 4096 actions, eight episodes per
environment and checkpoint. Evaluation uses independent RNGs. Training seed
is life*10000+episode; probe offsets are 5000..5007 and 6000..6007, with RNG
seed reset_seed XOR 0x5A17. Fresh disjoint life seeds are in spec.json.
State hashes include pending replay and are not resumable checkpoints.

Per phase limits remain 150 CPU seconds, 150 wall seconds, 512 MiB peak RSS,
1 MiB serialized learner with pending replay, 64 MiB trace and 8 MiB results.
Both phases together allow 300 CPU and wall seconds. Checks are cooperative,
RSS is checked every 64 calls and at completion, and individual operations
can overrun. One process and one BLAS thread. Energy NOT_MEASURED.

## Technical registration diff

V1 and V2 registered trees remain byte-exact. V2 lock SHA-256 is
954d8bbe6e130a5f59c2f144d20eeb56dd5f9bc897ce468c3c0c13491ee1801d.
V2 DEV gate passed on three lives, with 24/24 final fixed-Empty table
successes versus 2/24 random, gain 0.916667 and bootstrap [0.875, 1.0].
The independent POPPER review verified these values and recorded the original
DEV receipt, results and trace hashes. TEST stayed NOT_RUN because the
review scope accepted arbitrary evidence and did not pin the exact DEV bytes.
A whitespace-only receipt change passed the old DEV verifier. Original DEV
artifacts remain untouched outside Git.

V3 uses fresh DEV 9501..9503 and TEST 10601..10604 lives for a clean rerun.
No threshold or parameter was tuned on DEV. A standalone scope guard accepts
only the exact phase and lock. DEV rejects all TEST binding fields and prior
gate arguments. TEST requires dev_receipt_sha256, results_sha256 and
trace_sha256 in its separate POPPER review. Before creating any environment
or output directory, the runner verifies the separately reviewed passing DEV
and compares those three hashes with the exact current file bytes. Each phase
writes its own results, trace and receipt; the TEST receipt also binds the
DEV receipt and its own review. Review validation checks content and binding,
not reviewer identity.

No video, viewer or frame files are produced or included in the V3 lock.
The selected-episode JSONL retains actions, rewards, flags and action modes.
All transition digests still cover RGB before/after, action, reward and flags.
Per-episode metrics and probe digests are retained. The compact trace cannot
reconstruct images. The lock binds LF-normalized source, protocol, schedule,
tests, V1 learner dependencies and runtime pins; the receipt binds exact lock
and evidence bytes.

## Reproduction

Use the existing isolated Python 3.12.10 MiniGrid environment. Synthetic
checks do not construct real worlds.

~~~powershell
& $python -m unittest experiments.minigrid_pilot_v3.test_pilot -v
& $python -m experiments.minigrid_pilot_v3.runner fixture
& $python -m experiments.minigrid_pilot_v3.runner lock
# Only after independent POPPER PASS on the exact lock
& $python -m experiments.minigrid_pilot_v3.runner run --phase dev --review $devReview --out $devOut
# Only after passing DEV and separate POPPER TEST review
& $python -m experiments.minigrid_pilot_v3.runner run --phase test --review $testReview --dev-review $devReview --dev-dir $devOut --out $testOut
~~~

A DEV review contains exactly reviewer=POPPER, decision=PASS, lock_sha256,
phases=["dev"] and nonempty string evidence. A TEST review has the same
fields with phases=["test"] and the three required SHA-256 fields above.
Use lowercase hex hashes of the exact file bytes. Keep reviews and new output
directories outside Git. Exit 0 means gate PASS, 2 means complete gate FAIL,
1 means incomplete or invalid invocation. Independent review of the new lock
is the next step. Registered DEV and TEST remain NOT_RUN.
