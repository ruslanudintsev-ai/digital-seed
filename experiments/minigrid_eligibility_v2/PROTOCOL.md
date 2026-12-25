# MiniGrid Empty · E020 eligibility own-action study · v2

Status **REGISTERED v2 / DEV NOT_RUN / TEST NOT_RUN**. No private instance or core
integration. This is the isolated E020-derived policy-gradient eligibility
candidate from 69b1afc, with its source unchanged. It is not the central core.
No novelty or intelligence claim is made.

## Capability and falsification

Test whether an initially zero-weight policy can acquire successful own-action
behavior from partial RGB and scalar consequences. This is a first-interaction
experiment. It does not test cross-task retention or transfer. The same Empty
layout is used throughout, with fixed versus varied start pose in frozen
evaluation. Varied starts can overlap training views.

Primary TEST criterion at 4096 actions on fixed Empty is eligibility success
at least 0.50, gain over random at least 0.15, and positive lower bound of the
paired 95% bootstrap interval across lives. Use 2000 resamples and seed 77191.
Report the paired eligibility minus TableQ difference and interval separately.
Only a positive lower bound supports superiority over TableQ. Failure remains
a result. DEV is feasibility only. It cannot establish the scientific claim.

## Conditions

Eligibility uses the exact bridge policy, including stochastic action sampling,
fixed pooling, terminal modulation and episode-boundary updates. No tuning or
algorithm changes after viewing any real data. TableQ is the ordinary exact
pixel control, copied byte-for-byte from
`68a23df60167803bd8efcca6f5c2db16104164cc:experiments/minigrid_pilot/learners.py`
(SHA-256 `2bb9c704c31942666141d02f3532e6c8a166a3543b7b1a304ba8a97d7626a28c`).
Only TableQ, encode, greedy and replay are used. Its online and reverse replay
updates follow V3. At the final budget boundary pending Q transitions are
replayed. Eligibility is not forced to end a partial episode at the boundary.
TableQ uses V3 epsilon-greedy exploration, linearly 1.0 to 0.1 over 3072
actions. Frozen TableQ uses greedy uniform ties. Frozen eligibility samples its
unchanged distribution with an evaluator RNG. Uniform random uses no updates.
All three choose their own actions and receive exactly 4096 training actions
per life. The streams can differ. Count updates separately from actions.

Only uint8 partial RGB, own action, reward, next RGB and termination flags reach
the learner. No route, map, pose, semantic labels or environment seed is
provided. Reset only the environment. Keep policy weights, baseline, trace
when applicable, RNG and counters across resets. Evaluation uses copies and
independent RNGs and cannot change training state. Training seeds are
`life*10000+episode`, evaluation seeds add 5000 or 6000 plus probe index.
The policy seed is `life XOR 0x7341`, the control RNG is `life XOR 0x1234`,
and probe RNG is `reset_seed XOR 0x5A17`. The same probe seeds are paired
across methods and checkpoints. Fresh life seeds are in spec.json and are
disjoint from the V1, V2 and V3 pilot lists. Episode horizon is 24.

At 0, 1024 and 4096 training actions run eight frozen episodes per condition.
Record first and repeat successes, success rate, actual capped episode length
including failures, actions, updates, state size and digest, and CPU/wall/RSS.
Training's final incomplete episode is marked separately. Trace digests cover
RGB and transitions in memory. Export only digests and action histograms.
No video, frames, raw action sequences or learned state are exported. Energy
is NOT_MEASURED without telemetry. Acquisition on this layout cannot establish
retention across tasks or transfer to new layouts.

## Gates and limits

Before DEV, require independent POPPER authorization of the exact lock and
phase with all named checks. DEV passes only if all scheduled lives, methods,
checkpoints and probes complete with valid metrics, consistent trace and
receipt, and within limits. It is not gated on scientific performance.
TEST requires a separate explicit AUTHORIZE_TEST review of the same lock,
including the exact DEV receipt, results and trace byte hashes. Revalidate
the DEV review, receipt, results, trace and feasibility before constructing
any world or output directory. A generic evidence string or DEV authorization
cannot authorize TEST. A review file is an attestation, not proof of identity.

Each phase has at most 150 CPU seconds, 150 wall seconds, 512 MiB RSS and
1 MiB serialized learner state. One worker and one BLAS thread. A supervisor
monitors combined worker and supervisor CPU and working sets, with cooperative
checks inside the worker. Result resources cover the worker. Supervisor samples
are printed to stderr, including its own cost and the last observed worker CPU.
The sum of peak working sets conservatively counts shared pages twice. Sampling and OS
scheduling can cause small overruns. Results are limited to 8 MiB and compact
trace to 1 MiB. A limit or error invalidates the phase. No paid resources.
The supervisor launches a multiprocessing spawn target over a private pipe.
The child verifies the live multiprocessing parent and waits for its start
handshake. It exits if the parent dies. There is no worker CLI command.
This prevents the direct CLI bypass identified by POPPER in v1; Python
processes and attestations are not a security boundary against hostile code.

The exploratory seed 17001 is NOT_REGISTERED and excluded. Its diagnostic
was recorded in the v1 POPPER report. It is not used for tuning or evidence.
See REGISTRATION-DIFF.md for the v1 to v2 changes.

Synthetic fixtures exercise the implementation without creating MiniGrid
worlds. Scientific worlds remain NOT_RUN until independent POPPER review.

## Commands

Use the existing isolated Python 3.12.10 MiniGrid environment. Keep review
files and new output directories outside Git. From the repository root

~~~powershell
& $python -B -m unittest experiments.minigrid_eligibility_v2.test_experiment -v
& $python -B -m experiments.minigrid_eligibility_v2.runner fixture
& $python -B -m experiments.minigrid_eligibility_v2.runner lock
# After independent DEV authorization only
& $python -B -m experiments.minigrid_eligibility_v2.runner run --phase dev --review $devReview --out $devOut
# After separate TEST authorization of the exact DEV bytes only
& $python -B -m experiments.minigrid_eligibility_v2.runner run --phase test --review $testReview --dev-review $devReview --dev-dir $devOut --out $testOut
~~~

Exit 0 means feasibility PASS for DEV or primary criterion PASS for TEST.
Exit 2 means the completed TEST missed the primary criterion. Exit 1 means
invalid invocation, limit or error. Preserve all completed negative results.
Any change after real data requires a new registration.
