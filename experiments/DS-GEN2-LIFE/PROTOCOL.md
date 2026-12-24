# DS-GEN2-LIFE — preregistered bounded passive diagnostic

Role CODEX/MENDEL. Course alignment follows GUARDIAN-GEN2 REVISE.
Capability under test is reuse of acquired outcome statistics across inferred
contexts while retaining A/B. This is a synthetic passive prediction experiment.
No action changes the world. No core, UI, private instance or private state is used.

## Fixed design

Use LIFE001's seeded procedural generator, nine keys and three outcomes.
One fixed newborn architecture per hand, uniform smoothing and no learned
initial maps. Warm follows A(1024) → B(1024) → A(512) → C(1024).
No reset or phase signal is supplied within a life. Fresh starts at C;
unrelated has the same 2560 input/cue events as warm and independent balanced
outcome maps for A/B/A. At C all modes see the identical event stream.
Related C follows LIFE001's two B changes plus three other changes.
Independent C is a separately sampled balanced map, with identical x/cue
history and C inputs. Allocation rejects identical full C maps across dev and
test and excludes equality with the corresponding A/B maps. Accidental
key-level overlap remains possible. This is a constrained synthetic prior.
Only the evaluator has maps, phase, seeds and cursors. Learners receive
(a,b,z1,z2), predict, then receive y. Streams are identical across methods.

The common context filter enumerates six cue permutations (within the limit of
12). It has a 0.01 switching prior, known cue likelihoods 0.8/0.1, and its own
initially uniform outcome counts. It uses only observed cues and past outcomes
to calculate cue weights and outcome posterior responsibilities. Neither table
can influence the filter. Both hands independently execute the filter and
compare every packed pre/post responsibility bit-for-bit via the trace.
There is no learned context creation in this fixed six-hypothesis bank.
The shared hand pools x outcomes, subtracts the local context's soft counts
from the pool, and uses the smoothed remainder as a strength-3 prior for local
counts. The independent hand uses only local soft counts with 0.5 smoothing.
Both update local counts with identical posterior weights. The shared pool
receives each outcome once. These rules remain fixed throughout life.

Controls are global x-only counts, LIFE001 flat and decay (0.995) keyed by
x and cues, unmodified LocalMixture, and LIFE001 factor. Factor has the
six cue permutations and known cue likelihood; LocalMixture has its original
12-component cap. Alphabet, key decomposition, cue likelihood, switching,
smoothing, context bank and shrinkage are supplied inductive priors.
No claim of arbitrary factor discovery or general intelligence follows.

## Evaluation and decisions

Four development lives and sixteen disjoint test lives are fixed in config.
No parameter search or dev selection is performed. Dev checks feasibility and
runtime only. Code, configuration, tests, protocol and imported source hashes
are committed before test. No tuning on test. All C scores are prequential,
with cumulative prefixes 32/128/256/512/1024 and log loss in bits.
Feasibility reports evaluator-only known-map accuracy and cue discrimination
with known cue maps at 1/8/32 observations. The known-map oracle has expected
90% accuracy; empirical values fluctuate. Known cue maps are unavailable to
the learner. Independent outcome maps provide no designed transferable mapping.

Primary paired life contrasts use 10,000 percentile bootstrap resamples,
seed 954999, 95% intervals. Related shared C128 warm−fresh and warm−unrelated
must each be at least 3 percentage points with lower bound > 0.
Shared−independent on related warm C128 must have lower bound > 0.
Oriented frozen-parameter A after B versus after A must decline at most
5 points. A/B after return and after each C condition are also checked against
their corresponding pre-return or pre-C checkpoints, with the same 5-point
mean tolerance. Independent C128 warm−fresh must be at least −5 points.
All three probe modes are reported. Static keeps parameters and filter
orientation fixed at the checkpoint for each example. Filter updates transient
belief on the probe copy after each outcome. Oriented first filters 32 separate
examples, then filters 128 probe examples. Neither updates parameters or the
live life. A/B probes use identical streams at every checkpoint.

Price comparison selects the highest related warm C128 accuracy among simple
controls whose mean cumulative learning CPU through C128 is at most the shared
hand's. Shared must exceed that control with paired bootstrap lower bound > 0.
This test-set envelope is descriptive and selection can bias its interval.
No eligible control means the price criterion is unresolved and STOP.
For every method report the first recorded C prefix reaching shared C128
accuracy, with full history CPU, or not reached. Costs are noisy single-process
measurements, not matched instruction counts. Include context CPU in each
hand's learning cost. CPU per hand divides cumulative learning CPU by all
history and C hands. Probe/orientation cost is separately reported and included
in the 300 CPU-second per-method ceiling along with dev and test. Run one
process at a time, max 512 MiB peak RSS and 64 MiB serialized model state.
Learning timing includes evaluator loop and resource polling, excludes trace
serialization/I/O measured separately, checkpoint copies, scoring and output.
Wall includes trace I/O. Process totals include startup and output up to the
final measurement. State is pickle size of instance fields excluding the trace callback and
includes filter and instrumentation. Energy NOT_MEASURED. No GPU or paid work.

STOP on any failed or unresolved criterion or resource limit. Preserve partial
outputs on resource failure. No tuning after test, no LocalMixture tuning,
no core integration. Passing only permits independent POPPER review and
separate course consideration. No novelty or active-control claim.

Revision 2 repairs state-size serialization after a failed dev attempt. The
original registration and partial outputs remain in Git. Charge 10 CPU seconds
per method for that attempt. No test results were available at revision.
