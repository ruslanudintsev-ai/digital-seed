# DS-BENCH004 — preregistration

JOULE/CODEX. Capability: acquire one-step predictive dynamics, select an
action for output 0 = 1, and reuse knowledge across related input supports.
No core, UI or private state is used. The hypothesis is that inductive biases
and rehearsal change held-out prediction and retention at measured costs.
This is a controlled synthetic comparison, not a claim of novelty.

## Sources and conditions

The immutable E024 source is Git commit
`0b477c0105ebbf11ab8d2bb7d9c1a17a06483ec2`, file
`experiments/DS-E024/experiment.py`, SHA256 after CRLF normalization
`e84e46e73341b6b8ee1c9c54fd206b8edaf1274fc8ef79433152210d1a1a92f0`.
The loader verifies this hash. E023 supplied anchors and composition, and
its structured table matched its learner. E024 supplies the two-parent
candidate family and learns pair evidence. Factored structure learning is
established (Strehl, Diuk and Littman 2007, see DARWIN memo). BENCH001/002
measured key associations and scale, BENCH003 visual categories. This test
adds hidden pair functions and controlled resource measurements.

Use E024 world generator unchanged. Six input bits (4 state, 2 action), three
output bits, independently sampled hidden essential Boolean functions of two
inputs. Split four states out before generating outcomes, with E024's
identifiability preflight. Every model gets identical ordered transitions and
input positions, never parents, functions or seed as features. Test seeds
440100–440107, development seeds 440001–440002. Primary stream 256 observations,
checkpoints 16/32/64/128/256. No held-out updates. Goal selection maximizes
predicted probability of output 0 = 1, averaging ties within 1e-12. Report
success and regret against best available outcome. Log loss in bits per output
and bit accuracy use probability clipping at 1e-7.

## Models and budgets

E024 online Beta(1,1) pair mixture has a supplied two-parent cap and independent
output tables. Flat Beta table is a simple control. MLP receives six bits;
GRU processes six position-tagged bits; Transformer uses learned positions and
one encoder layer, four heads, mean pooling. Neural models start randomly,
use Adam and binary cross entropy. No pretrained weights. Each gets 16-example
batches, eight steps per batch. Equal-update mode repeats the current batch.
Rehearsal uses four current and four uniformly sampled past batches with
replacement (current batch when history is empty). The two modes have equal
optimizer steps, not equal FLOPs. Statistical methods update once per observation
and use sufficient statistics, without an artificial rehearsal loop.

Development compared (width, lr, steps) = (32,.003,2), (32,.003,8),
(64,.005,8) on equal-update dev loss at 256. Select lowest mean loss per
architecture. Replay fraction fixed at half, with no test tuning. Dev results
are in dev.json. Initial loader failure and initial dev run are retained.

Separate continual trajectories use the same world, split the 12 training
states into two seeded groups A and B of six, then present 128 A, 128 B,
128 A observations without reset. All actions remain available. Evaluate
all A/B support keys and held-out keys at each boundary. Compare B after A→B
with a separate fresh model given the identical B block. This measures transfer
between input supports of one mapping, with no context cue or conflicting labels.
It does not establish retention across changed dynamics or multiple families.

## Decisions and costs

Quality threshold is held loss ≤ 0.5 bits and accuracy ≥ 0.8 at a checkpoint.
Report first observed checkpoint and cumulative training time, or unreached.
This is descriptive, with no universal winner criterion. Compare loss, accuracy,
goal success, A retention, B transfer, and cost together. Keep failures.
One thread, CPU only, 300 CPU seconds and 1 GiB above runtime RSS. Parent also
limits wall time to 300 seconds. Worker peak RSS includes imports; baseline is
the process high-water mark after imports. Logical state sizes exclude Python
object overhead. Neural state and optimizer bytes count tensor storage,
replay bytes count nine logical bytes per example. Timings separate training,
initialization and frozen scoring. Process CPU includes imports and evaluation.
Energy NOT_MEASURED. No downloads or paid compute.

Commit executable/config before test, record hashes in prereg.json. Independent
POPPER review remains pending. No integration is authorized by these results.
