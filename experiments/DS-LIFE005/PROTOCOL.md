# DS-LIFE005 · layer width stress test

Role CODEX/MENDEL. Capability under examination is reuse of observed transitions
for changing terminal goals in a four-step world. The only stress dimension is
intermediate layer width 12, 24, 48. Eight starts, three actions, three terminal
symbols and four steps stay fixed. Graphs are deterministic and anonymous.
Uniform exploration follows LIFE004, including exclusion of one complete
action sequence per start. The evaluator alone sees the graph and reachability.
Unreachable goals remain in the denominator and define the oracle ceiling.
No hints, rewards during exploration, graph access for learners or new mechanisms.

## Fixed computation and controls

Import LIFE004 Planner and Q directly from its locked source, including their
birth configuration, update rules and first-action ties. Both receive identical
transition prefixes at 16, 64, 256, 512. Q uses the original hindsight labels.
Fresh creates a new planner fitted to the same current-world evidence.
Unrelated uses the same number of transitions from an independent graph with
the same symbols and exploration seed. Random takes uniform actions and
uniform terminal guesses. Reference coverage always uses the current-world
stream, including for controls. No 1024 extension is planned.

The evaluator repeats each ordered distinct goal pair as A/B/A with no learning
or state change. It verifies serialized learned state around assessment,
excluding the operation counter. Success is the actual terminal match across
all starts and goals. The ceiling is the fraction of reachable start/goal pairs.
Reserved-path accuracy uses the lowest terminal symbol on ties. Report it
separately for paths with all four edges observed and paths missing any edge.
Report row coverage, path ties and all-zero forecasts, action ties and zero
maxima, and abstentions. The unchanged learners always choose an action and
never abstain. Report Brier score and A/B/A success. Distinguish observed-edge
recombination from inference of unseen edges.

Four development seeds 750000–750003 and sixteen test seeds 751000–751015
are fixed for every width. Worlds are paired by seed. Report world-level
planner-minus-control differences for success and path accuracy with 2000
bootstrap resamples, seed 751999. Intervals are descriptive and do not establish
an architectural advantage. No test tuning or replacement of seeds.

## Boundary and budget

The finite-horizon Bellman recursions are equivalent on the same empirical
rows, including zero values for missing rows. Equal policies are expected.
If confirmed, document the coverage and resource boundary and STOP further
equivalent benchmarks and integration. No novelty or intelligence claim.
CPU at most 300 seconds per method across both splits, process RSS at most
512 MiB, serialized model at most 64 MiB. CPU includes construction, assessment
and instrumentation, excluding shared generation and aggregation. Record CPU
by width and peak serialized size. Energy NOT_MEASURED. No private state,
core/UI changes, downloads, GPU or paid resources.

## Reproduction

From the repository root use `python -B experiments/DS-LIFE005/run.py dev`
and `python -B experiments/DS-LIFE005/run.py test`, then run
`python -B experiments/DS-LIFE005/summarize.py dev` and the same command
with `test`. Output directories must be absent. The lock verifies the
preregistered executable, aggregation, tests, protocol and LIFE004 source.
Hashes use UTF-8 file bytes with CRLF normalized to LF.
Commit the lock and these files before running the test. A separate POPPER
review remains necessary for scientific acceptance.
