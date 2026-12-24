# POPPER independent audit — DS-CONTINUOUS-LIFE

**REVISE.** PASS for the recorded dev stop and the checked synthetic continuation. STOP for heldout and integration. The registered gate failed as specified. The evidence does not identify unavoidable sample scarcity or establish continuous acquisition or useful transfer.

## Evidence and scope

The capability under test is acquisition and retention of random associations in one continuous learner. Reviewed preregistration `ff4cd4b`, result `b744227`, the canonical course, protocol, runner, E016-B/C and raw predictions. All eight manifest input hashes match the working files. The seed scan before registration found the protocol reference only. The result diff adds evidence without changing the registered source.

Independent aggregation of `dev.jsonl.gz` found 28 records, seven methods on each of seeds 121700–121703. Stream hashes agree across methods and phase/position/cause/label sequences agree across non-oracle methods and corresponding history arms. The registered pooled final-point gate, in percent, is

| Phase | Oracle | Raw | Whiten | Ridge |
|---|---:|---:|---:|---:|
| A | 100 | 42.19 | 62.89 | 100 |
| B | 100 | 34.77 | 46.29 | 70.90 |
| C | 100 | 29.69 | 41.11 | 44.04 |

Ridge B by world was 71.09, 71.88, 68.75, 71.88%; C was 49.22, 47.27, 40.63, 39.06%. Neither B nor C met 95%. The oracle uses generator parameters, labels and phase membership. It establishes separability on these probes with privileged information only.

`execution.json` names the preregistered head, `execution-end.json` records STOP_DEV_GATE, and the runner breaks before the heldout loop on gate failure. No heldout file or heldout seed directory was present in the repository experiment directory or the specified scratch inventory. No heldout run was invoked in this audit. These records support NOT_RUN for the recorded execution; they cannot exclude unrelated executions elsewhere.

## Recomputed curves and decisions

Mean frozen-probe accuracy (%) across four worlds at 0/1/2/4/8/16/32 labels per cause, using the saved predictions:

| Temporal phase / skill | 0 | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 0 | 25.00 | 22.66 | 32.42 | 30.86 | 36.72 | 53.91 |
| B | 24.02 | 29.49 | 33.98 | 54.69 | 59.96 | 70.51 | 86.52 |
| C | 24.32 | 44.34 | 56.54 | 69.24 | 81.25 | 90.23 | 96.78 |
| Return A | 97.66 | 97.66 | 98.05 | 98.05 | 99.61 | 99.22 | 99.61 |
| Return B | 97.85 | 97.85 | 97.66 | 97.66 | 97.85 | 99.02 | 99.02 |

The first two consecutive points at or above 95% were absent for initial A/B/C in all four worlds. C reached 95% only at the final point in all four and is right-censored. Return A first/confirmation was 0/1 in all worlds. Return B was 0/1 in three worlds and 8/16 in 121701. No interpolation was used. Recomputed phase endpoints, threshold first points, minimum and retention flags agree with the saved summary.

Final A/B/C accuracy was 99.61/99.02/99.22%. Drops from the respective first endpoints were −45.70/−12.50/−2.44 percentage points. The first A endpoint was only 53.91%, so a negative drop is improvement relative to a weak baseline. At the registered 75% minimum, initial A passed 0/4, B 3/4 and C 4/4. After C the B drop averaged 11.33 pp. After return, B drops were −4.69/−29.69/−4.69/−10.94 pp, all improvements. The minimum and retention requirements are not jointly established across the life.

Paired early B/C contrasts at 1 and 2 labels per cause reproduce +11.55 pp versus fresh, −16.38 pp versus no old labels and −1.44 pp versus shuffled history. The shuffled assignment agreement by phase/world ranges from 0 to 50%; the control preserves frequencies and can retain assignments. Fresh has less total history. No-old-labels and shuffled controls match previous sensory exposure, with different outcome information. These dev comparisons do not support a benefit of linked outcomes. Random codes do not define semantic transfer to an unlabelled cause.

## Checkpoint verification

Read the 16 actual `.pkl` files in the specified synthetic scratch directory. Their SHA-256 values matched both sidecars and raw snapshot records, and lengths matched the records, totalling 17,945,912 bytes. Copied six phase 0/1/2 checkpoints from worlds 121700 and 121703 into a new temporary directory. In a new Python process, restored each learner, checked complete restored state equality, replayed 16 next events, compared each prediction and row with the raw record, and matched the saved digest of pairs, rows and full updated states. All six passed. The originals were not written. This checks six transitions independently, not all twelve claimed by the worker. The reference digest was produced by the worker's uninterrupted clone; this is not an independent implementation of the learning rule.

## Fairness and interpretation

All arms were supplied the same pairs and labels in the same order, with frozen probes. Actual use differs. E016 temporal accumulates the symmetric cross-product and covariance, then uses stored labelled second frames for nearest-neighbour prediction. Whiten uses both frames for covariance only. Raw and ridge use the second frame only; ridge is a fixed-penalty online linear readout without phase IDs. Exact and frequency controls also ignore temporal pairing. No unprivileged gate control exploits the temporal cross-product as a learned representation. Equal delivery therefore does not establish equal exploitation of the temporal signal. The oracle has extra information and is not a fair learner competitor.

The gate is a valid stopping rule for its specified controls. Its failure cannot distinguish low exposure from an inadequate readout or gate design. The 32 repeats per cause supply only 4/8/16 distinct cause-to-code assignments in A/B/C, which limits evidence about random assignments, but there is no information-theoretic bound showing the observed failures are inevitable. Greater C accuracy after prior phases also confounds exposure and history. No heldout inference, architecture superiority, novelty or energy savings are established.

## One bounded follow-up

If a new registration is warranted, run a dev-only exposure ladder at 32/64/128 labels per cause on four fresh worlds, with identical prefixes, fixed prototypes and frozen probes. Compare the unchanged temporal learner with the existing second-frame ridge and a ridge readout on the same unsupervised temporal representation, using identical labelled pairs and no phase IDs. Predeclare the gate, phase-wise accuracy, retention, CPU and state size; do not open heldout. A ridge gain from the temporal features at matched exposure would implicate the readout or gate controls. Improvement only with exposure would support an exposure limitation within this range. Failure of all arms would remain inconclusive about unavoidable scarcity. Stop at 128 and retain negative results.

Audit computation was limited to saved-data aggregation and six 16-event continuations, with BLAS threads set to one. No new worlds or full experiments ran. Energy remains NOT_MEASURED. No private instance, core or UI was accessed.
