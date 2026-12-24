# POPPER · independent DS-RANK audit

**PASS for the preregistered SENSITIVE verdict in this synthetic family.**
The rank-3 matched arm fails retention. A general rank effect, automatic rank
discovery, superiority, general intelligence and core integration remain
unsupported. No change to the learner or the test decision rule is warranted.

## Evidence and controls

- PASS: Git ancestry is abc762e → 89cf134 → a57e471 → da641a3. The first
  commit contains the protocol, runner, analysis and manifest. The amendment
  changes source inspection and its manifest hash before recorded dev data.
  a57e471 adds only dev outputs and gate; all five test-start markers name
  a57e471 and its manifest SHA-256
  `09c4da5ed87c6f174db46465c16ff8757192c983dc0d3ff8ef8a88f6a0095131`.
  The registered runner, analysis, protocol and manifest are unchanged after
  89cf134. Gate hashes match the dev files. Git and markers establish the
  recorded ordering, with no evidence of test tuning in the checked history.
  They cannot exclude an unrecorded earlier run or private exploration.
- PASS: all manifest input hashes match local bytes. E016-B and E016-C
  source blobs match their original registration commits 7b05de2 and
  9680dab respectively. The runner loads the original Learner from E016-B
  in a separate module, compares each of its seven methods with the
  reference import, and changes only that module's R at birth. The
  temporal ranks are 3/6/12; whiten and raw use the original methods.
  D=32, refresh=16, regularization=0.1, prediction and stored-example
  updates are unchanged. The saved observe_pair source hash matches
  `8ec604816f1c04c6dcf838b325c9d376f48ca2b0c4ee186c27b454af6e8e6d1a`.
  The method comparison uses two imports of the same source file.
- PASS: for each seed/true-rank combination, stream hashes and targets
  agree across all five configurations. Each receives 10,000 passive
  pairs without outcomes. Independent copies receive 64 A/B labels
  (32 each), then 8/16/32 cumulative C labels. Fresh A/B and fresh C-only
  receive their respective equal label budgets. Each group has 64 fixed
  held-out-background probes, used only for prediction. A/B are scored
  before and after C4. No probe target, true rank or world metadata enters
  Learner; diagnostic updates do not return to the passive instance.
  Seeds are paired across ranks, although generated causes and label
  permutations can differ across ranks. The generator constructs probes
  before continuation using its RNG; no probe values or outcomes are
  supplied to the learner as training examples.
- PASS: independently recomputed accuracy from all 230,400 saved
  predictions across 150 dev/test rows, all 495 heldout metric vectors,
  all cell intervals, paired contrasts, quality/retention flags, resource
  aggregates and the primary verdict. Bootstrap resamples worlds with
  replacement, 10,000 draws, seed 110899, percentile 2.5/97.5. Agreement
  with summary.json was within 1e-12. Intervals are marginal, descriptive
  and unadjusted for multiplicity. Dev is implementation/feasibility only.

## Reproduction

PASS: an independent NumPy learner implementation in an external temporary
script replayed seed 110800 for all 3 true ranks and all 5 configurations,
using the registered stream generator. All 15 runs matched stream hashes,
targets, passive state hashes and byte counts, and every warm/fresh
prediction, final state hash, byte count and update count. The independent
implementation omits the unused pre-update prediction during training.
The replay used 10.19 process CPU seconds with one BLAS thread. The
rank-6 generator was also checked against E016-C on dev seed 110700 for
the initial stream, labels, probes and 40 continuation pairs. This checks
one heldout seed, with a reused generator. Remaining predictions were
checked through the saved raw outputs and metrics, without full retraining.
No private state, paid compute or repository output files were used for
the replay.

## Verdict and retention

Matched minus fixed 6 on mean C1/C2 accuracy gives +52.15 pp
[45.41, 58.98] at true rank 3 and −0.39 pp [−1.46, 0.29] at true rank 12.
The first contrast meets the preregistered ≥5 pp and lower-bound >0 rule.
SENSITIVE is therefore reproduced. The rank-12 result does not establish
an advantage for matching. At true rank 6, birth 6 exceeds birth 3 by
10.84 pp [7.03, 14.94] and birth 12 by 74.32 pp [70.02, 78.91].

At true rank 3, birth 3 reaches C4 82.42%, with A/B 91.60/92.97% before
and 86.13/89.06% after. A drops 5.47 pp, exceeding the 5 pp retention
limit. At true rank 6, birth 6 reaches C4 100% and A/B 100% before
and after. At true rank 12, birth 6 reaches C4 100%, with A/B
100/100% before and 100/99.80% after. Both birth 6 and 12 meet quality
and retention in that world. These are diagnostic-copy results after
four C rounds, with stored labeled examples. Continuous accumulation of
skills in one life was not tested.

## Limits and next decision

The generator varies the number of signal and nuisance coordinates.
Signal vectors are normalized to sqrt(rank), so total signal energy changes
with rank. The tilt mixes nuisance into the signal directions and its shape
and scaling also change with rank. The family retains linear sensing,
finite causes, pair boundaries and temporal persistence. These coupled
changes limit causal attribution to rank alone. The latent rank describes
the generator's signal dimension and is not the rank of the full noisy
sensor covariance. Fixed-rank matching is an experimental comparison;
the learner receives no rank label and performs no rank estimation.

For a separately registered next experiment in the **same E016-C rank-6
sensor world**, retain fixed R=6 as the baseline. Its heldout C1/C2 was 99.71% and it
passed C4 and retention there. The protocol tests sensitivity and contains
no rule for selecting a new rank. The results give no reason to select a
larger rank from test outcomes. A changed sensor family needs a separate
preregistration and controls for signal energy and nuisance dimension if
the goal is to isolate rank. No integration or new tuning is approved here.

## Cost

PASS: measured dev+test process CPU is 74.11 s for the three temporal
configurations together, 20.13 s for whiten and 13.11 s for raw, below
300 s per family. Peak per-process RSS is at most 44.54 MiB, below
512 MiB. The gate forecast was 88.875/24.844/16.594 CPU s respectively.
Workers were sequential with one BLAS thread. Process CPU includes
imports, generation, diagnostics and state serialization up to the
measurement point; parent orchestration and postprocessing are excluded.
State byte counts omit random identity. Energy is NOT_MEASURED.
Controls missing the quality/retention thresholds do not establish
equal-quality speedup.
