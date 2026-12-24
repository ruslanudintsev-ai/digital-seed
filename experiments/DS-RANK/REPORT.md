# DS-RANK · results

**Preregistered verdict SENSITIVE.** Fixed birth rank 6 is advantageous in the
original rank-6 world relative to the two other birth ranks. Matching is not
uniformly best across worlds. This diagnostic does not establish automatic
rank discovery or knowledge of the true rank.

Protocol and executable manifest were committed in abc762e, with a source
inspection fix in 89cf134 before any data generation. The first dev attempt
failed at import inspection before generating data. Dev results and gate were
committed in a57e471 before heldout. No thresholds or learner rules changed
after data generation. Eight heldout seeds 110800–110807, three true ranks,
five configurations. Each world uses 10,000 passive pairs and the same
64 A/B labels, 8/16/32 C labels and fixed probes. Fresh controls receive
the corresponding labels without passive exposure. Predictions and targets
are saved in the dev/test JSON files.

## Heldout

True rank | Birth rank / control | C1/C2 mean % | Fresh AB C1/C2 % | C4 % | A/B before % | A/B after %
---|---|---:|---:|---:|---:|---:
3 | 3 | 72.46 | 4.59 | 82.42 | 91.60 / 92.97 | 86.13 / 89.06
3 | 6 | 20.31 | 5.47 | 37.30 | 44.53 / 48.05 | 37.11 / 39.45
3 | 12 | 8.69 | 5.08 | 16.80 | 24.80 / 21.68 | 18.75 / 16.80
3 | whiten | 4.88 | 4.39 | 10.74 | 11.52 / 14.84 | 7.62 / 12.50
3 | raw | 1.46 | 1.46 | 5.08 | 8.79 / 9.18 | 7.03 / 7.23
6 | 3 | 88.87 | 5.86 | 93.95 | 97.27 / 95.12 | 94.53 / 94.14
6 | 6 | 99.71 | 7.52 | 100 | 100 / 100 | 100 / 100
6 | 12 | 25.39 | 7.23 | 53.32 | 61.13 / 56.25 | 55.08 / 49.61
6 | whiten | 8.59 | 6.35 | 16.99 | 20.31 / 23.24 | 14.45 / 16.21
6 | raw | 3.61 | 3.61 | 7.23 | 9.57 / 10.74 | 4.49 / 6.25
12 | 3 | 94.34 | 19.43 | 97.66 | 96.48 / 95.90 | 96.09 / 94.73
12 | 6 | 99.90 | 30.96 | 100 | 100 / 100 | 100 / 99.80
12 | 12 | 99.51 | 38.96 | 100 | 99.80 / 100 | 100 / 100
12 | whiten | 56.15 | 37.99 | 80.47 | 54.30 / 60.35 | 51.56 / 58.40
12 | raw | 8.50 | 8.50 | 16.41 | 17.77 / 16.60 | 11.52 / 12.50

Matched minus fixed 6 at true rank 3 is +52.15 pp [45.41, 58.98].
At true rank 12 it is −0.39 pp [−1.46, 0.29]. At true rank 6,
birth 6 exceeds birth 3 by 10.84 pp [7.03, 14.94] and birth 12 by
74.32 pp [70.02, 78.91]. Intervals are paired percentile bootstrap
intervals over eight worlds, 10,000 resamples, seed 110899, without
multiplicity adjustment. The preregistered sensitivity criterion is met
by true rank 3. The matched rank-3 arm meets C4 quality but fails the
retention criterion because A drops 5.47 pp. Both birth 6 and 12 meet
quality and retention at true rank 12. Full intervals, fresh C-only
results and all retention criteria are in summary.json.

## Cost

Method | Dev + test CPU s | Peak RSS MiB | Mean passive state bytes
---|---:|---:|---:
temporal 3 | 24.31 | 44.53 | 40840
temporal 6 | 24.84 | 43.96 | 42799
temporal 12 | 24.95 | 44.21 | 46723
whiten | 20.13 | 43.90 | 40887
raw | 13.11 | 43.70 | 121

Temporal family total 74.11 CPU s, whitening 20.13, raw 13.11.
Process lifetime CPU includes imports, generation, training, probes and
state serialization. Parent orchestration and postprocessing are excluded.
RSS is per-process peak, with sequential workers. State bytes exclude the
random identity and include a trailing newline. Energy NOT_MEASURED.
No equal-quality speedup is asserted for controls that miss the thresholds.

## Interpretation and limits

The fixed rank is a material prior in this synthetic family. Under-capacity
in the rank-6 world is less damaging than over-capacity there. The rank-12
world also shows that a smaller fixed capacity can suffice at this budget.
Changing the true rank changes signal energy and nuisance dimension under
the original per-coordinate scaling law. The generator retains linear
persistent signals, pair boundaries, a fixed mixing family and finite
causes. These results cannot isolate rank from those accompanying changes,
or establish performance on natural data. The learner receives no rank
metadata and does not estimate rank. Retention is measured on diagnostic
copies after four C rounds. No private state, core integration, or independent
POPPER review was performed.

## Verification and next step

Run `python experiments/DS-RANK/verify.py` to check saved evidence and
recompute cell intervals without training. The post-run verifier accepts
LF/CRLF differences for hashes. The training runner requires the exact
registered bytes, so a checkout with different line endings may need
byte restoration in a disposable copy before reproduction. Preserve the
original learner and all recorded artifacts. The manifest records full
source-file hashes. The per-worker learner_source_sha256 field hashes
observe_pair specifically, and source equality is checked for all learner
methods. Stream hashes and probe targets agree across configurations.

Independent POPPER should examine the generator variation, paired contrasts
and retention before any scientific acceptance or integration. No additional
training or rank tuning is proposed here.
