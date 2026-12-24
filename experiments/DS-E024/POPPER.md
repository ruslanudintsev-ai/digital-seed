# DS-E024 — independent POPPER audit

## Verdict

**FAIL for strict protocol compliance. PASS for the registered primary numerical comparisons and the narrow empirical claim.** The exact-evidence lexicographic tie rule is violated in three output/checkpoint cases. This does not change the registered 64/256 decision. The reported claim that max evidence equals the oracle at every checkpoint depends on one accidental floating-point tie break at 16.

**Integration recommendation — no core integration.** This demonstrates inference of a hidden pair in a supplied, small synthetic family. It does not demonstrate a general learner or an architectural advantage. Keep architecture fixed within each experimental life, including the candidate machinery. No next mechanism or bespoke experiment is justified by this result alone. Any substantial core integration would require the separate GUARDIAN course review.

## Scope and provenance

Read AGENTS.md, the canonical roadmap, laboratory roles, POPPER card, and E024 protocol, executable, tests, results and report. Only this audit file is added. No core, UI, private state or remote changes.

Git blob 2cea30b5bd72e6b8ecc6af407cdea9bdef0bc589 at both 60ffa0e and 3db2c4b has SHA-256 e84e46e73341b6b8ee1c9c54fd206b8edaf1274fc8ef79433152210d1a1a92f0. The executable and protocol were committed at 60ffa0e (20:23:05 +05), tests at 0b477c0 (20:23:42), and results at 3db2c4b (20:25:22). Ancestry and unchanged blob establish repository order. Git timestamps cannot independently establish when the process ran or rule out an unrecorded earlier run.

## Independent verification

The four committed unit tests passed with python -B experiments/DS-E024/test_experiment.py. An independent standard-library calculation regenerated the splits, streams, outcomes and controls from the documented seeds without calling the executable. It enumerated all 15 input pairs and 10 essential truth tables, checked distinct signatures on training support and actual sampled keys, and scored all held-out keys at every checkpoint in both families. All 12 structured worlds had 150 distinct sampled signatures, with 48 distinct sampled keys in nine worlds and 47 in three. Training keys never contain a held-out state. Split rejection uses only inputs and precedes outcome generation. Evaluation reads frozen predictions. The learner receives keys and outcomes, not parents, functions or world IDs. Oracle parents are privileged only in the oracle.

For each candidate and output, independent row counts give evidence as the product over rows of a! b! / (a+b+1)!, with a and b the two counts. Exact rational sequential predictive products equal this batch evidence for every checked candidate and prefix. Normalized weights agree exactly in this independent calculation. Recomputed losses, Brier, calibration bins, ECE, goal regrets and true-pair masses agree with saved values to maximum absolute error 6.31e-14. The batch predictor agrees with the online mixture to numerical precision. Bootstrap intervals were independently reconstructed from paired world differences with 2,000 resamples and seed 240099.

At 64 the mixture loss is 0.098756 bits/output, flat 1.000000 and random pair 0.842210. Reductions are 0.901244 [0.891726, 0.908678] and 0.743454 [0.604936, 0.888301]. The shuffled loss is 0.883609 and does not pass both gain thresholds. At 256 the mixture minus oracle loss is 3.07e-13. The 64-step selected pairs are 36/36 correct, with mean reported pair mass 0.99978935. At 256 mixture Brier is 0.00037265, ECE 0.01816179 and goal regret zero. Goal regret is also zero at 64, versus 0.229167 for flat and 0.208333 for random pair. Only 7 of 12 worlds have an action-dependent output 0, so zero regret alone is a weak planning result.

## Exact ties and prior

The online implementation maximizes accumulated floating-point log evidence. Mathematically equal evidences can differ after summation. Exact lexicographic maximization changes these recorded selections

| Family | Seed | Prefix | Output | Recorded | Exact lexicographic |
|---|---:|---:|---:|---|---|
| Structured | 240107 | 16 | 1 | (3,5) | (2,5) |
| Unstructured | 240110 | 16 | 2 | (2,3) | (0,5) |
| Unstructured | 240107 | 32 | 0 | (4,5) | (3,4) |

The structured 16-step selection accuracy becomes 35/36 under the specified tie rule. Its aggregate max-evidence loss becomes 0.321786 instead of 0.316465, versus mixture 0.4484. The 64 and 256 decisions are unchanged. The minimal correction, if a compliant artifact is required, is exact evidence comparison for ties or a verified tie policy with an explicit numerical tolerance, followed by a separately versioned selector re-evaluation. Preserve the original run. No protocol or result was edited here.

The uniform prior over the 15 pairs matches the generator's pair marginal. The independent Beta(1,1) row likelihood does **not** exactly match a fixed deterministic essential Boolean function drawn uniformly from the 10 functions. It permits noisy repeated outcomes and nonessential functions. Consequently the reported mass is a posterior under the learner's table model, not the exact posterior of the generating family. As a separate check, counting consistent candidates under the uniform deterministic 150-candidate prior gives mean true-pair mass 0.972222 at 16 and 1.0 at 32, 64, 128 and 256. Each output has exactly one consistent candidate from 32 onward in these worlds. This strengthens identifiability in this family while exposing the prior mismatch.

## Negative control and limits

The unstructured family fixes independent fair labels for each full key and output. Held-out keys are disjoint from training, so no held-out label is predictable from the training labels in expectation. A confident pair model still projects training regularities onto these keys. For an independent fair label, expected log loss at probability p is -0.5 log2(p(1-p)), at least one bit, with equality only at p=0.5. This explains the observed 1.138888 and 1.191498 mixture losses at 64 and 256 versus chance 1.0. The 256 Brier score 0.291727 also exceeds chance 0.25. These are misspecification costs, not evidence of learning arbitrary structure.

An independent four-seed sanity check used 924001–924004 with the same generator and no tuning. Structured mixture losses at 64 were 0.08571, 0.08778, 0.10738 and 0.09670. At 256 they were 0.02562, 0.02308, 0.02524 and 0.02361. The corresponding unstructured losses at 256 were 1.42070, 1.19419, 1.15590 and 1.37163. These are exploratory checks within the same family, not a new registered test.

The flat model necessarily predicts 0.5 on unseen full keys. The random-pair control is informative but lacks adaptive selection. Max evidence and mixture share the enumerated tables and prior. Their success is evidence of choosing among provided pairs. There is no learned sensory factorization, discovery of the parent cap, architecture growth, causal identification, exploration, retention under interference or multi-step planning. The experiment cannot establish scientific novelty or a general advantage over other learning methods.

## Cost

The recorded run used one process, 2.78125 CPU seconds, 2.82022 wall seconds and 22,777,856 peak RSS bytes. Energy is NOT_MEASURED. At 256 across 12 structured worlds, mixture uses 138,240 row updates versus 9,216 for each single-table control. Reported mean serialized state is 2,758.3 bytes/world for mixture and 1,236.5 for flat, excluding runtime overhead. CPU attribution is coarse, including zero readings. Per-model inference CPU was not measured. The current max selector computes all candidate probabilities before selecting, so a possible single-table prediction optimization is not a measured speedup. Total CPU includes evaluation and other overhead. No energy or architecture efficiency claim follows.

## Disposition

Retain the primary result as a constrained synthetic capability check and preserve the negative control. Resolve the tie-rule discrepancy only if strict protocol compliance is needed for reuse. Do not promote the pilot into the core or initiate another mechanism on this evidence. A future claim about a fixed learner across tasks needs evidence from a shared life with learning, retention, transfer and total resource cost under the same architecture.