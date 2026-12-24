# DS-E024 — report

## Outcome

**Registered numerical criteria PASS. Independent POPPER review pending.** The pilot supports learning a hidden pair within the specified synthetic family. No core integration or scientific novelty is established.

Protocol and executable locked in `60ffa0e`, preflight tests in `0b477c0`. One registered run produced [results.json](results.json). The executable SHA256 of the committed LF blob is `e84e46e73341b6b8ee1c9c54fd206b8edaf1274fc8ef79433152210d1a1a92f0`. Git ancestry records the lock before the result, and cannot independently attest execution time.

## Registered comparisons

Loss is mean bits per output on all held-out keys, averaged across 12 worlds. Smaller is better.

| Transitions | Mixture | Flat | Random pair | Oracle | Max evidence | Batch | Shuffled | Chance | True pair mass | Selection |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 0.4484 | 1.0000 | 0.8672 | 0.3165 | 0.3165 | 0.4484 | 0.9005 | 1.0000 | 0.654054 | 100% |
| 32 | 0.2031 | 1.0000 | 0.8766 | 0.1874 | 0.1874 | 0.2031 | 0.9543 | 1.0000 | 0.971762 | 100% |
| 64 | 0.0988 | 1.0000 | 0.8422 | 0.0986 | 0.0986 | 0.0988 | 0.8836 | 1.0000 | 0.999789 | 100% |
| 128 | 0.0521 | 1.0000 | 0.8361 | 0.0521 | 0.0521 | 0.0521 | 0.8900 | 1.0000 | 1.000000 | 100% |
| 256 | 0.0265 | 1.0000 | 0.8655 | 0.0265 | 0.0265 | 0.0265 | 0.8969 | 1.0000 | 1.000000 | 100% |

At 64, paired loss reductions against flat and random-pair controls are 0.9012 [0.8917, 0.9087], 0.7435 [0.6049, 0.8883] bits/output, with 95% world-bootstrap intervals. At 256 the mixture minus oracle gap is 3.07e-13 bits/output. The shuffled control does not meet the registered gain criterion.

Max-evidence selection matches the oracle at every checkpoint and improves on the mixture at 16, 32 and 64. The selector uses the same maintained pair tables and can use a single table for prediction. Prefer it where a single selected pair is sufficient. Batch reconstruction matches online weights within the registered tolerance. Inference CPU was not separately measured, so no measured speed advantage is claimed.

At 256 structured mixture Brier / ECE / goal regret are 0.000373 / 0.018162 / 0.000000. Goal regret compares the frozen action choice with the true best action for output 0. Ties are averaged uniformly. ECE uses ten fixed probability bins per world and is averaged across worlds. The flat table has no held-out keys by construction.

## Worlds

The raw file includes every model, checkpoint, per-output selected pair and posterior mass, calibration bins, Brier score and goal regret. Below are the structured primary checkpoints.

| Seed | Mix 64 | Flat 64 | Random 64 | Mix 256 | Oracle 256 | Mean mass 64 | Correct pairs 64 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 240100 | 0.09815 | 1.00000 | 1.17229 | 0.02609 | 0.02609 | 1.00000 | 3/3 |
| 240101 | 0.11457 | 1.00000 | 0.54445 | 0.03412 | 0.03412 | 1.00000 | 3/3 |
| 240102 | 0.08747 | 1.00000 | 0.95270 | 0.02419 | 0.02419 | 1.00000 | 3/3 |
| 240103 | 0.11199 | 1.00000 | 0.56221 | 0.02568 | 0.02568 | 0.99987 | 3/3 |
| 240104 | 0.08870 | 1.00000 | 0.60093 | 0.02480 | 0.02480 | 0.99999 | 3/3 |
| 240105 | 0.13837 | 1.00000 | 1.31794 | 0.03546 | 0.03546 | 0.99771 | 3/3 |
| 240106 | 0.09658 | 1.00000 | 0.82127 | 0.02563 | 0.02563 | 1.00000 | 3/3 |
| 240107 | 0.09082 | 1.00000 | 1.08113 | 0.02521 | 0.02521 | 0.99992 | 3/3 |
| 240108 | 0.09385 | 1.00000 | 0.55672 | 0.02482 | 0.02482 | 0.99999 | 3/3 |
| 240109 | 0.09107 | 1.00000 | 0.94461 | 0.02454 | 0.02454 | 1.00000 | 3/3 |
| 240110 | 0.08364 | 1.00000 | 0.82357 | 0.02245 | 0.02245 | 1.00000 | 3/3 |
| 240111 | 0.08986 | 1.00000 | 0.72870 | 0.02472 | 0.02472 | 1.00000 | 3/3 |

## Unstructured diagnostic

At 64, mixture / flat / chance loss is 1.1389 / 1.0000 / 1.0000. At 256 mixture loss is 1.1915, Brier 0.2917, ECE 0.2120. Fixed independent random outputs per full key violate the pair assumption. There is no true pair oracle here. The same 256-transition schedule and held-out split are used.

## Identifiability and isolation

Input-only preflight enumerated all 150 essential pair/function candidates. Every world had 150 distinct signatures on the full training support and on its actual sampled input keys. Nine worlds covered 48 distinct training keys and three covered 47. The preflight did not inspect outcomes. This guarantees distinguishability for these deterministic candidates from the full observed support, not for arbitrary noisy worlds or earlier checkpoints. Dev seed 240001 was used only for unit checks. No thresholds or code were tuned after the run.

## Resources

One process, 2.78125 CPU s, 2.82022 wall s, peak RSS 22777856 bytes. Results JSON 1395646 bytes. Energy NOT_MEASURED. 3072 shared transitions per family, 6144 across both. Runtime includes evaluation and overhead.

Structured family at 256, aggregated across 12 worlds. A row update means one output and one candidate table row. Serialized state is compact JSON of model fields and excludes interpreter and code.

| Model | Mean state bytes/world | Row updates | Training CPU s |
|---|---:|---:|---:|
| mixture | 2758.3 | 138240 | 0.03125 |
| flat | 1236.5 | 9216 | 0.00000 |
| random_pair | 310.0 | 9216 | 0.01562 |
| oracle | 302.2 | 9216 | 0.00000 |
| shuffled_prefix (all checkpoints) | — | 267840 | 0.21875 |
| batch_prefix (all checkpoints) | — | 267840 | 0.06250 |

Max-evidence and batch share the mixture's structural prior. Max-evidence reuses its tables. Batch rebuilds counts per prefix. CPU readings are coarse on Windows, including zero-duration measurements; only training CPU is attributed per model. Prediction, serialization and other work are included in total CPU. The unstructured family has the same row update counts. Per-world timings, bytes and counts are in the raw file.

## Limits and next step

Known factorized inputs, a two-parent cap and separate output models are strong assumptions. The learner is given all candidate pairs and a Beta prior. It does not discover sensory factors, the parent cap or output independence. The world is deterministic and the split explicitly identifiable. The result does not establish general structure discovery, causal identification, exploration, multi-step planning, retention under interference or energy efficiency. No private instance or core was touched.

Development checks used only the dev seed and input-only main preflight. `python -B experiments/DS-E024/test_experiment.py` passed all four tests after the run. To reproduce in a clean checkout, run `python -B experiments/DS-E024/experiment.py --run` before a results file exists. The runner refuses to overwrite existing results. Independent POPPER should audit the lock, split, controls and metrics before any substantive acceptance. No further experiment or tuning is proposed in this task.
