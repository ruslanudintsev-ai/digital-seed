# POPPER — final independent audit

**PASS for the bounded diagnostic; STOP for tuning and integration.** Reviewed preregistration `0f7f722` and results `0e039b9`. This tests acquisition and retention of synthetic associations under a temporal representation. It does not establish autonomous transfer or an efficient lifelong learner.

## Evidence and reproduction

- PASS — all four registered source SHA-256 values match the Git blobs at `0f7f722` after CRLF-to-LF normalization and UTF-8 BOM removal. The working files and committed blobs also pass `run.py --verify`. The preregistration is an ancestor of the results commit, dated 03:32:52 and 03:34:06 respectively, UTC+05. This establishes repository order. Commit timestamps alone cannot independently establish the actual execution time.
- PASS — all four raw method JSONL hashes match `summary.json` and the result Git blobs byte for byte. Endpoints and summary match the result blobs after line-ending normalization. The complete expected key set has 240 unique lives (80 NN, 80 ridge, 40 each oracle), eight DEV seeds, five world settings, no heldout seeds. Each life has 36 checkpoints, 5,632 pairs and 5,120 labels. Stream hashes and powers agree across methods and births for each world setting.
- PASS — independently recomputed all endpoints, both return scores, maximum post-endpoint drops, gates, first consecutive 95% checkpoints, confirmations and censoring from correct counts and probe sizes. All 240 endpoint records and all 36 eight-seed contrasts, means, positive counts and threshold decisions agree. Sustained times are checkpoint resolutions, with right censoring at phase end. Repeated probes are not independent samples.
- PASS — repeated 36 existing lives for seeds 125100 and 125107, rank 3 original and jointly matched, rank 6 original, both learned births and both oracle readouts. Stream hashes, powers, state sizes and all checkpoint correct counts matched. Instrumented basis hashes matched at every refresh for 12 NN/ridge pairs. CPU was 10.42 s for the reproduction loop including generation, below the requested 120 CPU s. Timing values were excluded from equality checks. No new worlds, heldout or tuning.

## Primary paired results

Entries are mean percentage points / number of positive differences out of eight. Columns compare rank 3 minus rank 6, then rank-3 signal-only, nuisance-only and joint matching minus original. All eight differences per contrast are in `summary.json`. No entry reaches the preregistered improvement rule of at least 5 pp and 6/8 positive.

| Birth / readout | Rank gap | Signal | Nuisance | Joint |
|---|---:|---:|---:|---:|
| 3 / NN | −4.004 / 1 | +1.465 / 6 | +0.049 / 2 | +1.514 / 6 |
| 3 / ridge | −0.049 / 4 | +0.488 / 4 | +0.049 / 1 | +0.537 / 4 |
| 6 / NN | −35.498 / 0 | +1.221 / 7 | +0.049 / 3 | +1.221 / 7 |
| 6 / ridge | −14.551 / 0 | +0.928 / 4 | −0.049 / 0 | +1.025 / 5 |

The primary outcome is the minimum of three phase endpoints and two return endpoints. It can change its limiting group between conditions. At birth 3, original rank-3 NN mean A/B/C is 89.65/89.84/81.59%, return A/B 84.18/83.98%, mean maximum drop 18.36 pp. Joint matching gives 91.02/91.31/83.89%, return 86.52/84.47%, drop 17.97 pp. Neither passes the gate in any seed. Rank-6 NN at birth 6 gives 98.44/99.80/99.95%, return 99.80/100%, drop 0.68 pp, gate 8/8. Across all recorded lives, gates for NN/ridge/oracle NN/oracle ridge are 8/0/8/0. Sustained counts A/B/C/return are respectively 20/11/8/9, 21/0/0/0, 40/32/16/8 and 24/1/0/0. Factorial repeats and readouts are paired, so these counts are descriptive.

## Interpretation and limits

Population signal/nuisance powers averaged across worlds are 3.0432/131.3748 for original rank 3 and 6.0864/124.7266 for original rank 6. Joint matching reaches the rank-6 powers per seed. Independent 4,096-frame empirical estimates agree closely. In jointly matched rank 3, per-seed relative deviations are −0.367 to +0.127% for signal and −0.890 to +0.757% for nuisance. Empirical cross power is small on average and is not matched. Scaling also scales signal jitter or nuisance background and noise together. The test does not isolate fixed absolute observation noise.

Energy matching leaves most of the birth-6 NN gap (descriptively −34.277 pp after joint matching). It does not equate latent distances, dimensionality, covariance spectra, tilt, conditioning or signal–nuisance cross geometry. Shared innovations, labels, order and probes reduce pairing variance but do not equate worlds. Thus total power alone does not explain the deficit under these interventions. Geometry and representation effects remain entangled.

The oracle knows true rank and the dual signal projection that annihilates nuisance. Rank-3 oracle NN exceeds learned NN at true birth rank by 10.303 pp original and 8.789 pp jointly matched, each positive 8/8. This supports a limitation of the learned representation/readout combination in this generator. It cannot separate rank knowledge, nuisance removal and the oracle metric. Oracle rank-3 NN still misses the full gate in all eight worlds. Ridge on the same learned basis is much worse than NN in absolute terms, despite its smaller rank gap. The basis is unsupervised and identical across readouts for the same birth and stream; readouts differ in memory, decision rule and regularization. Ridge uses fixed L2 and no intercept. The comparison does not establish superiority over all linear readouts or equal resource budgets.

The strongest supported conclusion is that matching aggregate powers did not rescue this fixed learner, while privileged signal access improved rank-3 NN. The remaining cause is not uniquely identified. Eight synthetic worlds and the shared construction do not support general learning, transfer, novelty or energy-efficiency claims.

## Resources and stop

Worker CPU maxima (last saved cumulative values) are 46.859/38.484/21.984/16.828 s for NN/ridge/oracle NN/oracle ridge, totaling 124.156 s. Sampled RSS maxima are 49,700,864/49,934,336/49,491,968/48,005,120 bytes, below 512 MiB per worker. All are below the registered 300 CPU s per-worker cap. The saved cumulative values include generation and prior writes after worker verification, but omit some startup and final write/exit costs. No independent full-process session ledger is recorded for this diagnostic. Per-life CPU includes evaluation and serialization, and pickled state is about 2.08–2.52 MiB. The prior night-search `sessions.jsonl` separately totals 119.5875 CPU s and is not this run's ledger. Energy NOT_MEASURED.

STOP. Further parameter searches or decomposition of this artificial rank task would mainly optimize the benchmark. Reopen only if a concrete mechanism can be tested against acquisition, retention, transfer to unknown families and cost in the canonical lifelong course. No core integration is justified by these results.
