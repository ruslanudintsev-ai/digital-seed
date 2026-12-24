# DS-RANK-SNR-DIAGNOSTIC

MENDEL/CODEX. Capability under test is acquisition and retention of A/B/C associations with temporal representations. This is a diagnostic for the failed true-rank-3 night search, not a novelty or intelligence claim. STOP after this fixed run. Independent POPPER review remains pending.

## Design

Fresh DEV seeds 125100–125107. Paired rank 3/6 worlds, learned birth ranks 3/6, refresh 16 and regularization .1. Each life sees 512 passive pairs followed by 128 labeled rounds per cause in A4/B8/C16 and 128 return rounds A+B. All methods see identical labeled examples and probes. No true rank, phase or cause ID is supplied to learned models. The original night temporal NN and temporal ridge (L2=1) share the same learned basis. Separate privileged oracle NN/ridge use the true-rank dual signal projection, which annihilates the nuisance mixing columns. This removes nuisance and supplies true dimension, so oracle gains cannot uniquely identify which privilege matters. Oracle has no birth-rank parameter.

Factorial signal and nuisance scales independently retain original energy or match the rank-6 population powers in the same seed. Rank-6 cells coincide and are run once. The original sensor law has norm-sqrt(rank) latent vectors, .12 signal jitter, 1.8 background, 1.4 Gaussian nuisance and .65 tilted nuisance. The paired generator uses shared full-dimensional innovations, labels, order, and probe indices across cells. Rank changes subspace dimension, latent distances and concentration, nuisance dimension, tilt and conditioning even when total energies match. Matching scales both jitter and signal or both background and nuisance noise. The original noise coefficients are fixed before scaling, so fixed absolute observation noise is not a separate intervention. Matching energy does not equate geometry or covariance spectra.

Population powers are conditional on each world, averaged over uniform causes, training backgrounds and Gaussian innovations. An independent 4096-frame Monte Carlo reports empirical signal, nuisance and cross power. These quantities never enter learners. Probes use held-out background indices and are never trained on.

## Predeclared decisions

Primary outcome is each world's minimum of A/B/C endpoints and both return endpoints. Primary contrasts are paired rank-3 minus rank-6 at each birth rank, and within rank-3 the signal-only, nuisance-only and joint matching changes versus original. Report paired means and all eight differences. A meaningful effect requires at least 5 percentage points mean improvement and positive differences in at least 6/8 seeds. Compare ridge minus NN on identical learned representations and oracle minus learned at true birth rank using the same rule. Interpret interaction and remaining differences descriptively, with no significance or causal exclusivity claim.

Record all endpoints, return, maximum drop from each initial endpoint to any later probe, gate (all endpoints >=95% and drop <=5pp), and first two consecutive >=95% checkpoints with confirmation or right censoring. Checkpoints 0/1/2/4/8/16/32/64/128; return requires both groups. CPU includes evaluation and serialization, state bytes use pickle, process RSS includes generation. Energy NOT_MEASURED. One BLAS thread, below-normal priority, 300 CPU seconds and 512 MiB RSS per method, no paid work. Four workers run concurrently. Stop on limit and preserve partial files. No heldout, tuning, no-passive condition, core/UI or private state.

## Reproduction

Commit sources and prereg.json before running. Source hashes normalize CRLF to LF and remove UTF-8 BOM. Evidence JSONL hashes are raw bytes. From repository root run python experiments/DS-RANK-SNR-DIAGNOSTIC/run.py --verify then --run. Existing output is never overwritten. Python, NumPy and psutil versions are recorded in prereg.json.
