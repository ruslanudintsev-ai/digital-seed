# DS-CATCH-GAME · results

Registered source commit `81cda1b1e9b64533d2f2293e6c23310334bfe9ce`. Four test seeds, 256 frozen episodes per probe. Percentages are pooled over equally sized seed samples. Independent POPPER review is pending.

## Success rate

| Block | Model | Q | Random |
|---|---:|---:|---:|
| A-probe-0 | 20.70% | 20.70% | 20.70% |
| A-train-100 | 39.50% | 39.75% | 22.00% |
| A-probe-100 | 50.88% | 62.79% | 20.70% |
| A-train-500 | 55.56% | 80.44% | 19.69% |
| A-probe-500 | 60.74% | 99.51% | 20.70% |
| A-train-2000 | 54.70% | 89.07% | 19.25% |
| A-probe-2000 | 60.84% | 100.00% | 20.70% |
| A-train-10000 | 55.11% | 89.34% | 20.20% |
| A-probe-10000 | 59.77% | 100.00% | 20.70% |
| B-probe-0 | 43.46% | 64.84% | 18.55% |
| B-train-2000 | 44.71% | 75.64% | 17.24% |
| B-probe-2000 | 50.88% | 96.68% | 18.55% |
| A-return | 59.77% | 100.00% | 20.70% |

Training rows are the incremental blocks ending at the indicated episode count and use exploration. Probe rows use frozen copies.

## Seed results

| Method | Seed | A 10000 | B before | B after | A return |
|---|---:|---:|---:|---:|---:|
| model | 910100 | 57.81% | 39.84% | 47.27% | 61.33% |
| model | 910101 | 60.16% | 50.00% | 57.03% | 60.55% |
| model | 910102 | 57.03% | 40.23% | 51.17% | 55.47% |
| model | 910103 | 64.06% | 43.75% | 48.05% | 61.72% |
| q | 910100 | 100.00% | 69.14% | 92.97% | 100.00% |
| q | 910101 | 100.00% | 67.58% | 97.27% | 100.00% |
| q | 910102 | 100.00% | 57.03% | 100.00% | 100.00% |
| q | 910103 | 100.00% | 65.62% | 96.48% | 100.00% |
| random | 910100 | 23.05% | 17.19% | 17.19% | 23.05% |
| random | 910101 | 17.97% | 21.09% | 21.09% | 17.97% |
| random | 910102 | 19.14% | 17.97% | 17.97% | 19.14% |
| random | 910103 | 22.66% | 17.97% | 17.97% | 22.66% |

## Registered criteria

- model: acquisition PASS, +39.06 pp against random, 4/4 positive. Retention PASS, +0.00 pp on A return.
- q: acquisition PASS, +79.30 pp against random, 4/4 positive. Retention PASS, +0.00 pp on A return.

## Resources

| Method | Episodes | Steps | Runner CPU* | Audit CPU | Peak RSS** | Max state |
|---|---:|---:|---:|---:|---:|---:|
| model | 56192 | 280960 | 2.469 s | 2.391 s | 34.73 MiB | 13467 B |
| q | 56192 | 280960 | 1.109 s | 1.078 s | 33.95 MiB | 9299 B |
| random | 56192 | 280960 | 0.953 s | 0.812 s | 33.70 MiB | 3900 B |

* Runner process CPU includes trace writing and probes. ** Maximum of runner and audit process peaks. State is pickle size, including policy RNG and counters. Dev checks were also run and were well below the 300 s limit. Energy NOT_MEASURED.

## Interpretation and limits

Both learners passed the acquisition and retention criteria in this game. Q reached the oracle ceiling on the sampled A probes. Model remained below Q. The two-step estimator has limited lookahead for a five-step terminal reward, which is a possible explanation requiring a separate test. No policy changes were made after seeing test results.

B changes width from 5 to 6. Its width is not explicitly supplied to the policies, so identical observations can have different boundary transitions. B before/after is descriptive and has no fresh B control; positive transfer is unestablished. A return measures frozen performance on the same paired starts after B, not long-term retention. The game uses discrete positions and a stationary horizontal ball coordinate. No pixel perception, temporal learner, general intelligence or architectural advantage is established.

The evaluator-only oracle can catch from every start in both widths. The separate audit replays actions, transitions, start streams, counts and serialized sizes. Raw episode traces and metrics are in `raw/`. Run `python experiments/DS-CATCH-GAME/summarize.py` to reproduce this report. Next step is independent POPPER review of the evidence. Any further hypothesis needs a new preregistration.
