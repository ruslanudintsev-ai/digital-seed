# DS-BENCH004 results

Means over eight independent synthetic worlds. Loss in bits/output.

| Method / mode | Loss | Accuracy | Goal success | Goal regret | Quality hits |
|---|---:|---:|---:|---:|---:|
| mixture / native | 0.025 | 100.0% | 78.1% | 0.0% | 8/8 |
| flat / native | 1.000 | 52.1% | 57.8% | 20.3% | 0/8 |
| mlp / equal_update | 0.740 | 64.6% | 78.1% | 0.0% | 1/8 |
| mlp / rehearsal | 0.774 | 65.1% | 78.1% | 0.0% | 1/8 |
| gru / equal_update | 1.034 | 64.3% | 78.1% | 0.0% | 1/8 |
| gru / rehearsal | 0.912 | 68.2% | 78.1% | 0.0% | 1/8 |
| transformer / equal_update | 0.943 | 63.5% | 78.1% | 0.0% | 0/8 |
| transformer / rehearsal | 0.819 | 66.9% | 78.1% | 0.0% | 0/8 |

## Continual A→B→A

Each block has 128 observations. A and B are disjoint input supports of the same mapping. Loss is measured on all keys in each support.

| Method / mode | A after A | A after B | A after return | B after A→B | Fresh B | B transfer gain |
|---|---:|---:|---:|---:|---:|---:|
| mixture / native | 0.043 | 0.023 | 0.015 | 0.022 | 0.043 | +0.021 |
| flat / native | 0.241 | 0.241 | 0.127 | 0.242 | 0.242 | +0.000 |
| mlp / equal_update | 0.560 | 0.680 | 0.366 | 0.443 | 0.526 | +0.083 |
| mlp / rehearsal | 0.547 | 0.519 | 0.357 | 0.468 | 0.520 | +0.052 |
| gru / equal_update | 0.710 | 1.117 | 0.283 | 0.396 | 0.667 | +0.270 |
| gru / rehearsal | 0.644 | 0.481 | 0.190 | 0.376 | 0.642 | +0.266 |
| transformer / equal_update | 0.822 | 1.075 | 0.670 | 0.727 | 0.740 | +0.013 |
| transformer / rehearsal | 0.741 | 0.608 | 0.358 | 0.505 | 0.614 | +0.109 |

| Method / mode | A accuracy after A | A after B | A after return | B accuracy after A | B after A→B |
|---|---:|---:|---:|---:|---:|
| mixture / native | 100.0% | 100.0% | 100.0% | 99.3% | 100.0% |
| flat / native | 99.8% | 99.8% | 100.0% | 48.6% | 99.7% |
| mlp / equal_update | 82.6% | 75.9% | 89.9% | 65.5% | 84.5% |
| mlp / rehearsal | 84.0% | 80.9% | 90.1% | 66.8% | 83.9% |
| gru / equal_update | 72.4% | 68.8% | 90.3% | 62.8% | 87.0% |
| gru / rehearsal | 77.1% | 85.1% | 94.8% | 62.0% | 87.2% |
| transformer / equal_update | 69.3% | 65.8% | 74.1% | 58.7% | 72.7% |
| transformer / rehearsal | 72.6% | 75.7% | 85.9% | 59.2% | 80.2% |

## Resources

Mean primary training and scoring seconds per world, CPU / wall. Peak RSS is per worker across all worlds and modes, including imports. State and optimizer are logical bytes.

| Method / mode | Train CPU/wall | Score CPU/wall | Params | State B | Adam B | Replay B | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| mixture / native | 0.0039/0.0045 | 0.0020/0.0020 | 0 | 3303 | 0 | 0 | 21.9 |
| flat / native | 0.0000/0.0002 | 0.0000/0.0004 | 0 | 1629 | 0 | 0 | 22.0 |
| mlp / equal_update | 0.1074/0.2548 | 0.0000/0.0011 | 1379 | 5660 | 11056 | 0 | 567.1 |
| mlp / rehearsal | 0.0957/0.0974 | 0.0000/0.0011 | 1379 | 5660 | 11056 | 2304 | 567.1 |
| gru / equal_update | 0.2695/0.3465 | 0.0039/0.0030 | 14211 | 56988 | 113712 | 0 | 570.5 |
| gru / rehearsal | 0.2598/0.2615 | 0.0039/0.0027 | 14211 | 56988 | 113712 | 2304 | 570.5 |
| transformer / equal_update | 0.3438/0.4216 | 0.0039/0.0037 | 34179 | 136860 | 273500 | 0 | 572.4 |
| transformer / rehearsal | 0.3398/0.3389 | 0.0059/0.0037 | 34179 | 136860 | 273500 | 2304 | 572.4 |

## Time to quality

First observed checkpoint meeting loss ≤ 0.5 and accuracy ≥ 80%. Means among hits only, training time excludes initialization and scoring.

- mixture / native — 8/8, mean 16.0 observations, 0.0003 s wall.
- flat / native — 0/8, unreached.
- mlp / equal_update — 1/8, mean 128.0 observations, 0.0488 s wall.
- mlp / rehearsal — 1/8, mean 128.0 observations, 0.0492 s wall.
- gru / equal_update — 1/8, mean 256.0 observations, 0.2611 s wall.
- gru / rehearsal — 1/8, mean 256.0 observations, 0.2622 s wall.
- transformer / equal_update — 0/8, unreached.
- transformer / rehearsal — 0/8, unreached.

Worker CPU total 43.094 s, elapsed wall 52.373 s. Energy NOT_MEASURED.

Each primary trajectory uses 256 draws with replacement. Neural methods use 128 optimizer steps and 2048 example presentations (8 effective epochs). Statistical methods use one pass, with 11520 pair-row updates for mixture and 768 count updates for flat. Continual trajectories use 384 observations, and the fresh-B control uses 128. See results.json for per-world scores, initialization times, checkpoint timings and all counts.
