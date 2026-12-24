# DS-BENCH003 results

Held-out renders, mean over three seeds. N is labels per class.
Each cell lists N, known accuracy, false acceptance, coverage, first-class accuracy.
Stage 0 has one known class; stage 2 has three.

## extra:0

Stage 0: 1: 55.2% / 50.3% / 55.2% / 55.2%; 4: 88.5% / 81.9% / 88.5% / 88.5%; 16: 69.8% / 59.7% / 69.8% / 69.8%; 64: 51.0% / 40.3% / 51.0% / 51.0%; 256: 63.5% / 52.4% / 63.5% / 63.5%.
First robust N: unreached.

Stage 2: 1: 0.0% / 0.0% / 0.3% / 0.0%; 4: 1.4% / 11.5% / 8.7% / 0.0%; 16: 5.2% / 13.5% / 14.6% / 0.0%; 64: 2.1% / 3.1% / 6.2% / 0.0%; 256: 4.2% / 25.0% / 22.9% / 0.0%.
First robust N: unreached.

N=256 stage 2 train wall/CPU 0.511/0.500 s, inference wall/CPU 0.717/0.714 s, peak RSS 663.7 MiB, state 2507159 B, parameters 10723, steps 96.

## extra:1

Stage 0: 1: 41.7% / 29.2% / 41.7% / 41.7%; 4: 60.4% / 48.6% / 60.4% / 60.4%; 16: 5.2% / 3.5% / 5.2% / 5.2%; 64: 10.4% / 3.5% / 10.4% / 10.4%; 256: 8.3% / 2.8% / 8.3% / 8.3%.
First robust N: unreached.

Stage 2: 1: 0.7% / 3.1% / 0.7% / 0.0%; 4: 0.3% / 1.0% / 0.7% / 0.0%; 16: 0.7% / 0.0% / 3.1% / 0.0%; 64: 1.4% / 3.1% / 7.3% / 0.0%; 256: 0.7% / 5.2% / 5.2% / 0.0%.
First robust N: unreached.

N=256 stage 2 train wall/CPU 0.404/0.380 s, inference wall/CPU 0.599/0.599 s, peak RSS 665.9 MiB, state 2507159 B, parameters 10723, steps 104.

## linear:0

Stage 0: 1: 43.8% / 35.8% / 43.8% / 43.8%; 4: 82.3% / 73.6% / 82.3% / 82.3%; 16: 84.4% / 67.0% / 84.4% / 84.4%; 64: 58.3% / 33.7% / 58.3% / 58.3%; 256: 61.5% / 27.4% / 61.5% / 61.5%.
First robust N: unreached.

Stage 2: 1: 0.0% / 1.0% / 0.0% / 0.0%; 4: 0.7% / 1.0% / 2.4% / 0.0%; 16: 3.1% / 3.1% / 10.1% / 0.0%; 64: 3.5% / 0.0% / 9.4% / 0.0%; 256: 7.6% / 3.1% / 24.3% / 0.0%.
First robust N: unreached.

N=256 stage 2 train wall/CPU 0.076/0.073 s, inference wall/CPU 0.656/0.651 s, peak RSS 832.1 MiB, state 2390477 B, parameters 2307, steps 48.

## linear:1

Stage 0: 1: 43.8% / 35.8% / 43.8% / 43.8%; 4: 82.3% / 73.6% / 82.3% / 82.3%; 16: 84.4% / 67.0% / 84.4% / 84.4%; 64: 58.3% / 33.7% / 58.3% / 58.3%; 256: 61.5% / 27.4% / 61.5% / 61.5%.
First robust N: unreached.

Stage 2: 1: 0.0% / 1.0% / 0.0% / 0.0%; 4: 0.7% / 1.0% / 2.4% / 0.0%; 16: 3.1% / 3.1% / 10.1% / 0.0%; 64: 3.5% / 0.0% / 9.4% / 0.0%; 256: 7.6% / 3.1% / 24.3% / 0.0%.
First robust N: unreached.

N=256 stage 2 train wall/CPU 0.072/0.062 s, inference wall/CPU 0.602/0.604 s, peak RSS 832.9 MiB, state 2390477 B, parameters 2307, steps 48.

## raw:0

Stage 0: 1: 43.8% / 35.8% / 43.8% / 43.8%; 4: 82.3% / 73.6% / 82.3% / 82.3%; 16: 84.4% / 67.0% / 84.4% / 84.4%; 64: 58.3% / 33.7% / 58.3% / 58.3%; 256: 61.5% / 27.4% / 61.5% / 61.5%.
First robust N: unreached.

Stage 2: 1: 0.0% / 1.0% / 0.0% / 0.0%; 4: 1.7% / 1.0% / 2.4% / 1.0%; 16: 6.9% / 3.1% / 10.1% / 5.2%; 64: 12.8% / 2.1% / 17.0% / 11.5%; 256: 28.5% / 13.5% / 38.2% / 28.1%.
First robust N: unreached.

N=256 stage 2 train wall/CPU 0.000/0.000 s, inference wall/CPU 0.742/0.745 s, peak RSS 235.4 MiB, state 589824 B, parameters 0, steps 0.

## raw:1

Stage 0: 1: 43.8% / 35.8% / 43.8% / 43.8%; 4: 82.3% / 73.6% / 82.3% / 82.3%; 16: 84.4% / 67.0% / 84.4% / 84.4%; 64: 58.3% / 33.7% / 58.3% / 58.3%; 256: 61.5% / 27.4% / 61.5% / 61.5%.
First robust N: unreached.

Stage 2: 1: 0.0% / 1.0% / 0.0% / 0.0%; 4: 1.7% / 1.0% / 2.4% / 1.0%; 16: 6.9% / 3.1% / 10.1% / 5.2%; 64: 12.8% / 2.1% / 17.0% / 11.5%; 256: 28.5% / 13.5% / 38.2% / 28.1%.
First robust N: unreached.

N=256 stage 2 train wall/CPU 0.000/0.000 s, inference wall/CPU 0.798/0.802 s, peak RSS 235.2 MiB, state 589824 B, parameters 0, steps 0.

## replay:0

Stage 0: 1: 55.2% / 50.3% / 55.2% / 55.2%; 4: 88.5% / 81.9% / 88.5% / 88.5%; 16: 69.8% / 59.7% / 69.8% / 69.8%; 64: 51.0% / 40.3% / 51.0% / 51.0%; 256: 63.5% / 52.4% / 63.5% / 63.5%.
First robust N: unreached.

Stage 2: 1: 3.8% / 14.6% / 11.5% / 0.0%; 4: 1.0% / 2.1% / 2.1% / 0.0%; 16: 0.3% / 0.0% / 1.0% / 0.0%; 64: 7.3% / 11.5% / 20.1% / 0.0%; 256: 0.0% / 0.0% / 0.0% / 0.0%.
First robust N: unreached.

N=256 stage 2 train wall/CPU 0.447/0.448 s, inference wall/CPU 0.599/0.589 s, peak RSS 664.5 MiB, state 2507159 B, parameters 10723, steps 96.

## replay:1

Stage 0: 1: 41.7% / 29.2% / 41.7% / 41.7%; 4: 60.4% / 48.6% / 60.4% / 60.4%; 16: 5.2% / 3.5% / 5.2% / 5.2%; 64: 10.4% / 3.5% / 10.4% / 10.4%; 256: 8.3% / 2.8% / 8.3% / 8.3%.
First robust N: unreached.

Stage 2: 1: 0.0% / 1.0% / 0.0% / 0.0%; 4: 0.0% / 1.0% / 0.3% / 0.0%; 16: 1.4% / 0.0% / 2.4% / 0.0%; 64: 0.3% / 0.0% / 0.7% / 0.0%; 256: 10.1% / 19.8% / 30.6% / 0.0%.
First robust N: unreached.

N=256 stage 2 train wall/CPU 0.429/0.422 s, inference wall/CPU 0.574/0.573 s, peak RSS 665.4 MiB, state 2507159 B, parameters 10723, steps 104.

## temporal:0

Stage 0: 1: 52.1% / 54.2% / 52.1% / 52.1%; 4: 67.7% / 68.8% / 67.7% / 67.7%; 16: 66.7% / 66.7% / 66.7% / 66.7%; 64: 57.3% / 59.4% / 57.3% / 57.3%; 256: 29.2% / 28.5% / 29.2% / 29.2%.
First robust N: unreached.

Stage 2: 1: 0.7% / 6.2% / 2.4% / 1.0%; 4: 0.0% / 0.0% / 0.0% / 0.0%; 16: 0.0% / 0.0% / 0.0% / 0.0%; 64: 0.3% / 0.0% / 0.3% / 0.0%; 256: 0.3% / 0.0% / 0.3% / 0.0%.
First robust N: unreached.

N=256 stage 2 train wall/CPU 0.056/0.052 s, inference wall/CPU 0.059/0.062 s, peak RSS 105.6 MiB, state 783355 B, parameters 0, steps 0.

## temporal:1

Stage 0: 1: 36.5% / 33.7% / 36.5% / 36.5%; 4: 12.5% / 9.4% / 12.5% / 12.5%; 16: 65.6% / 72.2% / 65.6% / 65.6%; 64: 65.6% / 58.3% / 65.6% / 65.6%; 256: 67.7% / 55.9% / 67.7% / 67.7%.
First robust N: unreached.

Stage 2: 1: 0.7% / 2.1% / 1.4% / 2.1%; 4: 0.3% / 0.0% / 0.7% / 0.0%; 16: 0.7% / 0.0% / 1.0% / 1.0%; 64: 0.0% / 0.0% / 0.0% / 0.0%; 256: 0.0% / 0.0% / 0.0% / 0.0%.
First robust N: unreached.

N=256 stage 2 train wall/CPU 0.064/0.052 s, inference wall/CPU 0.065/0.068 s, peak RSS 106.6 MiB, state 858805 B, parameters 0, steps 0.

## transformer:0

Stage 0: 1: 55.2% / 50.3% / 55.2% / 55.2%; 4: 88.5% / 81.9% / 88.5% / 88.5%; 16: 69.8% / 59.7% / 69.8% / 69.8%; 64: 51.0% / 40.3% / 51.0% / 51.0%; 256: 63.5% / 52.4% / 63.5% / 63.5%.
First robust N: unreached.

Stage 2: 1: 0.7% / 8.3% / 4.9% / 0.0%; 4: 2.1% / 8.3% / 9.0% / 0.0%; 16: 1.0% / 2.1% / 4.2% / 0.0%; 64: 4.9% / 9.4% / 15.6% / 0.0%; 256: 6.9% / 25.0% / 24.3% / 0.0%.
First robust N: unreached.

N=256 stage 2 train wall/CPU 0.193/0.193 s, inference wall/CPU 0.538/0.542 s, peak RSS 664.2 MiB, state 2507159 B, parameters 10723, steps 48.

## transformer:1

Stage 0: 1: 39.6% / 28.1% / 39.6% / 39.6%; 4: 26.0% / 23.6% / 26.0% / 26.0%; 16: 7.3% / 4.5% / 7.3% / 7.3%; 64: 11.5% / 3.5% / 11.5% / 11.5%; 256: 8.3% / 2.8% / 8.3% / 8.3%.
First robust N: unreached.

Stage 2: 1: 0.3% / 3.1% / 1.0% / 0.0%; 4: 0.0% / 1.0% / 1.0% / 0.0%; 16: 1.0% / 1.0% / 2.4% / 1.0%; 64: 0.7% / 0.0% / 1.4% / 0.0%; 256: 0.3% / 1.0% / 2.1% / 0.0%.
First robust N: unreached.

N=256 stage 2 train wall/CPU 0.218/0.208 s, inference wall/CPU 0.628/0.630 s, peak RSS 666.4 MiB, state 2507159 B, parameters 10723, steps 56.

## Render variation at N=256, three known classes

| Method | Ordinary known / false accept | Held-out known / false accept |
|---|---:|---:|
| extra:0 | 5.9% / 16.7% | 4.2% / 25.0% |
| extra:1 | 1.7% / 4.2% | 0.7% / 5.2% |
| linear:0 | 10.4% / 6.2% | 7.6% / 3.1% |
| linear:1 | 10.4% / 6.2% | 7.6% / 3.1% |
| raw:0 | 28.8% / 18.8% | 28.5% / 13.5% |
| raw:1 | 28.8% / 18.8% | 28.5% / 13.5% |
| replay:0 | 0.0% / 0.0% | 0.0% / 0.0% |
| replay:1 | 11.1% / 27.1% | 10.1% / 19.8% |
| temporal:0 | 18.4% / 50.0% | 0.3% / 0.0% |
| temporal:1 | 0.7% / 0.0% | 0.0% / 0.0% |
| transformer:0 | 6.6% / 21.9% | 6.9% / 25.0% |
| transformer:1 | 0.7% / 0.0% | 0.3% / 1.0% |

## Interpretation

No method reached the preregistered robust criterion on all three seeds at any N. Sample efficiency at matched robust accuracy is therefore censored for every method. The timings above compare equal exposure, and cannot establish a speed advantage at equal quality.

History 0 supplies no unlabeled frames. History 1 supplies identical paired frames; the Transformer uses contrastive updates, temporal uses the E017 update, and raw/linear ignore them. Extra and replay match the number of supervised steps. The one-class stage measures rejection only. Stage 2 includes retention of the first class.

Limitations include three synthetic test worlds, fixed class blocks, a fixed small model and a nearest-embedding rejection rule for neural classifiers. The reported inference time includes re-embedding stored examples and evaluation of both render conditions. History updates are included in initialization wall time in results.json, but initialization CPU was not captured. State sizes omit Python object overhead. Peak RSS is cumulative per worker and includes imports, data generation and evaluation.

Energy NOT_RUN. Thresholds and results are descriptive for this synthetic world.
Independent POPPER review NOT_RUN. No claim of general architectural superiority.
