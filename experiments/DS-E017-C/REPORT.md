# DS-E017-C — diagnostic result

**STOP.** The preregistered development gate failed. At A16, dev AUC was
0.687 for fixed position, 0.558 for alignment and 0.531 for raw RGB.
The 0.70 requirements and the 0.03 improvement requirement were unmet.
The local temporal and shuffled learners were **NOT_RUN**. Their code
passed a unit test, but their learning performance remains unknown.

## Independent test

| Method | A16 AUC | B16 AUC | A16 correct / false accept | B16 correct / false accept |
|---|---:|---:|---:|---:|
| Full RGB | 0.408 | 0.449 | 2.8% / 8.3% | 0.7% / 0.0% |
| Pooled | 0.389 | 0.424 | 31.9% / 50.0% | 0.0% / 0.7% |
| RGB alignment | 0.621 | 0.649 | 48.6% / 30.1% | 19.4% / 4.9% |
| Fixed position | 0.635 | 0.804 | 44.4% / 19.9% | 55.6% / 8.3% |
| Fixed aligned | 0.530 | 0.708 | 50.0% / 40.3% | 30.6% / 4.9% |

Rates use balanced dev thresholds. For aligned A16 and B16, the separate
dev FPR10 threshold yielded 13.9% / 7.9% and 20.8% / 5.6%.
Aligned class A correct acceptance fell from 48.6% to 12.5% after B16.
Stage thresholds differ, so this includes calibration effects. All stages,
per-world AUC, class rates and known acceptance are in summary.json.

Alignment is an explicit pixel-only inductive bias. Its improvement over raw
does not establish a learned invariant or reliable shape recognition. The
fixed-position control is weak at A16. Six worlds and one synthetic renderer
limit inference. No test tuning was performed. A new positive-control design
on fresh seeds and independent POPPER review are the next steps.

## Cost and reproduction

Frozen commit 1081c32c8f611e532c3369d1957d520d8394b74b.
UTC and SHA-256 hashes are in execution-start.json and end.json.
CPU 1.328 s, wall 1.433 s, peak RSS 82,681,856 bytes. Numeric state
at 32 examples is 442,392 bytes for raw/aligned and 27,672 for pooled,
including label bytes and excluding Python overhead. Energy was not measured.
Four unit tests PASS. Independent POPPER and CI NOT_RUN.

In a clean isolated checkout of the frozen commit:

```powershell
python -m unittest discover -s experiments/DS-E017-C -p test_experiment.py
python experiments/DS-E017-C/run.py --run
```

The related slow feature method is described by
[Wiskott and Sejnowski, 2002](https://doi.org/10.1162/089976602317318938).
No novelty or core integration is claimed. Core, UI and private state were untouched.
