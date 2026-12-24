# DS-LIFE006 — FAIL, stop

The bounded feasibility gate did not reach its preregistered mean gain of
0.03 bits. The six-pair oracle gained 0.026054 bits over the exact
position- and input-conditioned no-history oracle. All four gains were
positive. The signal is present in these probes but falls below the required
mean. **STOP** the proposed tree pilot under this gate. No test seeds, learner,
tree, core, UI or private instance were run or changed.

## Results

Losses are conditional cross entropy in bits per scored event, averaged over
128 positions after six orientation pairs. Each world has one independent
C probe. Equal weight is given to each world.

| Seed | No history | Six | Full | Gain | Six − full | Uniform − six |
|---|---:|---:|---:|---:|---:|---:|
| 910001 | 0.767847 | 0.723491 | 0.723490 | 0.044356 | 0.00000047 | 0.00000007 |
| 910002 | 0.939533 | 0.934205 | 0.934204 | 0.005328 | 0.00000102 | 0.00000015 |
| 910003 | 0.940237 | 0.907910 | 0.907898 | 0.032327 | 0.00001195 | −0.00000233 |
| 910004 | 0.914556 | 0.892350 | 0.892334 | 0.022205 | 0.00001569 | 0.00000763 |
| Mean | 0.890543 | 0.864489 | 0.864482 | 0.026054 | 0.00000728 | 0.00000138 |

The positive-world condition passed (4/4). The mean condition failed.
The full filter and uniform-window prior are diagnostics. The score uses
the full causal posterior as the target probability at each observed prefix.
It averages conditional expected loss along the fixed sampled paths and
does not integrate over every possible prefix. Four worlds do not establish
a population effect. No transfer, novelty or intelligence claim follows.

## Provenance and cost

- Preregistration commit `f326ed7062874baa098e5ec276ec871eb35dfcb8`.
- [Protocol](PROTOCOL.md), [manifest](manifest.json), [raw per-world results](results.json).
- Python 3.12.10, standard library. Six synthetic unit tests PASS.
- Gate process CPU 0.0625 s, wall 0.1870 s, peak working set 20,226,048
  bytes. CPU is process time for the gate body and excludes Git child CPU and
  interpreter startup. Process peak is not an incremental model footprint.
  Energy NOT_MEASURED. Limits 60 CPU s and 128 MiB.
- Run once with `python experiments/DS-LIFE006/gate.py` after the
  preregistration commit. The script refuses to overwrite results.
- Independent POPPER review NOT_RUN. This report is the author's record.
  Any new environment or threshold requires a separate preregistration.
