# DS-E012-C — privileged context gate positive control

24-unit conceptual rate-model allocation, 60 runs (20 environment seeds x 3 conditions, 10,000 observations each). Ten paired E012-B seeds and ten fresh seeds; same environment family. No tuning, no core changes. This is a diagnostic of the output learning mechanism, not a self-organizing candidate.

The E012-B fixed network predicts from its own 12-dimensional hidden activity. For the positive control replace that feature with one of three disjoint preassigned groups of four units, provided the true current context before prediction. Sham uses an independent uniformly random group at every observation. Each active group unit has value 0.2*sqrt(3), matching the norm of a uniform 0.2 hidden vector, not the exact realized hidden norm. All retain 468 allocated weights and train the same 216 output weights with the same delta rule and learning rate 0.1; W/U are unused in the gated cases. The output rule sees the observed outcome only after prediction. Context IDs are given only to this diagnostic, not the target system.

| Condition | Online accuracy paired/fresh | First 5 on return paired/fresh | Frozen preferred mapping at 10k paired/fresh |
|---|---:|---:|---:|
| Known context | 79.69 / 79.73% | 79.43 / 79.13% | 100 / 100% |
| Random gate | 41.21 / 42.22% | 29.99 / 29.62% | 33.33 / 33.33% |
| Own recurrent activity | 49.99 / 50.47% | 26.78 / 25.81% | 33.33 / 33.89% |

Correct-gate frozen recall was 100% at 1k, 3k, 6k and 10k in both groups (all 18 preferred cue/context pairs per run). Online prediction is limited to ~80% by stochastic outcomes. Frozen probes verify unchanged weight digest; the diagnostic gets the correct context signal, whereas the hidden network gets the E012-B warmup only. The sham averaged over every gate and every context has a structurally guaranteed 1/3 score because preferred outcomes partition all three labels per cue; it is not independent evidence of forgetting. Online sham performance is a meaningful matched random-label control. Parameter allocation is matched, but active computation and hidden feature norms differ.

**Interpretation:** the existing output update can learn and retain multiple incompatible associations given separable context signals. The spontaneous internal state does not yet deliver such a usable signal to the output. This does not prove which hidden-memory process fails, nor that biological mechanisms will solve it. Next: measure separation and stability of hidden trajectories under independent warmup histories, compare a fixed random orthogonal projection of history against the externally labeled gate, and only then test a local biological competition/association mechanism. No context classifier or hard-coded gate in the target system.

Run: `python experiments/DS-E012-C/positive-control.py experiments/DS-E012-C/positive-control.json` (NumPy). Raw per-seed statistics and checkpoint probes included. No new scientific novelty claim.
