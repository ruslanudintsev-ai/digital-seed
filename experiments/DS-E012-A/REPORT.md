# DS-E012-A: multiple conflicting associations with hidden context

Environment validation, not a neural-learning result. Three latent contexts, six observed cue categories, three observed outcomes. At every trial cue is uniform; a context maps each cue to a preferred outcome (80% probability, other two 10% each). Mappings are balanced cyclic permutations with randomized cue and outcome labels and context order per seed. Context changes unpredictably with probability .01 per trial, selecting either other state equally; no explicit boundary or context signal. Identifiable and indistinguishable controls (uniform outcome in every context). Context and outcomes have identical marginal distributions; cue/outcome co-occurrence history carries information. This is still a deliberately small structured task; cyclic mapping may be exploitable by simple latent-state models.

Ten new fixed development seeds, 10,000 observations each, 20 streams, 9 predictors per stream (180 predictor trajectories). All predictions precede observed outcome. Control A receives the actual context and learns cue/outcome counts online; known oracle also receives true mapping; known filter is privileged with true transition and emission parameters but no context label. Shared-count and per-cue recency models receive only sensory observations. Recency uses exponential probabilities at four preselected rates, not a tuned architecture. Return bins are nonoverlapping based on age since switch; first 5 observations after re-entering any previously visited context vs age >=20. First-trial return accuracy is not equated with long-term memory.

| Model | Overall | First 5 after return | Late after return |
|---|---:|---:|---:|
| Chance | 33.33% | 33.33% | 33.33% |
| Shared learned counts | 36.87% | 32.85% | 37.50% |
| Recency .01 | 44.90% | 28.80% | 48.31% |
| Recency .03 | 52.23% | 25.32% | 57.95% |
| Recency .1 | 62.29% | 19.23% | 70.91% |
| Recency .3 | 68.69% | 19.49% | 75.41% |
| Known-dynamics filter | 76.82% | 30.18% | 79.54% |
| Context-aware learned oracle (A) | 79.69% | 79.45% | 79.88% |
| Fully privileged oracle | 79.86% | 79.57% | 79.89% |

Known-filter posterior context decoding after observation 96.58%. On indistinguishable streams all methods ~33.2-33.4%, confirming no context signal. The known filter cannot immediately recover a context after unannounced switches, even with full knowledge of rules. A's instant return advantage depends on privileged context label, not necessarily the quality of its memory. The gap between recency and known filter highlights a useful opportunity but is not proof that only a neural mechanism can close it. The simple recency controls have 18 probability entries plus fixed alpha; A uses 54 counts (all modalities share cue/output coding). Next B/C must use the same external stream, neither labels nor context-specific code. Compare learned HMM/finite-history references and a frozen old-context probe that measures retention separately from inferring which context is active; use novel noncyclic mappings and independently generated test seeds after design is frozen. No specialized rule embedded into Digital Seed.

Reproduce: python experiments/DS-E012-A/multi-context-controls.py experiments/DS-E012-A/multi-context-controls.json
