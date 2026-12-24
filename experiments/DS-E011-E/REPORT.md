# DS-E011-E: output-only controlled replication

220 trials across 10 new fixed seeds, 2 environments, 11 variants, 10,000 observations each. No change to the selected E011-D raw-product network condition; no tuning on these new seeds. Output-only variants use 20 identical feature slots with same output initialization and .03 update as the 482-parameter network, but no reservoir (42 allocated output weights/biases). Constant .23, signed current symbol at .23, a fixed .7 relaxation of signed sensory input scaled by .2, and zero feature/bias-only. Explicit scalar repeat-probability estimator with four fixed learning rates is a non-neural statistical control, not a Digital Seed architecture. Its one probability state requires the previous observation and fixed learning rate. All predictions precede observations; no latent labels are used by any learner.

| Control | Identifiable accuracy | Indistinguishable accuracy |
|---|---:|---:|
| Bias-only | 51.60% | 49.90% |
| Constant feature | 51.58% | 49.90% |
| Current-symbol signed feature only | 65.68% | 50.14% |
| Fixed scalar filter | 65.71% | 50.15% |
| Network no recurrence | 65.48% | 50.08% |
| Network fixed recurrence | 65.54% | 50.11% |
| Network plastic recurrence | 65.49% | 50.10% |
| Repetition estimator alpha .01 | 67.54% | 49.85% |
| Repetition estimator alpha .03 | 74.78% | 49.86% |
| Repetition estimator alpha .1 | 80.52% | 49.93% |
| Repetition estimator alpha .3 | 81.02% | 49.86% |

The current-symbol-only output control reaches 65.68% with no hidden dynamics, slightly exceeding all three networks. Thus the E011-D improvement is explained by the engineered signed feature plus adaptation of the output weights; no demonstrated behavioral benefit from a reservoir, let alone learned internal context. The explicit scalar statistical comparator reaches 81.02% accuracy at alpha .3 but has worse probability log loss than alpha .1 (.612 vs .504); this is not a fair learned-context candidate, since its feature directly encodes the rule structure. No-context environment is ~50% for all. Do not select alpha based on these results or claim superiority to the earlier privileged Bayesian reference using different seeds.

The current binary environment is a useful negative/control test but too easily solved through one recency statistic. Next design a more discriminating stream where latent state affects multiple partially conflicting mappings and where previous experiences must be reused rather than merely estimating an exponentially weighted repetition tendency. Include matched recency and finite-history baselines and exact solvability control. This is necessary before escalating model complexity or declaring a context representation. Original learning objective: physically/locally motivated self-organization, not a specialized estimator of repeat/switch. No adopted mechanism, no claim of unique artificial intelligence.

Reproduce: python experiments/DS-E011-E/output-only-controls.py experiments/DS-E011-E/output-only-controls.json
