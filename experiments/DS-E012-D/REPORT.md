# DS-E012-D — stability and separation of internal context

We ask whether the same hidden context evokes similar internal states across different observations, without updating weights or supplying labels to the network. Ten E012-C seeds, three dynamics (leak, fixed recurrence, centered Hebbian), before and after 10,000 online observations. For each checkpoint, dynamics are reset and evaluated on two independent sets of 240 histories (80 per context). Context is held fixed for each history. History lengths 5/20/40/100; identical sampling for comparisons, plus indistinguishable uniform-outcome control. External evaluator trains a nearest-centroid classifier and a ridge decoder on the first set only, scores the second. These are supervised diagnostic tools, not learner components. Frozen digest verified. Batched hidden activity agrees with original scalar Net.observe in 72 checks within 1e-12.

All representations have 12 dimensions. Additive control exponentially averages separate cue and outcome input projections. Pair projection instead averages a fixed random 12-D projection of the one-hot observed cue/outcome pair (18 possibilities). This explicitly supplied conjunction is a statistical control, not a brain mechanism or target architecture. Both use the same relaxation factor .85. Hidden network also contains sigmoid, threshold adaptation and (where enabled) recurrence. Comparison is not compute-matched.

After 10,000 observations, histories of 40 observations:

| Representation | Centroid | Ridge decoder | Between/within squared-distance ratio |
|---|---:|---:|---:|
| Hidden leak | 38.38% | 89.29% | 0.03275 |
| Hidden fixed recurrence | 38.63% | 75.58% | 0.03286 |
| Hidden Hebbian | 35.04% | 60.04% | 0.02228 |
| Additive projection (fixed) | 34.96% | 34.17% | 0.02241 |
| Conjunctive pair projection | 96.46% | 99.58% | 2.08452 |

The hidden fixed and leak features do not change with output-only training. Hebbian ridge decode drops from 75.58% to 60.04%. In the null condition ridge performance is 33.4–34.3% (chance 33.33%). These are means across seeds, 1440 diagnostic rows, not online prediction/recall accuracy. The large difference between centroid and ridge indicates weak context separation relative to variation in ongoing activity; the centroid metric alone is not definitive evidence of no representation. The fixed pair projection demonstrates that context information is in joint cue-outcome statistics, not separate marginal frequencies. The nonlinear hidden units do encode some of that information (even before learning), but in a less readily clustered form. No useful self-organized representations established. No claim of neural biological fidelity or scientific novelty.

Next: investigate whether generic local coincident-input mechanisms (dendritic interaction or local competition) can preserve joint sensory information without using an explicit lookup of 18 pairs. Use same controls and fresh seeds; measure online recall as well as diagnostic decoding. Avoid turning the engineered statistical control into the research architecture. No core model changes.

Reproduce: `python experiments/DS-E012-D/state-separation.py experiments/DS-E012-D/state-separation.json`.
