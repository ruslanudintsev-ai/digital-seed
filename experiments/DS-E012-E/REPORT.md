# DS-E012-E — branch nonlinearity, plasticity and competition

120 runs: 10 fresh seeds, 3 environment families, 4 models, 10,000 observations/run. 24 conceptual rate units (6 cue, 3 outcome, 12 hidden, 3 output); two branch input banks per hidden unit, 432 allocated weights in every condition. No recurrent weights. All receive raw one-hot cue and observed outcome after prediction, no explicit pair or context ID. Point control A averages the same two banks before sigmoid; B applies sigmoid separately, then averages. C adds centered covariance updates to input weights. D subtracts half of sister branch's covariance-driving activity deviation (competition on plasticity, not a simulated inhibitory conductance). Same output delta rule in all; A/B train 216 weights, C/D train 432. Equal allocation, not equal training computation. Fixed parameters, no sweep. This is a simplified diagnostic inspired by literature, not a reproduction of published mechanisms.

| Model | Cyclic online | Noncyclic online | Cyclic frozen modal recall | Cyclic external centroid |
|---|---:|---:|---:|---:|
| A point | 50.05% | 60.22% | 33.06% | 40.21% |
| B branches | 50.49% | 60.44% | 33.40% | 42.75% |
| C plastic | 54.94% | 62.48% | 33.13% | 45.67% |
| D competitive | 57.79% | 64.15% | 33.47% | 88.62% |
| Recency .3 | 69.18% | 71.56% | n/a | n/a |

D beats A in 10/10 seeds in each identifiable family; paired online gains +7.742 pp (seed SD 1.320 pp) and +3.926 pp (SD 1.623 pp). In null, all online ~33.6%, D-A +0.003 pp. D raises external centroid separation in cyclic histories, ridge 95.42% vs A89.38%; history length 40, held-fixed contexts, external labeled decoder not a component. 24 vectorized/scalar state comparisons pass within 1e-12. Frozen recall uses 8 independent histories per context and checkpoint; digest unchanged. Cyclic D first five after return 24.17% vs A25.49%; no improvement in reliable retained associations. Noncyclic mappings differ in >=3 of 6 cues, may overlap, so context-independent best modal prediction averages 61.11%; D final frozen probe 57.08%. Thus neither family shows context-specific retained memory. An explicit recency control beats all candidates. D may help adaptive representation but is not successful continual learning. No biological validation or novelty claim.

## Related work
- Legenstein & Maass (2011), https://doi.org/10.1523/JNEUROSCI.5684-10.2011: local dendritic and synaptic plasticity can drive branch specialization and competition; their model is distinct from our phenomenological rule.
- Bicknell & Hausser (2021), https://doi.org/10.1016/j.neuron.2021.09.044: detailed mouse cortical model and supervised spike-time/voltage learning for feature binding. A useful physiological modeling reference, not direct proof of unsupervised context discovery.
- Tamosiunaite et al. (2024), https://doi.org/10.1371/journal.pcbi.1011926: unsupervised feature-combination learning with correlation-based growth and activity-dependent annealing. Relevant to stability, not evidence for our architecture.

Next: verify published reference mechanisms/protocols rather than continually inventing task-specific rules. Investigate whether improved feature separation can be converted into durable associations without externally supplied contexts. No core changes.

Reproduce both scripts with NumPy: `python experiments/DS-E012-E/dendrite-controls.py experiments/DS-E012-E/dendrite-controls.json`; `python experiments/DS-E012-E/check-controls.py experiments/DS-E012-E/check-controls.json`.
