# DS-E011-A: hidden-context stream solvability control

Separate exploratory self-organization track; no implementation of biological learner in this experiment. Context is a hidden two-state Markov process (switch probability .01 at each observation). Both states emit binary symbols with identical stationary marginals, but opposite transition tendencies: probability of repeating previous symbol .85 or .15. No boundary signal, no fixed switching schedule; earlier observations provide probabilistic evidence. Prediction is scored before the next observation is disclosed.

Ten fixed pilot seeds, 10,000 observations per stream, three conditions (distinguishable, both states identical, shuffled observations), 30 stream trials/299,970 scored transitions. References: chance, online single shared first-order Markov counts with unit pseudocounts, two-state filter with known generative parameters (privileged analytic reference, not learner), and oracle with actual current latent state and known generative parameters. Labels never enter the shared Markov baseline; Bayesian filter uses observation history but already knows the number of states, transition and emission probabilities. Therefore it cannot be presented as from-zero self-organization. Oracle predicts using information that would not be available to B/C. Shuffling invalidates the oracle as a meaningful upper bound.

| Stream | Chance | Online Markov | Known-dynamics filter | State oracle |
|---|---:|---:|---:|---:|
| Distinguishable | 50.00% | 52.80% | 81.80% | 84.80% |
| Indistinguishable | 50.00% | 50.12% | 50.00% | 50.00% |
| Shuffled observations | 50.00% | 49.97% | 49.94% | N/A |

Filter context accuracy 96.59% after observation in identifiable case vs 50.00% in indistinguishable and 50.70% shuffled. The task thus contains practically usable temporal information but cannot be solved reliably from a single observation. This only verifies the evaluation environment. These pilot seed results are not held-out confirmation; future model architecture and criteria must be fixed before new test seeds. A sophisticated learner should also be compared with simple finite-history baselines and learned HMM, not just Markov and idealized references. The future experiment compares identical observation stream, positive context-aware control A, no-context B, and locally self-organizing C. No biological validation or novel learning behavior is established.

Reproduce: python experiments/DS-E011-A/stream-controls.py --output experiments/DS-E011-A/stream-controls.json

Related: LCNet, https://doi.org/10.1038/s41598-024-64272-5; TACOS https://arxiv.org/abs/2409.00021; PFC-MD https://doi.org/10.1038/s41467-024-52289-3; full discussion docs/RELATED-RESEARCH-2026-12-23.ru.md.
