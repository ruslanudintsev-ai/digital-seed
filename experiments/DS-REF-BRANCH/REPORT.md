# DS-REF-BRANCH — Legenstein & Maass 2011, first independent reconstruction

Source: [J Neurosci 31:10787–10802](https://doi.org/10.1523/JNEUROSCI.5684-10.2011), Methods Eqs 1–6, 9–12, Table 2 and Figs 5–9. The authors used C++ with 0.5 ms steps. Their original code was not located in the article, author publication page or ModelDB paper record. This independent Python/Numba implementation is not the original program.

The paper itself explicitly includes sequential overlapping feature combinations (a,c), (b,d), (b,e). Thus dendritic specialization with overlap is already a published research target, not our novelty. It also freezes synaptic learning locally once the adaptive rate falls below 2%; this is a phenomenological stabilization assumption, not measured human physiology. The paper reports approximately 50 Hz after single-pattern acquisition in Fig 5 and good separation in Fig 9A.

Implemented 864 input neurons, six equal ensembles, random assignment to six branches, 35/2 Hz Bernoulli Poisson approximation, passive EPSPs, nonlinear dendritic responses, stochastic soma, rate-dependent local potentiation, STDP and BSP, all Table 2 constants. Explicit update order, all-pairs traces and timing convention chosen where source code absent. Test uses 0.5 s per pair with independent fast-state resets and plasticity off. No hard winner and no labels in learner.

## Outcome

20 primary training runs (5 seeds each): Fig5 10s, Fig6 3x15s, Fig9 3x40s with/without BSP. 300 frozen pair probes. Primary parameter values not tuned.

| Case | Trained mean Hz | Untrained mean Hz | Mean min trained Hz | Mean max untrained Hz | Strict separation |
|---|---:|---:|---:|---:|---:|
| Fig5 | 2.80 | 1.00 | 2.80 | 3.60 | 1/5 |
| Fig6 | 5.20 | 3.13 | 1.20 | 13.20 | 0/5 |
| Fig9 +BSP | 1.33 | 0.97 | 0.40 | 3.60 | 0/5 |
| Fig9 no BSP | 2.67 | 1.80 | 1.20 | 4.80 | 0/5 |

Ten additional single-pattern 40s runs, 0.5/0.25 ms (independent random events for each dt, not pathwise convergence): all 10 show one branch with dendritic spikes and increased strength, but last 10s mean soma rate is only 3.88/3.92 Hz and no synapse freezes. EPSP recurrence checked against analytical kernel 1e-13 tolerance; BSP integrated vs closed form at constant branch voltage within 0.001. The qualitative single-branch potentiation is present but published strong firing is not reproduced.

15 nearest-prior-spike sensitivity runs and 225 probes using the same parameters: strict separation Fig5 1/5, Fig9 +BSP 1/5, no BSP 0/5. Mean min trained / max untrained Fig9 +BSP 1.2/3.6 Hz. All weights finite and bounded in primary runs; test copies unchanged. No evidence of successful reproduction of the full task.

## Next

Audit exact spike pairing conventions, spike-trigger integration and plasticity order, then compare independent implementation with a reference trace or author code if obtainable. Do not tune constants to force matching results. Do not integrate into Digital Seed before reproducing the positive control. Failure of our independent implementation does not establish a defect in the publication.
