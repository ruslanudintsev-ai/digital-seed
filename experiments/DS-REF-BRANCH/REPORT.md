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
## Follow-up audit: 24 December

The same published Table 2 reconstruction on five fresh seeds and its two explicitly reported alternatives were tested (30 training runs, 450 frozen 2s pair probes). The rate-independent control uses the paper's lower STDP constants, and passive attenuation 0.2 is also from the paper. None of the three variants separates all three patterns on any of five seeds, despite single-pattern separation in 4/5, 2/5 and 5/5 respectively. Final 10s single-pattern firing rates are 3.98, 2.76 and 4.10 Hz. No synapse froze in these 30 training runs.

Isolated soma diagnostic: at sustained unreset drive 28.4 mV, the published stochastic soma + reset implementation produces 51.28 Hz over five 100s trials. In 15 5s frozen replay trials of earlier Fig9BSP weights, dendritic active fraction averages only 1.21%; mean unreset somatic drive conditional on active dendrites is 28.41 mV. Thus the soma can produce the expected firing rate at sufficient sustained input; our trained branches rarely supply it. Thirty privileged fixed-state tests confirm capability: initial random weights 0.68 Hz; all active contacts on the largest branch at w_max, branch strength set to (30-7)/9, 41.08 Hz; all contacts on that branch at w_max, including background, 51.10 Hz. These are manually assigned diagnostic weights, not learning.

20 matched ablation runs (5 seeds, 40s one pattern), unchanged published constants, final ten seconds:
| Plasticity | Mean soma Hz | Max branch duty | Mean frozen synapses |
|---|---:|---:|---:|
| Full | 3.98 | 2.858% | 0 |
| LTD removed | 244.0 | 62.692% | 706.6 |
| Post-spike LTP removed | 3.90 | 2.852% | 0 |
| Continuous LTP removed | 0.36 | 0% | 0 |

The current reconstruction is trapped in a low-rate balance between continuous potentiation and post-before-pre depression. Removing LTD demonstrates its causal influence in our code, but causes pathological rates and does not reproduce the intended mechanism. It does not prove that LTD is implemented incorrectly or that the published model is incorrect. Need exact upstream pairing/weight-update semantics or reference trajectory, not another arbitrary coefficient sweep. No original source located. No core model changes.

Files: published-variants.py/json, soma-audit.py/json, oracle-bound.py/json, plasticity-ablation.py/json. Eighty training/ablation/fixed-state runs in follow-up, plus 80 isolated soma clamps and 15 frozen replays (not independent training trials). Four analytic checks passed; no learned-parameter tuning.
## Final bounded audit and disposition

15 fresh paired 40-s single-pattern runs compare the published-style current-weight convolution, alternative event-time fixed EPSP weighting, and exact integrated escape hazard at unchanged parameters. Final 10s means 4.02, 3.92, 4.06 Hz respectively; branch duty 2.61%, 2.783%, 2.799%; no frozen synapses. These implementation alternatives do not explain the gap. An additional independent integration of the paper's simplified mean-field Eq17, in an illustrative regime satisfying its sufficient condition, confirms that the initially strongest branch survives and all five others approach zero (10/10 initial conditions). This is not the full spiking model or a reproduction at Table2 constants.

Disposition: partial mechanistic reproduction (branch competition demonstrated), quantitative Fig5–9 reproduction unsuccessful in our independent reconstruction. Preserve all evidence and stop tuning/variant sweeps. Original simulation source or exact reference event/weight traces would be required for a stronger reproduction statement. No allegation of a defect in the paper. Do not merge the mechanism into the main learning engine. Return to frontier-first research.
