# DS-E013-A — sequential ALL with branch competition

240 trajectories: 20 new random seeds, two input families, six conditions, three consecutive training blocks A/B/A (25,500 observations each; 18,360,000 total). Four raw channels, A and B are randomized pairs, either disjoint or sharing one channel. No pair or context labels supplied to the learner; training streams contain single and coincident inputs as in the prior ALL reference. At each boundary, fixed weights tested on silence, four singles and six possible pairs (512 independently noisy examples per pattern, reused for paired checkpoints). Test amplitudes equal mean 1.1 on all active channels. Labels only in evaluator. A/B entries are positive response rates, not complete accuracy; unrelated false positives are mean over nine negative patterns. Each branch weight vector has all four inputs; random initial weights around .001. The output is the maximum branch response, an imposed readout, not a learned biological mechanism.

Six conditions: single-unit original ALL equations extended to 4 inputs; 4 branches with identical shared annealing signal; 4 independent annealing branches; local annealing plus hard raw-drive winner for learning; same with a learning-rate floor of 1e-7; no annealing 4 branches. The floor is not a biological model of metaplasticity, and hard winner selection is an abstract competition, not measured inhibition. Equal 16 weights in multi-branch conditions, vs 4 for single control. No parameter tuning. Independent pure-Python check on 1000 observations in all six configurations matches compiled updates within 1e-12. All trajectories finite.

| Condition after B | A | B | mean false positives | A | B | mean false positives |
|---|---:|---:|---:|---:|---:|---:|
| | **Disjoint** | | | **Overlap** | | |
| Single ALL | 99.69% | 0% | 0% | 99.69% | 0% | 0% |
| Global ALL | 99.69% | 0% | 0% | 99.69% | 0% | 0% |
| Local ALL | 99.69% | 0% | 0% | 99.69% | 0% | 0% |
| Local competition | 99.57% | 89.62% | 10.88% | 99.57% | 76.97% | 24.09% |
| Competition + floor | 99.63% | 89.70% | 11.04% | 99.65% | 77.51% | 24.52% |
| No annealing | 100% | 100% | 88.89% | 100% | 100% | 77.78% |

Local competition: after returning to A, same metrics (effective freeze); B initially 0% disjoint, 16.34% overlapping before B training. Mean balanced multi-positive accuracy 91.86% disjoint, 82.09% overlap vs 74.92% for single ALL. For disjoint B, 12/20 seeds meet retrospective diagnostic criterion A and B>=90%, mean negatives <=10%; same 12/20 contain two distinct branches each >=90% on its target and <=10% on every other tested pattern. Overlap 0/20 meets either criterion; worst negative pattern mean response 59.78% (max per run then mean). Floor does not clearly help; it slightly increases false positives. No claim of general retention or biological validity. Competition allocates spare branches, not unlimited learning; test uses blocked, explicitly restricted positive feature streams, not arbitrary continuous mixed experience. No preassigned branch-to-category map. Existing E012 context task remains unsolved.

Next: compare with published branch-specific plasticity and more realistic overlap/mixed streams; explicitly test exhaustion of spare branches and return to old contexts before scaling. Ref: https://doi.org/10.1371/journal.pcbi.1011926 (ALL); https://doi.org/10.1523/JNEUROSCI.5684-10.2011 (branch competition is known, distinct mechanism). Reproduce `python experiments/DS-E013-A/sequential-all.py experiments/DS-E013-A/sequential-all.json` with numpy and numba. Raw weights/rates per checkpoint in JSON.
