# POPPER · DS-LIFE003 independent audit

**PASS for the reported STOP decision. FAIL for the transfer hypothesis under the preregistered gate.** Q and the empirical planner remain known controls. No integration, test tuning, novelty or energy claim is supported.

## Evidence

Reviewed AGENTS, the canonical course, POPPER role, COUNCIL001 minutes and prior POPPER review, the protocol, lock, implementation, history and raw test records. The capability is using learned delayed consequences on new starts while retaining A/B. The falsifier is the paired warm versus fresh and unrelated comparison, with retention and independent-world controls.

- In world.py, the first action selects a different middle symbol and gives zero reward. The second action determines terminal reward. Independently enumerating both first actions and both continuations for all 1,024 test starts across A/B/C/I confirmed exactly one useful path per start. This establishes the causal effect in the constructed world. The intermediate symbols and stable rewards are supplied by design.
- Learners receive only observations, actions, rewards and next observations. Neither learner accesses maps, phase or oracle. Both use epsilon 0.1 and gamma 0.95, zero initial estimates and random ties. Q bootstraps from the next row; the model counts observed joint outcomes and evaluates a two-step continuation. The runner supplies the same interface and paired maps/order. Active actions can differ. In common mode forced actions and observations match exactly across methods, as verified by trace hashes and action replay.
- Fresh starts at C; unrelated receives an equal-length ABA history from an independent map using the same symbols. Both face the same C map. Unrelated can be harmed by conflicting history, so its defeat alone cannot establish transfer. I changes middle symbols and consequences. A/B probes are frozen with epsilon zero on copies, and do not update the life.

## Independent recomputation

Read the compressed binary records directly, checked indexed SHA-256 values and computed reward and useful-first-path separately for each life. C128 uses the first 128 episodes, C512 pools all four 128-episode blocks. Paired bootstrap resamples the 16 lives 2,000 times with seed 731999. Values below are percentage points, with 95% percentile intervals.

| Method | C128 reward W/F/U | W−F | W−U |
|---|---:|---:|---:|
| Q | 79.00 / 75.05 / 54.83 | +3.96 [−0.49, 8.64] | +24.17 [18.46, 30.13] |
| Model | 78.17 / 78.17 / 42.09 | 0.00 [−3.42, 3.81] | +36.08 [26.07, 46.29] |

Q versus fresh is uncertain and fails the positive lower-bound requirement. The model has a zero point estimate, with an interval admitting gains and losses. Neither establishes an advantage over fresh. Neither interval proves equivalence. Both beat unrelated.

| Method | C128 first useful path W/F/U | C512 reward W/F/U | C512 first useful path W/F/U |
|---|---:|---:|---:|
| Q | 82.62 / 80.96 / 65.04 | 87.02 / 86.49 / 73.25 | 92.05 / 91.38 / 79.20 |
| Model | 82.37 / 83.79 / 62.89 | 87.00 / 87.37 / 47.19 | 92.04 / 92.00 / 70.04 |

First-path scores use evaluator knowledge of the path and do not require the second action to succeed. Terminal reward requires both. C512 is cumulative and secondary. Frozen A/B retention drops after C and I are zero for both methods. I128 fresh−warm harm is −0.49 [−3.61, 2.29] for Q and −0.29 [−3.42, 2.73] for the model. Both meet the specified mean harm bound. Common-stream frozen C128 warm and fresh both score 99.71% for each method. These probes measure learned policies, while common active rewards reflect forced random actions.

## Reproduction and integrity

- PASS: all six locked file hashes match. Comparing ff4e60c, 560f5d0, de0330b and 3428644 shows unchanged world, learners and trace auditor. Before test, run.py changed only Windows RSS handle typing and failed-run budget charging. The analyzer changed the CPU savings estimator to a pooled ratio, retained zero timings and restricted the pass gate to active data. Protocol notes and hashes were updated before test. Scientific transitions, learning rules, seeds and thresholds were unchanged. Post-test additions are verification, descriptions and reporting.
- PASS: four unit tests, audit.py test, verify_actions.verify on saved data, and verify_restart.py. The trace audit checked 1,212,416 episodes in 4,896 streams, transition rewards, ordering, per-stream hashes and common matches. Replay independently reproduced actions, update and lookup counts. Restart checked 512 exact steps after disk restoration in a new process for both methods, active and forced, including RNG and unfinished stream state. Existing raw files were not overwritten.
- A fresh synthetic repeat with seeds 732100 and 732101 used an in-memory trace sink and 1.17 CPU seconds. C128 W/F/U for Q was 89.84/78.91/51.56 and 76.56/85.94/32.03%; for model 89.84/78.12/57.81 and 76.56/85.16/42.19%. This is a smoke repeat, not an additional confirmatory test or parameter selection.
- PASS: replay counts for each method were 950,272 steps and 458,752 updates; Q made 927,129 lookups and model 2,690,194. Lookup definitions differ, including recursive model estimates, so counts are not equal-cost operations. CPU dev+test was 3.969 s and 7.578 s respectively, including history, probes, controls and trace overhead. Peak process RSS was 142,139,392 B and is a process high-water mark, not per-method memory. Maximum serialized session was 16,090 B, distinct from live memory. All budgets were met. Replay CPU is separate from training. Energy is NOT_MEASURED.
- All 16 lives per method reached two consecutive frozen scores ≥80% by C256. Windows CPU time is quantized, including zero intervals. The pre-test conservative clock guard and failed transfer gates preclude a ≥20% efficiency claim. Wall time is descriptive and does not measure energy.

Commands from the repository root are `python -B -m unittest discover -s tests -p test_ds_life003.py -v`, `python -B experiments/DS-LIFE003/audit.py test` and `python -B experiments/DS-LIFE003/verify_restart.py`. For action replay call `verify_actions.verify` on the test folder without its CLI, which writes a file. Fresh repeats used `run_life` with a trace sink whose write method does nothing.

## Next decision

STOP tuning LIFE003. A separate goal-change test is useful only to ask whether learned two-step dynamics can be reused when the desired terminal outcome changes. Keep transitions fixed, define explicit observable terminal outcomes and targets, and give exploration no reward. Train on observed transitions, then freeze before testing a new goal without relearning. Give goal-conditioned Q the same outcome observations and goal information, allowing equally specified goal relabeling from observed outcomes. Match experience and resources, and compare with fresh and unrelated controls. A tabular Q denied outcome information would be unfair.

E023 already tested frozen one-step goal choice with a supplied modular composition rule. A new test must isolate multi-step reuse under changed goals and compare against equally informed goal-conditioned values. If it merely repeats one-step selection or supplies a privileged composition rule, stop. This proposal has no result and needs a separate protocol. Hidden context, generalization beyond this family and scientific novelty remain untested.

## Per-life active C results

Each entry is W/F/U in percent. Each cell gives terminal reward followed by useful first path. C512 includes all 512 episodes.

| Seed | Method | C128 reward | C128 path | C512 reward | C512 path |
|---|---|---|---|---|---|
| 731000 | q | 78.91/78.12/45.31 | 82.03/84.38/46.09 | 86.52/88.09/64.45 | 91.02/92.58/67.58 |
| 731000 | model | 78.91/80.47/42.19 | 82.03/90.62/46.88 | 86.52/88.48/27.93 | 91.02/94.34/29.88 |
| 731001 | q | 84.38/73.44/72.66 | 87.50/78.91/76.56 | 88.87/85.35/84.77 | 93.95/90.43/88.87 |
| 731001 | model | 81.25/80.47/60.94 | 86.72/84.38/64.06 | 89.06/87.70/65.23 | 93.95/92.19/68.75 |
| 731002 | q | 80.47/69.53/39.06 | 83.59/76.56/42.97 | 86.52/86.13/61.91 | 91.99/90.43/65.23 |
| 731002 | model | 76.56/82.81/49.22 | 82.03/89.84/51.56 | 87.70/89.65/63.48 | 92.77/94.53/67.38 |
| 731003 | q | 78.12/79.69/52.34 | 84.38/81.25/53.91 | 85.74/88.67/63.67 | 91.99/91.80/66.99 |
| 731003 | model | 78.12/78.91/57.81 | 84.38/83.59/61.72 | 85.74/87.11/53.52 | 91.99/90.82/57.03 |
| 731004 | q | 75.00/83.59/50.78 | 80.47/86.72/53.91 | 87.11/90.62/66.21 | 93.16/93.75/70.90 |
| 731004 | model | 75.00/83.59/49.22 | 80.47/86.72/51.56 | 87.11/90.62/64.45 | 93.16/93.75/68.95 |
| 731005 | q | 65.62/70.31/36.72 | 71.88/78.12/48.44 | 83.20/85.35/61.91 | 88.87/90.43/68.75 |
| 731005 | model | 65.62/76.56/17.19 | 71.88/84.38/50.00 | 83.20/86.52/21.48 | 88.87/91.99/63.48 |
| 731006 | q | 85.16/71.09/67.19 | 86.72/79.69/69.53 | 87.50/85.35/75.59 | 92.58/90.23/80.08 |
| 731006 | model | 85.16/70.31/61.72 | 86.72/74.22/66.41 | 87.50/85.74/73.05 | 92.58/89.26/76.76 |
| 731007 | q | 83.59/77.34/75.78 | 85.94/83.59/78.91 | 89.45/86.52/83.79 | 92.38/91.60/88.09 |
| 731007 | model | 71.88/78.12/62.50 | 75.00/85.94/65.62 | 86.13/86.72/69.53 | 89.84/90.82/73.05 |
| 731008 | q | 74.22/81.25/59.38 | 79.69/88.28/85.94 | 85.74/88.09/82.03 | 91.02/92.77/92.19 |
| 731008 | model | 74.22/82.03/4.69 | 79.69/86.72/85.94 | 85.74/88.28/5.66 | 91.02/92.38/92.19 |
| 731009 | q | 89.06/82.03/71.88 | 91.41/85.94/76.56 | 89.65/87.89/85.16 | 94.34/93.16/89.65 |
| 731009 | model | 89.06/81.25/73.44 | 91.41/82.81/78.12 | 89.65/87.50/82.42 | 94.34/92.19/87.11 |
| 731010 | q | 77.34/62.50/29.69 | 80.47/71.88/34.38 | 86.33/83.98/50.59 | 91.21/90.04/54.49 |
| 731010 | model | 77.34/72.66/26.56 | 80.47/82.03/32.03 | 86.33/86.33/29.49 | 91.21/92.19/32.42 |
| 731011 | q | 73.44/80.47/29.69 | 75.78/86.72/78.12 | 84.77/87.11/75.00 | 89.06/91.60/90.04 |
| 731011 | model | 73.44/73.44/17.97 | 75.78/78.12/78.12 | 84.77/85.35/24.61 | 89.06/90.23/90.04 |
| 731012 | q | 82.81/57.81/75.78 | 85.94/64.06/75.78 | 89.26/81.25/83.01 | 93.75/86.52/85.94 |
| 731012 | model | 82.81/68.75/83.59 | 85.94/75.00/86.72 | 89.26/84.57/88.87 | 93.75/89.06/92.77 |
| 731013 | q | 78.12/79.69/57.03 | 81.25/84.38/70.31 | 87.30/87.50/79.49 | 92.38/92.77/87.11 |
| 731013 | model | 78.12/77.34/34.38 | 81.25/84.38/52.34 | 87.30/87.11/41.80 | 92.38/91.60/64.45 |
| 731014 | q | 83.59/78.91/71.09 | 87.50/85.94/87.50 | 87.89/86.72/84.77 | 93.95/93.16/93.95 |
| 731014 | model | 83.59/82.03/1.56 | 87.50/86.72/82.81 | 87.89/87.70/4.10 | 93.95/93.36/92.97 |
| 731015 | q | 74.22/75.00/42.97 | 77.34/78.91/61.72 | 86.52/85.16/69.73 | 91.21/90.82/77.34 |
| 731015 | model | 79.69/82.03/30.47 | 86.72/85.16/52.34 | 88.09/88.48/39.45 | 92.77/93.36/63.48 |
