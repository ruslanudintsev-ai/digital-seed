# DS-E012-B: weight-frozen recall control on multi-context stream

30 runs, ten reused development seeds, 10,000 observations per run. Rate abstraction with 24 units (6 sensory cues, 3 outcome inputs, 12 hidden, 3 outputs). Three variants: intrinsic relaxation only; fixed random recurrent; centered local Hebbian recurrent/input weights. Same 468 allocated weights and same intrinsic relaxation .85/adaptive thresholds; 216 mutable output weights in non-Hebb, 468 mutable in Hebb. Cue-specific output paths are an engineered sensory interaction (not a hidden-context label). All observe actual outcome only after making prediction; softmax output mismatch updates active output path. No hidden regime information, no external sample store or replay in learner.

Frozen recall probe at 0, 1k, 3k, 6k and 10k observations: clone the learner, reset cloned fast state and adaptation state, expose 40 outcomes generated from a selected regime (no regime label), disable all weight changes throughout, then test all six cues against their preferred modal outcomes without updating. SHA256 of the three weight arrays unchanged. This is an evaluator-triggered controlled reactivation attempt, not spontaneous replay or usual lifetime learning. Modal prediction chance 33.33%; not directly comparable with stochastic online accuracy. It cannot determine whether failing retrieval means storage loss or failure of the provided cue/history to reactivate representations.

| Variant | Online accuracy | First 5 on return | Late on return | Frozen modal recall at 10k |
|---|---:|---:|---:|---:|
| Intrinsic relaxation | 49.99% | 26.73% | 54.59% | 32.78% |
| Fixed recurrence | 49.99% | 26.78% | 54.57% | 33.33% |
| Local Hebb | 49.68% | 26.79% | 54.16% | 33.33% |

All frozen recall checkpoints remain approximately 32.8-34.4%, including naive initial controls. Thus no evidence of durable context-selective retrieval across this probe; online accuracy improves over chance but is below E012-A per-cue recency .3 (68.69%). No meaningful behavior advantage from recurrence or tested local plasticity. Return prediction remains below chance initially; known-filter first five is only30.18%, so unannounced context inference has inherent latency. More informative next experiment: separate online inference of a regime from stored alternative associations, e.g. an explicitly context-labeled A with same learning mechanism and matched weights, plus no-label B/C and learned statistical latent-state control. Validate its frozen recall before interpreting C failure; use independent warm-up replicates and unseen noncyclic mappings. Do not optimize this readout merely to pass a synthetic task.

Reproduce: python experiments/DS-E012-B/frozen-recall-pilot.py experiments/DS-E012-B/frozen-recall-pilot.json
