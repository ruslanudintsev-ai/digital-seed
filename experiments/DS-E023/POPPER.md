# POPPER independent audit — DS-E023

## Decision

**Protocol criterion PASS. Scientific review REVISE. Integration STOP.** The registered numerical criterion is satisfied. The evidence supports one-step prediction and goal-conditioned action selection in this particular family given the supplied composition rule. It does not show discovery of that rule or an advantage over an equally structured table. No core integration is justified.

Capability tested: reuse of observed action outcomes for unseen combinations. Falsification was the registered paired comparison against the specified controls. Cost and limits are recorded below.

## Provenance

- Git order is `10b9589` (protocol and code), `ba7d777` (hash/check normalization repair), then `8b06ea8` (results, report and tests). The initial committed Python does not compile at line 221 and its SHA256 is `c9c1d342af8ce3fda123ffc0967ef1f0ed6700948364c64d1bcfbfbe3e746e99`, different from its protocol's `503bedfc375873aed7d5a996189d65777953d28c58e8098f441430350f415644`. Thus the first commit is not a valid executable hash lock.
- At `ba7d777` the committed code compiles and its SHA256 is `a4dd674ff93400225b5bd54f9f240f80dc4c6b7d45c93b22a25a2885428d5483`, matching the protocol. The working file normalized from CRLF to LF and the committed LF blob match. The raw CRLF representation of the corrected blob hashes to `849f6f4e4cbf2fbe1f6ddb9089d71212ad8db02bfe0af3d974b7027fe35eef3d`. The repair changes only the main entry point's byte normalization and the protocol hash. The learning and evaluation code and thresholds were unchanged.
- The corrected lock precedes the results commit in Git ancestry. Git does not independently attest when execution occurred or whether unrecorded runs occurred. Treat preregistration timing as supported by the repository sequence, with that limitation.

## Independent reconstruction

I rebuilt the seeded permutations, balanced stream, label shuffle, counts, categorical convolution, tie-averaged scores, JSON state sizes and paired bootstrap separately from the subject implementation. All model metrics, update counts and state sizes matched the 12 registered worlds. The five registered paired differences and their intervals matched using 2,000 world-level resamples with seed 230099. The bootstrap is conditional on this synthetic family and 12 worlds.

Training has 80 observations over 10 distinct anchor keys, each repeated eight times. Evaluation has 36 distinct (x,y,a) keys with x,y in 1..3 and a in 0..3. None occurs in training. There are nine contexts per goal. Scores average ties analytically, so 25% is expected success under uniform action choice, not a sampled action trace.

| Model | Prediction | Goal A / B / A | Mean state bytes |
|---|---:|---:|---:|
| Factor | 100% | 100 / 100 / 100% | 295 |
| Exact table | 25% | 25 / 25 / 25% | 295 |
| No action | 25% | 25 / 25 / 25% | 193 |
| Shuffled action slice | 47.92% | 51.85 / 51.39 / 51.85% | 295 |
| Fresh | 25% | 25 / 25 / 25% | 26 |
| Unrelated history | 23.84% | 22.22 / 20.37 / 22.22% | 295 |
| Reward-only Q | N/A | 25 / 25 / 25% | 205 |

Factor minus control, percentage points with bootstrap 95% intervals

- No-action prediction +75 [75, 75]
- Shuffled prediction +52.08 [41.67, 62.50]
- Fresh goal B +75 [75, 75]
- Unrelated goal B +79.63 [75.00, 85.19]
- Q goal B +75 [75, 75]

Fresh seeds 230200–230211 were checked separately against both the independent reconstruction and the implementation. All 12 matched. Factor prediction and all goals were 100%; shuffled prediction was 50% and goal B 52.31%; unrelated goal B was 33.33%. Exact table, no-action, fresh and Q goal B remained 25%. These are additional draws from the same generator, not a test of a new family.

## What was learned

The generator supplies the same modular family as the predictor. Let `T` store the observed deterministic outcome at each anchor. Its prediction is

`(T[x,0,0] + T[0,y,0] + T[0,0,a] - 2*T[0,0,0]) mod 4`.

This is exactly the factor predictor on complete deterministic anchors. I checked all 64 keys in each registered world (768/768), including keys outside the evaluation subset, against the generator. The factor model learns the anchor outcomes and their frequencies. It does not infer modular addition, the choice of anchors, the factorization or the numerical encoding. The supplied algebra performs the extrapolation. A structured anchor table with the same rule gives identical predictions and goal choices; for uncertain rows the equivalent table can apply the same categorical convolution. The ordinary table only looks up full keys, which are all unseen here.

Outcome observations provide informative labels even without scalar reward. The system therefore learns a limited predictive mapping without reward and performs one-step inference by explicitly maximizing target probability over four actions. The experience stream is fixed, so this does not establish autonomous exploration, discovery of a world model, multistep planning or general intelligence. A/B/A repeats the same goal with frozen state and no intervening learning. It checks consistent selection, not retention under interference.

## Controls and state

The warm controls share the stream schedule and zero scalar rewards where relevant, with important exceptions to the protocol's wording. Shuffling changes action labels on the action slice, and unrelated history substitutes outcomes from a different seeded world. Fresh has no experience. The shuffle preserves some correct associations by chance and leaves other slices intact. The no-action control has no observed test context pairs. The exact table and Q have no observed test triples.

Q is zero initialized and receives zero rewards throughout. Its score does not depend on the goal, and the update discards outcome labels. Equal stream length does not equalize information or inductive bias. This comparison cannot establish superiority over goal-conditioned reward learning with informative feedback or a model-based control using the same prior.

The implementation asserts unchanged serialized state around each evaluation. The factor checkpoint is written to a temporary file, restored and compared for state and evaluation equality. The fresh runs exercised those assertions. The checkpoint stores counts and update count, sufficient for this deterministic model's tested prediction. This is not a test of atomic recovery, lifelong persistence or restoration of an exploration RNG.

## Resources and checks

The report's recorded aggregate is 2.96875 CPU seconds, 3.07594 wall seconds and 99,769 peak traced Python bytes. Each warm model has 80 updates. Traced allocations exclude native memory, so compliance with a 512 MiB process RSS limit was not established. Energy is NOT_MEASURED. State bytes are serialized JSON sizes, excluding program code and runtime objects. Per-model CPU, latency and RSS were not measured. Equal serialized size for factor and the exact table is not equal compute. The factor implementation loops over 256 combinations per prediction; a deterministic anchor lookup can use the formula above.

- `python -B experiments/DS-E023/experiment.py --self-test` PASS
- `python -B experiments/DS-E023/test_experiment.py` PASS, 2 tests
- Independent reconstruction and fresh-seed comparison PASS. Reconstruction and comparison took 0.84375 process CPU seconds as reported by the audit process. The registered results file was read only.
- Full `--run` was not invoked because it overwrites results.json. No private state or core code was used.

## One discriminating follow-up

If the next capability is learning a composition rule, preregister one isolated comparison where worlds randomly use either additive composition or a specified interaction rule. Give all learners the same candidate rules and a balanced stream including enough mixed observations to distinguish them. Hold out other mixed combinations and unseen world seeds. Compare evidence-based rule selection against fixed additive and an equally informed structured table/model selector at matched experience and measured cost. Specify the split, identifiability checks and pass threshold before execution. Success requires held-out gains on interaction worlds without losing additive performance. This addresses the privileged-rule limitation; it does not warrant tuning E023 or integrating its code.
