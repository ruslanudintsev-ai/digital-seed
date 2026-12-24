# DS-BENCH002 — preregistration

Capability: acquire arbitrary associations and retain A while learning B. This is
memorization of observed keys, with no claim of generalization or intelligence.
BENCH001 used nine pairs and three classes. The experimental sparse variant
retains its mixture update, prior, surprise threshold, four-event buffer and
12-component cap. It changes the key and outcome cardinalities and stores
observed counts with implicit 0.5 pseudocounts. Cue is constant. Transition
cardinality equals the number of keys. Production LocalMixture is unchanged.
The 9-key/3-class parity test compares probabilities, argmax and full dense
state after every event, including variable cues, at 1e-12 tolerance.

For each N in 10, 100, 1000, 10000, a seeded random bijection maps N keys to N
labels. Keys are split equally into disjoint A and B. Three shuffled passes A
then three B, with no phase ID. Models receive key and then label only. Test
seeds 73100–73101, development 73000. Labels and maps belong to the evaluator.
No pretrained weights. No tuning against test. A dictionary is a lookup
control. Transformer uses two radix digits, one causal block, width 16, two
heads, FF 32, Adam 0.01 and batches of up to 32. Output width N and embedding
radix ceil(sqrt(N)) grow with N. Capacity is fixed by this rule before test.

All methods see identical batches and external observations. Dictionary and
mixture update sequentially after batch release. Transformer takes one step per
batch. Extra takes a second step on the current batch except the first batch.
Replay takes a second step on equally many uniformly sampled historical
examples except the first batch. Replay history contains past external
observations only. Thus extra and replay have matched optimizer steps and
examples, while no-replay has half as many except for the first batch.

Frozen A, B and overall accuracy after each pass, with B/overall reported
after the first B pass. Threshold 95% is checked after each complete pass,
only once all relevant keys have been presented. Training wall and CPU exclude
evaluation and initialization. Time to threshold is censored when not reached.
Per-worker process CPU/wall and peak RSS include import and evaluation;
before/after import RSS separates library overhead. State sizes use pickle
or torch serialization including optimizer; replay buffer is reported
separately. Energy is unmeasured. CPU only, one torch thread. Per-worker
25 seconds, total 150 seconds including subprocess overhead, ordered by size,
seed and method. A timeout or exhausted budget is recorded, never imputed.
Short CPU measurements have coarse resolution. No personal state or paid compute.

Prior work: BENCH001 and POPPER found 100% for lookup and LocalMixture and
56.94% for the specified Transformer. Its 204x wall ratio was at equal
observations, not equal quality. This experiment tests whether that result
persists under increased cardinality and whether replay changes retention.
It cannot establish architectural superiority or scientific novelty.

Reproduce parity and a fresh test run from repository root with
`python experiments/DS-BENCH002/test_parity.py` and
`python experiments/DS-BENCH002/experiment.py --split test --output <new-path>`.
A new run is an independent replication, not a tuning opportunity.
