# DS-BENCH003

Capability: acquire visual categories from RGB feedback and retain earlier ones.
Control: E017-A temporal learner versus raw nearest neighbor, linear classifier,
and randomly initialized CPU Transformer. BENCH001/002 measured arbitrary key
memorization; E017-A failed unknown rejection. No architectural superiority or
novelty is assumed. No core or private state changes.

Each seed generates identical 16×16 RGB frames and independent opaque tokens
for every method. The evaluator alone knows shapes. E017 uses its original
fixed pooling and temporal basis. Other methods receive full RGB. Three
classes are taught in randomized sequential blocks. Each independent trajectory
has N = 1, 4, 16, 64, 256 labeled examples **per class**. Stage 0 has N
labels and tests rejection of the other three shapes. Stage 2 has 3N labels,
tests three known classes and a fourth unknown, and measures first-class
retention. No unknown token is supplied. Probes never update the model.
Both ordinary and held-out background-gradient renderings are evaluated.

History 0 supplies no unlabeled frames. History 1 supplies the same 128
same-shape RGB pairs. Temporal uses the E017 pair update, Transformer uses
one epoch of paired contrastive learning (batch 16, temperature 0.1).
Raw NN and linear receive but ignore history. Thus history utilization differs.
Transformer uses 16 patches, width 32, four heads, one encoder layer, FF 64,
mean pooling and a three-slot head. Slots are assigned only on feedback.
Adam lr 0.003, batches at most 16, one step per batch. Extra takes two
current-batch steps. Replay takes a second step on past examples sampled
uniformly with replacement, or current batch when history is empty.
Linear uses the same optimizer and one step. Neural rejection uses nearest
stored embedding distance, recomputed under current weights. Raw uses pixel
distance, temporal uses its native projected distance. These methods retain
examples and incur corresponding memory and inference costs.

Dev seed 84100 selects a rejection threshold separately for each method,
history, N and stage, maximizing balanced correct-known and unknown-reject
rates on held-out renders. Test seeds 84200–84202 are fixed and never used
for tuning. Report balanced known accuracy including abstentions, known
coverage, abstention, unknown false acceptance, and first-class accuracy.
Robust criterion on held-out renders is known accuracy >= 0.8, unknown
false acceptance <= 0.2, coverage >= 0.8, and for stage 2 first-class
accuracy >= 0.8. Compare minimum N meeting the criterion on all seeds;
unreached thresholds are censored. Stage 0 cannot learn unseen labels.

One CPU thread, no GPU or external models. Each worker has a 90 s timeout
and the run a 300 s limit. Peak process working set includes libraries,
data and evaluation. Training excludes initialization and inference;
history training is included in initialization wall time. Serialized neural
state includes Adam plus stored float32 images, temporal state uses JSON,
raw uses uint8 image size. Runtime overhead and Python objects are excluded
from state sizes. Energy is unmeasured. The 2 GiB budget is monitored by
reported process peak RSS. No private state or paid services.

Run from root with Python, NumPy, CPU-capable PyTorch and psutil.
Run \`python experiments/DS-BENCH003/run.py --dev\` before freezing,
then \`python experiments/DS-BENCH003/run.py --test\` after committing
code, protocol and thresholds. Existing output is protected.
Independent POPPER review remains required before substantive claims.
