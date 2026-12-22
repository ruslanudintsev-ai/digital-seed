# DS-E009-H - local synaptic competition, depression and inhibition

Same 24 neurons and 288 excitation contacts as F, unchanged fast dynamics, input trace, threshold homeostasis and training stimuli. Fresh seeds 20270671-82; first three paired at 0.5 ms. 2048 balanced presentations per condition, checkpoints 0/128/512/1024/2048, five test delays 25/30/40/50/55, no early output. All modes receive identical physical events, no labels in plasticity. The output spike following a hidden axon arrival can be internally generated; no distinction between internally generated and externally evoked spikes is made by the update.
- baseline F threshold rule.
- ltd: add anti-causal depression on an arrival proportional to postsynaptic spike trace (20 ms), factor .035; same LTP as baseline.
- competition: each hidden axon has bounded total outgoing excitation (sum cap 6.0); scale its own weights down if above cap; no winner or category assigned.
- ltd_competition: both.
- inhibition: pairwise inhibitory plastic contacts among all 12 port cells (132 extra directed contacts, same allocated storage in every arm, zero inactive); postsynaptic coincidence trace strengthens inhibition .012, single-sided activity weakens .002, cap .4; recurrent inhibitory conductance driven by previous spikes, no explicit winner selection.
- all: three mechanisms together.
- shuffled: all mechanisms, shuffled outcome stream.
All thresholds adapt exactly as F; no learned weights frozen, no stored replay. Inhibition arm adds effective connections, compare as exploratory rather than attributing benefit to equal effective capacity. Record precision, coverage, wrong/ambiguous/silent and single cue controls. H1: one active mode at 2048 at least 75% and +15pp over baseline, and <=10pp loss vs 512. H2: >=9/12 full coverage, >=3 more than baseline. H3: shuffled <=25%, single cue unique <=25%. No optimization after results.
