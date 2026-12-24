# DS-E011-B: exploratory local recurrent rate-network pilot

24 units (2 sensory, 20 recurrent, 2 predictive); simplified rate abstraction with signed weights, NOT a biophysical cell or SNN. Compare recurrence off (also removes intrinsic rate relaxation), frozen random recurrence, and recurrent/input centered Hebbian plasticity with local synaptic decay. All three have adaptive thresholds and readout updates with the next sensory observation available only after prediction. Output mismatch is an explicit local predictive-learning objective, not a context label. Hyperparameters exploratory, not calibrated; no tuning/search. All three allocated 482 weights/biases and 60 internal states, but recurrence-off uses fewer operations. This is not yet a strictly equal-compute comparison.

10 paired seeds reused from DS-E011-A (development only), 10,000 observations each, 30 network runs. Compare purely statistical online n-grams including up to 8 previous observations; n-gram storage differs and is reported. Evaluate every transition prequentially. Additionally estimate context decodability from the 20 hidden rates: ridge readout fit on first half, tested on second half, separately for each current observed symbol to control direct symbol information. Labels are used ONLY by evaluator after simulation, never by the learner. This decoder is not a mechanism of the network.

| Mode | Next-symbol accuracy | Context balanced decoder | Mean absolute context-specific rate difference |
|---|---:|---:|---:|
| Recurrence off | 58.72% | 50.62% | .00028 |
| Fixed recurrence | 49.85% | 85.64% | .02602 |
| Local plasticity | 49.85% | 82.65% | .02753 |
| n-gram 1 | 52.80% | not measured | - |
| n-gram 2 | 73.71% | not measured | - |
| n-gram 4 | 79.15% | not measured | - |
| n-gram 8 | 79.61% | not measured | - |

The proposed network fails the primary behavioral task: local plasticity does not improve predictions or context decodability versus fixed recurrence, and the simpler statistical controls substantially outperform it. A temporal signal associated with context exists in recurrent rates (even with frozen random weights); this does not prove learned context categories, stable assemblies, memory retention, or a biological mechanism. Adaptive thresholds are active even in fixed recurrence, so not completely static. Readout can fail to exploit nonlinear temporal features. Epoch halves and switch-window statistics are exploratory and do not constitute a separate retention probe; overlapping switch windows can double count observations. No oracle or B/C budget claim yet.

Next isolate intrinsic relaxation versus recurrence (same relaxation in both), remove adaptation separately, evaluate decoder on untrained dynamics/held-out streams, and test whether a local predictive readout can exploit the representation. Compare to finite-history controls, conditional on current symbol and immediate transitions; a high offline decoder score by itself is insufficient. Freeze a new protocol before independent seeds. Do not optimize merely to match the Bayesian reference. See docs/RELATED-RESEARCH-2026-12-23.ru.md: LCNet, TACOS and PFC-MD studies already demonstrate task-free/context-related learning under different assumptions.

Reproduce: python experiments/DS-E011-B/local-recurrent-pilot.py experiments/DS-E011-B/local-recurrent-pilot.json
