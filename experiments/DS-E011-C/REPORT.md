# DS-E011-C: recurrence, intrinsic dynamics and readout controls

80 exploratory runs, 10 reused pilot seeds, 8 pre-specified configurations, 10,000 observations each. Same 24 rate units and .7 intrinsic relaxation in every condition; recurrence contribution is multiplied by 0 or 1 without removing relaxation, and adaptation and Hebbian updates are independently toggled. Allocated 482 parameters per run; actual plasticity update compute differs. The two centered readout runs subtract a running local mean, adding no learned context ID; no hyperparameter search. All output weights update only on the next observed symbol, after scoring the prediction.

External analyses are NOT part of the learner. Ridge linear predictor fits next observations from the first half and predicts the second half; conditional linear predictor fits separate mappings for each CURRENT sensory symbol (not a hidden context label), increasing readout expressivity and doubling its fitted coefficients. Context decoder uses true hidden labels exclusively in retrospective evaluation, conditioned on current input. The finite history decoder uses last 8 bits and immediate equality features, which encodes transition statistics explicitly, and is not a neural mechanism.

| Recurrence | Adaptation | Hebb | Centered readout | Online accuracy | Offline linear | Offline conditional | Context decoder |
|---|---|---|---|---:|---:|---:|---:|
| no | no | no | no | 49.69% | 47.15% | 70.68% | 80.15% |
| no | yes | no | no | 49.78% | 48.63% | 70.07% | 79.21% |
| yes | no | no | no | 49.65% | 62.47% | 76.22% | 88.78% |
| yes | yes | no | no | 49.85% | 56.14% | 74.51% | 85.63% |
| yes | no | yes | no | 50.30% | 54.11% | 67.66% | 73.73% |
| yes | yes | yes | no | 49.86% | 52.86% | 72.43% | 82.64% |
| yes | yes | no | yes | 49.28% | 56.14% | 74.51% | 85.63% |
| yes | yes | yes | yes | 49.29% | 52.86% | 72.43% | 82.64% |

Main conclusions: intrinsic relaxation accounts for much of the decodable context (80.15% with no recurrent coupling, no adaptation). Fixed random recurrent edges add roughly 8.63pp; in this pilot the tested local Hebb rule reduces context decodability, especially without threshold adaptation (88.78 -> 73.73%). Threshold adaptation helps stabilize mean rate near .23 and reduces recurrent weight change in plastic variant (norm 3.77 -> 3.02), but is not a universal gain. The current online readout fails across all conditions, including centered feature control. The externally fitted conditional predictor can extract substantially more useful next-symbol information than the single linear one; this suggests investigating interactions of current input/history at the output. It is not successful self-organized behavior. Offline 8-bit + transition-feature context decoder is 94.55%, stronger than any hidden network case; context decoding alone can be explained by finite history. n-gram8 online 79.61% (DS-E011-B) also exceeds conditional readout.

No conclusion of learned context categories, retention or generalization. Next a small pre-specified local output-mechanism comparison with multiplicative dendrite-like gating (no externally inferred context), plus matched non-neural feature controls; separate proof of hidden representation beyond finite history. Keep same cell/weight budgets or disclose added coefficients, no external context labels, never feed offline decoder into network. Use new held-out seeds after protocol frozen. DS-E011-C is exploratory, not a new architecture claim.

Reproduce: python experiments/DS-E011-C/recurrent-controls.py experiments/DS-E011-C/recurrent-controls.json
