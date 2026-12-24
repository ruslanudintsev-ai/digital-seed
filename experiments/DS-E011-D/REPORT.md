# DS-E011-D: local input-state interaction at the output

140 exploratory runs (14 conditions, 10 reused pilot seeds), retaining the same 24 rate units, .7 relaxation, 482 allocated parameters and output mismatch update. Explicitly engineered sensory-state multiplication is a diagnostic abstraction, not an emergent dendritic mechanism: the current sensory bit sets the sign of each input to the output units. No hidden context label, no replay, no increase in learned weights. Four features: raw rate, centered rate, centered rate times signed current input, raw rate times signed current input. The multiplication is task-inspired, so it must not be treated as autonomous discovery of the transition rule.

| Recurrence / Hebb (adaptation on) | Linear | Centered | Centered product | Raw-rate product |
|---|---:|---:|---:|---:|
| off / off | 49.78% | 49.23% | 51.24% | 65.08% |
| on / off | 49.85% | 49.28% | 51.56% | 65.15% |
| on / on | 49.86% | 49.29% | 51.57% | 65.05% |

No-adaptation fixed recurrent control: 49.65% linear vs 51.77% centered product. Raw product raises online accuracy by ~15.3pp over linear but gives virtually identical result without recurrence (65.08%) or with plastic weights (65.05%); last-half accuracy 62.79-62.98%, lower than overall. Log loss .628 for raw product vs .676 for linear. Thus the engineered interaction helps prediction, but neither network recurrence nor Hebbian plasticity is shown necessary for that gain. Simple prior n-gram2 73.71% and n-gram8 79.61% remain better. The raw product may be exploiting current-symbol sign and slow output adaptation, not learning stable representations.

Next use an output-only control driven by the current symbol with no reservoir, and controlled fixed history filters; compare fresh seeds and nonbinary symbol tasks before further complexity. A local dendritic-like gate should be generated from generic local activity and tested on multiple input statistics, not encode a handcrafted solution for same/switch. No biological fidelity, generalization or novelty claim. No accepted core changes.

Reproduce: python experiments/DS-E011-D/local-output-interaction.py experiments/DS-E011-D/local-output-interaction.json
