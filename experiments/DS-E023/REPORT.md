# DS-E023 results

**Protocol criterion PASS. STOP before core integration.** Independent POPPER review pending.

The 12 worlds gave 100% held-out prediction and 100% frozen goal A/B/A selection. Exact transition table and no-action control each gave 25%, as did fresh and reward-only Q selection. Shuffled prediction 47.92%, goal B 51.39%. Unrelated history goal B 20.37%. Paired factor minus shuffled prediction +52.08 pp, bootstrap 95% [41.67, 62.50]. Factor minus fresh goal B +75 pp [75,75]. Oracle 100%, uniform chance 25%.

The factor learner has a supplied modular composition rule and anchor coordinates. The environment matches this prior exactly. The model learns only observed anchor outcomes. Selection explicitly maximizes predicted target probability. The ordinary table cannot generalize unseen keys. A table of anchor counts with the same composition rule is the factor learner itself. No advantage over an equally structured table is established. Q receives identical observations but uses only zero scalar rewards, so this comparison cannot establish superiority over reward-based learning with informative feedback. No multi-step planning, causal abstraction or general intelligence is established.

80 observations per warm model. Mean serialized state 295 bytes for factor and exact table, 193 no-action, 205 Q. Synthetic checkpoint disk round trips and frozen-state checks passed. CPU 2.96875 s (see exact results.json), wall and traced Python allocation recorded there. Peak traced allocation excludes native process memory. Energy NOT_MEASURED. No per-model timing or peak RSS measured.

Reproduce with python -B experiments/DS-E023/experiment.py --self-test and python -B experiments/DS-E023/experiment.py --run. The latter rewrites results.json. Run python -B experiments/DS-E023/test_experiment.py for checks.

Next: independent POPPER audit if this result is used for a scientific decision. Stop tuning this synthetic family. Any next experiment needs a separate protocol testing a less privileged structural prior against an equally structured baseline.
