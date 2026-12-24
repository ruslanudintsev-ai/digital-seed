# DS-LIFE006 — independent POPPER audit

**PASS for reproducibility of the gate. Gate FAIL / STOP remains in force.**
The audit advances the reliability of the temporal-signal feasibility decision.
It tests the preregistered threshold and exact causal oracle against an
independent standard-library implementation on the four specified dev worlds.
No learner capability or population effect is established.

## Provenance and scope

- `f326ed7062874baa098e5ec276ec871eb35dfcb8` is the direct parent of
  `1ac11d1b7a0cd67c8ba156149c70633045581c68`. Their commit times are
  00:04:14 and 00:05:02 +05:00 on 2026-12-25. The latter adds results and
  report and updates the roadmap. The prior independent protocol review is
  `f7412f4`, the parent of the preregistration.
- The manifest and locked protocol, generator/evaluator and test hashes match
  the files. The manifest SHA-256 is
  `f21231b865e2c6ed0fdb1d4f0173b536ab11d52f641c686a810930f8415f9cac`.
  All four independently generated probe hashes match results.json.
- Only seeds 910001–910004 appear in the gate and this reproduction. The
  preregistered code is evaluator-only. The results commit changes no
  candidate or core. No test seeds, candidate, core, private state or paid
  compute were used in this audit. Git establishes recorded content and order,
  not the absence of unrecorded runs by others.

## Independent calculation

Python 3.12.10, separate temporary implementation, no import of gate.py and no
write to results. SHA-256 of UTF-8 decimal seed and stream label separated by
a colon seeds independent RNGs. For each world the structure stream draws
two 5×5 row-normalized Gamma(0.3,1) matrices, then five Beta(0.4,0.4)
emissions. The four labels are structure-v1, C-input-v1, C-state-v1 and
C-emission-v1. The initial state is uniform, then each event draws x, a
transition, and an emission using the separate streams. The same 134 pairs
are used for all forecasts. Only positions 6–133 are scored.

With row-vector belief b, transition T[x] and emission vector e, predict
q=bT[x], p=q·e. After observing y, normalize q multiplied by the likelihood
of y. The full filter begins uniform and uses only revealed outcomes.
For the no-history forecast, advance the uniform initial marginal once per
preceding position with M=(T[0]+T[1])/2, then apply current T[x] and e.
This is exact for independent fair inputs and the specified initial law.
For the six-pair forecast start at the marginal before position t−6,
condition on pairs t−6 through t−1, and predict using x at t. Repeat with a
uniform window prior as the sensitivity diagnostic. No current or future y
enters a prediction.

Score each r against the full-filter probability p using
`−p log2(r) − (1−p) log2(1−r)`. Average over 128 positions per world,
then equally over four worlds. Independent values below are bits per event.

| Seed | No history | Six | Full | Gain no history − six |
|---|---:|---:|---:|---:|
| 910001 | 0.767847024623 | 0.723490953410 | 0.723490488146 | 0.044356071212 |
| 910002 | 0.939533177791 | 0.934205443945 | 0.934204427964 | 0.005327733846 |
| 910003 | 0.940237359942 | 0.907910118309 | 0.907898169526 | 0.032327241634 |
| 910004 | 0.914555534328 | 0.892350095774 | 0.892334405789 | 0.022205438554 |
| Mean | 0.890543274171 | 0.864489152860 | 0.864481872856 | 0.026054121311 |

All four gains and diagnostic losses reproduce to the displayed precision.
Mean six−full is 0.000007280003 bits. Mean uniform−six is 0.000001381239
bits. Four of four gains are positive, but 0.026054121311 < 0.03. The
conjunctive gate fails. **STOP the tree pilot under this protocol.**

## Interpretation and limits

The earlier proposal allowed a constant comparison and the prior POPPER
review required position- and input-conditioning. The gate resolves that
ambiguity with the exact unconditional position marginal. The uniform
six-window initialization is a sensitivity check, not the exact marginal
except at the initial boundary or when the marginal happens to be uniform.
The small signed uniform−six differences can vary along sampled prefixes.

There is one sampled C path per generated HMM world. Conditional expected
loss integrates over the next outcome given each observed prefix, while
the prefixes themselves are sampled and serially dependent. The four
worlds and their positions do not establish a population effect or
independent event-level uncertainty. The oracle knows generator parameters,
so the gain does not demonstrate learning, transfer, candidate superiority
or novelty. A new environment or threshold requires a separate registration.

The independent calculation reported 0.0625 process CPU seconds at the
available timer resolution. Energy NOT_MEASURED. No result files were
overwritten. The audit is bounded to the requested gate.
