# DS-CONTEXT-EVIDENCE-GATE

MENDEL/NEURON · preregistration proposal · **DEV NOT_RUN / TEST NOT_RUN**.
Reversible experiment only. No core integration or private state. The
[ABA-v2 audit](../../research/POPPER-DS-CONTEXT-ABA-V2-RESULT.ru.md) records
FAIL for select's primary advantage and noise guardrail, with no established
equivalence. The [council synthesis](../../research/ARGON-MEMORY-COUNCIL.ru.md)
motivates a bounded, causal test of context inference. This proposal follows
the [course](../../docs/RESEARCH-ROADMAP-2026-12-24.ru.md).

## Question and information

Advance adaptation and recall across A → B → A. Does sustained prospective
advantage of an alternate memory improve early adaptation and return compared
with a surprise detector on the same memory substrate? No novelty or general
intelligence claim follows from this test.

Each life has 192 events per segment. Draw a random 2-D direction of norm 1.5,
independent standard normal u,v and outcome noise SD 0.15. A uses w·(u,v),
B uses −w·(u,v). In switch_cue, z has mean ±1.5 (random orientation per life)
and SD 0.6. In switch_ambiguous, z is independent N(0,1) in all segments.
Stationary keeps +w throughout with independent z. Noise has independent z
and y ~ N(0, 2.25 + 0.15²) (second argument is variance), with no switch.
All methods receive identical (u,v,z,1), then y after forecasting. Phase,
seed, index and true coefficients remain with the evaluator. A/B probes
are independent, 64 each, frozen and never used for training.

In ambiguous, the current x has the same distribution under both rules.
At fixed state and x, equally weighted opposite noiseless targets give
mean squared error f(x)² + prediction² ≥ f(x)². History can favor a rule,
but cannot identify an unobserved switch from the current cue. Adaptation
and recall are assessed after feedback. Frozen active and best-stored
probe losses are separate. The latter is an evaluator oracle over whole
probe sets and does not demonstrate automatic retrieval.

## Mechanism and controls

Two persistent ridge slots (active and one saved) plus one fast shadow,
dimension 4, ridge penalty 1. The shadow trains on every event with decay
0.90. Capture all forecasts before y. Realized squared losses become
available only after y; the next prediction uses past evidence. For each
alternate, maintain EMA (0.90) of active minus alternate loss, each loss
clipped at 9. An alternate must exceed 0.15 for eight consecutive EMA
updates. After at least 16 events since the last switch and 16 prior fast updates,
switch to the eligible alternate with highest advantage. Ties favor fast.
Copy its pre-update state, save the old active, reset evidence, then update
the new active and the fast shadow on the current event. Saved state is
frozen until reused or replaced. No raw history is retained.

CUSUM uses the same slots, shadow, predictions, updates and alternate ranking.
Its trigger is clipped cumulative active loss minus 0.20, floored at zero,
threshold 6, with the same 16-event minimum. It does not require alternate
advantage to trigger. This isolates trigger timing at matched substrate cost.
The trigger itself is cheap; shadow training is charged to both methods.
Other controls are the unchanged ABA-v2 select and sign routes, fixed
forgetting 0.98, and a fresh gate started by the evaluator only at return.
The sign route uses z ≥ 0 and can exploit cue information. Fresh is an
external reset control, not a capability of the learner.

## Decision before TEST

For each independent seed, compute early MSE over the first 32 events
of B and return, using predictions made before feedback. Primary contrasts
in switch_ambiguous are CUSUM − gate and forget − gate in both segments,
plus fresh − gate on return. Each must have mean ≥0.15 and lower paired
95% bootstrap bound >0. The increase in best-stored frozen A MSE from
end A to end B must have upper bound ≤0.15. Report active loss separately.
Noise and stationary gate switches per event must each have upper bound
≤0.10. In stationary, the lower bound of forget − gate early MSE must be
≥−0.15 in segments 1 and 2. All conditions are required for support.
Report select/sign contrasts in both switch regimes, especially cue, without
claiming superiority to sign unless its own contrast supports it.
Failure or wide intervals leave the hypothesis unsupported or unresolved.
No grid, threshold adjustment or tuning on the opened ABA-v2 TEST.

Use 5,000 paired bootstrap resamples of independent seeds, seed 314159.
Intervals are marginal, with no joint coverage guarantee. DEV has two
seeds for implementation and resource feasibility only. TEST has 16 new
seeds, paired across methods and regimes. No new-family transfer claim.
Exact lists and constants are in config.json. Changes require a new
registration and fresh TEST seeds.

## Cost and admission

Python 3.11+, standard library, one CPU worker. DEV+TEST ceilings 300 CPU-s,
300 wall-s, 512 MiB combined peak RSS and 1 MiB reachable learner state.
State uses the larger of pickle and recursive object sizes. Every event
checks state; the supervisor polls process usage. Trial predictions,
fast updates and switches are counted. Each method's CPU/wall includes
training, trial work, probes and state diagnostics. Whole-run resources
also include generation, aggregation and supervision. RSS sums process
peaks conservatively; polling may miss transient peaks. Energy NOT_MEASURED.
The resource gate forecasts DEV + 1.25 × DEV × TEST/DEV for time and
1.25 × DEV for memory. It is an estimate, not a guarantee.

An independent POPPER DEV-only receipt must match the exact lock SHA-256.
TEST additionally requires a passing gate bound to the exact DEV result
and a separate POPPER TEST-only receipt matching both lock and exact gate
bytes. Receipt authorship must be checked externally. No receipt is issued
by this proposal. Runs write only to new directories outside the repository.
Partial outputs survive failure.

From the repository root, fixture checks alone are safe to run

```powershell
python -B -m unittest discover -s experiments/DS-CONTEXT-EVIDENCE-GATE -p test_fixture.py -v
```

After independent review, use real receipts and new external paths

```powershell
python -B experiments/DS-CONTEXT-EVIDENCE-GATE/run.py run --scope DEV --receipt C:/local/dev-popper.json --out C:/local/gate-dev
python -B experiments/DS-CONTEXT-EVIDENCE-GATE/run.py gate --dev C:/local/gate-dev/result.json --out C:/local/gate.json
python -B experiments/DS-CONTEXT-EVIDENCE-GATE/run.py run --scope TEST --receipt C:/local/test-popper.json --dev C:/local/gate-dev/result.json --gate C:/local/gate.json --out C:/local/gate-test
```

DEV receipts contain role=POPPER, reviewer, independent=true, decision=PASS,
scope=DEV and registration_sha256. TEST uses scope=TEST and additionally
gate_sha256. The lock covers code, configuration and this protocol.
Legacy controls are copied from ABA-v2 learner.py, SHA-256
5cd5dd05ad506e286f5182beab8e14d0716519aff83b335a6b1c0a2d1de01eea.
No experiment results or integration authorization are implied.
