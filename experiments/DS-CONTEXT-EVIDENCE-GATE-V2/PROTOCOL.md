# DS-CONTEXT-EVIDENCE-GATE-V2

MENDEL/NEURON preregistration · DEV NOT_RUN / TEST NOT_RUN.
Capability under test is adaptation and reuse of bounded memory in A → B → A.
This is a reversible synthetic experiment, with no core integration, private
state, pretrained learner or claim of novelty or general intelligence.
The [V1 POPPER review](../../research/POPPER-DS-CONTEXT-EVIDENCE-GATE-PREREG.ru.md)
returned REVISE. V1 and its lock remain unchanged.

## Changes from V1

- Both detectors rank eligible alternatives by EMA advantage, falling back to
  all available alternatives when none is eligible. Fast wins ties. Only the
  trigger differs. A literal simultaneous-trigger fixture covers conflicting
  eligibility and advantage ranks.
- Replace oracle-best retention with absolute frozen A quality for active at
  end A and the actual saved slot at end B. Missing saved makes support fail.
- Add saved_off, a conditional intervention at return, with the same prefix,
  storage, forecasts, evidence computation and fast updates as gate. It
  prevents selecting the saved slot from that point onward. Its active bank
  and fast shadow are preserved, including any information already in them.
  Compare return against saved_off and fresh. Record selection events,
  prediction source counts and return delay.
- Separate the first forecast from forecasts after feedback. Drop the
  V1 select control and retain sign as a cue comparator. Use fresh, disjoint
  DEV and TEST seeds and a new exact lock with separately scoped receipts.

## Information and worlds

Each life has 192 events per phase. Draw a random 2-D direction w of norm
1.5, independent standard normal u,v and outcome noise SD 0.15. A uses
w·(u,v), B uses its negative, return uses A. In switch_cue, z has mean
±1.5 with random orientation per life and SD 0.6. In switch_ambiguous,
z is independent N(0,1) in all phases. Stationary keeps +w and independent
z. Noise has independent z and y ~ N(0, 2.25 + 0.15²), with the second
argument denoting variance. Independent frozen A/B probes have 64 samples
each and never enter training. All methods see the same events, only
(u,v,z,1) before prediction and y afterward. Phase, index, seed and w
remain evaluator-only. Fresh is explicitly reset by the evaluator at return.

The ambiguous current observation cannot identify an unobserved switch.
History can favor a rule, but at fixed state and x, equally weighted opposite
noiseless targets yield mean squared loss f(x)² + prediction². The first
forecast and cue-regime results are descriptive. Primary adaptation scores
use events 2–32 after each boundary, with feedback available after event 1.
No frozen active recall requirement is imposed. Cue comparisons do not
establish a learned cue-routing mechanism.

## Fixed mechanism

Two ridge slots (active and saved) and one fast shadow, dimension 4,
penalty 1. Active updates with decay 1 and fast with decay 0.90. Capture
forecasts before feedback. Clip each squared loss at 9. For each alternative
maintain EMA advantage with decay 0.90. Eligibility requires advantage
greater than 0.15 for eight consecutive EMA updates. Rank eligible banks
by advantage, or all available banks if none is eligible. A gate trigger
requires eligibility. CUSUM accumulates clipped active loss minus 0.20,
floored at zero and capped at 6, and triggers at 6. Both require 16 events
since switching and 16 prior fast updates. Promote the selected pre-update
bank, save the old active, reset evidence and update active and fast on
the current event. Saved is frozen until replaced. Saved_off disables
saved eligibility and selection at return, while still computing its
forecast and evidence. Sign uses the unchanged ABA-v2 route z ≥ 0;
forget uses ridge decay 0.98. No raw history is retained by the learner.

An event source denotes the bank most recently promoted into active,
which subsequently receives updates. Events are logged after feedback
with 1-based phase-local indices. first_saved_prediction is the first
1-based prediction index whose active bank was last promoted from saved,
or null if absent. It can be 1 if inherited from the prior phase.
first_saved_after_event records a promotion, including one after the last
scored prediction. Null is censored, not zero delay. Source labels alone
do not identify an A memory. The absolute saved A probe and saved_off
contrast constrain interpretation. The intervention identifies the
incremental effect of saved-slot access conditional on the shared
pre-return history, including downstream changes in switching. It cannot
remove A information already in active or fast, or establish that every
gain comes from a particular historical bank.

## Decision

Use independent seeds as paired units and 5,000 bootstrap resamples with
seed 314159. Intervals are marginal, without joint coverage. In
switch_ambiguous require mean control minus gate ≥ 0.15 and lower bound > 0
for CUSUM and forget in both B and return, and saved_off and fresh at return.
Require upper bounds ≤ 0.1725 (noise variance 0.0225 plus tolerance 0.15)
for active frozen A at end A and saved frozen A at end B. Missing saved
in any seed fails this criterion. Require upper bounds on gate switch
rate ≤ 0.10 in noise and stationary. In stationary, lower bounds on
forget minus gate after-feedback MSE must be ≥ −0.15 in B and return.
All conditions are required for support. Otherwise report unsupported
or unresolved, including missing banks and wide intervals. Report all
methods, first and after-feedback errors, and cue contrasts descriptively.
No inference of new-family transfer or novelty. No tuning on opened TEST
or on the opened ABA-v2 TEST. Thresholds are fixed proposals, not measured
effects. A failed test does not authorize integration or retuning.

## Cost and admission

Python 3.11+, standard library, one CPU worker. Combined DEV+TEST ceilings
are 300 CPU-s, 300 wall-s, 512 MiB peak RSS and 1 MiB learner state.
State size is the larger of pickle and recursive object sizes, checked
per event. Count fast updates, trial predictions, switches and state sizes.
Method time includes probes and diagnostics; whole-run resources include
generation, aggregation and supervision. RSS polling can miss transient
peaks. Energy NOT_MEASURED. Equal-budget saved_off retains the same
maximum bank capacity and forecast/update operations per event; actual
costs and differing switch counts are reported. Fresh has less training
experience by design.

DEV has two seeds for implementation and resource feasibility only.
TEST has 16 fresh seeds. Exact constants and lists are in config.json.
The gate forecasts DEV + 1.25 × DEV × TEST/DEV for time and 1.25 × DEV
for memory. It is an estimate. Independent POPPER DEV-only PASS receipt
must match exact lock SHA-256. TEST additionally requires a passing gate
bound to exact DEV evidence and a separate POPPER TEST-only PASS receipt
matching the lock and exact gate bytes. Verify receipt authorship externally.
No receipt is issued here. Outputs must use new paths outside the repository.
Partial outputs survive failure.

Only literal fixture checks are authorized for this registration work.

```powershell
python -B -m unittest discover -s experiments/DS-CONTEXT-EVIDENCE-GATE-V2 -p test_fixture.py -v
```

After independent review, the registered commands are

```powershell
python -B experiments/DS-CONTEXT-EVIDENCE-GATE-V2/run.py run --scope DEV --receipt C:/local/dev-popper.json --out C:/local/gate-v2-dev
python -B experiments/DS-CONTEXT-EVIDENCE-GATE-V2/run.py gate --dev C:/local/gate-v2-dev/result.json --out C:/local/gate-v2.json
python -B experiments/DS-CONTEXT-EVIDENCE-GATE-V2/run.py run --scope TEST --receipt C:/local/test-popper.json --dev C:/local/gate-v2-dev/result.json --gate C:/local/gate-v2.json --out C:/local/gate-v2-test
```

DEV receipt fields are role=POPPER, reviewer, independent=true,
decision=PASS, scope=DEV and registration_sha256. TEST uses scope=TEST
and additionally gate_sha256. The lock covers code, configuration and this
protocol. The next step is independent preregistration review.
