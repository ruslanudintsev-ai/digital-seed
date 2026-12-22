# Brain-inspired experimental program v0.2 — proposal, not approved

No experiments have been conducted under this protocol. The earlier text protocol is a historical control, not the development roadmap. The initial problem is functional neural computation, not natural-language output.

## Environment and controls

External deterministic simulator sends generic timestamped channel/amplitude events and accepts bounded actions through a typed interface. Its latent states and evaluator are inaccessible to the learner. Begin with procedural nonlinguistic signals: pulses, noisy patterns, delays, simultaneous competing streams, and contingent action outcomes. Per seed randomize mappings and code assignments. No language parser, labels or task-specific semantic features in the learner. A future text adapter converts UTF-8 into events but provides no selected answer, language knowledge or trained embedding.

Baselines: random action at specified cardinality; feedforward/rate network; fixed random recurrent reservoir with identical readout budget; SORN reference; exact retrieval as a negative generalization control; later online gradient/e-prop baseline explicitly separated from local learning. Factorial ablations: plasticity off, homeostasis off, recurrence off, eligibility decay removed, reward shuffled, spontaneous activity off, no replay, structural changes off, attention uniform. Same observations, task budgets, initialization policy, memory caps and evaluator. Compare algorithm and hardware separately. No learned embeddings, pretrained model, external knowledge or LLM judge.

## Ordered gates

Targets are proposed, not measured. Lock architecture, development seed policy, test seeds, numerical tolerances, primary hypothesis and thresholds before exposing test results. Use 10 paired independent test seeds after development runs. Report all seeds, median and dispersion, paired differences and intervals; do not silently tune on held-out outcomes.

| Gate | Hypothesis and procedure | Proposed criterion and disconfirmation |
|---|---|---|
| G0 | Reference neuron and synapse dynamics can be reproduced and replayed | Analytic or independently simulated cases: integrate/leak, threshold/reset/refractory, delay, excitatory/inhibitory sign, positive/negative timing update, eligibility decay; numerical tolerances registered with time step. Identical seed/log checkpoints replay deterministically on same environment; no preloaded factual state. Fail any required invariant → do not scale. |
| G1 | Homeostasis and balanced inhibition prevent unstable activity during plastic learning | Neutral, sparse, bursty, noisy and silent streams, up to 1M ticks; no NaN, unbounded weights, or event explosion. Proposed neutral median excitatory rate 1–10 Hz, <5% dead/runaway units under specified active stimulus, ≤1% clipped weights. Silence can legitimately be inactive. Compare no-homeostasis, fixed and no-plasticity controls. Do not treat firing distribution alone as intelligence. |
| G2 | Local plasticity produces functional learning, not merely activity | Four arbitrary action ports (chance 25%), action before feedback, independently randomized cue–action mappings; frozen novel trajectories of learned mapping. ≥80% accuracy within 1,000 episodes and ≥20 pp gain over matched fixed reservoir with paired interval excluding zero is a proposed demanding target. Compare simple associative control as well. |
| G3 | Internal memory and eligibility traces bridge time between events | Cue→delay→action with distractors; reward delays 0, 0.1, 0.5, 1, 2 simulated seconds. Compare no-recurrence, zero trace and shuffled modulation; ≥10 pp gain at preregistered 0.5s delay. A trace can bridge a specific task without demonstrating general reasoning. |
| G4 | Consolidation and bounded structural changes improve retention, not just new-task accuracy | Learn A then B, reverse contingencies, freeze and retest A. ≤10 pp mean old-task forgetting, ≥10 pp retention benefit vs no replay, ≤5 pp new-task penalty; report correction latency and negative transfer. Separately test prune/grow against fixed count with equal resource caps. |
| G5 | Learned selective processing and invariant representations support generalization | Competing streams with nuisance variations and held-out object/attribute combinations; category scores derive from frozen evaluator probe. ≥70% heldout transfer, ≥15 pp above exact memorization. Add paired sensor/text aliases only after nonlinguistic tests; same core learns both, no adapter classification. Compare uniform gain and feature/label leakage controls. |
| G6 | Sparse/event-driven computation reduces resource use at matched capability | Match accuracy within 5 pp; aim ≥20% reduction in metered joules/correct action and J to learning criterion relative to declared rate-model baseline on same system. Measure absolute performance, latency, throughput, memory and actual synaptic ops. If energy unavailable, report N/A, not inferred energy savings. |

G0 and G1 are prerequisite validation; G2 is primary learning hypothesis. G3–G6 need separate registration and multiple-comparison control if confirmatory. A failure can reject the proposed mechanism, require revising the abstraction, or indicate insufficient power; report that distinction rather than claim intelligence.

## Reproducibility and energy

Use paired streams and held-out generator seeds, split entire combinations, independent frozen evaluator, no feedback or state changes in probes; hash state before/after. Prequential outcome and performance curves, reward, sample efficiency, retention, correction latency, generalization, firing rates, weights, active synapses, activity distributions and resource use. Keep immutable raw synthetic event logs, configurations, dependency versions, commit, seed and state hashes, failures, timings and deviations. Human chat is exploratory evidence only.

Use [NeuroBench (2025)](https://doi.org/10.1038/s41467-025-56739-4) principles: report algorithmic operation/footprint metrics separately from hardware latency and actual energy. Meter entire CPU/GPU system with a wall meter if available; GPU NVML component joules are not directly comparable with CPU whole-system energy. Specify sampling, idle, warmup, total and incremental scope; note preprocessing, data transfer, checkpoint and background costs. Simulated time is not wall time.

## Resource envelope and sequencing

Ryzen 7 5800H, 32 GB RAM, RTX 3060 6 GB. CPU-first; neuron count and fanout follow scientific requirements and measured resource profiles. The example below illustrates storage arithmetic only, not a prescribed model size. Illustrative storage: 1024×32 outgoing synapses ×24 raw bytes ≈0.75 MiB, excluding buffers, object overhead and logs; not a hardware performance measurement. Use sparse representations and deterministic reference ordering first. 1 ms reference tick is simulated time; event-driven optimization requires parity tests. Caps: 24 GiB RSS, 5 GiB VRAM, at most 2 h/run and explicit stop on limit. No paid compute. Existing scientific simulator (e.g. Brian 2) may provide independent reference; no toolchain or implementation until approval.

## Model and mechanism selection gate

Before G0, register the comparison of single cell/synapse models described in [NEURON-MODEL-STUDY.md](NEURON-MODEL-STUDY.md). No fixed neuron count or predetermined winning model. Independently assess each mechanism, including optional glia-inspired hypotheses. Owner approval required before implementation.

## Safety

Isolated learner process with no network or arbitrary external tools, only bounded input/action events and private checkpoint; no self-modification or increase in resource limits. Explicit external feedback distinct from ordinary inputs. Abort excessive activity, unexpected resource use, invalid weights or event bursts and record failures. No private chat data in public repository.
