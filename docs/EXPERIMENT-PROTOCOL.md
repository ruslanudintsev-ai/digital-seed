# Experimental protocol v0.1 — proposed, not preregistered yet

## Research question

Does interaction-only learning from an empty learned state produce measurable acquisition, transfer and retention beyond matched simple baselines? A negative result is meaningful.

## Controlled tasks

- A: 8–16 randomly assigned nonce stimuli and action labels; mapping is regenerated per seed. Evaluate independent occurrences of learned associations, not impossible prediction of unseen arbitrary mappings.
- B: two latent attributes, multiple objects, deliberately withheld attribute combinations. No latent IDs exposed.
- C: compositional commands; withhold entire operator × primitive combinations, not random rows. Observe examples; no learner access to semantics/parser.
- D: reversal and conflicting feedback; introduce new tasks then revisit earlier ones; measure correction and unrelated retention.
- E: active choice of queries vs passive stream under the same action/feedback budget.

Teacher is deterministic, external, and records interactions. Human chat is exploratory; evaluate controlled tasks separately. Use randomized symbol permutations, counterbalanced distractors, heldout generator seeds and combination splits. Training/dev/test separated. Within a run heldout probes share its learned mapping but not example rows; separate runs have fresh mappings. Never reveal answers or rewards during frozen probes. Dev seeds may guide design; lock code/config/thresholds before independent test seeds. Test once per locked experiment; later changes are new registered experiments.

## Controls

Uniform random over identical available action labels (declare chance per task), majority/recency, exact dictionary, byte n-gram/nearest memory, small random-init byte GRU, and proposed learner. Equal observations and feedback budget; same computational and memory ceilings with actual usage reported. Ablations: memory off, shuffled rewards, replay off, query policy replaced by random. If memory budget cannot be meaningfully matched, disclose tradeoff and interpret accordingly. No pretrained teacher or judge. Oracle available only for evaluator sanity checking.

## Proposed quantitative gates

Thresholds below are design targets, not observed facts or promises. Freeze on dev data before testing; H1 is the primary gate, others are exploratory until independently registered with multiplicity control.

| ID | Hypothesis | Proposed falsifiable criterion |
|---|---|---|
| H1 | Associative acquisition | ≥80% balanced accuracy on independent heldout presentations of learned mappings within 1,000 feedback turns, ≥20 percentage points above random, paired 95% bootstrap CI across seeds excludes zero. Compare dictionary as sanity check; matching it does not demonstrate novelty. |
| H2 | Composition / concept reuse | ≥70% exact match on withheld combinations and ≥15 pp above exact retrieval baseline; failure means evidence of memorization rather than composition. |
| H3 | Retention | ≥10 pp improvement over no replay/memory-off, ≤10 pp average old-task forgetting, and ≤5 pp new-task penalty, under matched caps. |
| H4 | Correction | ≥80% on 20 frozen corrected probes within ten corrective events, unrelated-task drop ≤10 pp. |
| H5 | Active queries | ≥20% fewer feedback interactions to the same ≥80% criterion vs passive/random, including query costs. |
| H6 | Energy | ≥20% fewer measured joules per correct heldout response vs tiny neural baseline at accuracy within five pp. No meter → unavailable rather than estimated savings. |

## Reproducibility and lifecycle records

For new runs apply the laboratory's [three existing-record practices](../research/agents/README.md#воспроизводимость-каждого-нового-эксперимента-практики-olmo): lock the run passport (code/config/environment seeds and regeneration instructions) before held-out evaluation; record life checkpoints and validate exact restart on synthetic copies when continuity is claimed; report full cost and quality jointly, including unreached targets. No private learner state in Git. No additional approval stage. Historical runs remain as recorded; missing evidence is a limitation, not retroactive success.

## Measurement

At turns 0, 100, 250, 500, 1,000 and 2,000: frozen-clone exact match, balanced accuracy, success/reward, regret where optimum is defined, prequential accuracy (predict → score → learn), learning curve area, time/turns to criterion, forgetting (max historical accuracy on task j minus final accuracy), backward transfer (final minus first post-task accuracy), correction latency, abstention/coverage and Brier score for distributions. Hash learner state before/after each frozen probe; no change allowed. Record seed-wise raw metrics and median, paired intervals; include failed/time-out and OOM runs. Treat seed, not individual turn, as independent unit. No H2–H6 confirmatory claims without preregistration and Holm adjustment where applicable.

## Resources

CPU-first on Ryzen-class laptop, 32 GB RAM, optional RTX 3060 6 GB. Proposed safety limits: 24 GiB RSS, 5 GiB VRAM, 2 hours per run, initial 10 prespecified paired test seeds; can pilot on 2 separate development seeds before locking. Stop on resource failure; do not drop unsuccessful runs. Count peak CPU/RAM/VRAM, wall time, energy where directly metered and record hardware, meter and sampling. GPU power integration covers GPU only; system energy requires wall meter, do not compare incompatible scopes. Zero paid compute.

## Results status

No experiments have been conducted. Record every result in [the experiment register](../experiments/README.md). At this stage no scientific claim has been verified by Digital Seed.
