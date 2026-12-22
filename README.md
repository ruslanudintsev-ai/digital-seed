# Digital Seed 🌱

[Русская версия](README.ru.md)

**Open research proposal — Phase 0, architectural review. No implementation or experimental results yet.**

Can an artificial learner acquire useful, persistent knowledge from a genuinely empty learned state through interaction and its own experience? Digital Seed investigates this question under strict, reproducible constraints, beginning with a text chat and a small controlled textual environment.

## Research contract

- No pretrained models, embeddings, learned tokenizers, dictionaries, external retrieval, or preloaded world/language facts in the learner.
- All learned state starts empty or randomly initialized. Generic byte encoding, learning rules and a documented interaction protocol are explicit inductive biases, not acquired knowledge.
- The learner updates only from experience after launch; prediction precedes feedback and learning.
- Investigate associations, concepts, memory, correction, retention, transfer and active learning rather than assume intelligence emerges.
- Safety, bounded compute, transparent logs, repeatability, and publication of failures are mandatory.
- Human chat is the initial interface; controlled synthetic text interaction is the scientific measurement environment. Neither proves real-world semantic understanding.

## Proposed first experiment

A small learner with online association estimates and bounded episodic memory competes against random, frequency, retrieval and a tiny randomly initialized neural baseline. It receives arbitrary symbols, proposes replies, receives independently scored feedback and learns. We test new combinations, corrections and retention only after establishing basic acquisition.

CPU-first on a consumer laptop (RTX 3060 6 GB, 32 GB RAM); optional GPU for a small neural baseline. No paid compute without explicit approval. No autonomous external actions.

## Documents

- [Research background and precedents](docs/LITERATURE.md)
- [Proposed minimal architecture](docs/ARCHITECTURE.md)
- [Hypotheses, protocol and evaluation](docs/EXPERIMENT-PROTOCOL.md)
- [Reproducibility and safety](docs/REPRODUCIBILITY.md)
- [Experiment register — currently empty](experiments/README.md)

## Milestones

1. Phase 0: literature, definitions, falsifiable hypotheses and architecture review (current).
2. Phase 1: after approval, minimal deterministic text environment, interaction loop and matched baselines.
3. Phase 2: controlled correction, retention and compositional transfer.
4. Phase 3: only if justified by the evidence, more open-ended human chat and richer environments.

This is not a claim of AGI, consciousness, or a novel learning algorithm. The intended contribution is an empirical comparison under a strict, auditably interaction-only regime. Architecture and experiment thresholds are proposals, not established results.

License: [Apache License 2.0](LICENSE).
