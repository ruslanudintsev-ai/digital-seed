# Digital Seed research overview

[Русская версия](README.ru.md)

**Current direction: biology-first development of an initially untrained artificial nervous system.** We investigate whether functional learning, memory and generalization can arise from local biologically motivated processes, without preloaded semantic knowledge or a language model. This is a scientific simulation project, not an established intelligent system.

- [Biology-first methodology](docs/BIOLOGY-FIRST.md) — human biological reference and first validation milestone DS-B001.
- [Research decisions and 11-stage programme (Russian)](docs/RESEARCH-DECISIONS-2026-12-22.ru.md) — consolidated scientific discussion, findings, limits and hypotheses.
- [Fundamental principles](docs/PRINCIPLES.md) and [learning, development and evolution](docs/DEVELOPMENT-AND-EVOLUTION.md).
- [Experiment register](experiments/README.md) — previous experimental evidence, including negative results.
- [Research foundations](docs/BRAIN-FOUNDATIONS.md), [historical architecture proposal](docs/ARCHITECTURE.md), [earlier experiments](docs/BRAIN-EXPERIMENTS.md), [reproducibility](docs/REPRODUCIBILITY.md).
- [Interactive laboratory](docs/LABORATORY.md), start with `python -m digital_seed.laboratory`; separate from scientific runs.

First validate individual mechanisms and their interactions against biological observations, then observe emergent abilities. Evolutionary selection is deferred. No paid computation without approval; CPU-first on Ryzen 7 5800H, RTX 3060 6 GB and 32 GB RAM.

## Research status — 23 December 2026

DS-E001–E009 explored spiking, recurrent activity, local plasticity, association and context. They identified interference and unstable retention; general learning has not been demonstrated.

The biology-first programme (DS-B001/B002) now focuses on quantitative cell physiology. The research branch contains:
- 457 human L2/3 recordings from 98 donors as a reference dataset; separate voltage-clamp and morphology evidence.
- Independent numerical replays of published ion-channel and calcium/BK models.
- Comparison of full reconstructed and reduced cell models; explicit distinction between measured membrane geometry and effective electrical load.
- Negative results on sustained firing, post-stimulus recovery and local dendritic response.

[Current DS-B002 report](experiments/DS-B002/REPORT.md) · [Checkpoint](docs/CHECKPOINT-2026-12-23.ru.md).

Biological equivalence, robust memory, continual learning and research novelty are **not established**. The current work is a reproducible scientific investigation; successful software tests alone do not establish biological validity.

License: [Apache 2.0](LICENSE).
