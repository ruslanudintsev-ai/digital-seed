# Digital Seed research overview

**Born without knowledge. Learning through life. Growing through experience.** 🌱

[Русская версия](README.ru.md)

**Mission: investigate intelligence that learns from its own experience rather than being pretrained.** We study acquisition, continual memory, self-organization and transfer through local learning and development. Biological mechanisms and evolution are candidate tools, not ends in themselves. This is a research project, not an established intelligent system.

- [Canonical project course (Russian)](docs/RESEARCH-ROADMAP-2026-12-24.ru.md) — mission, lifelong local instance, energy efficiency, milestones and course checks.

- [Research laboratory roles and task template (Russian)](research/agents/README.md).
- [Biology-first methodology](docs/BIOLOGY-FIRST.md) — human biological reference and first validation milestone DS-B001.
- [Research decisions and 11-stage programme (Russian)](docs/RESEARCH-DECISIONS-2026-12-22.ru.md) — consolidated scientific discussion, findings, limits and hypotheses.
- [Fundamental principles](docs/PRINCIPLES.md) and [learning, development and evolution](docs/DEVELOPMENT-AND-EVOLUTION.md).
- [Latest benchmarks and audits](experiments/README.md#latest-benchmarks-and-audits) · [Experiment register](experiments/README.md) — includes negative results.
- [Research foundations](docs/BRAIN-FOUNDATIONS.md), [historical architecture proposal](docs/ARCHITECTURE.md), [earlier experiments](docs/BRAIN-EXPERIMENTS.md), [reproducibility](docs/REPRODUCIBILITY.md).
- [Interactive laboratory](docs/LABORATORY.md), start with `python -m digital_seed.laboratory`; separate from scientific runs.

The biology-first experiments are retained as a research foundation. Current priority: a persistent local instance foundation and controlled checks of learnable environments; evolutionary selection is not yet running. No paid computation without approval; CPU-first on Ryzen 7 5800H, RTX 3060 6 GB and 32 GB RAM.

## Research status — 25 December 2026

The [Transformer control archive](research/MINIGRID-TRANSFORMER-CONTROL-ARCHIVE.ru.md)
and [independent audit](research/POPPER-MINIGRID-TRANSFORMER-CONTROL-RESULT.ru.md)
record 25% fixed and 25.78125% varied at 100k actions per life, versus E020
at 100% on both starts. Four lives on one layout do not establish universal
architectural superiority. E020 and random CPU costs were measured together,
so an equal-CPU comparison remains NOT_RUN.

The [MiniGrid exposure archive](research/MINIGRID-EXPOSURE-SCALE-ARCHIVE.ru.md)
records fixed-start success of 6.25→14.06→68.75→100% at 0/4096/10k/100k
actions per life. At 100k, both starts totalled 256/256 successes and mean
fixed episode length fell from 23.64 to 5.42 steps. POPPER confirmed the
descriptive result and replayed life 41001 in 130.531 s. The 1M endpoint
remains NOT_RUN after BUDGET_STOP. Cross-task transfer and retention remain
untested. DoorKey and full checkpoint work are in progress.

The [R6 plateau A2 audit](experiments/DS-R6-PLATEAU-A2/POPPER.md) supports a 1.039 pp full-history readout gain and a 1.767 pp two-frame gain on eight synthetic test worlds. These are offline diagnostics; noise averaging remains an explanation. [Archive and provenance](experiments/DS-R6-PLATEAU-A2/ARCHIVE.ru.md) describe verification limits and cost.

In the latest [independently audited four-learner comparison](experiments/DS-EXPOSURE-FRONTIER/POPPER.md), eight synthetic test worlds yielded 88.57/83.38/82.35/79.18% for R6/ridge/GRU/Transformer at 100 observations; 91.66/92.11/93.51/93.39% at 10k. R6 had a strong early start in this setup but the diversity target was not met, its fixed rank matches the world latent dimension, and late learning plateaued. General intelligence, energy efficiency and readiness of a personal learner are not established.

### Biological foundation (23 December)

DS-E001–E009 explored spiking, recurrent activity, local plasticity, association and context. They identified interference and unstable retention; general learning has not been demonstrated.

The biology-first programme (DS-B001/B002) now focuses on quantitative cell physiology. The research branch contains:
- 457 human L2/3 recordings from 98 donors as a reference dataset; separate voltage-clamp and morphology evidence.
- Independent numerical replays of published ion-channel and calcium/BK models.
- Comparison of full reconstructed and reduced cell models; explicit distinction between measured membrane geometry and effective electrical load.
- Negative results on sustained firing, post-stimulus recovery and local dendritic response.

[Current DS-B002 report](experiments/DS-B002/REPORT.md) · [Checkpoint](docs/CHECKPOINT-2026-12-23.ru.md).

Biological equivalence, robust memory, continual learning and research novelty are **not established**. The current work is a reproducible scientific investigation; successful software tests alone do not establish biological validity.

License: [Apache 2.0](LICENSE).
