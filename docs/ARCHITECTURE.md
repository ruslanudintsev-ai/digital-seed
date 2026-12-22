# Digital Seed — architecture proposal v0.2 (historical baseline)

**Current methodology supersedes this proposal: [Biology-first](BIOLOGY-FIRST.md).** The existing implementation is an experimental baseline, not a final design.

**Current research: local experiments are authorized; major new directions, paid resources and irreversible actions require owner approval.** Updated scope: [neuron model and mechanism study](NEURON-MODEL-STUDY.md). No neuronal model or number of neurons is predetermined. This replaces the previous text-first architecture. The human nervous system is the research reference. The exact-pair demo in draft PR #2 is an exploratory negative/control baseline only; do not develop it as the target architecture. The v0.1 proposal and its history remain available in Git.

## Fundamental research principle

[Fundamental principles and review checklist (EN/RU)](PRINCIPLES.md) govern current work.

Complex functional behavior must, where possible, arise from the interaction and adaptation of elementary mechanisms, rather than from hard-coded algorithms for the desired intelligent behavior. Declare all inductive priors, distinguish built-in properties from acquired changes, use independent controls, and publish negative results. The first experiment was strictly a single-neuron comparison, not a learning demonstration. [DS-E001 protocol](../experiments/DS-E001-PROTOCOL.md) is complete. The six-stage sequence is recorded in the [experiment register](../experiments/README.md).

## Scientific objective

Investigate whether initially untrained, plastic neural circuits acquire useful internal representations, memories, behavioral adaptation and abstraction through their own interaction with a controlled environment. The architecture must be independent of language or input format. No pretrained weights, hand-authored semantic memories, language parser, learned tokenizer, external knowledge access or LLM teacher. No promise of human-level intelligence. The biological evidence and limits are documented in [BRAIN-FOUNDATIONS.md](BRAIN-FOUNDATIONS.md).

"From zero" means no acquired knowledge, not no structure. Declare generic initial topology, dynamics, connectivity, sensory/action interface, local learning rules, resource limits and random init. Biological newborns also have prior structure and experience; this project is an abstraction, not a newborn simulator.

## Modality-independent architecture

```mermaid
flowchart LR
 E[External world / human] --> S[Sensory adapter]
 S --> N[Sparse recurrent E/I circuit]
 N --> A[Bounded action readout]
 A --> E
 E --> O[Observed consequences / explicit feedback]
 O --> M[Bounded modulatory signals]
 M --> N
 N --> T[Fast episodic traces]
 T --> C[Slow consolidation / replay]
 C --> N
 N --> H[Activity homeostasis]
 H --> N
 N --> L[External observability and checkpoints]
```

The environment and evaluator operate outside the learner. Adapters translate sensors/actions into generic events (timestamp, channel, magnitude) and back. A text adapter can eventually handle byte events and decode output, but the network has no built-in language semantics. The first test can use a pulse or pattern stream instead of text. Language acquisition is not the first objective. Prediction is one useful learning signal, not a definition of intelligence.

## Proposed neural substrate

- **Unit dynamics:** LIF or threshold model. A leak-integrator accumulates signed synaptic currents, emits a discrete spike at threshold, resets and has a refractory period. Generic equations, not task answers. Compare detailed Hodgkin–Huxley single-cell reference only for mechanistic cases; no molecule-level simulation of the whole brain.
- **Synapses:** sparse directed excitatory/inhibitory edges, strength, delay, local pre/post traces. Begin with fixed random topology and untrained weights. Local timing-dependent learning adjusts connections. Later evaluate bounded connection growth/pruning at equal edge count; no arbitrary self-modification.
- **Temporal state:** recurrent loops carry recent context; seeded spontaneous events are optional separate experimental condition. Measure whether they improve representation vs no background activity.
- **Stability:** homeostatic thresholds, normalization and inhibitory feedback keep activity and resources bounded. Avoid assuming all spiking networks are efficient.
- **Learning from outcome:** optional three-factor update: local eligibility trace multiplied by bounded external consequence/modulatory signal. Compare delayed reward, non-reward sensory regularity and shuffled feedback. Do not equate this abstraction with biochemical dopamine.
- **Perception and attention:** later compare competition/selective gain with uniform processing, on streams containing relevant events and distractors.
- **Memory and consolidation:** fast transient states and sparse episode traces, slower distributed generalization over experiences. Optional offline replay is bounded and does not insert facts.
- **Concept formation:** no hardcoded category IDs or rules. Evaluate invariance across nuisance variation, retrieval from partial cues, behavior on unseen combinations and novel contexts. Representation probes are evaluator-only; high probe score does not prove understanding.
- **Action:** small finite set of generic effectors in a synthetic world. Learned action readout, not an oracle. A human-facing text channel will be implemented only once there is evidence that appropriate interaction mechanisms exist.

## Sequence of research

1. Validate single-unit equations and synapses against analytical cases or an established simulator; document numerical tolerances (G0).
2. Compare stable sparse circuits with fixed reservoir and SORN-style plasticity/homeostasis (G1). SORN is a reference threshold network, not a complete spiking brain.
3. Controlled nonlinguistic conditioning, memory delays and feedback learning (G2–G3). Add mechanisms one at a time with ablations.
4. Only if evidence supports it: consolidation, rewiring, selective perception and transfer (G4–G5).
5. Later adapt to additional modalities including chat; energy benchmark at matched learning capability (G6).

Detailed falsifiable hypotheses, controls and safety gates: [BRAIN-EXPERIMENTS.md](BRAIN-EXPERIMENTS.md). CPU-first on Ryzen 7 5800H/32 GB, optional RTX 3060 6 GB; scale follows the scientific task and measured resource budget, never a fixed neuron count. No large development, paid compute, external autonomy or speculative scale promises.

## Approval gate

Historical initial gate (completed for the approved stages). Review the functional properties and comparison protocol for LIF, Izhikevich and Hodgkin–Huxley before choosing neuronal dynamics; evaluate optional glia-inspired mechanisms separately. Review strict definitions, external environment, baselines and G0/G1 criteria. Authorize only the smallest validated experiment, not an entire artificial brain. No claim of verified results before actual measurements.

## Implementation-language study (open decision)

The scientific architecture and learning rules come before implementation language. We will compare Python, Rust, Mojo and C++ on the actual target laptop (Ryzen 7 5800H, RTX 3060 6 GB, 32 GB RAM). No toolchain installation or kernel development is authorized at Phase 0.

| Language | Strength | Limitation / question |
|---|---|---|
| Python | Rapid research iteration, mature numerical ecosystem; native NumPy/library kernels avoid many interpreter costs | Pure Python loops, object overhead, memory and latency for frequent fine-grained updates |
| Rust | Native execution, ownership-based memory safety for safe Rust; explicit data layout and resource control | Smaller AI ecosystem; FFI/unsafe/GPU bindings require validation; porting cost |
| Mojo | Python-like systems language intended for CPU and accelerator kernels | Younger ecosystem; verify supported Windows/WSL toolchain, RTX 3060, licensing and reproducible installation before considering it |
| C++ | Mature native numerical and CUDA tools; explicit allocation and scheduling | Larger development and memory-safety burden; compiler/GPU version dependencies |

**Provisional direction, not a technology decision:** first build the reference implementation in Python after architecture approval. Profile real experiments before investing in a second language. If measured bottlenecks justify it, consider a Python research harness with a Rust computational core, or Mojo/C++ for targeted kernels. Candidate core responsibilities include memory, sparse association updates, prediction and signal processing; neurons, synapses and plasticity are possible experimental abstractions, not requirements or evidence of biological realism.

**Comparison protocol (future):** replay the same locked synthetic event stream, initial state, algorithm, precision, update order and budget in every candidate. Include pure Python and optimized native-library Python, so a Rust/C++/Mojo port is not compared only to an artificially slow baseline. Measure parity of outputs/state and learning quality first; then median/p95 turn latency, throughput, peak RAM/VRAM, measured system or device energy per correct response (same scope), setup/maintenance cost and dependency portability. Include FFI, serialization, checkpointing and host-device transfer overhead in end-to-end totals. Use fixed threads and power settings, multiple warm and cold runs; report all failures and unavailable toolchains. A faster kernel with worse learning or higher end-to-end energy does not establish an improvement. No conclusion is registered until a reproducible benchmark exists. No paid resources.

Primary technical references: [CPython native extensions](https://docs.python.org/3/extending/index.html), [Rust ownership](https://doc.rust-lang.org/stable/book/ch04-01-what-is-ownership.html), [Mojo documentation](https://docs.modular.com/mojo/), [CUDA C++ programming guide](https://docs.nvidia.com/cuda/cuda-programming-guide/).

По-русски: Python для первых научных экспериментов и анализа, Rust как возможное вычислительное ядро, Mojo и C++ как альтернативы. Не выбираем язык и не пишем ядро до согласования механизмов и измерения реальных узких мест. Производительность, качество обучения, память и энергия сравниваются на одинаковом опыте.


## Резюме по-русски

Текст — только один из будущих каналов восприятия. Ядро: нейронная активность, изменяемые связи, обратная связь, память и самоорганизация. Сначала проверяем физически осмысленные программные аналоги отдельных механизмов, затем учим систему простым действиям в независимой среде без языка. Не знаем заранее, приведёт ли это к формированию понятий. Именно это и проверяем. Разработка остановлена до согласования.
