# Architecture proposal v0.1 — not approved

## Definitions and boundary

"From scratch" means no transferred learned state (random/zero trainable parameters, empty persistent memory) and no preloaded facts. Computation itself necessarily requires inductive bias. Explicitly declare all priors: byte alphabet (UTF-8 transport), turn delimiters, action interface, learning/selection rules, random generator and memory capacity. No built-in language parsing, semantic operators, learned tokenization or world model. A program with an embedded answer key is an oracle, not a compliant learner.

```mermaid
flowchart LR
  H[Human / deterministic text environment] -->|observation bytes| P[Predict or reply]
  P -->|action bytes| H
  H -->|authenticated feedback / next observation| U[Online update]
  U --> M[Bounded episodic memory]
  U --> A[Association / prediction estimates]
  M --> P
  A --> P
  U --> L[Append-only experiment ledger]
  P --> L
```

Teacher and evaluator are separate processes, never callable by arbitrary chat text. Only the harness exposes observations, allowed action interface, feedback and turn boundaries. The evaluation generator/latent labels are not readable by the learner. The safety supervisor is external and does not supply semantic answers.

## Revised research direction: brain-inspired learning (2026-12-22)

The owner clarified that the human brain, not a question–answer dictionary, is the reference. The existing exact-pair chat implementation is a **negative/control baseline only**, not the intended Digital Seed architecture. Do not expand that lookup table into the product. The architecture below is a research proposal requiring review; it does not claim to reproduce the human brain.

### Mechanisms to compare

| Biological inspiration | Proposed computational abstraction | Evidence / caveat |
|---|---|---|
| Experience-dependent synaptic plasticity | Sparse recurrent units with plastic synaptic weights; compare local activity-dependent updates with conventional online gradient updates | [Bi & Poo (1998)](https://pubmed.ncbi.nlm.nih.gov/9852584/): timing-dependent changes in cultured neurons. This does not establish that STDP alone learns language. |
| Distributed, recurrent activity | Internal state persists across input and encodes temporal context without mapping entire utterances to replies | [Maass et al. (2002)](https://pubmed.ncbi.nlm.nih.gov/12433288/): recurrent dynamics as computational substrate; not a model of a whole human brain. |
| Fast and slow memory | Recent episodic traces plus slower distributed learned representations, bounded replay | [McClelland et al. (1995)](https://pubmed.ncbi.nlm.nih.gov/7624455/): complementary learning systems theory. |
| Predictive processing | Predict the next observation; update from discrepancy between prediction and actual input | [Rao & Ballard (1999)](https://doi.org/10.1038/4580): visual predictive coding model, not proof of universal cortical implementation. |
| Infant statistical language learning | Detect recurrent byte/chunk regularities in conversational streams, without a learned tokenizer or supplied dictionary | [Saffran et al. (1996)](https://doi.org/10.1126/science.274.5294.1926); infants also have evolved structure and rich sensory experience. |
| Cross-situational association | Infer latent representations across multiple independently ambiguous situations; later connect a symbol to simulated sensory/action consequences | [Smith & Yu (2008)](https://doi.org/10.1016/j.cognition.2007.06.010). Text alone cannot establish physical-world referents. |

### Proposed next neural candidate

Start with an independently seeded, small recurrent network, byte input/output (256 byte symbols plus turn markers), no pretrained parameters, no meanings hardcoded. Shared learned weights, not exact message keys. State evolves as each byte arrives. Predict the next byte before it arrives; update only using observed experience, including ordinary text without a manually entered answer. Optional human feedback is a separate event. A context-sensitive generation head can later attempt a response; early incoherent output or abstention is expected. Keep the prediction pathway separate from evaluation and any episodic retrieval.

Compare (1) exact-pair baseline, (2) online byte n-gram, (3) randomly initialized recurrent neural learner, (4) experimental sparse recurrent learner with local plasticity. Use the same controlled interaction stream, sample budget and held-out sequences. Aim first to measure predictive improvement and transfer, not to generate convincing chat. Random connectivity, initialization, unit update, loss, memory and output decoder are documented inductive priors. Do not introduce semantic rules or an LLM teacher. The architecture is intentionally small enough to prototype on CPU (e.g., 128–512 hidden units as a development range, not final tuning).

### Acceptance before expansion

1. Ordinary input alone changes predictive state after the prediction, not before. Unseen strings do not require a manually recorded response.
2. Measure next-byte negative log likelihood / bits per byte on frozen heldout text, compare with n-gram and exact-pair controls at equal budget. Guard against train/test leakage and repeated-dialogue memorization.
3. Test unseen combinations and controlled symbol–action–outcome mappings; use frozen tests, negative controls and correction/retention tests from the existing proposed protocol.
4. Compare local plasticity and gradient baselines; log state hashes, wall time, memory and energy if measured. Negative results are valid. No claim that the candidate understands language or is a brain simulation.
5. Only after approval, implement and test a small neural candidate. Do not train on or publish personal chat without separate consent.

The following initial plan is retained as a historical proposal and control design; it does not take precedence over the revised neural research direction.

## Initial control candidate (historical Phase 1 proposal)

1. **Transport:** local CLI chat, bytes and turn boundaries. A human can send text and explicit feedback; at first outputs are arbitrary candidate strings or abstention, not fluent natural-language answers. The benchmark teacher uses nonce tokens and randomized targets.
2. **Working state:** bounded recent turns, candidate scores, confidence and uncertainty. No hidden pretrained components.
3. **Episodic memory:** fixed-capacity records (observation, action, outcome, timestamp, provenance), initialized empty. FIFO and reservoir retention are comparable policies, not both assumed optimal.
4. **Associative learner:** sparse byte context counts / action estimates updated incrementally; predict a candidate distribution, update with observed target or scalar feedback (same protocol for baselines). Distinguish feedback revealing the target from bandit-only rewards; report separately. Start with exact retrieval and byte-context generalization, not hard-coded meanings.
5. **Prediction and concept candidate:** contexts that repeatedly predict equivalent consequences can acquire learned clusters or reusable chunks. No preloaded relation templates. First ablation asks whether induced equivalence improves withheld combinations over simple retrieval. A more complex learned latent representation is optional after H1.
6. **Exploration:** optional bounded choice of question/example by change in held-out-of-training *online* prediction error over recent episodes, compared with random/passive choices; never query the frozen test set.
7. **Checkpointing:** atomically save seeds, counters, parameters and memory. Resume from exact state and replay logged experience. Evaluate a clone without updates.

## Mechanisms and measurements

| Mechanism | Candidate implementation | Diagnostic |
|---|---|---|
| Association | sparse counts and incremental estimates | learning curve and exact/balanced accuracy |
| Episodic memory | bounded stored experience | retention and interference |
| Error correction | update after corrective demonstration or reward | adaptation latency, unrelated items |
| Concept formation | induced predictive equivalence/chunking | unseen combination generalization |
| Exploration | progress-based query selection | interactions and cost to criterion |
| Consolidation | optional replay at fixed budget | backward transfer and forgetting |

Prefer Python standard library/NumPy for deterministic CPU experiments; optional small random-init GRU for matched neural control (1–5M parameters, subword vocabulary not allowed). Freeze exact dependency versions when implementation is approved. CPU first. No distributed training, external APIs, general chatbot, self-modification or large-scale neural training at this stage.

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

## Approval gate

Approve or revise: strict zero definition; first controlled chat environment and feedback protocol; association+memory learner vs controls; resource caps and predeclared acceptance thresholds. After approval, implement a minimal harness + Phase 1 only. Every expansion depends on observed evidence.

По-русски: начинаем не с «искусственного мозга», а с маленькой проверяемой системы. Память пуста. После каждого сообщения она делает предположение, получает независимое подтверждение или исправление и обновляет состояние. Понятия должны возникать из подтверждённых закономерностей, а не из прописанных правил языка.
