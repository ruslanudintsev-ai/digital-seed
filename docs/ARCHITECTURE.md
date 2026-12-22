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

## Minimal candidate (Phase 1)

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

## Approval gate

Approve or revise: strict zero definition; first controlled chat environment and feedback protocol; association+memory learner vs controls; resource caps and predeclared acceptance thresholds. After approval, implement a minimal harness + Phase 1 only. Every expansion depends on observed evidence.

По-русски: начинаем не с «искусственного мозга», а с маленькой проверяемой системы. Память пуста. После каждого сообщения она делает предположение, получает независимое подтверждение или исправление и обновляет состояние. Понятия должны возникать из подтверждённых закономерностей, а не из прописанных правил языка.
