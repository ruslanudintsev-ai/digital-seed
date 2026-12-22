# Reproducibility, safety and publication

## Experiment contract

Each run gets a unique experiment and run ID; register hypothesis, code commit, protocol version, train/dev/test seed policy, candidate/configuration, budgets, baselines, success and failure criteria *before* seeing test evidence. Record Python/OS/library versions, hardware, initial checkpoint hash, seed, event log hash, final state hash, time, memory and measurement scope. Test determinism on replay and reset; cross-hardware floating-point differences must be quantified, not concealed.

Proposed event fields: run_id, turn, observation_bytes, available_actions, action_bytes, prediction_before_feedback, feedback_kind, feedback_payload, elapsed_ms, update_applied, state_hash. Record actual order of operations; preserve raw synthetic logs and failed-run traces. Frozen evaluation gets no reward, teacher answer or updates in the learner. Compare initial/final hashes and rerun the same seed independently.

Result status: planned / running / completed / failed / stopped. Each report gives all seed outcomes, failure modes, deviations, and limitations. No selective reruns or fabricated results. A later change gets a new experiment ID. Keep raw artifacts out of Git when too large; archive by hash and provide reproducible retrieval, subject to privacy.

## Boundary and controls

- Learner process: no network, shell, browser, external models, OS APIs or free filesystem access; only a bounded experiment-state directory and typed transport. Implement and test permissions, no claim of isolation until verified.
- Separate teacher/evaluator process and answer keys; no direct access to test generator/runtime state.
- Resource/time limits, input/output length limits and explicit stop/checkpoint/reset. No autonomous real-world actions or self-modification.
- Explicit feedback is typed/authenticated outside arbitrary user messages; conflicting feedback is data to test, not permission escalation.
- No personal chat logs, secrets, identifying data or private project information in public artifacts. Publish synthetic transcripts and documented provenance. Human interaction requires consent and an explicit publication decision.
- No paid compute without project owner's approval.

## Publication

Apache-2.0 covers repository materials as licensed; third-party sources retain their own license. Cite primary articles instead of redistributing unlicensed papers. Report negative and inconclusive findings with the same visibility as positive ones. The project is research, not a claim of consciousness, autonomous agency, or product readiness.
