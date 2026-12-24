# Digital Seed — project working rules

Read [the canonical research course](docs/RESEARCH-ROADMAP-2026-12-24.ru.md) before planning, implementing or reviewing a task. It defines the mission, requirements, development milestones, evaluation and course-correction rules. Historical documents and experiments are evidence, not competing instructions.

For every task, state the capability it advances, the falsifiable test/control (if research), and the resource cost. Prefer one small complete task over a broad speculative architecture. Preserve negative results and do not claim scientific novelty or intelligence without evidence.

Keep the eventual lifelong instance and its learned state local, outside Git; work on isolated test copies. Never silently reset it, use a pretrained model or hardcode answers. Benchmark acquisition, retention, transfer and resources together. Keep the public repository limited to code, methods, public datasets and non-private results.

Record decisions, results, limitations and next step in the existing roadmap/reports. If the proposed work conflicts with the canonical course, flag it before proceeding. One task, one branch, one reviewable change; avoid duplicate work.

Treat alternative brain-inspired resource-efficient architecture as the research objective, not an assumed achievement. Keep Transformer/GPT baselines separate from the learner. Before creating a private lifelong instance, implement and test the local-state safeguards in the canonical course; never use private state in CI or public artifacts. Report measured energy only when actual telemetry is available.

Read [the research laboratory roles](research/agents/README.md) and the assigned role card. Use the provided task template; delegate only when useful, avoid duplicate work. An independent POPPER review is required for substantive scientific claims.

Keep checks proportional to actual risk and the next experiment. Do not block progress on nonessential infrastructure polish: record it as backlog, verify changed areas after fixes, and return to learning, retention, transfer and efficiency. See ARGON's course-correction rule.

For substantial core integration or a change of the learning paradigm, request a separate GUARDIAN course-alignment review. It is distinct from scientific POPPER review and does not apply to ordinary reversible experiments or UI work.
