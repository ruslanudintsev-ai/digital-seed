# First chat: exploratory reference (not DS-E001)

A minimal Python exact-association learner, initialized empty. It receives UTF-8 text and emits a learned reply or abstains. The UI label for abstention is not a learned answer. A separate explicit feedback event demonstrates a response for the preceding observation; ordinary chat messages do not act as feedback or execute commands. The learner updates bounded episodic memory; deterministic replay starts from empty state.

This is a **baseline**, not an implementation of all proposed mechanisms. It has no concept generalization beyond exact matches, no pretrained weights, no language knowledge, no autonomous tools. The current module does not by itself enforce OS-level sandboxing; the trusted harness must isolate it before adversarial benchmarking. The first human chat is qualitative and private, not a scientific result.

Local usage (Python 3.12, standard library only):
```shell
python -m digital_seed --initialize
python -m digital_seed --status
```
Send one JSON object to stdin for each subsequent call: `{"observation":"..."}` or `{"feedback":"..."}`. The file `.seed-state/session.json` is private and ignored by Git. Single-writer use only; do not reset or publish it without permission.

Direct desktop chat: python -m digital_seed.desktop (Tkinter, local only). Send submits an observation. Type a demonstration and click Teach; Confirm repeats the actual predicted response as feedback. The window reads and writes the same private journal; only one writer should be active. Close it to use the CLI. The UI does not add facts to the learner.
DS-E001 still requires its locked controlled experiment, paired baselines and test seeds. No claim of general intelligence, energy savings or scientific discovery.
