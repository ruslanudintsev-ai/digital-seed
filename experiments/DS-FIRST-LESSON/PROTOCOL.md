# DS-FIRST-LESSON — preregistration

Role CODEX / MENDEL. [GUARDIAN](../../research/GUARDIAN-FIRST-INTERACTION.ru.md)
stops founder birth and UI integration. This experiment checks a synthetic exact
symbol association contract using the existing [ExperienceMemory](../../digital_seed/experience_memory.py).
It advances the engineering test of one-example association and persistence.
E016-A [audit](../DS-E016-A/POPPER.md) established exact lookup and exposed false
acceptance with partial cues. Here no masks or partial cues are exposed.

## Frozen contract

The sensor accepts exactly four rows of four integer binary cells. Row-major
packing is a bijection onto 0…65535, most significant cell first. The adapter
passes the entire key to `predict` or `recall`. One `feedback` follows each
prediction before another prediction or checkpoint. Only feedback assigns
the next free ID to a previously unseen string, with a 65,536-label limit.
Empty and Unicode strings are valid. None means abstention and is distinct
from ID zero. Recall performs no learning. Missing keys and equal top counts
abstain. There is no interpretation of strings, shape, or meaning.

Version 1 serializes the format, ordered labels and the existing memory state
as one checksummed envelope. Restore validates framing, versions, unique labels,
the contiguous used ID range, key bounds and the memory's own state checks.
The checksum detects accidental corruption and is not authentication. Checkpoints
are allowed only at feedback boundaries. No private or production state is used.
The memory stores counts, not the complete chronological event sequence.

## Design and decision

Six independent synthetic worlds use seeds 93200, 93201, 93202, 93203,
93204, 93205. Python `random.Random(seed)` samples 20 distinct 16-bit keys
and 20 independent 128-bit hexadecimal strings. Labels are delivered only in
feedback; `predict` receives only the symbol. A has 8 keys, B has 8 new keys,
C has 4 new keys. Each is taught once, in order. After each phase probe all
known keys and eight unseen keys, four at Hamming distance one from phase keys
and four uniformly sampled unused keys. All keys and probes are distinct across
the generated world. No probes teach. Each first prediction must abstain.

Compare every probe with an ordinary count dictionary using the identical
stream. A fresh adapter per phase receives only that phase and is probed on
current and old keys. After AB, save the synthetic state and restore it in a
fresh subprocess, teach C and compare its predictions and complete serialized
state with the uninterrupted original, including UUID. In a separate clone,
teach two different labels once to the same key and require abstention on the
tie. Unit tests cover invalid input, feedback framing, capacity, corruption,
duplicate mappings, unknown versions, and read-only recall.

PASS requires 100% known accuracy, 100% exact unknown abstention including
one-bit variations, zero loss of old associations after B/C, all first
predictions abstaining, exact dictionary parity, the specified fresh control
behavior, tie abstention and exact continuation. Any failure is retained.
No threshold or seed changes after test execution. Record per-life raw probes,
metrics, state sizes, save/load times, CPU and wall time, and peak RSS bound.
Budget 60 CPU seconds and 128 MiB RSS, one parent and sequential restart children,
standard library only. RSS bound sums parent and maximum child peak working sets.
Energy NOT_MEASURED. Run `python experiments/DS-FIRST-LESSON/test_adapter.py`,
then `python experiments/DS-FIRST-LESSON/run.py --output experiments/DS-FIRST-LESSON/results.json`.
The runner checks committed locked inputs before execution and refuses overwrite.

The adapter is exactly dictionary-equivalent for this contract. It tests
memorization and serialization. It cannot establish transfer, noise tolerance,
concept acquisition, language understanding, intelligence, or user readiness.
Independent POPPER review is NOT_RUN and no scientific novelty is claimed.
