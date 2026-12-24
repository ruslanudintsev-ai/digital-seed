# DS-FIRST-LESSON — independent POPPER review

**Engineering contract: PASS** for exact synthetic associations only.
**Actual user readiness: STOP.** No generalization, language, intelligence or
scientific novelty claim follows. Do not birth the founder instance or connect UI.

## Evidence

- `8e480513206fd7e1139d4f974d1ee2da8f0f2cf3` is the direct parent of
  `8cb66b866ba50720c14e7cc436d6375ddc444a6b`. The latter changes only the
  results, report and results line-ending attribute. This establishes Git order,
  not proof of when any unrecorded local runs occurred.
- All ten locked file hashes matched after UTF-8 newline normalization; the
  runner also checked the lock and inputs against committed HEAD. The recorded
  results SHA-256 matches `661c57077ec9c022961b840a5c7c9a8ff0dcf08ce96497409fea98386b2784fd`.
  Python 3.12.10 matched the recorded version; the runner does not enforce it.
- `Adapter.predict/recall` call `ExperienceMemory.predict/recall` with only
  `pack(symbol)`. Memory prediction calls exact recall with its default full
  mask and sets the pending key; only feedback receives the label, maps it to
  an ID and updates counts. Truth and the dictionary live in the evaluator;
  neither is passed to recall. This is an interface check, not a sandbox
  against hostile code in the same process.
- Exhaustively checked `pack(unpack(k)) == k` for all 65,536 keys. Packing
  shifts left in row order; unpacking reads bits 15 through 0. The full mask
  selects the exact row, including key zero. A missing row or a tied maximum
  returns `None`; ID zero decodes normally. Empty and Unicode labels, repeated
  labels, ties and a later unique winner were exercised.
- Rebuilt `key -> Counter(string)` independently from the seeded lessons and
  recomputed every raw probe and phase metric. A unique maximum gives the same
  label as the memory because the label/ID mapping is one-to-one; otherwise
  both abstain. This equivalence holds for valid framed streams within capacity,
  so the result demonstrates exact storage, not learned structure.

## Reproduction

Ran `python -B experiments/DS-FIRST-LESSON/test_adapter.py` (6 PASS), then
`python -B experiments/DS-FIRST-LESSON/run.py --output <new-temp-dir>/rerun.json`
with bytecode writing disabled and a newly created temporary directory outside
the repository. Seeds 93200–93205 all passed. Lessons, phase traces, probes,
fresh controls, metrics, conflict traces and continuation flags matched the
original. UUIDs and state hashes are intentionally not compared across births.

| Raw totals | A | B | C |
|---|---:|---:|---:|
| Known correct | 48/48 | 96/96 | 120/120 |
| Old correct | — | 48/48 | 96/96 |
| Unknown abstain | 48/48 | 48/48 | 48/48 |
| One-bit abstain | 24/24 | 24/24 | 24/24 |
| Before feedback abstain | 48/48 | 48/48 | 24/24 |
| Fresh current correct | 48/48 | 48/48 | 24/24 |
| Fresh old abstain | — | 48/48 | 96/96 |

All six conflict ties abstained. The runner checks serialized state before and
after probes; recall leaves it unchanged. Its AB restart in a new interpreter
matched C predictions and full final serialized state including UUID. An
additional separate-process continuation with repeated keys, old and new labels
and conflicts matched predictions and full state exactly.

Restore rejected malformed versions, duplicate or unused label mappings,
out-of-range keys, duplicate rows/outcomes, invalid counts, inconsistent event
totals, invalid UUIDs and checksum/JSON framing errors. Valid UUIDv4 identity
survives restart; event totals equal summed positive counts and used IDs cover
the contiguous label range. A rechecksummed label permutation and a coherent
UUID/count alteration were accepted. SHA-256 here is an accidental corruption
check, not authentication or proof of history. State stores counts, not event
order. The experiment writes its temporary checkpoint directly; this does not
verify atomic durable file replacement or private state safeguards.

## Cost and limits

Rerun: 0.671875 s reported CPU, 1.02449 s wall, 48,189,440 B peak RSS bound
(parent plus maximum sequential child peak). Original: 0.53125 s CPU,
0.89046 s wall, 48,500,736 B bound. Rerun final states 1,254–1,262 B; AB
1,046–1,054 B. Summed save/load wall times 0.00354/0.04239 s. Runner timing
excludes lock verification and separate unit tests; short CPU measurements have
coarse resolution. Independent audit also ran below the 60 CPU s budget. Energy
NOT_MEASURED; no paid compute used. No core, UI or private state changed.

The exact key representation and dictionary rule are provided by design. A
one-bit change is unknown; there is no transfer or semantic interpretation.
No fresh seeds were added. CI and the other suites cited by the author were not
rerun in this review. Next: retain STOP for user interaction and independently
verify the canonical local state safeguards before any private birth; require a
separate falsifiable capability test for transfer or user interaction.
