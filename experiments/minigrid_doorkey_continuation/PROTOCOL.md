# DoorKey V2 technical continuation

**PREREG / SCIENCE NOT_RUN / INDEPENDENT POPPER REQUIRED.**
This registration resumes the exact audited V2 state at commit
`e5d9f941e0e959d4047aa822207bd11df36577cf`. The original protocol,
source lock, both checkpoint revisions, budget, supervisor record and all
eleven published stage files remain read-only. The SHA-256 pins are in
[`continuation.json`](continuation.json). The audit is
[here](../../research/POPPER-MINIGRID-DOORKEY-TRANSFER-V2-RESULT.ru.md).

## Scope

Use the original [V2 protocol](../minigrid_doorkey_transfer_v2/PROTOCOL.md),
spec, schedule, policy, RNG, partial episode, counters, probes, bootstrap,
metrics and verdict rules unchanged. Restore the saved cursor at task 118
with 2,344,628 actions accounted for. Finish only the registered 100k DoorKey
phase and frozen Empty return. At the saved cursor 54,116 training actions
remain, plus at most 57,600 probe actions. No new seeds, learning rules,
thresholds, core integration or scientific claims are introduced.
The capability tested remains transfer from Empty to DoorKey and retention
on Empty. Experienced versus novice and random are the original controls.

## Resources and recovery

The original 7,200 CPU-seconds and 7,200 wall-seconds remain fully charged.
The founder authorized 10 GiB across concurrent gaming experiments.
This continuation has a separate 3,600 CPU-second and 3,600 wall-second
ceiling and a 5 GiB combined supervisor/worker RSS allocation. The watchdog
samples the sum of process peak working sets every 50 ms, a conservative
upper estimate of simultaneous RSS. Other experiments must remain within
the remaining allocation. Energy is NOT_MEASURED.

The new output directory is the source sibling with suffix `-continuation`.
It must be outside Git and cloud sync. This fixed name prevents accidental
creation of a second ledger beside the source. The worker verifies the pinned archive before importing
the original cursor into a new checkpoint. No source files are opened for
writing. New snapshots use the unchanged V2 state format with the new lock.
The incremental ledger reserves the requested session before launch.
Only a matching completed worker record refunds unused time. A crash keeps
the reservation. Recovery requires an exclusive worker lease and resumes
the last intact new snapshot. Work after that snapshot may be lost and is
charged through the reservation. No automatic rollback or reinitialization
is permitted if a resume snapshot is missing. STOP requests a safe pause.
The original checkpoint operation time limit remains 60 seconds, with the
new RSS allocation. The original stage forecast and output cap remain in
effect. Lost work and replay cost time but do not count as new learner actions.

## Verification and authorization

Use the existing Python 3.12.10 environment and pinned V2 dependencies.
Synthetic tests exercise fresh-process replay, stage preservation, budget
exhaustion, crash reservation and recovery. Read-only source verification
reconstructs the active environment journal without policy actions or updates.

```powershell
# Set these environment variables to the existing interpreter and audited archive.
$python = $env:DOORKEY_PYTHON
$module = 'experiments.minigrid_doorkey_continuation.runner'
$source = $env:DOORKEY_V2_SOURCE
& $python -B -m unittest experiments.minigrid_doorkey_continuation.test_continuation -v
& $python -B -m $module lock
& $python -B -m $module verify-source --source $source
```

Scientific execution requires an independent POPPER JSON review with
`reviewer=POPPER`, `decision=AUTHORIZE_CONTINUATION`, the exact
`lock_sha256`, ordered `checks` from runner.CHECKS, and
`evidence` containing a separate report `path` and `sha256`.
The report must contain the exact lock SHA. The implementer cannot issue
this authorization. The review and all state stay outside Git.

```powershell
# Set $review to the independently supplied review file.
$out = "$source-continuation"
& $python -B -m $module run --source $source --out $out --review $review --seconds 3600
# After a pause, use the same output and review.
& $python -B -m $module resume --source $source --out $out --review $review --seconds 3600
```

Exit 0 means COMPLETE, 2 means paused or resource stopped, 1 means error.
Inspect `budget.json`, `supervisor.json`, `worker-final.json` and aggregate
`results`. A hard stop may leave no matching worker record. Only completed
results support the registered scientific verdict. Until independent
authorization and completion, transfer and retention remain NOT_RUN.
