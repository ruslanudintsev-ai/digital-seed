# Registration changes from v1

The v1 registration and bridge remain unchanged. POPPER at `2efbeed`
requested revision of the direct worker CLI route. V1 DEV and TEST remain
unauthorized.

| Item | v1 | v2 |
| --- | --- | --- |
| DEV lives | 18001–18003 | 28001–28003 |
| TEST lives | 19001–19004 | 29001–29004 |
| Worker launch | CLI `_worker` | Parent-owned spawn target and private IPC |
| Lock | `3e44b7cb4346c5d95818812b13f92374d185edf50e0cb979df7e4b4a34bb8290` | Fresh v2 lock |

The child checks the live multiprocessing parent, waits for the supervisor
handshake and exits on parent loss. The external combined CPU/RSS/wall guard
remains in place. A synthetic negative test rejects the former CLI route
before preflight, environment construction or output creation.

The exploratory life 17001 is NOT_REGISTERED and excluded. Its separate
diagnostic is recorded in the v1 POPPER report. It was not used for tuning.
The bridge, learner, Q control, metrics, evaluation, budgets and phase-specific
review and exact DEV-byte binding are unchanged. No scientific DEV or TEST
has run. A new independent POPPER authorization is required for this lock.
