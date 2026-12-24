# COUNCIL002 continuous life

One bounded synthetic experiment following [the protocol](../../research/POPPER-CONTINUOUS-LIFE-PROTOCOL.ru.md). The original E016-B temporal learner at fixed birth R=6 is the subject. This does not create a personal instance or infer semantic labels or rank.

Run from the repository root with Python 3.12 and NumPy: `python experiments/DS-CONTINUOUS-LIFE/run.py --run --scratch <isolated-local-directory>`; then `python experiments/DS-CONTINUOUS-LIFE/analyze.py`. Registration must be committed before running. The scratch directory must be new, outside Git and synced folders; retain it locally for review. The runner stops before heldout if the dev gate fails. Never commit scratch contents.
