# Continuation registration

The original 150-second global cap censored the 10000-key replay run for
seed 73100 and left seed 73101 unrun. After seeing the completed results,
run only these missing jobs, using the unchanged original worker, seeds,
thresholds and per-worker 25-second limit. Additional global wall limit
90 seconds including startup. The original results remain intact. This
continuation is post hoc and is reported separately; no tuning is permitted.
Run `python experiments/DS-BENCH002/continue.py` once with a fresh output path.
