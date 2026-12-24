"""Bounded continuation of the original preregistered, censored jobs."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

here = Path(__file__).resolve().parent
original = json.loads((here / "results.json").read_text(encoding="utf-8"))
jobs = [(r["method"], r["n"], r["seed"]) for r in original if r["status"] != "complete"]
out = here / "continuation.json"
if out.exists():
    raise SystemExit("Output already exists")
env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
start = time.perf_counter()
rows = []
for method, n, seed in jobs:
    remaining = 90 - (time.perf_counter() - start)
    if remaining < 2:
        rows.append(dict(method=method, n=n, seed=seed, status="not_run_budget"))
        continue
    try:
        p = subprocess.run([sys.executable, str(here / "experiment.py"), "--worker",
            method, str(n), str(seed)], capture_output=True, text=True, env=env,
            timeout=min(30, remaining), check=True)
        rows.append(json.loads(p.stdout))
    except subprocess.TimeoutExpired:
        rows.append(dict(method=method, n=n, seed=seed, status="censored_timeout"))
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
