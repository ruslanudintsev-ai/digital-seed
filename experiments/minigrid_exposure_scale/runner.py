"""Supervised scale study. No scientific environment is opened without review."""
import os

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys
import time

from experiments.minigrid_eligibility_v2.runtime import (
    BudgetExceeded, await_supervisor, process_usage,
)
from experiments.minigrid_eligibility_v2 import runner as v2
from . import engine

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CHECKS = ["unchanged_sources", "seed_separation", "continuity", "frozen_probes",
          "budget_and_stopping", "scientific_boundary"]
OWN = ("__init__.py", "engine.py", "runner.py", "test_scale.py", "spec.json",
       "PROTOCOL.md", ".gitattributes")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def lock_contents():
    v2.verify_lock()
    paths = [HERE / name for name in OWN]
    for folder in ("minigrid_eligibility_v1", "minigrid_eligibility_v2",
                   "minigrid_seed_bridge", "minigrid_preparation"):
        paths += [p for p in (ROOT / "experiments" / folder).iterdir()
                  if p.is_file() and (p.suffix in (".py", ".json", ".md", ".txt")
                                      or p.name == ".gitattributes")]
    return {"schema": 1, "text_hash": "sha256-lf",
            "files": {p.relative_to(ROOT).as_posix(): sha(p.read_bytes().replace(b"\r\n", b"\n"))
                      for p in paths}}


def verify_lock():
    raw = (HERE / "lock.json").read_bytes()
    if json.loads(raw) != lock_contents():
        raise ValueError("registration lock mismatch")
    return sha(raw)


def external(path):
    p = Path(path).resolve()
    if any((q / ".git").exists() for q in (p, *p.parents)) or p == ROOT or ROOT in p.parents:
        raise ValueError("review and output must be outside Git worktrees")
    return p


def unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate review field")
        obj[key] = value
    return obj


def review_hash(path, lock):
    with external(path).open("rb") as stream:
        raw = stream.read(16385)
    if len(raw) > 16384:
        raise ValueError("review size limit")
    review = json.loads(raw, object_pairs_hook=unique)
    if (not isinstance(review, dict)
            or set(review) != {"reviewer", "decision", "lock_sha256", "checks", "evidence"}
            or review["reviewer"] != "POPPER" or review["decision"] != "AUTHORIZE_SCALE"
            or review["lock_sha256"] != lock or review["checks"] != CHECKS
            or not isinstance(review["evidence"], str) or not review["evidence"].strip()):
        raise ValueError("independent POPPER scale authorization for exact lock required")
    return sha(raw)


def atomic(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("xb") as stream:
        stream.write(canonical(obj) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


class Budget:
    def __init__(self, spec, out, seconds):
        self.spec, self.out, self.seconds = spec, out, seconds
        self.start, self.cpu = time.monotonic(), time.process_time()
        self.peak = 0

    def check(self):
        if (time.monotonic() - self.start >= self.seconds
                or time.process_time() - self.cpu >= self.seconds):
            raise BudgetExceeded("CPU or wall budget")
        if (self.out / "STOP").exists():
            raise BudgetExceeded("STOP requested")
        _, peak = process_usage()
        self.peak = max(self.peak, peak)
        if self.peak > self.spec["rss_limit_bytes"]:
            raise BudgetExceeded("RSS budget")

    def metrics(self):
        return {"wall_seconds": time.monotonic() - self.start,
                "cpu_seconds": time.process_time() - self.cpu,
                "peak_worker_rss_bytes": self.peak, "energy": "NOT_MEASURED"}


def max_actions(spec, delta):
    n = len(spec["life_ids"]) * len(engine.METHODS)
    return n * (delta + len(engine.LAYOUTS) * spec["probe_episodes"] * spec["horizon"])


def publish_stage(out, target, data, spec):
    # Reserve room for status and supervisor records and the atomic temporary file.
    used = sum(p.stat().st_size for p in out.iterdir() if p.is_file())
    if used + len(canonical(data)) + 1 + 65536 > spec["output_limit_bytes"]:
        raise BudgetExceeded("output storage budget")
    atomic(out / f"stage-{target}.json", data)


def execute(spec, out, through, seconds, factory):
    """One process owns all lives. Only complete stages are published."""
    budget = Budget(spec, out, seconds)
    lives, completed = [], []
    status = "ERROR"
    reason = ""
    primary = "NOT_RUN"
    # Pilot estimate includes three methods and evaluation; it is only a planning prior.
    rate = 30.375 / (9 * 4096)
    measured_rates = []
    previous = 0
    baseline = None
    try:
        for slot in range(len(spec["life_ids"])):
            pair = {}
            lives.append(pair)
            for method in engine.METHODS:
                pair[method] = engine.Life(spec, slot, method, factory)
        for target in spec["checkpoints"]:
            if target > through:
                break
            predicted = 2 * rate * max_actions(spec, target - previous)
            remaining = seconds - (time.monotonic() - budget.start)
            if predicted > remaining:
                status, reason = "BUDGET_STOP", "next stage exceeds conservative wall forecast"
                break
            data = engine.stage(lives, target, spec, factory, budget)
            if target == 0:
                baseline = data["summary"]
            engine.change_from_zero(data["summary"], baseline, spec)
            if target == 1000000:
                fixed = data["summary"]["fixed"]
                data["primary_criterion"] = (
                    fixed["paired_gain"]["bootstrap_95"][0] > 0
                    and fixed["gain_change_from_zero"]["bootstrap_95"][0] > 0)
            data["resources"] = budget.metrics()
            data["forecast_rate_seconds_per_action"] = rate
            publish_stage(out, target, data, spec)
            completed.append(target)
            if target == 1000000:
                primary = "PASS" if data["primary_criterion"] else "FAIL"
            actions = sum(sum(row[m]["training"]["actions"])
                          for row in data["lives"] for m in engine.METHODS)
            probe_actions = sum(sum(row[m]["probes"][layout]["actions"])
                                for row in data["lives"] for m in engine.METHODS
                                for layout in engine.LAYOUTS)
            # Training actions are cumulative, probes are per stage.
            actual = actions - previous * len(lives) * len(engine.METHODS) + probe_actions
            if target > 0:
                measured_rates.append(data["stage_wall_seconds"] / actual)
                rate = max(measured_rates[-2:])
            if target == 100000:
                old = json.loads((out / "stage-10000.json").read_bytes())["summary"]
                if engine.saturated(old, data["summary"], spec):
                    status, reason = "SATURATED", "registered plateau at 100k"
                    break
            previous = target
        else:
            status, reason = "COMPLETE", "registered maximum reached"
        if status == "ERROR":
            status, reason = "STAGE_LIMIT", "requested stage ceiling reached"
    except (BudgetExceeded, KeyboardInterrupt) as exc:
        status, reason = "STOPPED", str(exc) or "keyboard interrupt"
    except Exception as exc:
        status, reason = "ERROR", f"{type(exc).__name__}: {exc}"
    finally:
        for pair in lives:
            for life in pair.values():
                life.close()
    result = {"status": status, "reason": reason, "completed_stages": completed,
              "primary_criterion": primary,
              "resources": budget.metrics(), "resume": "NOT_SUPPORTED"}
    atomic(out / "status.json", result)
    return 1 if status == "ERROR" else 0 if status in ("COMPLETE", "SATURATED") else 2


def worker(spec, out, through, seconds, channel, parent_pid):
    await_supervisor(channel, parent_pid)
    sys.exit(execute(spec, out, through, seconds, engine.make_env))


def supervise(spec, out, through, seconds):
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=worker, args=(spec, out, through, seconds, child, os.getpid()))
    start, cpu = time.monotonic(), time.process_time()
    peak, last_cpu, started, failure = 0, 0.0, False, None
    try:
        process.start()
        child.close()
        try:
            while process.is_alive():
                try:
                    worker_cpu, worker_peak = process_usage(process)
                except OSError:
                    if not process.is_alive():
                        break
                    raise
                last_cpu = worker_cpu
                peak = max(peak, worker_peak + process_usage()[1])
                if (time.monotonic() - start >= seconds or
                        worker_cpu + time.process_time() - cpu >= seconds
                        or peak > spec["rss_limit_bytes"]):
                    failure = "supervisor resource limit"
                    break
                if not started and parent.poll():
                    if parent.recv() != ("ready", process.pid):
                        raise ValueError("unexpected worker handshake")
                    parent.send("start")
                    started = True
                time.sleep(0.05)
        except KeyboardInterrupt:
            failure = "keyboard interrupt"
            (out / "STOP").touch()
            process.join(timeout=5)
        if failure and process.is_alive():
            process.kill()
        process.join()
        if not started and not failure:
            failure = "worker exited before handshake"
        atomic(out / "supervisor.json", {
            "wall_seconds": time.monotonic() - start,
            "supervisor_cpu_seconds": time.process_time() - cpu,
            "last_worker_cpu_seconds": last_cpu, "peak_combined_rss_sample_bytes": peak,
            "failure": failure, "worker_exitcode": process.exitcode})
        if failure:
            return 2
        return process.exitcode
    finally:
        parent.close()
        child.close()
        if process.pid is not None:
            if process.is_alive():
                process.kill()
            process.join()
            process.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("lock")
    run = sub.add_parser("run")
    run.add_argument("--review", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--through", type=int, choices=(4096, 10000, 100000, 1000000), required=True)
    run.add_argument("--seconds", type=int, default=7200)
    args = parser.parse_args()
    try:
        if args.command == "lock":
            print(json.dumps(lock_contents(), sort_keys=True, indent=2))
            return 0
        lock = verify_lock()
        review = review_hash(args.review, lock)
        v2.check_runtime()
        spec = json.loads((HERE / "spec.json").read_bytes())
        if not 1 <= args.seconds <= spec["cpu_wall_limit_seconds"]:
            raise ValueError("seconds must be in 1..registered limit")
        out = external(args.out)
        out.mkdir(parents=True, exist_ok=False)
        atomic(out / "run.json", {"lock_sha256": lock, "review_sha256": review,
                                  "through": args.through, "seconds": args.seconds,
                                  "resume": "NOT_SUPPORTED"})
        return supervise(spec, out, args.through, args.seconds)
    except (ValueError, OSError, KeyError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
