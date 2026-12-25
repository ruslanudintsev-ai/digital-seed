"""Scoped, supervised control. Scientific environments require an external review."""
import argparse
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import sys
import time

from experiments.minigrid_eligibility_v2.runtime import (
    BudgetExceeded, await_supervisor, process_usage,
)
from experiments.minigrid_eligibility_v2 import runner as v2
from experiments.minigrid_exposure_scale import runner as prior
from . import engine

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OWN = ("__init__.py", "model.py", "engine.py", "runner.py", "test_control.py", "bench_synthetic.py",
       "spec.json", "reference.json", "PROTOCOL.md", ".gitattributes")
CHECKS = ["source_binding", "seed_schedule", "own_actions", "frozen_probes",
          "budget_watchdog", "known_seed_boundary"]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def lock_contents():
    prior_hash = prior.verify_lock()
    ref = json.loads((HERE / "reference.json").read_bytes())
    paths = [HERE / n for n in OWN] + [ROOT / ref["source"]]
    files = {p.relative_to(ROOT).as_posix(): sha(p.read_bytes().replace(b"\r\n", b"\n"))
             for p in paths}
    if files[ref["source"]] != ref["source_sha256_lf"]:
        raise ValueError("published reference source changed")
    return {"schema": 1, "prior_scale_lock_sha256": prior_hash, "files": files}


def verify_lock():
    raw = (HERE / "lock.json").read_bytes()
    if json.loads(raw) != lock_contents():
        raise ValueError("registration lock mismatch")
    return sha(raw)


def external(path):
    return prior.external(path)


def review_hash(path, lock):
    with external(path).open("rb") as stream:
        raw = stream.read(16385)
    if len(raw) > 16384:
        raise ValueError("review too large")
    review = json.loads(raw, object_pairs_hook=prior.unique)
    if (not isinstance(review, dict)
            or set(review) != {"reviewer", "decision", "lock_sha256", "checks", "evidence"}
            or review["reviewer"] != "POPPER" or review["decision"] != "AUTHORIZE_TRANSFORMER"
            or review["lock_sha256"] != lock or review["checks"] != CHECKS
            or not isinstance(review["evidence"], str) or not review["evidence"].strip()):
        raise ValueError("independent POPPER authorization for exact control lock required")
    return sha(raw)


def atomic_bytes(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def write_json(path, obj):
    atomic_bytes(path, canonical(obj) + b"\n")


class Budget:
    def __init__(self, spec, out, seconds):
        self.spec, self.out, self.seconds = spec, out, seconds
        self.wall, self.cpu = time.monotonic(), time.process_time()
        self.peak = 0

    def check(self):
        if ((self.out / "STOP").exists() or time.monotonic()-self.wall >= self.seconds
                or time.process_time()-self.cpu >= self.seconds):
            raise BudgetExceeded("STOP or CPU/wall limit")
        self.peak = max(self.peak, process_usage()[1])
        if self.peak > self.spec["rss_limit_bytes"]:
            raise BudgetExceeded("worker RSS limit")

    def metrics(self):
        return {"wall_seconds": time.monotonic()-self.wall,
                "cpu_seconds": time.process_time()-self.cpu,
                "peak_worker_rss_bytes": self.peak, "energy": "NOT_MEASURED"}


def execute(spec, reference, out, through, seconds, factory, checkpoints=False):
    budget = Budget(spec, out, seconds)
    lives, completed, rates = [], [], []
    rate = spec["initial_seconds_per_action"]
    previous = 0
    status, reason = "STAGE_LIMIT", "requested ceiling"
    try:
        lives = [engine.Life(spec, slot, factory) for slot in range(len(spec["life_ids"]))]
        for target in spec["checkpoints"]:
            if target > through:
                break
            # Upper bound includes every probe action, even on early success.
            upper = len(lives) * (target-previous + 2*spec["probe_episodes"]*spec["horizon"])
            if 2*rate*upper > seconds - (time.monotonic()-budget.wall):
                status, reason = "BUDGET_STOP", "next stage exceeds conservative forecast"
                break
            stage_cpu = time.process_time()
            data = engine.stage(lives, target, spec, reference, budget, factory)
            data["stage_cpu_seconds"] = time.process_time() - stage_cpu
            data["resources"] = budget.metrics()
            data["forecast_seconds_per_action"] = rate
            data["cpu_comparison"] = {
                "transformer_cumulative_cpu_seconds": data["resources"]["cpu_seconds"],
                "equal_cpu_quality": "NOT_RUN",
                "reason": "E020 report has no per-method stage CPU measurements",
                "reference_combined_run": reference["resources"]}
            probe_actions = sum(sum(p["actions"]) for row in data["lives"]
                                for p in row["probes"].values())
            actual = len(lives)*(target-previous) + probe_actions
            if checkpoints:
                for life in lives:
                    payload = pickle.dumps(life.local_state(target), protocol=5)
                    atomic_bytes(out / f"local-{target}-{life.slot}.pkl", payload)
            raw = canonical(data) + b"\n"
            used = sum(p.stat().st_size for p in out.iterdir() if p.is_file())
            if used + len(raw) + 65536 > spec["output_limit_bytes"]:
                raise BudgetExceeded("output limit")
            atomic_bytes(out / f"stage-{target}.json", raw)
            completed.append(target)
            rates.append(data["stage_wall_seconds"] / max(1, actual))
            rate = max(spec["minimum_seconds_per_action"], *rates[-2:])
            previous = target
        else:
            status, reason = "COMPLETE", "registered stages reached"
    except (BudgetExceeded, KeyboardInterrupt) as exc:
        status, reason = "STOPPED", str(exc) or "interrupt"
    except Exception as exc:
        status, reason = "ERROR", f"{type(exc).__name__}: {exc}"
    finally:
        for life in lives:
            life.close()
    write_json(out / "status.json", {"status": status, "reason": reason,
               "completed_stages": completed,
               "stages": {str(t): "PASS" if t in completed else "NOT_RUN"
                          for t in spec["checkpoints"]},
               "resources": budget.metrics(), "resume": "NOT_SUPPORTED"})
    return 1 if status == "ERROR" else 0 if status == "COMPLETE" else 2


def worker(spec, reference, out, through, seconds, checkpoints, channel, parent_pid):
    await_supervisor(channel, parent_pid)
    sys.exit(execute(spec, reference, out, through, seconds, engine.make_env, checkpoints))


def supervise(spec, reference, out, through, seconds, checkpoints, target=worker):
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    proc = context.Process(target=target, args=(spec, reference, out, through, seconds,
                                               checkpoints, child, os.getpid()))
    wall, cpu = time.monotonic(), time.process_time()
    peak, last_cpu, started, failure = 0, 0.0, False, None
    try:
        proc.start()
        child.close()
        try:
            while proc.is_alive():
                try:
                    last_cpu, worker_peak = process_usage(proc)
                except OSError:
                    if not proc.is_alive():
                        break
                    raise
                peak = max(peak, worker_peak + process_usage()[1])
                if (time.monotonic()-wall >= seconds or
                        last_cpu + time.process_time()-cpu >= seconds or
                        peak > spec["rss_limit_bytes"]):
                    failure = "supervisor resource limit"
                    break
                if not started and parent.poll():
                    if parent.recv() != ("ready", proc.pid):
                        raise ValueError("unexpected worker handshake")
                    parent.send("start")
                    started = True
                time.sleep(0.05)
        except KeyboardInterrupt:
            failure = "interrupt"
            (out / "STOP").touch()
            proc.join(timeout=5)
        if failure and proc.is_alive():
            proc.kill()
        proc.join()
        if not started and not failure:
            failure = "worker exited before handshake"
        write_json(out / "supervisor.json", {"wall_seconds": time.monotonic()-wall,
                   "cpu_seconds": time.process_time()-cpu, "last_worker_cpu_seconds": last_cpu,
                   "peak_combined_rss_sample_bytes": peak, "failure": failure,
                   "worker_exitcode": proc.exitcode})
        return 2 if failure else proc.exitcode
    finally:
        parent.close()
        child.close()
        if proc.pid is not None:
            if proc.is_alive():
                proc.kill()
            proc.join()
            proc.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("lock")
    run = sub.add_parser("run")
    run.add_argument("--review", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--through", type=int, choices=(4096, 10000, 100000), default=100000)
    run.add_argument("--seconds", type=int, default=7200)
    run.add_argument("--local-checkpoints", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "lock":
            print(json.dumps(lock_contents(), sort_keys=True, indent=2))
            return 0
        lock = verify_lock()
        review = review_hash(args.review, lock)
        v2.check_runtime()
        spec = json.loads((HERE / "spec.json").read_bytes())
        reference = json.loads((HERE / "reference.json").read_bytes())
        if not 1 <= args.seconds <= spec["cpu_wall_limit_seconds"]:
            raise ValueError("seconds outside registered limit")
        out = external(args.out)
        out.mkdir(parents=True, exist_ok=False)
        write_json(out / "run.json", {"lock_sha256": lock, "review_sha256": review,
                   "through": args.through, "seconds": args.seconds,
                   "local_checkpoints": args.local_checkpoints})
        return supervise(spec, reference, out, args.through, args.seconds, args.local_checkpoints)
    except (ValueError, OSError, KeyError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
