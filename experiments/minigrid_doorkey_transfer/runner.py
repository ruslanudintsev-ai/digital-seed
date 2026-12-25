"""Supervised transfer study. Scientific environments require an exact-lock review."""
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

from experiments.minigrid_eligibility_v2.runtime import BudgetExceeded, await_supervisor, process_usage
from experiments.minigrid_eligibility_v2 import runner as v2
from experiments.minigrid_exposure_scale import runner as scale
from . import engine

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CHECKS = ["unchanged_sources", "seed_separation", "continuity", "frozen_probes",
          "budget_and_stopping", "scientific_boundary"]
OWN = ("__init__.py", ".gitattributes", "spec.json", "engine.py", "runner.py",
       "test_transfer.py", "PROTOCOL.md")
canonical, sha, external, unique = scale.canonical, scale.sha, scale.external, scale.unique
atomic, Budget, publish_stage = scale.atomic, scale.Budget, scale.publish_stage


def lock_contents():
    scale.verify_lock()
    paths = [HERE / name for name in OWN]
    return {"schema": 1, "text_hash": "sha256-lf",
            "files": {p.relative_to(ROOT).as_posix(): sha(p.read_bytes().replace(b"\r\n", b"\n"))
                      for p in paths},
            "historical_scale_lock_sha256": sha((scale.HERE / "lock.json").read_bytes())}


def verify_lock():
    raw = (HERE / "lock.json").read_bytes()
    if json.loads(raw) != lock_contents():
        raise ValueError("registration lock mismatch")
    return sha(raw)


def review_hash(path, lock):
    path = external(path)
    with path.open("rb") as stream:
        raw = stream.read(16385)
    if len(raw) > 16384:
        raise ValueError("review size limit")
    review = json.loads(raw, object_pairs_hook=unique)
    if (not isinstance(review, dict)
            or set(review) != {"reviewer", "decision", "lock_sha256", "checks", "evidence"}
            or review["reviewer"] != "POPPER" or review["decision"] != "AUTHORIZE_TRANSFER"
            or review["lock_sha256"] != lock or review["checks"] != CHECKS
            or not isinstance(review["evidence"], dict)
            or set(review["evidence"]) != {"path", "sha256"}
            or not isinstance(review["evidence"]["path"], str)
            or not review["evidence"]["path"]):
        raise ValueError("independent POPPER transfer authorization for exact lock required")
    evidence_path = Path(review["evidence"]["path"])
    evidence_path = external(evidence_path if evidence_path.is_absolute() else path.parent / evidence_path)
    if evidence_path == path:
        raise ValueError("review cannot be its own evidence")
    with evidence_path.open("rb") as stream:
        evidence = stream.read(1024**2 + 1)
    if (lock.encode("ascii") not in evidence or len(evidence) > 1024**2
            or sha(evidence) != review["evidence"]["sha256"]):
        raise ValueError("POPPER evidence hash mismatch or invalid evidence size")
    return sha(raw)


def upper_actions(spec, phase, delta):
    methods = 3 if phase == "door" else 2
    layouts = 1 if phase == "door" else 2
    return len(spec["life_ids"]) * methods * (
        delta + layouts * spec["probe_episodes"] * spec["horizon"])


def actual_actions(data):
    return sum(sum(method["probes"][layout]["actions"])
               for row in data["lives"] for name, method in row.items() if name != "life_id"
               for layout in method["probes"])


def execute(spec, out, seconds, make):
    """Only the supervised worker calls this with the scientific factory."""
    budget = Budget(spec, out, seconds)
    groups, completed, door_stages = [], [], []
    status, reason, primary = "ERROR", "", "NOT_RUN"
    rate = 30.375 / (9 * 4096)
    measured = []
    before_return = None
    try:
        for slot in range(len(spec["life_ids"])):
            group = {m: engine.Life(spec, slot, m, make)
                     for m in ("experienced", "novice", "random")}
            groups.append(group)
            for method in ("experienced", "random"):
                group[method].begin(0)
        for phase in ("empty", "door", "return"):
            if phase == "door":
                for group in groups:
                    group["experienced"].begin(1)
                    group["random"].begin(1)
                    group["novice"].begin(1)
            targets = spec["checkpoints"] if phase != "return" else [0]
            previous = 0
            for target in targets:
                delta = target - previous
                forecast = 2 * rate * upper_actions(spec, phase, delta)
                if forecast > seconds - (time.monotonic() - budget.start):
                    raise BudgetExceeded("next stage exceeds conservative wall forecast")
                data = engine.stage(groups, phase, target, spec, make, budget)
                data["forecast_seconds"] = forecast
                data["resources"] = budget.metrics()
                if phase == "return":
                    data["retention_after_minus_before"] = engine.retention(before_return, data, spec)
                    data["transfer_auc"] = engine.transfer_auc(door_stages, spec)
                    ci = data["transfer_auc"]["bootstrap_95"]
                    data["transfer_verdict"] = ("POSITIVE" if ci[0] > 0 else
                                                "NEGATIVE" if ci[1] < 0 else "INCONCLUSIVE")
                publish_stage(out, f"{phase}-{target}", data, spec)
                completed.append(f"{phase}-{target}")
                if phase == "door":
                    door_stages.append(data)
                if phase == "empty" and target == spec["checkpoints"][-1]:
                    before_return = data
                if phase == "return":
                    primary = data["transfer_verdict"]
                if delta > 0:
                    n = upper_actions(spec, phase, delta) - (
                        len(spec["life_ids"]) * (3 if phase == "door" else 2)
                        * (1 if phase == "door" else 2) * spec["probe_episodes"] * spec["horizon"])
                    measured.append(data["stage_wall_seconds"] / (n + actual_actions(data)))
                    rate = max(measured[-2:])
                previous = target
        status, reason = "COMPLETE", "registered schedule completed"
    except (BudgetExceeded, KeyboardInterrupt) as exc:
        status, reason = "STOPPED", str(exc) or "keyboard interrupt"
    except Exception as exc:
        status, reason = "ERROR", f"{type(exc).__name__}: {exc}"
    finally:
        for group in groups:
            for life in group.values():
                life.close()
    atomic(out / "status.json", {"status": status, "reason": reason, "completed_stages": completed,
                                 "transfer_verdict": primary, "resources": budget.metrics(),
                                 "resume": "NOT_SUPPORTED"})
    return 0 if status == "COMPLETE" else 1 if status == "ERROR" else 2


def worker(spec, out, seconds, review_path, lock, review_digest, channel, parent_pid):
    if (verify_lock() != lock or review_hash(review_path, lock) != review_digest
            or spec != json.loads((HERE / "spec.json").read_bytes())
            or not 1 <= seconds <= spec["cpu_wall_limit_seconds"]):
        raise ValueError("worker authorization mismatch")
    v2.check_runtime()
    await_supervisor(channel, parent_pid)
    sys.exit(execute(spec, out, seconds, engine.factory))


def supervise(spec, out, seconds, review_path=None, lock=None, review_digest=None):
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=worker, args=(spec, out, seconds, review_path, lock,
                                                   review_digest, child, os.getpid()))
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
        return 2 if failure else process.exitcode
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
                                  "seconds": args.seconds, "resume": "NOT_SUPPORTED"})
        return supervise(spec, out, args.seconds, external(args.review), lock, review)
    except (ValueError, OSError, KeyError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
