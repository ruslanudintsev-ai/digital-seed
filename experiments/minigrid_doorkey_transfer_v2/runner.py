"""Supervised, resumable transfer study. Scientific execution requires POPPER."""
import os

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import json
import multiprocessing
from pathlib import Path
import sys
import time
import uuid

from digital_seed.lifelong import atomic_write, safe_file
from experiments.minigrid_doorkey_transfer import runner as old_runner, engine as old
from experiments.minigrid_eligibility_v2.runtime import await_supervisor, process_usage
from experiments.minigrid_life_checkpoint import storage as base
from experiments.minigrid_life_checkpoint.codec import canonical, fields, parse, require, sha
from . import storage
from .state import Transfer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CHECKS = [*old_runner.CHECKS, "checkpoint_resume", "cumulative_budget"]
OWN = ("__init__.py", ".gitattributes", "spec.json", "state.py", "storage.py", "runner.py",
       "test_resume.py", "PROTOCOL.md")


def lock_contents():
    old_runner.verify_lock()
    base.verify_lock()
    def text_hash(path):
        return sha(path.read_bytes().replace(b"\r\n", b"\n"))
    return {"schema": 2, "text_hash": "sha256-lf",
            "historical_transfer_lock_sha256": text_hash(old_runner.HERE / "lock.json"),
            "checkpoint_lock_sha256": text_hash(base.HERE / "lock.json"),
            "files": {name: text_hash(HERE / name) for name in OWN}}


def verify_lock():
    raw = (HERE / "lock.json").read_bytes()
    require(parse(raw) == lock_contents(), "registration lock mismatch")
    return sha(raw)


def review_hash(path, lock):
    path = old_runner.external(path)
    with path.open("rb") as f:
        raw = f.read(16385)
    require(len(raw) <= 16384, "review size limit")
    review = parse(raw)
    fields(review, "reviewer decision lock_sha256 checks evidence")
    require(review["reviewer"] == "POPPER" and review["decision"] == "AUTHORIZE_TRANSFER"
            and review["lock_sha256"] == lock and review["checks"] == CHECKS,
            "independent POPPER authorization for exact V2 lock required")
    fields(review["evidence"], "path sha256")
    evidence = Path(review["evidence"]["path"])
    evidence = old_runner.external(evidence if evidence.is_absolute() else path.parent / evidence)
    require(evidence != path, "review cannot be its own evidence")
    with evidence.open("rb") as f:
        data = f.read(1024**2 + 1)
    require(len(data) <= 1024**2 and sha(data) == review["evidence"]["sha256"]
            and lock.encode() in data, "review evidence mismatch")
    return sha(raw)


def write(path, obj):
    atomic_write(path, canonical(obj) + b"\n")


def export(runner, out, spec):
    """Only aggregate results leave the checkpoint format."""
    out = storage.directory(out, create=True)
    for record in runner.stages:
        data = record["payload"]
        name = f"stage-{data['phase']}-{data['own_actions_in_phase']}.json"
        path = out / name
        raw = canonical(data) + b"\n"
        safe_file(path)
        if path.exists():
            require(storage.read(path) == raw, "published stage mismatch")
        else:
            used = sum(p.stat().st_size for p in out.iterdir() if p.is_file())
            require(used + len(raw) + 65536 <= spec["output_limit_bytes"], "output budget exceeded")
            atomic_write(path, raw)


def execute(spec, root, lock, runtime, make=old.factory, *, resume=False,
            session_seconds=7200, remaining=7200, pause_at=None):
    """Single-owner action loop. pause_at is used only by engineering fixtures."""
    start = time.monotonic()
    runner = (storage.load(root / "state", spec, lock, runtime, make) if resume
              else Transfer(spec, make))
    if not resume:
        require(not (root / "state").exists(), "state already exists; use resume")
    saved_actions = runner.budget_used
    forecast_stage = -1
    try:
        if not resume:
            storage.save(runner, root / "state", lock, runtime)
        export(runner, root / "results", spec)
        ticks = 0
        while not runner.complete:
            if ticks % 128 == 0 or pause_at is not None:
                elapsed = time.monotonic() - start
                if ((root / "STOP").exists() or elapsed >= session_seconds - min(5, session_seconds / 4)
                        or elapsed >= remaining - min(5, remaining / 4)
                        or (pause_at is not None and pause_at(runner))):
                    storage.save(runner, root / "state", lock, runtime)
                    export(runner, root / "results", spec)
                    return "PAUSED"
            i = runner.tasks[runner.task][0]
            # The original conservative planning rate bounds each new stage.
            if (forecast_stage != i and runner.mode == "train" and
                    (runner.task == 0 or runner.tasks[runner.task - 1][0] != i)):
                phase, target = runner.schedule[i]
                prev = spec["checkpoints"][spec["checkpoints"].index(target) - 1] if target else 0
                if phase == "return":
                    prev = 0
                forecast = 2 * (30.375 / (9 * 4096)) * old_runner.upper_actions(
                    spec, phase, target - prev)
                if forecast > remaining - (time.monotonic() - start):
                    storage.save(runner, root / "state", lock, runtime)
                    return "BUDGET_STOP"
                forecast_stage = i
            runner.tick()
            ticks += 1
            if runner.complete or len(runner.stages) > i or runner.budget_used - saved_actions >= 4096:
                storage.save(runner, root / "state", lock, runtime)
                export(runner, root / "results", spec)
                saved_actions = runner.budget_used
        return "COMPLETE"
    finally:
        runner.close()


def worker(root, spec, lock, review_path, review_digest, session, seconds, remaining,
           resume, channel, parent_pid):
    require(verify_lock() == lock and review_hash(review_path, lock) == review_digest,
            "worker authorization mismatch")
    require(spec == parse((HERE / "spec.json").read_bytes()), "worker spec mismatch")
    runtime = base.checked_runtime()
    await_supervisor(channel, parent_pid)
    try:
        status = execute(spec, root, lock, runtime, resume=resume,
                         session_seconds=seconds, remaining=remaining)
        error = None
    except Exception as exc:
        status, error = "ERROR", f"{type(exc).__name__}: {exc}"
    write(root / "worker-final.json", {"session": session, "status": status, "error": error,
                                       "cpu_seconds": time.process_time(), "energy": "NOT_MEASURED"})
    sys.exit(0 if status == "COMPLETE" else 2 if status != "ERROR" else 1)


def supervise(root, spec, lock, review_path, review_digest, seconds, resume, *, _worker=worker):
    """Reserve the whole session before launch; a crash keeps the reservation."""
    from digital_seed.lifelong import writer_lock
    root = storage.directory(root, create=not resume)
    with writer_lock(root):
        ledger_path = root / "budget.json"
        identity = {"lock": lock, "review": review_digest}
        if resume:
            ledger = parse(storage.read(ledger_path))
            require(ledger["identity"] == identity, "budget identity mismatch")
        else:
            require(not ledger_path.exists(), "run already exists")
            ledger = {"identity": identity, "wall_charged": 0.0, "cpu_charged": 0.0, "session": None}
        limit = spec["cpu_wall_limit_seconds"]
        remaining = min(limit - ledger["wall_charged"], limit - ledger["cpu_charged"])
        seconds = min(seconds, int(remaining))
        require(seconds >= 10, "cumulative CPU/wall budget exhausted")
        session = uuid.uuid4().hex
        ledger["wall_charged"] += seconds
        ledger["cpu_charged"] += seconds
        ledger["session"] = session
        write(ledger_path, ledger)
        ctx = multiprocessing.get_context("spawn")
        parent, child = ctx.Pipe()
        process = ctx.Process(target=_worker, args=(root, spec, lock, review_path, review_digest,
                              session, seconds, remaining, resume, child, os.getpid()))
        start, cpu = time.monotonic(), time.process_time()
        started, failure, peak = False, None, 0
        try:
            process.start()
            child.close()
            while process.is_alive():
                try:
                    wc, wp = process_usage(process)
                except OSError:
                    if not process.is_alive():
                        break
                    raise
                peak = max(peak, wp + process_usage()[1])
                if (time.monotonic() - start >= seconds or wc + time.process_time() - cpu >= seconds
                        or peak > spec["rss_limit_bytes"]):
                    failure = "supervisor resource limit"
                    break
                if not started and parent.poll():
                    require(parent.recv() == ("ready", process.pid), "invalid handshake")
                    parent.send("start")
                    started = True
                time.sleep(0.05)
            if failure and process.is_alive():
                process.kill()
            process.join()
            final = None
            path = root / "worker-final.json"
            if path.exists():
                final = parse(storage.read(path))
            if not failure and started and final and final["session"] == session:
                wall = min(seconds, time.monotonic() - start + 0.1)
                used_cpu = min(seconds, final["cpu_seconds"] + time.process_time() - cpu + 0.1)
                ledger["wall_charged"] -= seconds - wall
                ledger["cpu_charged"] -= seconds - used_cpu
            ledger["session"] = None
            write(ledger_path, ledger)
            write(root / "supervisor.json", {"failure": failure, "worker_exitcode": process.exitcode,
                  "peak_combined_rss_sample_bytes": peak, "budget": ledger, "energy": "NOT_MEASURED"})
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
    for command in ("run", "resume"):
        p = sub.add_parser(command)
        p.add_argument("--review", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--seconds", type=int, default=7200)
    args = parser.parse_args()
    try:
        if args.command == "lock":
            print(json.dumps(lock_contents(), sort_keys=True, indent=2))
            return 0
        lock = verify_lock()
        review_path = old_runner.external(args.review)
        review = review_hash(review_path, lock)
        spec = parse((HERE / "spec.json").read_bytes())
        require(10 <= args.seconds <= spec["cpu_wall_limit_seconds"], "invalid session limit")
        base.checked_runtime()
        return supervise(old_runner.external(args.out), spec, lock, review_path, review,
                         args.seconds, args.command == "resume")
    except (ValueError, OSError, KeyError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
