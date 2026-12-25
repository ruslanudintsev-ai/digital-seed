"""Bounded continuation. Only the supervised worker can import the audited life."""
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

from digital_seed.lifelong import atomic_write, writer_lock
from experiments.minigrid_doorkey_transfer_v2 import runner as v2
from experiments.minigrid_doorkey_transfer_v2.state import Transfer
from experiments.minigrid_eligibility_v2.runtime import await_supervisor, process_usage
from experiments.minigrid_life_checkpoint import storage as base
from experiments.minigrid_life_checkpoint.codec import canonical, fields, parse, require, sha
from . import storage

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OWN = ("__init__.py", ".gitattributes", "continuation.json", "PROTOCOL.md",
       "runner.py", "storage.py", "test_continuation.py")
CHECKS = [*v2.CHECKS, "audited_source_read_only", "incremental_budget_recovery",
          "combined_rss", "fresh_process_replay"]
AUDIT = "research/POPPER-MINIGRID-DOORKEY-TRANSFER-V2-RESULT.ru.md"


def manifest():
    return parse((HERE / "continuation.json").read_bytes())


def lock_contents():
    require(v2.verify_lock() == manifest()["source_lock_sha256"], "V2 lock mismatch")
    def digest(path):
        return sha(path.read_bytes().replace(b"\r\n", b"\n"))
    return {"schema": 1, "text_hash": "sha256-lf",
            "source_lock_sha256": v2.verify_lock(), "audit_sha256": digest(ROOT / AUDIT),
            "files": {name: digest(HERE / name) for name in OWN}}


def verify_lock():
    raw = (HERE / "lock.json").read_bytes()
    require(parse(raw) == lock_contents(), "continuation lock mismatch")
    return sha(raw)


def review_hash(path, lock):
    path = base.checkpoint_directory(path)
    with path.open("rb") as stream:
        raw = stream.read(16385)
    require(len(raw) <= 16384, "review size limit")
    review = parse(raw)
    fields(review, "reviewer decision lock_sha256 checks evidence")
    require(review["reviewer"] == "POPPER" and review["decision"] == "AUTHORIZE_CONTINUATION"
            and review["lock_sha256"] == lock and review["checks"] == CHECKS,
            "independent POPPER authorization for exact continuation lock required")
    fields(review["evidence"], "path sha256")
    evidence = Path(review["evidence"]["path"])
    evidence = base.checkpoint_directory(evidence if evidence.is_absolute() else path.parent / evidence)
    require(evidence != path, "review cannot be its own evidence")
    with evidence.open("rb") as stream:
        data = stream.read(1024**2 + 1)
    require(len(data) <= 1024**2 and sha(data) == review["evidence"]["sha256"]
            and lock.encode() in data, "review evidence mismatch")
    return sha(raw)


def separate(source, out):
    source = base.checkpoint_directory(source)
    out = base.checkpoint_directory(out)
    require(not (source == out or source in out.parents or out in source.parents),
            "source and output must be disjoint")
    require(out == source.with_name(source.name + "-continuation"),
            "use the single continuation directory beside the source")
    return source, out


def child_cpu(process, prior_usage):
    """Read the terminated worker's CPU time before closing its process handle."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes as w
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetProcessTimes.argtypes = [w.HANDLE] + [ctypes.POINTER(w.FILETIME)] * 4
        times = [w.FILETIME() for _ in range(4)]
        if not kernel.GetProcessTimes(w.HANDLE(process.sentinel), *(ctypes.byref(t) for t in times)):
            raise OSError("GetProcessTimes failed")
        return sum(((t.dwHighDateTime << 32) + t.dwLowDateTime) / 10**7 for t in times[2:])
    import resource
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime - prior_usage


def reaped_cpu():
    if os.name == "nt":
        return 0.0
    import resource
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def execute(spec, root, source, pins, old_lock, lock, runtime, make, *,
            resume, seconds, remaining, pause_at=None):
    """All source access is read-only. pause_at is for synthetic fixtures only."""
    start, cpu = time.monotonic(), time.process_time()
    raw = storage.verify_archive(source, pins, spec, old_lock, runtime)
    r = (storage.load(root / "state", spec, lock, runtime, make) if resume
         else storage.restore(raw, spec, old_lock, runtime, make))
    saved = r.budget_used
    try:
        if not resume:
            storage.save(r, root / "state", lock, runtime)
        v2.export(r, root / "results", spec)
        ticks = 0
        forecast_stage = -1
        while not r.complete:
            if ticks % 128 == 0 or pause_at is not None:
                elapsed = max(time.monotonic() - start, time.process_time() - cpu)
                if ((root / "STOP").exists() or elapsed >= min(seconds, remaining) - min(5, seconds / 4)
                        or (pause_at is not None and pause_at(r))):
                    storage.save(r, root / "state", lock, runtime)
                    v2.export(r, root / "results", spec)
                    return "PAUSED"
            i = r.tasks[r.task][0]
            if (forecast_stage != i and r.mode == "train" and
                    (r.task == 0 or r.tasks[r.task - 1][0] != i)):
                phase, target = r.schedule[i]
                prev = spec["checkpoints"][spec["checkpoints"].index(target) - 1] if target else 0
                if phase == "return":
                    prev = 0
                forecast = 2 * (30.375 / (9 * 4096)) * v2.old_runner.upper_actions(spec, phase, target - prev)
                if forecast > remaining - (time.monotonic() - start):
                    storage.save(r, root / "state", lock, runtime)
                    return "BUDGET_STOP"
                forecast_stage = i
            r.tick()
            ticks += 1
            if r.complete or len(r.stages) > i or r.budget_used - saved >= 4096:
                storage.save(r, root / "state", lock, runtime)
                v2.export(r, root / "results", spec)
                saved = r.budget_used
        return "COMPLETE"
    finally:
        r.close()


def worker(root, source, lock, review_path, review_digest, session, seconds, remaining,
           resume, channel, parent_pid):
    lease = storage.directory(root / "worker-lease")
    with writer_lock(lease):
        await_supervisor(channel, parent_pid)
        try:
            require(verify_lock() == lock and review_hash(review_path, lock) == review_digest,
                    "worker authorization mismatch")
            runtime = base.checked_runtime()
            spec = parse((v2.HERE / "spec.json").read_bytes())
            status = execute(spec, root, source, manifest(), v2.verify_lock(), lock, runtime,
                             v2.old.factory, resume=resume, seconds=seconds, remaining=remaining)
            error = None
        except Exception as exc:
            status, error = "ERROR", f"{type(exc).__name__}: {exc}"
        v2.write(root / "worker-final.json", {"session": session, "status": status, "error": error,
                 "cpu_seconds": time.process_time(), "energy": "NOT_MEASURED"})
        sys.exit(0 if status == "COMPLETE" else 2 if status != "ERROR" else 1)


def supervise(root, source, lock, review_path, review_digest, seconds, resume, *,
              limit=3600, rss=storage.RSS_LIMIT, _worker=worker):
    source, root = separate(source, root)
    root = storage.directory(root, create=not resume)
    with writer_lock(root):
        if not resume:
            require(all(p.name == ".writer-lock" for p in root.iterdir()), "output directory must be empty")
        lease = storage.directory(root / "worker-lease", create=True)
        ledger_path = root / "budget.json"
        identity = {"lock": lock, "review": review_digest, "source": manifest()["source_checkpoint_sha256"]}
        if resume:
            ledger = parse(storage.read(ledger_path))
            require(ledger["identity"] == identity, "budget identity mismatch")
            require((root / "state" / "checkpoint.json").is_file(), "resume checkpoint missing")
            # A lost supervisor keeps its entire reservation. An active worker blocks recovery.
            with writer_lock(lease):
                ledger["session"] = None
        else:
            require(not ledger_path.exists(), "run already exists")
            ledger = {"identity": identity, "wall_charged": 0.0, "cpu_charged": 0.0, "session": None}
        remaining = min(limit - ledger["wall_charged"], limit - ledger["cpu_charged"])
        seconds = min(seconds, int(remaining))
        require(seconds >= 10, "incremental CPU/wall budget exhausted")
        session = uuid.uuid4().hex
        ledger["wall_charged"] += seconds
        ledger["cpu_charged"] += seconds
        ledger["session"] = session
        v2.write(ledger_path, ledger)
        ctx = multiprocessing.get_context("spawn")
        parent, child = ctx.Pipe()
        process = ctx.Process(target=_worker, args=(root, source, lock, review_path, review_digest,
                              session, seconds, remaining, resume, child, os.getpid()))
        start, cpu, prior = time.monotonic(), time.process_time(), reaped_cpu()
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
                        or peak > rss):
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
            wall_used = time.monotonic() - start
            try:
                cpu_used = child_cpu(process, prior) + time.process_time() - cpu
            except OSError:
                cpu_used = seconds
            if wall_used >= seconds or cpu_used >= seconds:
                failure = failure or "supervisor resource limit"
            path = root / "worker-final.json"
            final = parse(storage.read(path)) if path.exists() else None
            if not failure and started and final and final["session"] == session:
                wall = min(seconds, wall_used + 0.1)
                used_cpu = min(seconds, cpu_used + 0.1)
                ledger["wall_charged"] -= seconds - wall
                ledger["cpu_charged"] -= seconds - used_cpu
            ledger["session"] = None
            v2.write(ledger_path, ledger)
            v2.write(root / "supervisor.json", {"failure": failure, "worker_exitcode": process.exitcode,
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
    p = sub.add_parser("verify-source", help="read-only checkpoint and environment replay")
    p.add_argument("--source", type=Path, required=True)
    for command in ("run", "resume"):
        p = sub.add_parser(command)
        p.add_argument("--source", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--review", type=Path, required=True)
        p.add_argument("--seconds", type=int, default=3600)
    args = parser.parse_args()
    try:
        if args.command == "lock":
            print(json.dumps(lock_contents(), sort_keys=True, indent=2))
            return 0
        lock = verify_lock()
        if args.command == "verify-source":
            runtime = base.checked_runtime()
            spec = parse((v2.HERE / "spec.json").read_bytes())
            old_lock = v2.verify_lock()
            raw = storage.verify_archive(args.source, manifest(), spec, old_lock, runtime)
            r = storage.restore(raw, spec, old_lock, runtime, v2.old.factory)
            try:
                require(canonical(r.state()) == canonical(storage.decode(raw, spec, old_lock, runtime)),
                        "restored state mismatch")
                print(json.dumps({"status": "PASS", "lock_sha256": lock,
                                  "task": r.task, "budget_used": r.budget_used,
                                  "learning": "NOT_RUN"}))
            finally:
                r.close()
            return 0
        review_path = base.checkpoint_directory(args.review)
        review = review_hash(review_path, lock)
        pins = manifest()
        require(10 <= args.seconds <= pins["incremental_cpu_wall_limit_seconds"], "invalid session limit")
        require(pins["combined_rss_limit_bytes"] == storage.RSS_LIMIT, "RSS contract mismatch")
        return supervise(args.out, args.source, lock, review_path, review, args.seconds,
                         args.command == "resume", limit=pins["incremental_cpu_wall_limit_seconds"],
                         rss=pins["combined_rss_limit_bytes"])
    except (ValueError, OSError, KeyError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
