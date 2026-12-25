"""Supervised exploratory runner. A separately authored review is required to start."""
import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

from .runtime import BudgetExceeded, await_supervisor, process_usage, supervise
from .session import Session, probe
from .state import atomic_write, canonical, local_root, read_snapshot

HERE = Path(__file__).resolve().parent
POINTS = (0, 10000, 100000, 1000000)
METHODS = ("eligibility", "random")
PROBES = 4
LIMIT = 7200


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def text_hash(path):
    return sha(path.read_bytes().replace(b"\r\n", b"\n"))


def verify_lock():
    raw = (HERE / "lock.json").read_bytes()
    lock = json.loads(raw)
    files = {p.name: text_hash(p) for p in HERE.iterdir()
             if p.is_file() and p.name not in ("lock.json",)}
    bridge = HERE.parent / "minigrid_seed_bridge" / "policy.py"
    if lock["files"] != files or lock["bridge_sha256"] != text_hash(bridge):
        raise ValueError("source lock mismatch")
    return sha(raw.replace(b"\r\n", b"\n"))


def check_versions():
    if sys.version.split()[0] != "3.12.10":
        raise ValueError("registered Python version is 3.12.10")
    for name, version in json.loads((HERE / "versions.json").read_text()).items():
        if importlib.metadata.version(name) != version:
            raise ValueError(f"dependency version mismatch: {name}")


def verify_review(path, lock):
    with Path(path).open("rb") as f:
        raw = f.read(16385)
    if len(raw) > 16384:
        raise ValueError("review too large")
    review = json.loads(raw)
    if (set(review) != {"reviewer", "decision", "lock_sha256", "evidence"}
            or review["reviewer"] not in ("ARGON", "POPPER")
            or review["decision"] != "AUTHORIZE_EXPLORATORY"
            or review["lock_sha256"] != lock or not isinstance(review["evidence"], str)
            or not review["evidence"].strip()):
        raise ValueError("independent scope/faithfulness review required")
    return sha(raw)


def low_priority():
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes as w
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.GetCurrentProcess.restype = w.HANDLE
        k.SetPriorityClass.argtypes = [w.HANDLE, w.DWORD]
        if not k.SetPriorityClass(k.GetCurrentProcess(), 0x4000):
            raise OSError(ctypes.get_last_error(), "SetPriorityClass failed")
    else:
        os.nice(5)


@contextlib.contextmanager
def exclusive(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".run-lock").open("a+b") as f:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                yield
            finally:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)


def session_path(root, slot, method):
    return root / f"life-{slot}-{method}.json"


def worker(root, lock, review, limit, fresh, channel, parent_pid):
    await_supervisor(channel, parent_pid)
    low_priority()
    if verify_lock() != lock:
        raise ValueError("lock changed")
    check_versions()
    start, cpu = time.monotonic(), time.process_time()

    def check():
        if max(time.monotonic() - start, time.process_time() - cpu) >= limit - 3:
            raise BudgetExceeded("registered resource limit")

    sessions = {}
    try:
        paths = [session_path(root, slot, method) for slot in range(3) for method in METHODS]
        if (fresh and any(p.exists() for p in paths)) or (not fresh and not all(p.exists() for p in paths)):
            raise ValueError("incomplete or unexpected life snapshots; refusing silent rebirth")
        for slot in range(3):
            for method in METHODS:
                path = session_path(root, slot, method)
                if path.exists():
                    data = read_snapshot(path)
                    if data["lock"] != lock or data["review"] != review:
                        raise ValueError("snapshot belongs to another registration/review")
                    session = Session.restore(data["session"], check=check)
                    if (session.slot, session.method) != (slot, method):
                        raise ValueError("session identity mismatch")
                else:
                    session = Session(slot, method)
                sessions[slot, method] = session

        def save(key):
            atomic_write(session_path(root, *key), {"lock": lock, "review": review,
                                                    "session": sessions[key].state()})

        if fresh:
            for key in sessions:
                save(key)

        # Interleave lives and methods in bounded chunks so early points survive a stop.
        for target in POINTS:
            while any(s.stats["steps"] < target for s in sessions.values()):
                for key, session in sessions.items():
                    end = min(target, session.stats["steps"] + 10000)
                    while session.stats["steps"] < end:
                        check()
                        session.step()
                    save(key)
            for key, session in sessions.items():
                point = str(target)
                if point not in session.probes:
                    if session.stats["steps"] != target:
                        raise ValueError("missing historical probe")
                    before = sha(canonical(session.state()))
                    rows = probe(session, PROBES, check)
                    if sha(canonical(session.state())) != before:
                        raise ValueError("frozen probe changed learner")
                    session.probes[point] = rows
                    save(key)
    except BudgetExceeded:
        # A partially loaded set must never overwrite sessions not yet restored.
        if len(sessions) == 3 * len(METHODS):
            for key, session in sessions.items():
                save(key)
        print("RESOURCE_STOP", file=sys.stderr, flush=True)
        sys.exit(75)


def run(root, review_path):
    lock = verify_lock()
    check_versions()
    review = verify_review(review_path, lock)
    root = local_root(root)
    with exclusive(root):
        manifest = root / "manifest.json"
        identity = {"lock": lock, "review": review}
        fresh = not manifest.exists()
        if fresh:
            if any(p.name != ".run-lock" for p in root.iterdir()):
                raise ValueError("new life requires an empty local directory")
            atomic_write(manifest, identity)
        elif read_snapshot(manifest) != identity:
            raise ValueError("run manifest does not match lock/review")
        ledger = root / "budget.json"
        if not fresh and not ledger.exists():
            raise ValueError("missing budget ledger; refusing budget reset")
        used = read_snapshot(ledger)["charged_seconds"] if ledger.exists() else 0
        remaining = LIMIT - used
        if remaining < 10:
            raise ValueError("cumulative resource budget exhausted")
        # Reserve the remaining budget before launch. An abnormal supervisor exit
        # leaves the reservation in place and cannot silently reset the budget.
        atomic_write(ledger, {"charged_seconds": LIMIT})
        start = time.monotonic()
        charge = None
        try:
            code, measured = supervise(worker, (root, lock, review, remaining, fresh), limit=remaining)
            charge = measured + 1
        finally:
            # On watchdog failure both processes may have run concurrently.
            if charge is None:
                charge = 2 * (time.monotonic() - start) + 1
            atomic_write(ledger, {"charged_seconds": min(LIMIT, used + charge)})
        return code


def describe(stats):
    n = stats["steps"]
    episodes = stats["episodes"]
    return dict(stats, mean_entropy_nats=stats["entropy_sum"] / n if n else None,
                reward_per_step=stats["reward"] / n if n else None,
                mean_survival_steps=stats["survival_steps"] / episodes if episodes else None)


def probe_metrics(rows):
    steps = sum(r["steps"] for r in rows)
    episodes = sum(r["episodes"] for r in rows)
    return {"mean_episode_reward": sum(r["reward"] for r in rows) / episodes,
            "reward_per_step": sum(r["reward"] for r in rows) / steps,
            "mean_survival_steps": sum(r["survival_steps"] for r in rows) / episodes,
            "mean_entropy_nats": sum(r["entropy_sum"] for r in rows) / steps}


def summary(root):
    root = local_root(root)
    lock = verify_lock()
    rows = []
    for slot in range(3):
        for method in METHODS:
            path = session_path(root, slot, method)
            if not path.exists():
                continue
            data = read_snapshot(path)
            if data["lock"] != lock:
                raise ValueError("lock mismatch")
            s = data["session"]
            rows.append({"slot": slot, "method": method, "train": describe(s["stats"]),
                         "frozen_probes": {p: [describe(r) for r in rs]
                                           for p, rs in s["probes"].items()}})
    comparisons = {}
    by_key = {(r["slot"], r["method"]): r for r in rows}
    for point in map(str, POINTS):
        differences = {}
        for slot in range(3):
            pair = [by_key.get((slot, m), {}).get("frozen_probes", {}).get(point)
                    for m in METHODS]
            if any(p is None for p in pair):
                continue
            a, b = map(probe_metrics, pair)
            differences[str(slot)] = {k: a[k] - b[k] for k in a}
        if differences:
            keys = next(iter(differences.values())).keys()
            comparisons[point] = {"eligibility_minus_random_by_life": differences,
                                  "mean_difference": {k: sum(d[k] for d in differences.values())
                                                      / len(differences) for k in keys}}
    complete = len(rows) == 6 and all(str(POINTS[-1]) in r["frozen_probes"] for r in rows)
    return {"status": "COMPLETE" if complete else ("PARTIAL" if rows else "NOT_RUN"),
            "comparisons": comparisons, "lives": rows,
            "budget": read_snapshot(root / "budget.json") if (root / "budget.json").exists() else None,
            "energy": "NOT_MEASURED"}


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("verify")
    p = sub.add_parser("run")
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--review", required=True, type=Path)
    p = sub.add_parser("summary")
    p.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "verify":
        print(verify_lock())
    elif args.command == "summary":
        print(canonical(summary(args.root)).decode())
    else:
        return run(args.root, args.review)
    return 0


if __name__ == "__main__":
    sys.exit(main())
