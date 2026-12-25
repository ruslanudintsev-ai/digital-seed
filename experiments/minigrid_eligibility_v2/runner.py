"""Register and run the isolated experiment after phase-specific review."""
import argparse
import json
from pathlib import Path
import sys

from .runtime import (Budget, BudgetExceeded, CPU_LIMIT, WALL_LIMIT, RSS_LIMIT,
                      await_supervisor, supervise)
from .scope import load_review, sha, verify_binding
from . import engine, metrics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULT_LIMIT = 8 * 1024**2
TRACE_LIMIT = 1024**2
BRIDGE_HASHES = {
    "experiments/minigrid_seed_bridge/policy.py":
        "1f13d6125ee22a6ccb5a01fa01c3618e43e70a750e8cdbe0cce490137a31bc1a",
    "experiments/minigrid_seed_bridge/bridge.py":
        "817e23bd229620447a7b5edd812e68b6f2541d7e0940ca5f26f838dcdbc40ac7",
}
Q_HASH = "2bb9c704c31942666141d02f3532e6c8a166a3543b7b1a304ba8a97d7626a28c"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def external(path):
    p = Path(path).resolve()
    if p == ROOT or ROOT in p.parents or any((q / ".git").exists() for q in (p, *p.parents)):
        raise ValueError("review and output must be outside Git worktrees")
    return p


def lock_contents():
    names = ["experiments/minigrid_eligibility_v2/" + n for n in (
        "__init__.py", "q_control.py", "scope.py", "engine.py", "metrics.py", "runtime.py",
        "runner.py", "test_experiment.py", "spec.json", "PROTOCOL.md",
        "REGISTRATION-DIFF.md", ".gitattributes")]
    names += list(BRIDGE_HASHES) + [
        "experiments/minigrid_seed_bridge/__init__.py",
        "experiments/minigrid_preparation/__init__.py",
        "experiments/minigrid_preparation/adapter.py",
        "experiments/minigrid_preparation/requirements.txt"]
    hashes = {name: sha((ROOT / name).read_bytes().replace(b"\r\n", b"\n")) for name in names}
    if any(hashes[name] != expected for name, expected in BRIDGE_HASHES.items()):
        raise ValueError("bridge source differs from 69b1afc")
    if hashes["experiments/minigrid_eligibility_v2/q_control.py"] != Q_HASH:
        raise ValueError("Q source differs from the V3 copy")
    return {"schema": 1, "text_hash": "sha256-lf", "files": hashes}


def verify_lock():
    raw = (HERE / "lock.json").read_bytes()
    if json.loads(raw) != lock_contents():
        raise ValueError("registration lock mismatch")
    return sha(raw)


def check_runtime():
    import importlib.metadata
    if sys.version_info[:3] != (3, 12, 10):
        raise ValueError("registered runtime requires Python 3.12.10")
    for line in (ROOT / "experiments/minigrid_preparation/requirements.txt").read_text().splitlines():
        if line.strip():
            name, version = line.strip().split("==")
            if importlib.metadata.version(name) != version:
                raise ValueError("dependency mismatch: " + name)


def read_spec():
    return json.loads((HERE / "spec.json").read_bytes())


def trace_bytes(lives):
    return b"".join(canonical(row) + b"\n" for row in engine.trace_rows(lives))


def receipt(phase, lock, review, results, trace, gate, dev=None):
    body = {"schema": 1, "phase": phase, "lock_sha256": lock, "review_sha256": review,
            "results_sha256": results, "trace_sha256": trace, "gate": gate,
            "dev_receipt_sha256": dev}
    return {**body, "receipt_sha256": sha(canonical(body))}


def read_limited(path, limit):
    with Path(path).open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("evidence size limit")
    return raw


def verify_dev(directory, lock, dev_review_hash, spec):
    directory = external(directory)
    raw = read_limited(directory / "results.json", RESULT_LIMIT)
    trace = read_limited(directory / "trace.jsonl", TRACE_LIMIT)
    receipt_raw = read_limited(directory / "receipt.json", 16384)
    data = json.loads(raw)
    if (data.get("phase") != "dev" or data.get("status") != "COMPLETE"
            or data.get("lock_sha256") != lock):
        raise ValueError("DEV is not complete for this lock")
    metrics.validate(data["lives"], spec["dev_seeds"], spec)
    resources = data["resources"]
    if (data["summary"] != metrics.summarize(data["lives"], spec)
            or not 0 <= resources["cpu_seconds"] <= CPU_LIMIT
            or not 0 <= resources["wall_seconds"] <= WALL_LIMIT
            or not 0 < resources["peak_rss_bytes"] <= RSS_LIMIT
            or data["trace_sha256"] != sha(trace) or trace != trace_bytes(data["lives"])):
        raise ValueError("DEV feasibility or trace mismatch")
    expected = receipt("dev", lock, dev_review_hash, sha(raw), sha(trace), "FEASIBLE")
    if json.loads(receipt_raw) != expected:
        raise ValueError("DEV receipt mismatch")
    return {"dev_receipt_sha256": sha(receipt_raw), "results_sha256": sha(raw),
            "trace_sha256": sha(trace)}


def preflight(args):
    lock = verify_lock()
    review, review_hash = load_review(external(args.review), lock, args.phase)
    check_runtime()
    spec = read_spec()
    dev = None
    if args.phase == "test":
        if not args.dev_dir or not args.dev_review:
            raise ValueError("TEST requires DEV directory and DEV review")
        _, dev_review_hash = load_review(external(args.dev_review), lock, "dev")
        binding = verify_dev(args.dev_dir, lock, dev_review_hash, spec)
        verify_binding(review, binding)
        dev = binding["dev_receipt_sha256"]
    elif args.dev_dir or args.dev_review:
        raise ValueError("DEV cannot accept prior gate arguments")
    out = external(args.out)
    if out.exists():
        raise ValueError("output already exists")
    return lock, review_hash, spec, dev, out


def _run_worker(args, factory=None):
    budget = Budget()
    lock, review_hash, spec, dev, out = preflight(args)
    out.mkdir(parents=True, exist_ok=False)
    data = {"phase": args.phase, "lock_sha256": lock, "status": "RUNNING", "lives": []}
    try:
        for life in spec[args.phase + "_seeds"]:
            data["lives"].append(engine.life_run(life, spec, factory or engine.make_env, budget))
        budget.check()
        metrics.validate(data["lives"], spec[args.phase + "_seeds"], spec)
        data["summary"] = metrics.summarize(data["lives"], spec)
        data["status"] = "COMPLETE"
    except BudgetExceeded as exc:
        data.update(status="LIMIT", reason=str(exc))
    except Exception as exc:
        data.update(status="ERROR", reason=f"{type(exc).__name__}: {exc}")
    trace = trace_bytes(data["lives"])
    data["trace_sha256"] = sha(trace)
    data["resources"] = budget.metrics()
    raw = canonical(data) + b"\n"
    if len(trace) > TRACE_LIMIT or len(raw) > RESULT_LIMIT:
        data.update(status="LIMIT", reason="evidence storage limit")
        raw = canonical(data) + b"\n"
        raise BudgetExceeded("evidence storage limit")
    resources = data["resources"]
    if (resources["cpu_seconds"] > CPU_LIMIT or resources["wall_seconds"] > WALL_LIMIT
            or resources["peak_rss_bytes"] > RSS_LIMIT):
        data.update(status="LIMIT", reason="final resource check")
        raw = canonical(data) + b"\n"
    gate = ("FEASIBLE" if args.phase == "dev" else
            "PASS" if data["summary"]["primary_criterion"] else "FAIL") if data["status"] == "COMPLETE" else "INVALID"
    (out / "trace.jsonl").write_bytes(trace)
    (out / "results.json").write_bytes(raw)
    (out / "receipt.json").write_bytes(canonical(receipt(
        args.phase, lock, review_hash, sha(raw), sha(trace), gate, dev)) + b"\n")
    print(json.dumps({"status": data["status"], "gate": gate}), flush=True)
    return 1 if gate == "INVALID" else 2 if gate == "FAIL" else 0


def _spawn_worker(args, channel, parent_pid):
    await_supervisor(channel, parent_pid)
    try:
        return_code = _run_worker(args)
    except (ValueError, OSError, KeyError, BudgetExceeded) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return_code = 1
    sys.exit(return_code)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("lock", "fixture"):
        sub.add_parser(name)
    for name in ("run",):
        p = sub.add_parser(name)
        p.add_argument("--phase", choices=("dev", "test"), required=True)
        p.add_argument("--review", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--dev-dir", type=Path)
        p.add_argument("--dev-review", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "lock":
            print(json.dumps(lock_contents(), sort_keys=True, indent=2))
            return 0
        if args.command == "fixture":
            from .test_experiment import fixture_run
            print(json.dumps(fixture_run(), sort_keys=True))
            return 0
        # Validate before starting the worker, then validate again inside it.
        preflight(args)
        return supervise(_spawn_worker, (args,))
    except (ValueError, OSError, KeyError, BudgetExceeded) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
