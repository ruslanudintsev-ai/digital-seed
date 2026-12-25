"""Private atomic snapshots with compare-and-swap and explicit recovery."""
from pathlib import Path

from digital_seed.lifelong import atomic_write, safe_file, secure_directory, writer_lock
from experiments.minigrid_life_checkpoint import storage as base
from experiments.minigrid_life_checkpoint.codec import canonical, fields, parse, require, sha
from .state import Transfer

MAX_BYTES = 32 * 1024**2


def directory(path, create=False):
    path = base.checkpoint_directory(Path(path))
    secure_directory(path, create=create)
    return path


def read(path):
    safe_file(path)
    with path.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    require(len(raw) <= MAX_BYTES, "snapshot size limit")
    return raw


def save(runner, path, lock, runtime):
    budget = base.OperationBudget()
    path = directory(path, create=True)
    body = {"schema": 1, "lock": lock, "runtime": runtime, "spec": runner.spec,
            "state": runner.state()}
    raw = canonical({**body, "sha256": sha(canonical(body))}) + b"\n"
    require(len(raw) <= MAX_BYTES, "snapshot size limit")
    budget.check()
    with writer_lock(path):
        current, previous = path / "checkpoint.json", path / "checkpoint.previous.json"
        safe_file(current)
        safe_file(previous)
        if current.exists():
            old = read(current)
            require(runner.token == (path, sha(old)), "stale checkpoint writer")
            atomic_write(previous, old)
        else:
            require(runner.token is None and not previous.exists(), "checkpoint missing")
            require(all(p.name == ".writer-lock" for p in path.iterdir()), "unexpected checkpoint files")
        budget.check()
        atomic_write(current, raw)
        runner.token = (path, sha(raw))


def load(path, spec, lock, runtime, make, *, previous=False):
    budget = base.OperationBudget()
    path = directory(path)
    with writer_lock(path):
        raw = read(path / ("checkpoint.previous.json" if previous else "checkpoint.json"))
        obj = parse(raw)
        fields(obj, "schema lock runtime spec state sha256")
        body = {k: v for k, v in obj.items() if k != "sha256"}
        require(obj["schema"] == 1 and obj["sha256"] == sha(canonical(body)), "snapshot checksum mismatch")
        require(obj["lock"] == lock and obj["runtime"] == runtime and obj["spec"] == spec,
                "snapshot identity mismatch")
        budget.check()
        runner = Transfer.restore(obj["state"], spec, make, budget.check)
        runner.token = None if previous else (path, sha(raw))
        return runner
