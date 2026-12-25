"""Atomic local storage. JSON only, with explicit recovery from the previous revision."""
from pathlib import Path

from digital_seed.lifelong import (atomic_write, local_path, safe_file, secure_directory,
                                   writer_lock)
from .codec import (canonical, fields, hash_string, parse, require, runtime_identity, sha)
from .runner_state import Runner, validate_spec

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MAX_BYTES = 32 * 1024**2
SOURCES = (
    "digital_seed/__init__.py",
    "digital_seed/lifelong.py",
    "digital_seed/plasticity.py",
    "digital_seed/synapse.py",
    "digital_seed/neuron.py",
    "experiments/minigrid_seed_bridge/__init__.py",
    "experiments/minigrid_seed_bridge/policy.py",
    "experiments/minigrid_preparation/__init__.py",
    "experiments/minigrid_preparation/adapter.py",
    "experiments/minigrid_preparation/requirements.txt",
    "experiments/minigrid_eligibility_v2/runtime.py",
    "experiments/minigrid_life_checkpoint/__init__.py",
    "experiments/minigrid_life_checkpoint/codec.py",
    "experiments/minigrid_life_checkpoint/environment.py",
    "experiments/minigrid_life_checkpoint/life.py",
    "experiments/minigrid_life_checkpoint/runner_state.py",
    "experiments/minigrid_life_checkpoint/storage.py",
)


def lock_contents():
    return {"schema": 1, "text_hash": "sha256-lf",
            "files": {name: sha((ROOT / name).read_bytes().replace(b"\r\n", b"\n"))
                      for name in SOURCES}}


def verify_lock():
    raw = (HERE / "lock.json").read_bytes()
    require(parse(raw) == lock_contents(), "source lock mismatch")
    return sha(canonical(parse(raw)))


def checkpoint_directory(path):
    directory = local_path(path)
    # The shared path guard handles Git, reparse points and configured OneDrive roots.
    sync_names = ("dropbox", "google drive", "googledrive", "icloud drive", "iclouddrive", "box sync")
    require(not any(p.name.casefold() in sync_names for p in (directory, *directory.parents)),
            "cloud sync path forbidden")
    return directory


def checked_runtime():
    import importlib.metadata
    import sys
    require(sys.version_info[:3] == (3, 12, 10), "Python 3.12.10 required")
    requirements = ROOT / "experiments/minigrid_preparation/requirements.txt"
    for line in requirements.read_text().splitlines():
        if line.strip():
            name, version = line.strip().split("==")
            require(importlib.metadata.version(name) == version, "dependency mismatch: " + name)
    import numpy as np
    result = runtime_identity()
    # Floating point execution can differ across CPU features and NumPy builds.
    result["cpu_features_sha256"] = sha(canonical(np.core._multiarray_umath.__cpu_features__))
    import contextlib
    import io
    import warnings
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Install `pyyaml` for better output", category=UserWarning)
        np.show_config()
    result["numpy_config_sha256"] = sha(buf.getvalue().encode())
    return result


def envelope(state, spec, lock, runtime):
    body = {"schema": 2, "lock_sha256": lock, "runtime": runtime,
            "spec": spec, "spec_sha256": validate_spec(spec), "state": state}
    return {**body, "sha256": sha(canonical(body))}


class OperationBudget:
    """Cooperative limits for one save/load, including environment replay."""
    def __init__(self):
        import time
        self.wall = time.monotonic()
        self.cpu = time.process_time()

    def check(self):
        import time
        from experiments.minigrid_eligibility_v2.runtime import process_usage
        require(time.monotonic() - self.wall < 60 and time.process_time() - self.cpu < 60,
                "checkpoint CPU or wall budget exceeded")
        require(process_usage()[1] <= 512 * 1024**2, "checkpoint RSS budget exceeded")


def read_snapshot(path, spec, lock, runtime, budget):
    budget.check()
    safe_file(path)
    with path.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    require(len(raw) <= MAX_BYTES, "checkpoint exceeds size limit")
    obj = parse(raw)
    fields(obj, "schema lock_sha256 runtime spec spec_sha256 state sha256")
    require(type(obj["schema"]) is int and obj["schema"] == 2, "unsupported schema")
    hash_string(obj["sha256"])
    body = {k: v for k, v in obj.items() if k != "sha256"}
    require(sha(canonical(body)) == obj["sha256"], "checkpoint checksum mismatch")
    stored_spec = obj["spec"]
    require(obj["lock_sha256"] == lock and obj["runtime"] == runtime
            and obj["spec_sha256"] == validate_spec(stored_spec), "checkpoint identity mismatch")
    if spec is not None:
        require(obj["spec_sha256"] == validate_spec(spec), "checkpoint spec mismatch")
    budget.check()
    runner = Runner.restore(obj["state"], stored_spec, budget.check)
    runner._checkpoint_token = (path.parent, sha(raw))
    return runner


def save(runner, directory):
    """Save only an isolated runner at a completed-observe boundary."""
    budget = OperationBudget()
    budget.check()
    lock, runtime = verify_lock(), checked_runtime()
    state = runner.state()
    raw = canonical(envelope(state, runner.spec, lock, runtime)) + b"\n"
    require(len(raw) <= MAX_BYTES, "checkpoint exceeds size limit")
    budget.check()
    directory = checkpoint_directory(directory)
    secure_directory(directory, create=True)
    with writer_lock(directory):
        target = directory / "checkpoint.json"
        previous = directory / "checkpoint.previous.json"
        safe_file(target)
        safe_file(previous)
        if target.exists():
            with target.open("rb") as stream:
                old_raw = stream.read(MAX_BYTES + 1)
            require(len(old_raw) <= MAX_BYTES, "checkpoint exceeds size limit")
            require(runner._checkpoint_token == (directory, sha(old_raw)), "stale checkpoint writer")
            # Never replace a known-good backup with an invalid or foreign snapshot.
            old = read_snapshot(target, runner.spec, lock, runtime, budget)
            old.close()
            atomic_write(previous, old_raw)
        else:
            require(runner._checkpoint_token is None or runner._checkpoint_token[0] != directory,
                    "checkpoint disappeared; explicit recovery required")
            require(not previous.exists() and all(p.name == ".writer-lock" for p in directory.iterdir()),
                    "nonempty directory without current checkpoint; explicit recovery required")
        budget.check()
        atomic_write(target, raw)
        runner._checkpoint_token = (directory, sha(raw))
    return sha(raw)


def load(directory, spec=None, *, previous=False):
    """Load the requested revision. Never silently fall back or overwrite."""
    budget = OperationBudget()
    budget.check()
    lock, runtime = verify_lock(), checked_runtime()
    directory = checkpoint_directory(directory)
    secure_directory(directory)
    with writer_lock(directory):
        name = "checkpoint.previous.json" if previous else "checkpoint.json"
        runner = read_snapshot(directory / name, spec, lock, runtime, budget)
        if previous:
            runner._checkpoint_token = None
        return runner
