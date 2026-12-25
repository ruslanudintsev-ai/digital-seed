"""Read the pinned V2 archive without writing to it; save only into a new run."""
import re

from digital_seed.lifelong import atomic_write, safe_file, writer_lock
from experiments.minigrid_doorkey_transfer_v2 import storage as old_storage
from experiments.minigrid_doorkey_transfer_v2.state import Transfer
from experiments.minigrid_life_checkpoint.codec import canonical, fields, parse, require, sha
from experiments.minigrid_eligibility_v2.runtime import process_usage

RSS_LIMIT = 5 * 1024**3


class OperationBudget:
    def __init__(self):
        import time
        self.wall, self.cpu = time.monotonic(), time.process_time()

    def check(self):
        import time
        require(time.monotonic() - self.wall < 60 and time.process_time() - self.cpu < 60,
                "checkpoint operation time limit")
        require(process_usage()[1] <= RSS_LIMIT, "checkpoint RSS limit")


directory = old_storage.directory
read = old_storage.read


def decode(raw, spec, lock, runtime):
    obj = parse(raw)
    fields(obj, "schema lock runtime spec state sha256")
    body = {k: v for k, v in obj.items() if k != "sha256"}
    require(obj["schema"] == 1 and obj["sha256"] == sha(canonical(body)), "snapshot checksum mismatch")
    require(obj["lock"] == lock and obj["runtime"] == runtime and obj["spec"] == spec,
            "snapshot identity mismatch")
    return obj["state"]


def restore(raw, spec, lock, runtime, make):
    budget = OperationBudget()
    budget.check()
    state = decode(raw, spec, lock, runtime)
    budget.check()
    return Transfer.restore(state, spec, make, budget.check)


def save(runner, path, lock, runtime):
    budget = OperationBudget()
    path = directory(path, create=True)
    body = {"schema": 1, "lock": lock, "runtime": runtime, "spec": runner.spec,
            "state": runner.state()}
    raw = canonical({**body, "sha256": sha(canonical(body))}) + b"\n"
    require(len(raw) <= old_storage.MAX_BYTES, "snapshot size limit")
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


def load(path, spec, lock, runtime, make):
    path = directory(path)
    with writer_lock(path):
        raw = read(path / "checkpoint.json")
        runner = restore(raw, spec, lock, runtime, make)
        runner.token = (path, sha(raw))
        return runner


def verify_archive(root, manifest, spec, old_lock, runtime):
    """Validate every audited byte before importing or resuming. Never lock the source."""
    root = directory(root)
    state = directory(root / "state")
    results = directory(root / "results")
    require({p.name for p in results.iterdir()} == set(manifest["source_stage_sha256"]),
            "source stage inventory mismatch")
    for name in manifest["source_stage_sha256"]:
        require(re.fullmatch(r"stage-(empty|door)-[0-9]+\.json", name), "invalid stage name")
        require(sha(read(results / name)) == manifest["source_stage_sha256"][name],
                "source stage hash mismatch")
    for path, key in ((state / "checkpoint.json", "source_checkpoint_sha256"),
                      (state / "checkpoint.previous.json", "source_previous_sha256"),
                      (root / "budget.json", "source_budget_sha256"),
                      (root / "supervisor.json", "source_supervisor_sha256")):
        require(sha(read(path)) == manifest[key], "source archive hash mismatch: " + path.name)
    ledger = parse(read(root / "budget.json"))
    charge = manifest["original_cpu_wall_charge_seconds"]
    require(ledger["cpu_charged"] == ledger["wall_charged"] == charge
            and ledger["session"] is None and ledger["identity"]["lock"] == old_lock,
            "source budget mismatch")
    require(old_lock == manifest["source_lock_sha256"]
            and sha(canonical(runtime)) == manifest["source_runtime_sha256"], "source identity mismatch")
    raw = read(state / "checkpoint.json")
    require(sha(raw) == manifest["source_checkpoint_sha256"], "source checkpoint changed")
    cursor = decode(raw, spec, old_lock, runtime)
    require({k: cursor[k] for k in manifest["source_cursor"]} == manifest["source_cursor"],
            "source cursor mismatch")
    require(len(cursor["stages"]) == len(manifest["source_stage_sha256"]), "source stages mismatch")
    for record in cursor["stages"]:
        stage = record["payload"]
        name = f"stage-{stage['phase']}-{stage['own_actions_in_phase']}.json"
        require(read(results / name) == canonical(stage) + b"\n", "source stage payload mismatch")
    return raw
