"""Local continuation. Preparing and verifying never train a scientific life."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile

# Import first to apply the original single-thread environment settings.
from experiments.crafter_e020 import runner as old
from experiments.crafter_e020.session import Session, draw, empty_stats, entropy, record, seed_for
from experiments.crafter_e020.state import atomic_write, canonical, local_root, read_snapshot
from experiments.crafter_e020.adapter import Crafter
from experiments.crafter_e020.policy import ACTIONS
from experiments.crafter_e020.runtime import RSS_LIMIT as ORIGINAL_RSS_LIMIT, await_supervisor
from .monitor import RSS_LIMIT, monitor
from experiments.crafter_e020_cont import runner as v1

HERE = Path(__file__).resolve().parent
KEYS = tuple((i, m) for i in range(3) for m in old.METHODS)
NAMES = tuple(f"life-{i}-{m}.json" for i, m in KEYS) + ("manifest.json", "budget.json")
CHUNK = 5000
SECONDS = 120


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha(path):
    return sha(path.read_bytes())


def verify():
    lock = json.loads((HERE / "lock.json").read_bytes())
    files = {p.name: old.text_hash(p) for p in HERE.iterdir()
             if p.is_file() and p.name != "lock.json"}
    prior, prior_digest = v1.verify()
    if (prior_digest != lock["continuation_v1_lock"]
            or prior_digest != "5f4241dd6b8c9993a65c92c9ca7ccfc30484d57a2c29a5dc5f358780e5a62e83"
            or any(lock[k] != prior[k] for k in
                   ("anchors", "original_lock", "original_review", "original_charge"))
            or lock["rss_limit_bytes"] != RSS_LIMIT
            or lock["original_rss_limit_bytes"] != 512 * 1024**2
            or ORIGINAL_RSS_LIMIT != lock["original_rss_limit_bytes"]
            or old.LIMIT != 7200 or lock["cumulative_limit_seconds"] != old.LIMIT):
        raise ValueError("continuation resource or provenance mismatch")
    if files != lock["files"] or old.verify_lock() != lock["original_lock"]:
        raise ValueError("continuation source lock mismatch")
    if set(lock["anchors"]) != set(NAMES):
        raise ValueError("invalid anchor set")
    return lock, old.text_hash(HERE / "lock.json")


def copy_bytes(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())


def validate_initial(root, lock):
    for name, digest in lock["anchors"].items():
        if file_sha(root / name) != digest:
            raise ValueError(f"original anchor mismatch: {name}")
    manifest = read_snapshot(root / "manifest.json")
    if manifest != {"lock": lock["original_lock"], "review": lock["original_review"]}:
        raise ValueError("original manifest mismatch")
    if read_snapshot(root / "budget.json")["charged_seconds"] != lock["original_charge"]:
        raise ValueError("original budget mismatch")


def validate_life(data, key, lock, check=lambda: None, factory=Crafter):
    if data["lock"] != lock["original_lock"] or data["review"] != lock["original_review"]:
        raise ValueError("original life identity mismatch")
    state = data["session"]
    if (state["slot"], state["method"]) != key:
        raise ValueError("life slot mismatch")
    session = Session.restore(state, factory=factory, check=check)
    if canonical(session.state()) != canonical(state):
        raise ValueError("restored state differs")
    return session


def prepare(source, review, root):
    lock, digest = verify()
    old.check_versions()
    source, root = local_root(source), local_root(root)
    if root.exists() or root == source or source in root.parents or root in source.parents:
        raise ValueError("new, separate local root required")
    if old.verify_review(review, lock["original_lock"]) != lock["original_review"]:
        raise ValueError("original review mismatch")
    validate_initial(source, lock)
    # Replay only the recorded active actions, without taking any new action.
    for key in KEYS:
        data = read_snapshot(old.session_path(source, *key))
        session = validate_life(data, key, lock)
        del session, data
    root.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".crafter-prepare-", dir=root.parent))
    try:
        for name in NAMES:
            copy_bytes(temp / "initial" / name, (source / name).read_bytes())
        validate_initial(temp / "initial", lock)
        head = {"lock": digest, "review": None, "partial": {},
                "lives": {f"{i}-{m}": lock["anchors"][f"life-{i}-{m}.json"] for i, m in KEYS}}
        atomic_write(temp / "head.json", head)
        atomic_write(temp / "budget.json", {"charged_seconds": lock["original_charge"],
                                          "pending": None, "events": []})
        os.rename(temp, root)
    finally:
        if temp.exists():
            shutil.rmtree(temp)
    return {"status": "PREPARED", "restored": len(KEYS), "lock": digest}


def object_path(root, head, key, lock):
    name = f"life-{key[0]}-{key[1]}.json"
    digest = head["lives"][f"{key[0]}-{key[1]}"]
    if digest == lock["anchors"][name]:
        path = root / "initial" / name
    else:
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("invalid object digest")
        path = root / "objects" / (digest + ".json")
    if file_sha(path) != digest:
        raise ValueError("life object digest mismatch")
    return path


def one_probe(session, index, check, factory=Crafter):
    # Same frozen evaluator as session.probe, with one registered world per process.
    seed = seed_for(session.slot, index, probe=True)
    env = factory(seed)
    image = env.reset()
    rng = random.Random(seed ^ 0x5A17)
    stats = empty_stats()
    for length in range(1, 10001):
        check()
        p = session.policy.probabilities(image) if session.policy else [1 / ACTIONS] * ACTIONS
        action = draw(p, rng) if session.policy else rng.randrange(ACTIONS)
        tr = env.step(action)
        record(stats, action, entropy(p), tr, length)
        image = tr.image
        if tr.terminated or tr.truncated:
            return stats
    raise ValueError("environment exceeded horizon")


def chunk_worker(path, key, job, amount, partial, output, lock, factory, channel, parent_pid):
    await_supervisor(channel, parent_pid)
    old.low_priority()
    if factory is Crafter:
        if verify()[0] != lock:
            raise ValueError("worker lock changed")
        old.check_versions()
    data = read_snapshot(path)
    session = validate_life(data, key, lock, factory=factory)
    before = canonical(session.state())
    if job == "train":
        for _ in range(amount):
            session.step()
    elif job == "probe":
        row = one_probe(session, len(partial), lambda: None, factory)
        if canonical(session.state()) != before:
            raise ValueError("frozen probe changed life")
        partial = [*partial, row]
        if len(partial) == old.PROBES:
            session.probes[str(session.stats["steps"])] = partial
            partial = []
    else:
        raise ValueError("unknown job")
    atomic_write(output, {"life": dict(data, session=session.state()), "partial": partial})


def authorize(path, digest, lock):
    raw = Path(path).read_bytes()
    if len(raw) > 16384:
        raise ValueError("review too large")
    review = json.loads(raw)
    if (set(review) != {"reviewer", "decision", "lock_sha256", "original_review", "evidence"}
            or review["reviewer"] != "POPPER"
            or review["decision"] != "AUTHORIZE_CONTINUATION"
            or review["lock_sha256"] != digest or review["original_review"] != lock["original_review"]
            or not isinstance(review["evidence"], str) or not review["evidence"].strip()):
        raise ValueError("independent scoped continuation review required")
    return sha(raw)


def next_job(root, head, lock):
    states = {}
    for key in KEYS:
        data = read_snapshot(object_path(root, head, key, lock))["session"]
        states[key] = data
    # Finish all probes at a registered point before advancing beyond it.
    for target in old.POINTS:
        for key in KEYS:
            state = states[key]
            if state["stats"]["steps"] == target and str(target) not in state["probes"]:
                return key, "probe", 0
        if any(s["stats"]["steps"] < target for s in states.values()):
            key = min(KEYS, key=lambda k: states[k]["stats"]["steps"])
            return key, "train", min(CHUNK, target - states[key]["stats"]["steps"])
    return None


def run(root, review):
    lock, digest = verify()
    old.check_versions()
    authorization = authorize(review, digest, lock)
    root = local_root(root)
    if not (root / "head.json").is_file() or not (root / "budget.json").is_file():
        raise ValueError("prepared continuation required")
    with old.exclusive(root):
        validate_initial(root / "initial", lock)
        head_path, budget_path = root / "head.json", root / "budget.json"
        head, budget = read_snapshot(head_path), read_snapshot(budget_path)
        if head["lock"] != digest or head["review"] not in (None, authorization):
            raise ValueError("continuation identity mismatch")
        if budget["pending"] is not None:
            # The full reservation was already charged before an interrupted launch.
            budget["events"].append({"reason": "interrupted_reservation",
                                     "reservation": budget["pending"]})
            budget["pending"] = None
            atomic_write(budget_path, budget)
        head["review"] = authorization
        atomic_write(head_path, head)
        while True:
            task = next_job(root, head, lock)
            if task is None:
                return 0
            key, job, amount = task
            remaining = old.LIMIT - budget["charged_seconds"]
            # Reserve two concurrent processes for the full watchdog interval.
            seconds = min(SECONDS, int((remaining - 12) / 2))
            if seconds < 10:
                print("CUMULATIVE_BUDGET_STOP", file=sys.stderr)
                return 75
            path = object_path(root, head, key, lock)
            reservation = 2 * (seconds + 5) + 2
            budget["charged_seconds"] += reservation
            budget["pending"] = {"key": list(key), "job": job, "seconds": reservation}
            atomic_write(budget_path, budget)
            # Unique output prevents a stale candidate from being accepted.
            with tempfile.TemporaryDirectory(prefix=".chunk-", dir=root) as tmp:
                output = Path(tmp) / "candidate.json"
                result = monitor(chunk_worker, (path, key, job, amount, head["partial"],
                                                output, lock, Crafter), seconds)
                accepted = False
                try:
                    if result["reason"] == "ok":
                        candidate = read_snapshot(output)
                        life = candidate["life"]
                        if life["lock"] != lock["original_lock"] or life["review"] != lock["original_review"]:
                            raise ValueError("candidate identity mismatch")
                        prior = read_snapshot(path)["session"]
                        state = life["session"]
                        if (state["slot"], state["method"]) != key:
                            raise ValueError("candidate slot mismatch")
                        if state["stats"]["steps"] != prior["stats"]["steps"] + amount:
                            raise ValueError("candidate step mismatch")
                        raw = canonical({"version": 1, "sha256": sha(canonical(life)), "payload": life})
                        obj = sha(raw)
                        dest = root / "objects" / (obj + ".json")
                        if not dest.exists():
                            atomic_write(dest, life)
                            if file_sha(dest) != obj:
                                raise ValueError("object serialization mismatch")
                        elif file_sha(dest) != obj:
                            raise ValueError("object collision")
                        head["lives"][f"{key[0]}-{key[1]}"] = obj
                        head["partial"] = candidate["partial"]
                        atomic_write(head_path, head)
                        accepted = True
                except Exception as exc:
                    result["validation_error"] = type(exc).__name__
                    raise
                finally:
                    # Failure charges the full conservative reservation. Successful
                    # launches use the greater of wall and observed CPU plus margin.
                    charge = reservation
                    if accepted:
                        sample = result["sample"]
                        measured = max(result["wall_seconds"],
                                       sample["worker_cpu_seconds"] + result["supervisor_cpu_seconds"])
                        charge = min(reservation, measured + 2)
                    budget["charged_seconds"] += charge - reservation
                    budget["pending"] = None
                    budget["events"].append({"key": list(key), "job": job, "charge": charge,
                                             "accepted": accepted, "monitor": result})
                    atomic_write(budget_path, budget)
                if not accepted:
                    print(json.dumps(result), file=sys.stderr)
                    return 75


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("verify")
    p = sub.add_parser("prepare")
    for name in ("source", "review", "root"):
        p.add_argument("--" + name, type=Path, required=True)
    p = sub.add_parser("run")
    for name in ("root", "review"):
        p.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.command == "verify":
        print(verify()[1])
    elif args.command == "prepare":
        print(json.dumps(prepare(args.source, args.review, args.root)))
    else:
        return run(args.root, args.review)
    return 0


if __name__ == "__main__":
    sys.exit(main())
