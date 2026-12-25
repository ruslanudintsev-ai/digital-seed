"""Isolated MiniGrid pilot. No environment metadata crosses the learner boundary."""
import argparse
import copy
import ctypes
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import struct
import sys
import time

START_WALL = time.monotonic()
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

from .learners import LinearQ, TableQ, encode, greedy, replay, state_bytes, state_hash

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FILES = (
    "experiments/minigrid_pilot/.gitattributes",
    "experiments/minigrid_pilot/__init__.py",
    "experiments/minigrid_pilot/learners.py",
    "experiments/minigrid_pilot/fixture.py",
    "experiments/minigrid_pilot/runner.py",
    "experiments/minigrid_pilot/spec.json",
    "experiments/minigrid_pilot/PROTOCOL.md",
    "experiments/minigrid_pilot/test_pilot.py",
    "experiments/minigrid_preparation/adapter.py",
    "experiments/minigrid_preparation/__init__.py",
    "experiments/minigrid_preparation/requirements.txt",
)
CPU_LIMIT = WALL_LIMIT = 150
RSS_LIMIT = 512 * 1024**2
STATE_LIMIT = 1024**2


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_bytes(canonical(value) + b"\n")


def peak_rss():
    if os.name == "nt":
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    "peak_working", "working", "peak_paged", "paged",
                    "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return counters.peak_working
    import resource
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


class BudgetExceeded(Exception):
    pass


class Budget:
    def __init__(self):
        self.cpu = 0.0
        self.wall = START_WALL
        self.calls = 0

    def metrics(self):
        return {"cpu_seconds": time.process_time() - self.cpu,
                "wall_seconds": time.monotonic() - self.wall,
                "peak_rss_bytes": peak_rss(), "energy": "NOT_MEASURED"}

    def check(self):
        self.calls += 1
        if time.process_time() - self.cpu >= CPU_LIMIT or time.monotonic() - self.wall >= WALL_LIMIT:
            raise BudgetExceeded("CPU or wall limit")
        if self.calls % 64 == 0 and peak_rss() > RSS_LIMIT:
            raise BudgetExceeded("RSS limit")


def check_runtime():
    if sys.version_info[:3] != (3, 12, 10):
        raise ValueError("registered runtime requires Python 3.12.10")
    for line in (ROOT / "experiments/minigrid_preparation/requirements.txt").read_text().splitlines():
        if line.strip():
            name, version = line.strip().split("==")
            if importlib.metadata.version(name) != version:
                raise ValueError(f"dependency mismatch: {name}")


def lock_contents():
    # Git may check out the existing adapter with CRLF on Windows.
    return {"schema": 1, "text_hash": "sha256-lf",
            "files": {name: sha((ROOT / name).read_bytes().replace(b"\r\n", b"\n"))
                      for name in FILES}}


def verify_lock():
    path = HERE / "lock.json"
    raw = path.read_bytes()
    if json.loads(raw) != lock_contents():
        raise ValueError("lock mismatch; register a new protocol before any run")
    return sha(raw)


def verify_review(path, lock_hash, phase):
    review = read_json(path)
    if (review.get("reviewer") != "POPPER" or review.get("decision") != "PASS"
            or review.get("lock_sha256") != lock_hash or review.get("phases") != [phase]
            or not review.get("evidence")):
        raise ValueError("independent POPPER PASS for this exact lock and phase required")
    return sha(Path(path).read_bytes())


def make_env(name, horizon):
    from experiments.minigrid_preparation.adapter import MiniGridAdapter
    if name == "empty":
        return MiniGridAdapter("empty", horizon)
    if name != "random_empty":
        raise ValueError("unknown environment")
    # Same pixel-only adapter contract, upstream random-start Empty variant.
    import gymnasium as gym
    import minigrid  # noqa: F401
    from minigrid.wrappers import RGBImgPartialObsWrapper
    env = MiniGridAdapter.__new__(MiniGridAdapter)
    base = gym.make("MiniGrid-Empty-Random-5x5-v0", render_mode=None, max_steps=horizon)
    base.unwrapped.see_through_walls = False
    env._env = RGBImgPartialObsWrapper(base, tile_size=8)
    env._active = False
    return env


def trace_step(digest, obs, action, transition):
    digest.update(obs.tobytes())
    digest.update(struct.pack("<Bd??", action, transition.reward,
                              transition.terminated, transition.truncated))
    digest.update(transition.observation.tobytes())


def probe(agent, env_factory, name, life, count, horizon, budget):
    """Frozen policy. Evaluation RNG and environment belong to the evaluator."""
    before = state_hash(agent)
    frozen = copy.deepcopy(agent)
    env = env_factory(name, horizon)
    episodes = []
    digest = hashlib.sha256()
    try:
        for index in range(count):
            seed = life * 10000 + (5000 if name == "empty" else 6000) + index
            rng = random.Random(seed ^ 0x5A17)
            obs = env.reset(seed)
            total = 0.0
            for step in range(1, horizon + 1):
                budget.check()
                action = rng.randrange(7) if frozen is None else greedy(frozen.values(encode(obs)), rng)
                tr = env.step(action)
                trace_step(digest, obs, action, tr)
                total += tr.reward
                obs = tr.observation
                if tr.done:
                    break
            else:
                raise ValueError("environment failed to terminate at horizon")
            episodes.append({"seed": seed, "success": tr.outcome == "success",
                             "steps": step, "reward": total})
    finally:
        env.close()
    if state_hash(agent) != before or state_hash(frozen) != before:
        raise ValueError("frozen probe changed learner state")
    return {"episodes": episodes, "trace_sha256": digest.hexdigest()}


def run_life(life, spec, env_factory, budget, record):
    agents = [TableQ(), LinearQ()]
    pending = []
    costs = {name: {"update_cpu_ns": 0, "update_wall_ns": 0, "probe_cpu_ns": 0,
                    "probe_wall_ns": 0, "probe_steps": 0} for name in ("table", "linear", "fresh_random")}
    names = {id(agent): name for name, agent in zip(("table", "linear"), agents)}

    def update(agent, *transition):
        cost = costs[names[id(agent)]]
        cpu, wall = time.process_time_ns(), time.monotonic_ns()
        agent.update(*transition)
        cost["update_cpu_ns"] += time.process_time_ns() - cpu
        cost["update_wall_ns"] += time.monotonic_ns() - wall

    def measured_probe(label, agent, name):
        cost = costs[label]
        cpu, wall = time.process_time_ns(), time.monotonic_ns()
        try:
            result = probe(agent, env_factory, name, life, spec["probe_episodes"], horizon, budget)
            cost["probe_steps"] += sum(e["steps"] for e in result["episodes"])
            return result
        finally:
            cost["probe_cpu_ns"] += time.process_time_ns() - cpu
            cost["probe_wall_ns"] += time.monotonic_ns() - wall

    rng = random.Random(life)
    horizon = spec["horizon"]
    checkpoints = spec["checkpoints"]
    record.update({"life": life, "checkpoints": {}, "training_steps": 0,
                   "training_episodes": [], "method_cost": costs})
    digest = hashlib.sha256()
    env = env_factory("empty", horizon)
    episode = 0
    episode_steps = 0
    episode_reward = 0.0
    obs = None
    try:
        for step in range(checkpoints[-1] + 1):
            if step in checkpoints:
                if step == checkpoints[-1]:
                    replay(agents, pending, update)
                entry = {"agents": {}, "cost_to_checkpoint": copy.deepcopy(costs)}
                record["checkpoints"][str(step)] = entry
                for name, agent in zip(("table", "linear"), agents):
                    size = len(state_bytes(agent, pending))
                    if size > STATE_LIMIT:
                        raise BudgetExceeded("serialized learner state limit")
                    entry["agents"][name] = {"state_sha256": state_hash(agent, pending),
                                             "state_bytes": size, "updates": agent.updates}
                # At zero both learners are uniform on ties. This is also the
                # fresh and random-policy control, using identical evaluator RNG.
                policies = {"fresh_random": None} if step == 0 else dict(zip(("table", "linear"), agents))
                entry["probes"] = {}
                for label, agent in policies.items():
                    entry["probes"][label] = {
                        name: measured_probe(label, agent, name)
                        for name in ("empty", "random_empty")}
            if step == checkpoints[-1]:
                break
            budget.check()
            if obs is None:
                obs = env.reset(life * 10000 + episode)
                episode += 1
            action = rng.randrange(7)
            tr = env.step(action)
            trace_step(digest, obs, action, tr)
            x, nxt = encode(obs), encode(tr.observation)
            for agent in agents:
                update(agent, x, action, tr.reward, nxt, tr.done)
            pending.append((x, action, tr.reward, nxt, tr.done))
            episode_steps += 1
            episode_reward += tr.reward
            if tr.done:
                replay(agents, pending, update)
                record["training_episodes"].append(
                    {"steps": episode_steps, "reward": episode_reward,
                     "success": tr.outcome == "success"})
                episode_steps, episode_reward = 0, 0.0
                obs = None
            else:
                obs = tr.observation
            record["training_steps"] = step + 1
            record["training_trace_sha256"] = digest.hexdigest()
            record["unfinished_episode_steps"] = episode_steps
    finally:
        env.close()


def success(probe_result):
    episodes = probe_result["episodes"]
    return sum(e["success"] for e in episodes) / len(episodes)


def paired_interval(differences):
    """Deterministic percentile bootstrap over lives, descriptive at small n."""
    rng = random.Random(77191)
    n = len(differences)
    samples = sorted(sum(rng.choice(differences) for _ in range(n)) / n for _ in range(2000))
    return [samples[49], samples[1949]]


def summarize(lives, spec):
    if not lives:
        return {}
    final = str(spec["checkpoints"][-1])
    rows = []
    for life in lives:
        initial = life["checkpoints"]["0"]["probes"]["fresh_random"]
        end = life["checkpoints"][final]["probes"]
        row = {"life": life["life"]}
        for env in ("empty", "random_empty"):
            row[env] = {"fresh_random": success(initial[env]),
                        "table": success(end["table"][env]), "linear": success(end["linear"][env])}
        rows.append(row)
    means = {env: {method: sum(r[env][method] for r in rows) / len(rows)
                   for method in ("fresh_random", "table", "linear")}
             for env in ("empty", "random_empty")}
    gain = means["empty"]["table"] - means["empty"]["fresh_random"]
    contrasts = {}
    for env in ("empty", "random_empty"):
        contrasts[env] = {}
        for control in ("fresh_random", "linear"):
            differences = [r[env]["table"] - r[env][control] for r in rows]
            contrasts[env][control] = {"mean": sum(differences) / len(differences),
                                       "bootstrap_95": paired_interval(differences)}
    lower = contrasts["empty"]["fresh_random"]["bootstrap_95"][0]
    curves = {}
    for step in spec["checkpoints"]:
        labels = ("fresh_random",) if step == 0 else ("table", "linear")
        curves[str(step)] = {}
        for label in labels:
            curves[str(step)][label] = {}
            for env in ("empty", "random_empty"):
                episodes = [episode for life in lives
                            for episode in life["checkpoints"][str(step)]["probes"][label][env]["episodes"]]
                wins = [episode["steps"] for episode in episodes if episode["success"]]
                curves[str(step)][label][env] = {
                    "success": len(wins) / len(episodes),
                    "mean_steps_to_goal_on_success": sum(wins) / len(wins) if wins else None}
    return {"per_life": rows, "means": means, "contrasts": contrasts, "fixed_gain": gain,
            "curves": curves,
            "criterion": means["empty"]["table"] >= 0.5 and gain >= 0.15 and lower > 0}


def receipt_payload(phase, lock_hash, review_hash, result_hash, passed, dev_hash=None):
    body = {"schema": 1, "phase": phase, "lock_sha256": lock_hash,
            "review_sha256": review_hash, "results_sha256": result_hash,
            "gate": "PASS" if passed else "FAIL", "dev_receipt_sha256": dev_hash}
    return {**body, "receipt_sha256": sha(canonical(body))}


def validate_lives(lives, spec, seeds):
    if [r["life"] for r in lives] != seeds:
        raise ValueError("life schedule mismatch")
    for life in lives:
        if life["training_steps"] != spec["checkpoints"][-1]:
            raise ValueError("incomplete training")
        if set(life["checkpoints"]) != set(map(str, spec["checkpoints"])):
            raise ValueError("checkpoint schedule mismatch")
        for step in spec["checkpoints"]:
            entry = life["checkpoints"][str(step)]
            for agent in ("table", "linear"):
                state = entry["agents"][agent]
                if not 0 < state["state_bytes"] <= STATE_LIMIT:
                    raise ValueError("invalid learner size")
                if step == spec["checkpoints"][-1] and state["updates"] != 2 * step:
                    raise ValueError("update budget mismatch")
            labels = {"fresh_random"} if step == 0 else {"table", "linear"}
            if set(entry["probes"]) != labels:
                raise ValueError("probe schedule mismatch")
            for probes in entry["probes"].values():
                for name, offset in (("empty", 5000), ("random_empty", 6000)):
                    episodes = probes[name]["episodes"]
                    expected = [life["life"] * 10000 + offset + i for i in range(spec["probe_episodes"])]
                    if [e["seed"] for e in episodes] != expected:
                        raise ValueError("probe seed mismatch")
                    if any(not 1 <= e["steps"] <= spec["horizon"] for e in episodes):
                        raise ValueError("invalid probe length")


def verify_dev(directory, lock_hash, review_hash, spec):
    directory = Path(directory)
    raw = (directory / "results.json").read_bytes()
    result = json.loads(raw)
    receipt = read_json(directory / "receipt.json")
    if (result.get("phase") != "dev" or result.get("status") != "COMPLETE"
            or result.get("lock_sha256") != lock_hash
            or [r["life"] for r in result["lives"]] != spec["dev_seeds"]):
        raise ValueError("invalid DEV results")
    validate_lives(result["lives"], spec, spec["dev_seeds"])
    resources = result["resources"]
    if (resources["cpu_seconds"] > CPU_LIMIT or resources["wall_seconds"] > WALL_LIMIT
            or resources["peak_rss_bytes"] > RSS_LIMIT):
        raise ValueError("DEV resource gate failed")
    summary = summarize(result["lives"], spec)
    if result.get("summary") != summary:
        raise ValueError("DEV summary mismatch")
    expected = receipt_payload("dev", lock_hash, review_hash, sha(raw), summary["criterion"])
    if receipt != expected or not summary["criterion"]:
        raise ValueError("DEV gate or exact receipt mismatch")
    return sha((directory / "receipt.json").read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("lock", help="print lock manifest; does not run an experiment")
    sub.add_parser("fixture", help="run only the synthetic interface fixture")
    run = sub.add_parser("run")
    run.add_argument("--phase", choices=("dev", "test"), required=True)
    run.add_argument("--review", required=True, type=Path)
    run.add_argument("--out", required=True, type=Path)
    run.add_argument("--dev-dir", type=Path)
    run.add_argument("--dev-review", type=Path)
    args = parser.parse_args()
    if args.command == "lock":
        print(json.dumps(lock_contents(), indent=2, sort_keys=True))
        return
    if args.command == "fixture":
        from .fixture import fixture_smoke
        print(json.dumps(fixture_smoke(), sort_keys=True))
        return
    budget = Budget()
    lock_hash = verify_lock()
    review_hash = verify_review(args.review, lock_hash, args.phase)
    check_runtime()
    spec = read_json(HERE / "spec.json")
    dev_hash = None
    if args.phase == "test":
        if args.dev_dir is None or args.dev_review is None:
            parser.error("TEST requires the exact passing DEV directory and DEV review")
        dev_review_hash = verify_review(args.dev_review, lock_hash, "dev")
        dev_hash = verify_dev(args.dev_dir, lock_hash, dev_review_hash, spec)
    elif args.dev_dir is not None or args.dev_review is not None:
        parser.error("DEV does not accept a previous gate")
    args.out.mkdir(parents=True, exist_ok=False)
    result = {"phase": args.phase, "lock_sha256": lock_hash, "status": "RUNNING", "lives": []}
    try:
        for life in spec[args.phase + "_seeds"]:
            record = {}
            result["lives"].append(record)
            run_life(life, spec, make_env, budget, record)
        budget.check()
        if peak_rss() > RSS_LIMIT:
            raise BudgetExceeded("RSS limit")
        validate_lives(result["lives"], spec, spec[args.phase + "_seeds"])
        result["status"] = "COMPLETE"
        result["summary"] = summarize(result["lives"], spec)
    except BudgetExceeded as exc:
        result["status"] = "LIMIT"
        result["reason"] = str(exc)
    except Exception as exc:
        result["status"] = "ERROR"
        result["reason"] = f"{type(exc).__name__}: {exc}"
    result["resources"] = budget.metrics()
    write_json(args.out / "results.json", result)
    passed = result["status"] == "COMPLETE" and result["summary"]["criterion"]
    write_json(args.out / "receipt.json", receipt_payload(
        args.phase, lock_hash, review_hash, sha((args.out / "results.json").read_bytes()), passed, dev_hash))
    print(json.dumps({"status": result["status"], "gate": "PASS" if passed else "FAIL"}))
    if result["status"] != "COMPLETE":
        sys.exit(1)
    if not passed:
        sys.exit(2)


if __name__ == "__main__":
    main()
