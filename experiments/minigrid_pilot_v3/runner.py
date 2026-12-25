"""Own-action pilot. Run only after a phase-specific independent review."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
import sys
import time

# Import first to constrain BLAS threads before numpy loads.
from .scope import load_review, verify_binding
from experiments.minigrid_pilot import runner as common
from experiments.minigrid_pilot.learners import (
    LinearQ, TableQ, encode, greedy, replay, state_bytes, state_hash)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TRACE_LIMIT = 64 * 1024**2
RESULT_LIMIT = 8 * 1024**2
METHODS = ("table", "linear")


def external(path):
    p = Path(path).resolve()
    if p == ROOT or ROOT in p.parents or any((q / ".git").exists() for q in (p, *p.parents)):
        raise ValueError("output must be outside all Git worktrees")
    return p


class Recorder:
    """Evaluator-only. A bounded episode buffer is passed here after actions."""
    def __init__(self, path):
        self.stream = Path(path).open("xb")
        self.digest = hashlib.sha256()
        self.size = 0
        self.episodes = 0

    def save(self, identity, steps, complete):
        row = {"identity": identity, "complete": complete, "steps": steps}
        data = common.canonical(row) + b"\n"
        if self.size + len(data) > TRACE_LIMIT:
            raise common.BudgetExceeded("trace storage limit")
        self.stream.write(data)
        self.digest.update(data)
        self.size += len(data)
        self.episodes += 1

    def close(self):
        self.stream.close()

    def receipt(self):
        return {"sha256": self.digest.hexdigest(), "bytes": self.size,
                "episodes": self.episodes, "limit_bytes": TRACE_LIMIT,
                "format": "jsonl; selected episode actions, rewards and flags"}


def capture(action, tr, step):
    return {"step": step, "action": action, "reward": tr.reward,
            "terminated": tr.terminated, "truncated": tr.truncated}


def epsilon(step, spec):
    fraction = min(step / spec["epsilon_decay_steps"], 1.0)
    return spec["epsilon_start"] + fraction * (spec["epsilon_end"] - spec["epsilon_start"])


def choose(agent, obs, rng, eps):
    if rng.random() < eps:
        return rng.randrange(7), "explore"
    return greedy(agent.values(encode(obs)), rng), "greedy"


def probe(agent, factory, name, life, count, horizon, budget, recorder, label, checkpoint):
    before = state_hash(agent) if agent is not None else None
    frozen = copy.deepcopy(agent)
    env = factory(name, horizon)
    rows = []
    digest = hashlib.sha256()
    try:
        for i in range(count):
            seed = life * 10000 + (5000 if name == "empty" else 6000) + i
            rng = random.Random(seed ^ 0x5A17)
            obs = env.reset(seed)
            total, sample = 0.0, []
            for step in range(1, horizon + 1):
                budget.check()
                action = rng.randrange(7) if frozen is None else greedy(frozen.values(encode(obs)), rng)
                tr = env.step(action)
                common.trace_step(digest, obs, action, tr)
                if i == 0:
                    sample.append(capture(action, tr, step))
                total += tr.reward
                obs = tr.observation
                if tr.done:
                    break
            else:
                raise ValueError("probe exceeded horizon")
            if i == 0:
                recorder.save({"kind": "probe", "life": life, "method": label,
                               "checkpoint": checkpoint, "environment": name,
                               "episode": i, "seed": seed}, sample, True)
            rows.append({"episode": i, "seed": seed, "steps": step,
                         "reward": total, "success": tr.outcome == "success"})
    finally:
        env.close()
    if agent is not None and (state_hash(agent) != before or state_hash(frozen) != before):
        raise ValueError("probe mutated learner")
    return {"episodes": rows, "trace_sha256": digest.hexdigest()}


def train(label, agent, life, spec, factory, budget, recorder):
    rng = random.Random(life ^ (0x1234 if label == "table" else 0x4321))
    env = factory("empty", spec["horizon"])
    pending, episodes, checkpoints = [], [], {}
    digest = hashlib.sha256()
    obs = None
    ep = -1
    sample = []
    first_success = None
    cost = {"action_update_cpu_ns": 0, "action_update_wall_ns": 0,
            "replay_cpu_ns": 0, "replay_wall_ns": 0,
            "probe_cpu_ns": 0, "probe_wall_ns": 0, "probe_steps": 0}
    def flush():
        cpu, wall = time.process_time_ns(), time.monotonic_ns()
        replay([agent], pending)
        cost["replay_cpu_ns"] += time.process_time_ns() - cpu
        cost["replay_wall_ns"] += time.monotonic_ns() - wall

    horizon = spec["horizon"]
    try:
        for step in range(spec["checkpoints"][-1] + 1):
            budget.check()
            if step in spec["checkpoints"]:
                if step == spec["checkpoints"][-1]:
                    flush()
                size = len(state_bytes(agent, pending))
                if size > common.STATE_LIMIT:
                    raise common.BudgetExceeded("serialized learner state limit")
                entry = {"state_sha256": state_hash(agent, pending), "state_bytes": size,
                         "updates": agent.updates, "pending": len(pending), "probes": {}}
                checkpoints[str(step)] = entry
                for name in ("empty", "random_empty"):
                    cpu, wall = time.process_time_ns(), time.monotonic_ns()
                    p = probe(agent, factory, name, life, spec["probe_episodes"], horizon,
                              budget, recorder, label, step)
                    cost["probe_cpu_ns"] += time.process_time_ns() - cpu
                    cost["probe_wall_ns"] += time.monotonic_ns() - wall
                    cost["probe_steps"] += sum(r["steps"] for r in p["episodes"])
                    entry["probes"][name] = p
            if step == spec["checkpoints"][-1]:
                break
            if obs is None:
                ep += 1
                seed = life * 10000 + ep
                obs = env.reset(seed)
                sample, reasons, total = [], [], 0.0
                start = step
            cpu, wall = time.process_time_ns(), time.monotonic_ns()
            action, mode = choose(agent, obs, rng, epsilon(step, spec))
            tr = env.step(action)
            # Environment and encoding are included in this cost.
            x, nxt = encode(obs), encode(tr.observation)
            agent.update(x, action, tr.reward, nxt, tr.done)
            pending.append((x, action, tr.reward, nxt, tr.done))
            cost["action_update_cpu_ns"] += time.process_time_ns() - cpu
            cost["action_update_wall_ns"] += time.monotonic_ns() - wall
            common.trace_step(digest, obs, action, tr)
            item = capture(action, tr, len(sample) + 1)
            item["action_mode"] = mode
            sample.append(item)
            reasons.append(mode)
            total += tr.reward
            obs = tr.observation
            if tr.done or step + 1 == spec["checkpoints"][-1]:
                flush()
                won = tr.done and tr.outcome == "success"
                if won and first_success is None:
                    first_success = ep
                selected = []
                if start == 0:
                    selected.append("first")
                if start <= spec["checkpoints"][-1] // 2 < step + 1:
                    selected.append("middle")
                if step + 1 == spec["checkpoints"][-1]:
                    selected.append("final")
                if won and first_success == ep:
                    selected.append("first_success")
                if selected:
                    recorder.save({"kind": "training", "life": life, "method": label,
                                   "episode": ep, "seed": seed, "start_step": start,
                                   "selection": selected}, sample, tr.done)
                episodes.append({"episode": ep, "seed": seed, "start_step": start,
                                 "steps": len(sample), "reward": total, "done": tr.done,
                                 "success": won, "explore_steps": reasons.count("explore")})
                obs = None
        return {"training_steps": spec["checkpoints"][-1], "first_success_episode": first_success,
                "success_count": sum(e["success"] for e in episodes), "episodes": episodes,
                "trace_sha256": digest.hexdigest(), "checkpoints": checkpoints, "cost": cost}
    finally:
        env.close()


def life_run(life, spec, factory, budget, recorder):
    result = {}
    for name, cls in zip(METHODS, (TableQ, LinearQ)):
        result[name] = train(name, cls(), life, spec, factory, budget, recorder)
    result["random"] = {}
    for step in spec["checkpoints"]:
        result["random"][str(step)] = {
            name: probe(None, factory, name, life, spec["probe_episodes"], spec["horizon"],
                        budget, recorder, "random", step) for name in ("empty", "random_empty")}
    return {"life": life, "methods": result}


def summarize(lives, spec):
    curves = {}
    for step in spec["checkpoints"]:
        curves[str(step)] = {}
        for method in (*METHODS, "random"):
            probes = []
            for life in lives:
                data = life["methods"][method]
                probes.append(data[str(step)] if method == "random"
                              else data["checkpoints"][str(step)]["probes"])
            curves[str(step)][method] = {}
            for name in ("empty", "random_empty"):
                rows = [r for p in probes for r in p[name]["episodes"]]
                wins = [r["steps"] for r in rows if r["success"]]
                curves[str(step)][method][name] = {
                    "success_rate": len(wins) / len(rows),
                    "mean_success_steps": sum(wins) / len(wins) if wins else None,
                    "mean_capped_steps": sum(r["steps"] if r["success"] else spec["horizon"] + 1
                                             for r in rows) / len(rows)}
    final = str(spec["checkpoints"][-1])
    differences = []
    for life in lives:
        m = life["methods"]
        a = m["table"]["checkpoints"][final]["probes"]["empty"]["episodes"]
        b = m["random"][final]["empty"]["episodes"]
        differences.append(sum(r["success"] for r in a) / len(a)
                           - sum(r["success"] for r in b) / len(b))
    gain = sum(differences) / len(differences)
    interval = common.paired_interval(differences)
    return {"curves": curves, "fixed_table_random_gain": gain, "bootstrap_95": interval,
            "per_life_gain": differences,
            "criterion": (curves[final]["table"]["empty"]["success_rate"] >= 0.5
                          and gain >= 0.15 and interval[0] > 0)}


def validate(lives, seeds, spec):
    if [r["life"] for r in lives] != seeds:
        raise ValueError("life schedule mismatch")
    for life in lives:
        for method in METHODS:
            m = life["methods"][method]
            if m["training_steps"] != spec["checkpoints"][-1]:
                raise ValueError("training budget mismatch")
            if sum(e["steps"] for e in m["episodes"]) != m["training_steps"]:
                raise ValueError("episode budget mismatch")
            if m["checkpoints"][str(spec["checkpoints"][-1])]["updates"] != 2 * m["training_steps"]:
                raise ValueError("update budget mismatch")
            for step in spec["checkpoints"]:
                entry = m["checkpoints"][str(step)]
                if not 0 < entry["state_bytes"] <= common.STATE_LIMIT:
                    raise ValueError("state size mismatch")
        for method in (*METHODS, "random"):
            for step in spec["checkpoints"]:
                m = life["methods"][method]
                probes = m[str(step)] if method == "random" else m["checkpoints"][str(step)]["probes"]
                for name, offset in (("empty", 5000), ("random_empty", 6000)):
                    rows = probes[name]["episodes"]
                    if [r["seed"] for r in rows] != [
                        life["life"] * 10000 + offset + i for i in range(spec["probe_episodes"])]:
                        raise ValueError("probe seed mismatch")
                    if any(not 1 <= r["steps"] <= spec["horizon"] for r in rows):
                        raise ValueError("probe length mismatch")


def lock_contents():
    names = list(common.FILES) + ["experiments/minigrid_pilot/lock.json"]
    names += [str(p.relative_to(ROOT)).replace("\\", "/") for p in HERE.iterdir()
              if p.is_file() and p.name != "lock.json"]
    return {"schema": 3, "text_hash": "sha256-lf",
            "files": {n: common.sha((ROOT / n).read_bytes().replace(b"\r\n", b"\n"))
                      for n in sorted(names)}}


def verify_lock():
    raw = (HERE / "lock.json").read_bytes()
    if json.loads(raw) != lock_contents():
        raise ValueError("v3 lock mismatch")
    return common.sha(raw)


def receipt(phase, lock, review, result, trace, passed, dev=None):
    body = {"schema": 3, "phase": phase, "lock_sha256": lock, "review_sha256": review,
            "results_sha256": result, "trace_sha256": trace,
            "gate": "PASS" if passed else "FAIL", "dev_receipt_sha256": dev}
    return {**body, "receipt_sha256": common.sha(common.canonical(body))}


def verify_dev(directory, lock, review, spec):
    directory = external(directory)
    raw = (directory / "results.json").read_bytes()
    trace = (directory / "trace.jsonl").read_bytes()
    result = json.loads(raw)
    if (result.get("phase") != "dev" or result.get("status") != "COMPLETE"
            or result.get("lock_sha256") != lock or len(trace) > TRACE_LIMIT):
        raise ValueError("invalid DEV")
    validate(result["lives"], spec["dev_seeds"], spec)
    summary = summarize(result["lives"], spec)
    resources = result["resources"]
    if (result["summary"] != summary or not summary["criterion"]
            or resources["cpu_seconds"] > common.CPU_LIMIT
            or resources["wall_seconds"] > common.WALL_LIMIT
            or resources["peak_rss_bytes"] > common.RSS_LIMIT
            or result["trace"]["sha256"] != common.sha(trace)):
        raise ValueError("DEV gate failed")
    expected = receipt("dev", lock, review, common.sha(raw), common.sha(trace), True)
    receipt_raw = (directory / "receipt.json").read_bytes()
    if json.loads(receipt_raw) != expected:
        raise ValueError("DEV receipt mismatch")
    return {"dev_receipt_sha256": common.sha(receipt_raw),
            "results_sha256": common.sha(raw), "trace_sha256": common.sha(trace)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("lock")
    sub.add_parser("fixture")
    run = sub.add_parser("run")
    run.add_argument("--phase", choices=("dev", "test"), required=True)
    run.add_argument("--review", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--dev-dir", type=Path)
    run.add_argument("--dev-review", type=Path)
    args = parser.parse_args()
    if args.command == "lock":
        print(json.dumps(lock_contents(), indent=2, sort_keys=True))
        return
    if args.command == "fixture":
        from experiments.minigrid_pilot.fixture import Fixture
        import tempfile
        spec = {"horizon": 4, "checkpoints": [0, 4, 16], "probe_episodes": 2,
                "epsilon_start": 1.0, "epsilon_end": 0.1, "epsilon_decay_steps": 12}
        with tempfile.TemporaryDirectory() as tmp:
            recorder = Recorder(external(tmp) / "trace.jsonl")
            try:
                life = life_run(11, spec, Fixture, common.Budget(), recorder)
                validate([life], [11], spec)
                summary = summarize([life], spec)
                print(json.dumps({"mode": "synthetic_fixture", "trace": recorder.receipt(),
                                  "criterion": summary["criterion"]}, sort_keys=True))
            finally:
                recorder.close()
        return
    budget = common.Budget()
    lock = verify_lock()
    review, review_hash = load_review(args.review, lock, args.phase)
    common.check_runtime()
    spec = common.read_json(HERE / "spec.json")
    dev = None
    if args.phase == "test":
        if not args.dev_dir or not args.dev_review:
            parser.error("TEST requires DEV directory and review")
        _, dev_review_hash = load_review(args.dev_review, lock, "dev")
        binding = verify_dev(args.dev_dir, lock, dev_review_hash, spec)
        verify_binding(review, binding)
        dev = binding["dev_receipt_sha256"]
    elif args.dev_dir or args.dev_review:
        parser.error("DEV does not accept previous gate")
    out = external(args.out)
    out.mkdir(parents=True, exist_ok=False)
    recorder = Recorder(out / "trace.jsonl")
    result = {"phase": args.phase, "lock_sha256": lock, "status": "RUNNING", "lives": []}
    try:
        for life in spec[args.phase + "_seeds"]:
            result["lives"].append(life_run(life, spec, common.make_env, budget, recorder))
        budget.check()
        if common.peak_rss() > common.RSS_LIMIT:
            raise common.BudgetExceeded("RSS limit")
        validate(result["lives"], spec[args.phase + "_seeds"], spec)
        result["summary"] = summarize(result["lives"], spec)
        result["status"] = "COMPLETE"
    except common.BudgetExceeded as exc:
        result.update(status="LIMIT", reason=str(exc))
    except Exception as exc:
        result.update(status="ERROR", reason=f"{type(exc).__name__}: {exc}")
    finally:
        recorder.close()
    result["trace"] = recorder.receipt()
    result["resources"] = budget.metrics()
    raw = common.canonical(result) + b"\n"
    if len(raw) > RESULT_LIMIT:
        result = {"phase": args.phase, "lock_sha256": lock, "status": "LIMIT",
                  "reason": "result storage limit", "trace": recorder.receipt(),
                  "resources": budget.metrics()}
        raw = common.canonical(result) + b"\n"
    (out / "results.json").write_bytes(raw)
    passed = result["status"] == "COMPLETE" and result["summary"]["criterion"]
    common.write_json(out / "receipt.json", receipt(args.phase, lock, review_hash, common.sha(raw),
                      recorder.digest.hexdigest(), passed, dev))
    print(json.dumps({"status": result["status"], "gate": "PASS" if passed else "FAIL"}))
    sys.exit(0 if passed else 2 if result["status"] == "COMPLETE" else 1)


if __name__ == "__main__":
    main()
