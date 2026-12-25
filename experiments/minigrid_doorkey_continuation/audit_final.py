"""Read-only final audit. Public verification needs only the standard library."""
import argparse
import hashlib
import json
import random
from pathlib import Path

POINTS = [0, 4096, 10000, 25000, 50000, 100000]
LAYOUTS = ["fixed", "varied_start_same_layout"]
IDS = [61001, 61002, 61003, 61004]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def estimate(values):
    rng = random.Random(77191)
    n = len(values)
    samples = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n
                     for _ in range(2000))
    return {"per_life": values, "mean": sum(values) / n,
            "bootstrap_95": [samples[49], samples[1949]]}


def summarize(rows, layouts, methods):
    result = {}
    for layout in layouts:
        result[layout] = {}
        for metric in ("success_rate", "mean_capped_steps"):
            values = {m: [r[m]["probes"][layout][metric] for r in rows] for m in methods}
            stats = {m: estimate(v) for m, v in values.items()}
            pairs = [("experienced", "random")]
            if "novice" in methods:
                pairs += [("experienced", "novice"), ("novice", "random")]
            for a, b in pairs:
                stats[a + "_minus_" + b] = estimate(
                    [x - y for x, y in zip(values[a], values[b])])
            result[layout][metric] = stats
    return result


def verify_stages(stages, full=False):
    schedule = [("empty", p) for p in POINTS] + [("door", p) for p in POINTS] + [("return", 0)]
    check([(s["phase"], s["own_actions_in_phase"]) for s in stages] == schedule,
          "stage schedule")
    summaries = []
    evaluation = 0
    for s in stages:
        phase, rows = s["phase"], s["lives"]
        methods = ["experienced", "novice", "random"] if phase == "door" else ["experienced", "random"]
        layouts = ["doorkey"] if phase == "door" else LAYOUTS
        check([r["life_id"] for r in rows] == IDS, "life identity")
        for row in rows:
            check(set(row) == {"life_id", *methods}, "method inventory")
            for method in methods:
                item = row[method]
                target = 100000 if phase == "return" else s["own_actions_in_phase"]
                check(item["phase_actions"] == target, "phase action target")
                check(set(item["probes"]) == set(layouts), "probe layouts")
                for p in item["probes"].values():
                    check(p["episodes"] == 32 and 0 <= p["wins"] <= 32, "probe episodes")
                    check(sum(p["actions"]) == p["completed_steps"], "probe action count")
                    check(p["success_rate"] == p["wins"] / 32 and
                          p["mean_capped_steps"] == p["completed_steps"] / 32, "probe metrics")
                    evaluation += p["completed_steps"]
            if full:
                for layout in layouts:
                    check(len({row[m]["probes"][layout]["initial_rgb_sequence_sha256"]
                               for m in methods}) == 1, "unpaired initial observations")
        summary = summarize(rows, layouts, methods)
        if full:
            check(summary == s["summary"], "stored summary mismatch")
        summaries.append(summary)
    curves = [s["doorkey"]["success_rate"]["experienced_minus_novice"]["per_life"]
              for s in summaries[6:12]]
    auc = estimate([sum((POINTS[i] - POINTS[i-1]) *
                        (curves[i][slot] + curves[i-1][slot]) / 2
                        for i in range(1, len(POINTS))) / 100000 for slot in range(4)])
    lo, hi = auc["bootstrap_95"]
    verdict = "POSITIVE" if lo > 0 else "NEGATIVE" if hi < 0 else "INCONCLUSIVE"
    retention = {}
    for layout in LAYOUTS:
        retention[layout] = {}
        for metric in ("success_rate", "mean_capped_steps"):
            before = summaries[5][layout][metric]["experienced"]["per_life"]
            after = summaries[12][layout][metric]["experienced"]["per_life"]
            retention[layout][metric] = estimate([b-a for a, b in zip(before, after)])
    if full:
        final = stages[-1]
        check(final["transfer_auc"] == auc and final["transfer_verdict"] == verdict and
              final["retention_after_minus_before"] == retention, "stored verdict or retention mismatch")
        for before, after in zip(stages[11]["lives"], final["lives"]):
            for method in ("experienced", "random"):
                for field in ("phase_actions", "training", "partial_episode_steps",
                              "policy_rng_sha256", "updates"):
                    check(before[method][field] == after[method][field], "return not frozen")
    return {"transfer_auc": auc, "transfer_verdict": verdict, "retention": retention,
            "door_100k": summaries[11]["doorkey"],
            "empty_before": summaries[5], "empty_after": summaries[12],
            "evaluation_actions": evaluation}


def verify_evidence(evidence):
    check(evidence["schema"] == 1, "evidence schema")
    check(verify_stages(evidence["stages"]) == evidence["metrics"], "public metrics mismatch")
    hashes = evidence["stage_sha256"]
    names = {f"stage-{s['phase']}-{s['own_actions_in_phase']}.json" for s in evidence["stages"]}
    check(set(hashes) == names and len(evidence["source_stage_sha256"]) == 11, "stage inventory")
    check(all(hashes.get(k) == v for k, v in evidence["source_stage_sha256"].items()),
          "source stage identity")
    cursor = evidence["final_cursor"]
    check(cursor["mode"] == "complete" and cursor["task"] == 128 and cursor["layout"] == 0,
          "final cursor")
    check(evidence["training_actions"] == 2000000 and
          cursor["evaluation_steps"] == evidence["metrics"]["evaluation_actions"] and
          cursor["budget_used"] == evidence["training_actions"] + cursor["evaluation_steps"],
          "action ledger")
    check(evidence["worker_status"] == "COMPLETE" and evidence["worker_exitcode"] == 0 and
          evidence["energy"] == "NOT_MEASURED", "completion status")
    check(evidence["source_budget"] == {"cpu_charged": 7200, "wall_charged": 7200} and
          max(evidence["continuation_budget"].values()) <= 3600 and
          evidence["peak_combined_rss_sample_bytes"] <= 5 * 1024**3, "resource ledger")


def collect(source, output, review):
    # These imports and runtime checks are only needed for the local private audit.
    from . import runner, storage
    from experiments.minigrid_doorkey_transfer_v2 import runner as v2
    from experiments.minigrid_seed_bridge.policy import PixelEligibilityPolicy
    from unittest.mock import patch

    source, output = runner.separate(source, output)
    lock = runner.verify_lock()
    pins = runner.manifest()
    runtime = runner.base.checked_runtime()
    spec = read(v2.HERE / "spec.json")
    old_lock = v2.verify_lock()
    raw = storage.verify_archive(source, pins, spec, old_lock, runtime)
    original = storage.decode(raw, spec, old_lock, runtime)
    def restored(data, identity):
        with patch.object(PixelEligibilityPolicy, "act", side_effect=AssertionError("policy act")), \
             patch.object(PixelEligibilityPolicy, "observe", side_effect=AssertionError("policy update")):
            return storage.restore(data, spec, identity, runtime, v2.old.factory)

    for name in ("checkpoint.json", "checkpoint.previous.json"):
        data = storage.read(source / "state" / name)
        restored_state = restored(data, old_lock)
        try:
            check(canonical(restored_state.state()) ==
                  canonical(storage.decode(data, spec, old_lock, runtime)), "source restore mismatch")
        finally:
            restored_state.close()
    state_dir = output / "state"
    snapshots = {}
    for name in ("checkpoint.json", "checkpoint.previous.json"):
        data = storage.read(state_dir / name)
        state = storage.decode(data, spec, lock, runtime)
        runner_state = restored(data, lock)
        try:
            check(canonical(runner_state.state()) == canonical(state), "restored state mismatch")
            if name == "checkpoint.json":
                for slot, row in enumerate(state["stages"][-1]["payload"]["lives"]):
                    for method in ("experienced", "random"):
                        snapshot = runner_state.lives[slot, method].snapshot()
                        check(all(snapshot[k] == row[method][k] for k in snapshot),
                              "final learner differs from frozen return")
        finally:
            runner_state.close()
        snapshots[name] = (digest(data), state)
    final_hash, final = snapshots["checkpoint.json"]
    previous_hash, previous = snapshots["checkpoint.previous.json"]
    check((final["task"], final["mode"], final["layout"], final["rows"], final["probe"]) ==
          (128, "complete", 0, [], None), "final cursor")
    check(final["stages"][:11] == original["stages"], "original stage history changed")
    unchanged = 0
    for before, after in zip(original["lives"], final["lives"]):
        if before["phase"] == 1 and before["steps"] == 100000:
            check(canonical(before) == canonical(after), "completed original life changed")
            unchanged += 1
        else:
            check(before["phase"] == after["phase"] == 1 and
                  before["steps"] <= after["steps"] and
                  all(a <= b for a, b in zip(before["stats"]["actions"], after["stats"]["actions"])),
                  "partial original life regressed")
            for key in ("first", "second"):
                if before["stats"][key] is not None:
                    check(before["stats"][key] == after["stats"][key], "training history changed")
    check(unchanged == 10, "completed original life count")
    check(previous["budget_used"] <= final["budget_used"] and
          previous["evaluation_steps"] <= final["evaluation_steps"], "revision order")
    records = final["stages"]
    stages = []
    hashes = {}
    for record in records:
        s = record["payload"]
        check(digest(canonical(s)) == record["sha256"], "stage digest")
        name = f"stage-{s['phase']}-{s['own_actions_in_phase']}.json"
        data = storage.read(output / "results" / name)
        check(data == canonical(s) + b"\n", "published stage mismatch")
        hashes[name] = digest(data)
        if name in pins["source_stage_sha256"]:
            check(data == storage.read(source / "results" / name), "old stage changed")
        stages.append(s)
    check({p.name for p in (output / "results").iterdir()} == set(hashes), "stage inventory")
    metrics = verify_stages(stages, full=True)
    train = sum(life["total_steps"] for life in final["lives"])
    check(train == 2000000 and metrics["evaluation_actions"] == final["evaluation_steps"]
          and train + final["evaluation_steps"] == final["budget_used"], "global action accounting")
    budget, supervisor, worker = (read(output / name) for name in
                                  ("budget.json", "supervisor.json", "worker-final.json"))
    check(worker["status"] == "COMPLETE" and worker["error"] is None and
          supervisor["failure"] is None and supervisor["worker_exitcode"] == 0 and
          supervisor["budget"] == budget and budget["session"] is None and
          budget["identity"]["lock"] == lock and
          budget["identity"]["source"] == pins["source_checkpoint_sha256"], "completion ledger")
    check(max(budget["cpu_charged"], budget["wall_charged"]) <= 3600 and
          supervisor["peak_combined_rss_sample_bytes"] <= storage.RSS_LIMIT, "resource limits")
    check(runner.review_hash(review, lock) == budget["identity"]["review"], "review identity")
    check(storage.verify_archive(source, pins, spec, old_lock, runtime) == raw,
          "source changed during audit")
    old_budget = read(source / "budget.json")
    # Retain sufficient per-life probe counts for independent public metric verification.
    compact = []
    for s in stages:
        rows = []
        for row in s["lives"]:
            out = {"life_id": row["life_id"]}
            for m in ("experienced", "novice", "random"):
                if m not in row:
                    continue
                item = row[m]
                out[m] = {"phase_actions": item["phase_actions"], "probes": {}}
                for layout, p in item["probes"].items():
                    out[m]["probes"][layout] = {k: p[k] for k in
                        ("episodes", "wins", "completed_steps", "actions",
                         "success_rate", "mean_capped_steps")}
            rows.append(out)
        compact.append({"phase": s["phase"], "own_actions_in_phase": s["own_actions_in_phase"],
                        "lives": rows})
    training = []
    for row in stages[11]["lives"]:
        training.append({"life_id": row["life_id"], **{
            m: {k: row[m]["training"][k] for k in ("episodes", "wins", "first", "second")}
            for m in ("experienced", "novice", "random")}})
    return {"schema": 1, "lock_sha256": lock, "source_lock_sha256": old_lock,
            "source_checkpoint_sha256": digest(raw), "source_previous_sha256": pins["source_previous_sha256"],
            "source_budget_sha256": pins["source_budget_sha256"],
            "source_supervisor_sha256": pins["source_supervisor_sha256"],
            "unchanged_completed_lives": unchanged,
            "continuation_budget_sha256": digest(storage.read(output / "budget.json")),
            "continuation_supervisor_sha256": digest(storage.read(output / "supervisor.json")),
            "worker_final_sha256": digest(storage.read(output / "worker-final.json")),
            "source_stage_sha256": pins["source_stage_sha256"], "stage_sha256": hashes,
            "final_checkpoint_sha256": final_hash, "previous_checkpoint_sha256": previous_hash,
            "source_cursor": pins["source_cursor"],
            "final_cursor": {k: final[k] for k in ("task", "mode", "layout", "budget_used", "evaluation_steps")},
            "previous_cursor": {k: previous[k] for k in ("task", "mode", "layout", "budget_used", "evaluation_steps")},
            "training_actions": train, "source_budget": {k: old_budget[k] for k in ("cpu_charged", "wall_charged")},
            "continuation_budget": {k: budget[k] for k in ("cpu_charged", "wall_charged")},
            "worker_cpu_seconds": worker["cpu_seconds"],
            "review_sha256": budget["identity"]["review"], "door_100k_training": training,
            "peak_combined_rss_sample_bytes": supervisor["peak_combined_rss_sample_bytes"],
            "worker_status": worker["status"], "worker_exitcode": supervisor["worker_exitcode"],
            "energy": "NOT_MEASURED", "stages": compact, "metrics": metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect", help="Read local archives; write sanitized evidence only")
    c.add_argument("--source", type=Path, required=True)
    c.add_argument("--output", type=Path, required=True)
    c.add_argument("--review", type=Path, required=True)
    c.add_argument("--evidence", type=Path, required=True)
    v = sub.add_parser("verify", help="Recalculate public aggregate metrics")
    v.add_argument("evidence", type=Path)
    args = parser.parse_args()
    if args.command == "collect":
        evidence = collect(args.source, args.output, args.review)
        verify_evidence(evidence)
        args.evidence.write_text(json.dumps(evidence, sort_keys=True, indent=2, ensure_ascii=False)
                                 + "\n", encoding="utf-8", newline="\n")
    else:
        evidence = read(args.evidence)
    verify_evidence(evidence)
    print(json.dumps(evidence["metrics"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
