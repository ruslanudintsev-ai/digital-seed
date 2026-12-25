"""Verify the audited Transformer archive without learning or third-party packages."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import re

if __package__:
    from . import verify_minigrid_exposure_scale_archive as scale_archive
else:
    import verify_minigrid_exposure_scale_archive as scale_archive

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "experiments/minigrid_transformer_control"
ARCHIVE = ROOT / "research/evidence/MINIGRID-TRANSFORMER-CONTROL"
REVIEW_PATH = ROOT / "research/MINIGRID-TRANSFORMER-CONTROL-POPPER.json"
LOCK = "9cb740b336fa18bd20ccdbc861ba66ebb2c6b279690dce100b8b4d655207ee27"
REVIEW = "f5b43b0942745eb638ab71c2e170c424ef4f62121ab3e2b20e400daa74367939"
HASHES = {
    "run.json": "d5fb1bb217b51c7ff0c8dc6d5a243db3a5111079af5b92975201d47b145517e0",
    "stage-0.json": "b03d423a5ff46acbc255a499bc0f2adad2e0008e2419a56f788be709af2f389f",
    "stage-4096.json": "a36412e0001c3d475fca65d96e587b70f96473179c0ef6243b25cf3b92535066",
    "stage-10000.json": "0963cefaf10e7c6b2848aef93d207feb6b0047f83f89718e9de35b058d0bef8b",
    "stage-100000.json": "45563a5402d467e4f7efe1985c15b423014aa727b8329e96f12f3c30eef70e10",
    "status.json": "3a196432e22d036f6ba51133d661f89e2dd61dc98679a88a632a308f361d4928",
    "supervisor.json": "917ff442e822fe05f076e6f1a13df1c186def91022408fbc7c17f6d0839aa468",
}
STEPS = (0, 4096, 10000, 100000)
LAYOUTS = ("fixed", "varied_start_same_layout")
CHECKS = ["source_binding", "seed_schedule", "own_actions", "frozen_probes",
          "budget_watchdog", "known_seed_boundary"]


def require(condition, label):
    if not condition:
        raise ValueError(label)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def parse(raw):
    def reject(value):
        raise ValueError("nonfinite JSON number")
    return json.loads(raw, object_pairs_hook=unique, parse_constant=reject)


def interval(values, spec):
    rng = random.Random(spec["bootstrap_seed"])
    samples = sorted(sum(values[rng.randrange(len(values))] for _ in values) / len(values)
                     for _ in range(spec["bootstrap_samples"]))
    return [samples[49], samples[1949]]


def compare(rows, reference, step, spec):
    result = {}
    for layout in LAYOUTS:
        key = "fixed" if layout == "fixed" else "varied"
        current = [row["probes"][layout]["success_rate"] for row in rows]
        methods = {}
        for method in ("eligibility", "random"):
            saved = reference["stages"][str(step)][method][key]
            values = [n / spec["probe_episodes"] for n in saved["wins"]]
            diff = [a - b for a, b in zip(current, values)]
            methods[method] = {"reference_per_life": values, "difference_per_life": diff,
                               "mean_difference": sum(diff) / len(diff),
                               "bootstrap_95": interval(diff, spec)}
            for metric, field in (("mean_steps", "mean_episode_steps"),
                                  ("entropy", "mean_policy_entropy_nats")):
                delta = [row["probes"][layout][field] - value
                         for row, value in zip(rows, saved[metric])]
                methods[method][metric] = {
                    "reference_per_life": saved[metric], "difference_per_life": delta,
                    "mean_difference": sum(delta) / len(delta),
                    "bootstrap_95": interval(delta, spec)}
        result[layout] = {"transformer_per_life": current, "paired_vs": methods}
    return result


def check_reference(reference, scale=scale_archive.ARCHIVE):
    """Check actual archived scale bytes, including the reference's rounded entropy."""
    scale_archive.verify(scale)
    require(reference["life_ids"] == [41001, 41002, 41003, 41004]
            and reference["episodes_per_layout"] == 32
            and set(reference["stages"]) == {str(s) for s in STEPS}, "reference identity")
    for step in STEPS:
        stage = parse((scale / f"stage-{step}.json").read_bytes())
        require([r["life_id"] for r in stage["lives"]] == reference["life_ids"], "scale lives")
        for method in ("eligibility", "random"):
            for layout, key in zip(LAYOUTS, ("fixed", "varied")):
                saved = reference["stages"][str(step)][method][key]
                probes = [r[method]["probes"][layout] for r in stage["lives"]]
                require(saved["wins"] == [p["wins"] for p in probes]
                        and saved["mean_steps"] == [p["mean_episode_steps"] for p in probes]
                        and saved["entropy"] == [round(p["mean_policy_entropy_nats"], 6)
                                                 for p in probes], "scale reference values")
    status = parse((scale / "status.json").read_bytes())["resources"]
    supervisor = parse((scale / "supervisor.json").read_bytes())
    require(reference["resources"] == {
        "energy": status["energy"],
        "peak_combined_rss_sample_bytes": supervisor["peak_combined_rss_sample_bytes"],
        "per_method_stage_cpu": "NOT_MEASURED",
        "scope": "E020 and random combined, through 100000, includes probes",
        "supervisor_cpu_seconds": supervisor["supervisor_cpu_seconds"],
        "supervisor_wall_seconds": round(supervisor["wall_seconds"], 3),
        "worker_cpu_seconds": status["cpu_seconds"],
        "worker_wall_seconds": status["wall_seconds"],
    }, "combined scale resources")


def check_stats(stats, steps, horizon):
    require(len(stats["actions"]) == 7
            and all(type(n) is int and n >= 0 for n in stats["actions"])
            and sum(stats["actions"]) == steps
            and 0 <= stats["wins"] <= stats["episodes"]
            and stats["episodes"] <= stats["completed_steps"] <= stats["episodes"] * horizon,
            "action and episode counters")
    for index, key in enumerate(("first", "second"), 1):
        entry = stats[key]
        require((entry is None and stats["wins"] < index) or
                (entry is not None and stats["wins"] >= index
                 and index <= entry["episode"] <= stats["episodes"]
                 and entry["episode"] <= entry["action_step"] <= steps), "success order")


def verify(archive=ARCHIVE):
    lock_raw = (SOURCE / "lock.json").read_bytes()
    require(sha(lock_raw) == LOCK, "lock hash")
    lock = parse(lock_raw)
    require(lock["prior_scale_lock_sha256"] == scale_archive.LOCK, "prior lock")
    for name, digest in lock["files"].items():
        require(sha((ROOT / name).read_bytes().replace(b"\r\n", b"\n")) == digest,
                "frozen source: " + name)
    review_raw = REVIEW_PATH.read_bytes()
    review = parse(review_raw)
    require(sha(review_raw) == REVIEW and set(review) ==
            {"reviewer", "decision", "lock_sha256", "checks", "evidence"}
            and review["reviewer"] == "POPPER" and review["decision"] == "AUTHORIZE_TRANSFORMER"
            and review["lock_sha256"] == LOCK and review["checks"] == CHECKS
            and isinstance(review["evidence"], str) and review["evidence"].strip(), "review binding")
    require({p.relative_to(archive).as_posix() for p in archive.rglob("*") if p.is_file()}
            == set(HASHES), "archive file set")
    data = {}
    for name, digest in HASHES.items():
        raw = (archive / name).read_bytes()
        require(sha(raw) == digest, "evidence hash: " + name)
        data[name] = parse(raw)
    spec = parse((SOURCE / "spec.json").read_bytes())
    reference = parse((SOURCE / "reference.json").read_bytes())
    check_reference(reference)
    require(data["run.json"] == {"lock_sha256": LOCK, "review_sha256": REVIEW,
            "through": 100000, "seconds": 7200, "local_checkpoints": False}, "run binding")
    status, supervisor = data["status.json"], data["supervisor.json"]
    require(status["status"] == "COMPLETE" and status["completed_stages"] == list(STEPS)
            and status["stages"] == {str(s): "PASS" for s in STEPS}
            and status["resume"] == "NOT_SUPPORTED" and supervisor["failure"] is None
            and supervisor["worker_exitcode"] == 0, "completion")
    require(status["resources"]["energy"] == "NOT_MEASURED"
            and 0 < supervisor["peak_combined_rss_sample_bytes"] <= spec["rss_limit_bytes"]
            and 0 <= supervisor["cpu_seconds"] <= spec["cpu_wall_limit_seconds"]
            and 0 <= supervisor["wall_seconds"] <= spec["cpu_wall_limit_seconds"]
            and 0 <= supervisor["last_worker_cpu_seconds"] <= spec["cpu_wall_limit_seconds"],
            "supervisor budget")
    last_cpu = last_wall = 0
    previous = None
    probe_actions = 0
    for step in STEPS:
        stage = data[f"stage-{step}.json"]
        rows = stage["lives"]
        require(stage["own_actions_per_life"] == step
                and [r["life_id"] for r in rows] == spec["life_ids"], "stage identity")
        for slot, row in enumerate(rows):
            train = row["training"]
            check_stats(train, step, spec["horizon"])
            if previous is not None:
                old = previous[slot]["training"]
                require(all(a >= b for a, b in zip(train["actions"], old["actions"]))
                        and train["episodes"] >= old["episodes"]
                        and train["wins"] >= old["wins"]
                        and train["completed_steps"] >= old["completed_steps"]
                        and all(old[k] is None or old[k] == train[k] for k in ("first", "second")),
                        "continuous training counters")
            require(row["own_actions"] == step and train["completed_steps"] +
                    row["partial_episode_steps"] == step
                    and 0 <= row["partial_episode_steps"] < spec["horizon"]
                    and row["updates"] == train["episodes"] and row["parameters"] == 7719
                    and re.fullmatch(r"[0-9a-f]{64}", row["policy_optimizer_rng_sha256"]),
                    "life counters")
            require((row["mean_policy_entropy_nats"] is None if step == 0 else
                     0 <= row["mean_policy_entropy_nats"] <= math.log(7) + 1e-6),
                    "training entropy")
            require(set(row["probes"]) == set(LAYOUTS), "probe layouts")
            for probe in row["probes"].values():
                check_stats(probe, probe["completed_steps"], spec["horizon"])
                probe_actions += probe["completed_steps"]
                require(probe["episodes"] == spec["probe_episodes"]
                        and probe["success_rate"] == probe["wins"] / probe["episodes"]
                        and probe["mean_episode_steps"] == probe["completed_steps"] / probe["episodes"]
                        and probe["repeat_successes"] == max(0, probe["wins"] - 1)
                        and 0 <= probe["mean_policy_entropy_nats"] <= math.log(7) + 1e-6,
                        "probe counters")
        require(stage["comparison"] == compare(rows, reference, step, spec), "paired comparison")
        res = stage["resources"]
        require(last_cpu <= res["cpu_seconds"] <= spec["cpu_wall_limit_seconds"]
                and last_wall <= res["wall_seconds"] <= spec["cpu_wall_limit_seconds"]
                and 0 < res["peak_worker_rss_bytes"] <= spec["rss_limit_bytes"]
                and res["energy"] == "NOT_MEASURED", "stage budget")
        require(stage["cpu_comparison"]["equal_cpu_quality"] == "NOT_RUN"
                and stage["cpu_comparison"]["transformer_cumulative_cpu_seconds"] == res["cpu_seconds"]
                and stage["cpu_comparison"]["reference_combined_run"] == reference["resources"],
                "CPU scope")
        last_cpu, last_wall = res["cpu_seconds"], res["wall_seconds"]
        previous = rows
    require(last_cpu <= status["resources"]["cpu_seconds"] <= spec["cpu_wall_limit_seconds"]
            and last_wall <= status["resources"]["wall_seconds"] <= spec["cpu_wall_limit_seconds"]
            and 0 < status["resources"]["peak_worker_rss_bytes"] <= spec["rss_limit_bytes"],
            "final budget")
    require(sum((archive / name).stat().st_size for name in HASHES) <= spec["output_limit_bytes"],
            "output budget")
    require(probe_actions == 20605 and len(spec["life_ids"]) * STEPS[-1] == 400000,
            "action totals")
    return "PASS: frozen bytes, scale reference, review, counters, comparisons and budgets"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=ARCHIVE)
    print(verify(parser.parse_args().evidence))
