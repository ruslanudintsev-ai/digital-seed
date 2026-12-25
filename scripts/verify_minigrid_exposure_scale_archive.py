"""Verify the frozen MiniGrid exposure archive using only the standard library."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "research/evidence/MINIGRID-EXPOSURE-SCALE"
SOURCE = ROOT / "experiments/minigrid_exposure_scale"
LOCK = "27067459f9c7e264453b9948eae923ca920a73e271bb850e65d69b4dac78db67"
REVIEW = "1f31ea439a74083949398c6de37e41e598d1dd976cbb402fbdec5d1fee9d82b5"
HASHES = {
    "run.json": "53b80cc36dd704c0b5134dc9b7c18263ea01885dfbf3c69b82412e719da50916",
    "stage-0.json": "8dec84fd86b4df345badb193548a5ec03f0ec8014a51f8e3cdb070145388d4f4",
    "stage-4096.json": "819c3340d85a19af251b27132d3328c231f9493acd15980552d1858bc87bad1e",
    "stage-10000.json": "c30ac528424b86e18362c21b83cd0f7dff841c64cd04ab87129aa77b6bd1733f",
    "stage-100000.json": "d32058f7e8bcfd5d46b47ea01d20b7d0d38867f4c1142a6fb8cae26a4213cba6",
    "status.json": "3a93df45fd28f16980f8f650a2da2c613acb09bb59e658f7451a1821f460601a",
    "supervisor.json": "d3b7442ba9553efb968d2f6b96c060d1e846c066541efbfdb626dbdc36f9b486",
}
METHODS = ("eligibility", "random")
LAYOUTS = ("fixed", "varied_start_same_layout")
STEPS = (0, 4096, 10000, 100000)


def require(condition, label):
    if not condition:
        raise ValueError(label)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def interval(values, spec):
    rng = random.Random(spec["bootstrap_seed"])
    n = len(values)
    samples = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n
                     for _ in range(spec["bootstrap_samples"]))
    return [samples[49], samples[1949]]


def describe(values, spec):
    return {"per_life": values, "mean": sum(values) / len(values),
            "bootstrap_95": interval(values, spec)}


def summarize(rows, spec, baseline=None):
    result = {}
    for layout in LAYOUTS:
        rates = {m: [r[m]["probes"][layout]["wins"] / r[m]["probes"][layout]["episodes"]
                     for r in rows] for m in METHODS}
        gains = [a - b for a, b in zip(rates["eligibility"], rates["random"])]
        initial = baseline[layout]["paired_gain"]["per_life"] if baseline else gains
        result[layout] = {m: describe(rates[m], spec) for m in METHODS}
        result[layout]["paired_gain"] = describe(gains, spec)
        result[layout]["gain_change_from_zero"] = describe(
            [a - b for a, b in zip(gains, initial)], spec)
    return result


def check_budget(stages, status, supervisor, spec):
    require(status["status"] == "BUDGET_STOP" and status["primary_criterion"] == "NOT_RUN"
            and status["completed_stages"] == list(STEPS)
            and status["resume"] == "NOT_SUPPORTED"
            and status["reason"] == "next stage exceeds conservative wall forecast", "stop status")
    require(supervisor["failure"] is None and supervisor["worker_exitcode"] == 2, "supervisor")
    res = status["resources"]
    require(res["energy"] == "NOT_MEASURED"
            and 0 <= res["cpu_seconds"] <= spec["cpu_wall_limit_seconds"]
            and 0 <= res["wall_seconds"] <= spec["cpu_wall_limit_seconds"]
            and 0 < res["peak_worker_rss_bytes"] <= spec["rss_limit_bytes"]
            and 0 < supervisor["peak_combined_rss_sample_bytes"] <= spec["rss_limit_bytes"]
            and 0 <= supervisor["wall_seconds"] <= spec["cpu_wall_limit_seconds"]
            and 0 <= supervisor["supervisor_cpu_seconds"] <= spec["cpu_wall_limit_seconds"]
            and 0 <= supervisor["last_worker_cpu_seconds"] <= spec["cpu_wall_limit_seconds"],
            "resource budget")
    rates = []
    for i in (2, 3):
        stage = stages[i]
        probes = sum(sum(row[m]["probes"][l]["actions"])
                     for row in stage["lives"] for m in METHODS for l in LAYOUTS)
        actions = (STEPS[i] - STEPS[i - 1]) * len(spec["life_ids"]) * len(METHODS) + probes
        rates.append(stage["stage_wall_seconds"] / actions)
    next_actions = len(spec["life_ids"]) * len(METHODS) * (
        spec["checkpoints"][-1] - STEPS[-1] + len(LAYOUTS) * spec["probe_episodes"] * spec["horizon"])
    require(2 * max(rates) * next_actions > spec["cpu_wall_limit_seconds"] - res["wall_seconds"],
            "forecast must exceed remaining wall budget")
    return 2 * max(rates) * next_actions


def verify(archive=ARCHIVE):
    raw_lock = (SOURCE / "lock.json").read_bytes()
    require(sha(raw_lock) == LOCK, "lock hash")
    for name, digest in json.loads(raw_lock)["files"].items():
        require(sha((ROOT / name).read_bytes().replace(b"\r\n", b"\n")) == digest,
                "source hash: " + name)
    review = (ROOT / "research/MINIGRID-EXPOSURE-SCALE-POPPER.json").read_bytes()
    require(sha(review) == REVIEW, "review hash")
    review_data = json.loads(review)
    require(review_data["reviewer"] == "POPPER" and review_data["decision"] == "AUTHORIZE_SCALE"
            and review_data["lock_sha256"] == LOCK and review_data["checks"] == [
                "unchanged_sources", "seed_separation", "continuity", "frozen_probes",
                "budget_and_stopping", "scientific_boundary"], "review scope")
    require({p.relative_to(archive).as_posix() for p in archive.rglob("*") if p.is_file()}
            == set(HASHES), "archive file set")
    data = {}
    for name, digest in HASHES.items():
        raw = (archive / name).read_bytes()
        require(sha(raw) == digest, "evidence hash: " + name)
        data[name] = json.loads(raw)
    spec = json.loads((SOURCE / "spec.json").read_bytes())
    require(data["run.json"] == {"lock_sha256": LOCK, "review_sha256": REVIEW,
            "resume": "NOT_SUPPORTED", "seconds": spec["cpu_wall_limit_seconds"],
            "through": spec["checkpoints"][-1]}, "run binding")
    stages = [data[f"stage-{s}.json"] for s in STEPS]
    baseline = None
    random_probes = None
    for step, stage in zip(STEPS, stages):
        rows = stage["lives"]
        require(stage["own_actions_per_life_method"] == step
                and [r["life_id"] for r in rows] == spec["life_ids"], "stage identity")
        for row in rows:
            for m in METHODS:
                life = row[m]
                train = life["training"]
                require(life["own_actions"] == step and sum(train["actions"]) == step
                        and train["completed_steps"] + life["partial_episode_steps"] == step
                        and 0 <= train["wins"] <= train["episodes"]
                        and life["updates"] == (train["episodes"] if m == "eligibility" else 0)
                        and 0 < life["policy_rng_bytes"] <= 1024**2
                        and len(life["policy_rng_sha256"]) == 64, "training counters")
                for layout in LAYOUTS:
                    p = life["probes"][layout]
                    require(p["episodes"] == spec["probe_episodes"]
                            and 0 <= p["wins"] <= p["episodes"]
                            and p["success_rate"] == p["wins"] / p["episodes"]
                            and sum(p["actions"]) == p["completed_steps"]
                            and p["mean_episode_steps"] == p["completed_steps"] / p["episodes"]
                            and p["episodes"] <= p["completed_steps"] <= p["episodes"] * spec["horizon"]
                            and p["repeat_successes"] == max(0, p["wins"] - 1)
                            and 0 <= p["mean_policy_entropy_nats"] <= math.log(7) + 1e-12,
                            "probe counters")
        frozen = [r["random"]["probes"] for r in rows]
        if random_probes is None:
            random_probes = frozen
        require(frozen == random_probes, "random frozen probes")
        require(summarize(rows, spec, baseline) == stage["summary"], "summary")
        if baseline is None:
            baseline = stage["summary"]
        res = stage["resources"]
        require(res["energy"] == "NOT_MEASURED" and 0 <= res["cpu_seconds"] <= spec["cpu_wall_limit_seconds"]
                and 0 <= res["wall_seconds"] <= spec["cpu_wall_limit_seconds"]
                and 0 < res["peak_worker_rss_bytes"] <= spec["rss_limit_bytes"], "stage resources")
    forecast = check_budget(stages, data["status.json"], data["supervisor.json"], spec)
    require(sum(len((archive / n).read_bytes()) for n in HASHES) <= spec["output_limit_bytes"],
            "output budget")
    return f"PASS: exact bytes, locks, summaries and BUDGET_STOP; forecast {forecast:.3f}s; 1M NOT_RUN"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=ARCHIVE)
    print(verify(parser.parse_args().evidence))
