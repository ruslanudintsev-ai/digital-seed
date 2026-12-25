"""Verify the released MiniGrid eligibility v2 evidence without training or dependencies."""
import argparse
import hashlib
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "research/evidence/MINIGRID-ELIGIBILITY-V2"
SOURCE = ROOT / "experiments/minigrid_eligibility_v2"
LOCK = "7c26b00560836a18c427bc0d9fa39a5a513ff06a95ae3c0c9183a5d43d331eef"
REVIEWS = {
    "dev": "f961a355f0713491b8b48048039f750d5704bb30fd31ff326e65f3925f290566",
    "test": "ef408a77302e55c45afc869a3858a14615438195b28bea26df65ecbac28c02ca",
}
HASHES = {
    "dev": ("444e6e95a728a31d835350a3ed8bff17bdd8d2051bbafac776caa5ef248d0d3a",
            "ec208f705272f07d4a40c418169885cc05a8a168f914f6f2cb2ceb0f727cce63",
            "ebbd5e114035cfd2f08438d4b251782d8df88be948ab08c113b9aa528e1afc20"),
    "test": ("5310a4b3e90ef7a590aaf6f3ce5bd3e93dcc9a2f9366bdf161f777095d23c006",
             "464ffe2808ae6016199a7ffaf1ab3876f2bfdf075aeea47ce82bb68b62de5c25",
             "47c3b663b0748b8ff9d75becac625a3db6bbdb5d58ece215d1385cc617e4d8f1"),
}
METHODS = ("eligibility", "table", "random")
LAYOUTS = ("fixed", "varied_start_same_layout")


def require(condition, label):
    if not condition:
        raise ValueError(label)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def interval(values):
    rng = random.Random(77191)
    n = len(values)
    samples = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(2000))
    return [samples[49], samples[1949]]


def summarize(lives, spec):
    curves = {}
    for step in spec["checkpoints"]:
        curves[str(step)] = {}
        for method in METHODS:
            curves[str(step)][method] = {}
            for layout in LAYOUTS:
                groups = [life["methods"][method]["checkpoints"][str(step)]["probes"][layout]["episodes"]
                          for life in lives]
                rows = [row for group in groups for row in group]
                curves[str(step)][method][layout] = {
                    "success_rate": sum(r["success"] for r in rows) / len(rows),
                    "first_success_episode_by_life": [
                        next((i + 1 for i, r in enumerate(group) if r["success"]), None)
                        for group in groups],
                    "repeat_successes": sum(max(0, sum(r["success"] for r in group) - 1) for group in groups),
                    "mean_capped_episode_steps": sum(r["steps"] for r in rows) / len(rows),
                    "own_actions": sum(r["steps"] for r in rows),
                }
    final = str(spec["checkpoints"][-1])

    def rate(life, method):
        rows = life["methods"][method]["checkpoints"][final]["probes"]["fixed"]["episodes"]
        return sum(r["success"] for r in rows) / len(rows)

    comparisons = {}
    for control in ("random", "table"):
        differences = [rate(life, "eligibility") - rate(life, control) for life in lives]
        comparisons[control] = {"per_life": differences, "mean": sum(differences) / len(lives),
                                "bootstrap_95": interval(differences)}
    gain = comparisons["random"]
    criterion = (curves[final]["eligibility"]["fixed"]["success_rate"] >= 0.5
                 and gain["mean"] >= 0.15 and gain["bootstrap_95"][0] > 0)
    return {"curves": curves, "fixed_final_comparisons": comparisons,
            "primary_criterion": criterion, "table_superiority": comparisons["table"]["bootstrap_95"][0] > 0}


def trace_bytes(lives):
    rows = []
    for life in lives:
        for method in METHODS:
            data = life["methods"][method]
            rows.append({"life": life["life"], "method": method, "kind": "train",
                         "trace_sha256": data["trace_sha256"],
                         "actions": [sum(e["actions"][a] for e in data["episodes"]) for a in range(7)]})
            for step in sorted(data["checkpoints"], key=int):
                for layout in LAYOUTS:
                    probe = data["checkpoints"][step]["probes"][layout]
                    rows.append({"life": life["life"], "method": method, "kind": layout,
                                 "checkpoint": int(step), "trace_sha256": probe["trace_sha256"],
                                 "actions": [sum(e["actions"][a] for e in probe["episodes"]) for a in range(7)]})
    return b"".join(canonical(row) + b"\n" for row in rows)


def verify(archive=ARCHIVE):
    raw_lock = (SOURCE / "lock.json").read_bytes()
    require(sha(raw_lock) == LOCK, "lock hash")
    for name, digest in json.loads(raw_lock)["files"].items():
        require(sha((ROOT / name).read_bytes().replace(b"\r\n", b"\n")) == digest, "source hash: " + name)
    spec = json.loads((SOURCE / "spec.json").read_bytes())
    expected = {f"{phase}/{name}" for phase in HASHES for name in ("receipt.json", "results.json", "trace.jsonl")}
    require({p.relative_to(archive).as_posix() for p in archive.rglob("*") if p.is_file()} == expected,
            "archive file set")
    for phase in ("dev", "test"):
        folder = archive / phase
        raw_receipt, raw_result, trace = [(folder / name).read_bytes()
                                         for name in ("receipt.json", "results.json", "trace.jsonl")]
        require(tuple(map(sha, (raw_receipt, raw_result, trace))) == HASHES[phase], "evidence hash: " + phase)
        review = (ROOT / f"research/MINIGRID-ELIGIBILITY-V2-{phase.upper()}-POPPER.json").read_bytes()
        require(sha(review) == REVIEWS[phase], "review hash")
        review_data = json.loads(review)
        require(review_data["lock_sha256"] == LOCK and review_data["phase"] == phase
                and review_data["decision"] == "AUTHORIZE_" + phase.upper(), "review scope")
        if phase == "test":
            require(tuple(review_data[k] for k in ("dev_receipt_sha256", "results_sha256", "trace_sha256"))
                    == HASHES["dev"], "DEV binding")
        result = json.loads(raw_result)
        require(result["phase"] == phase and result["status"] == "COMPLETE" and result["lock_sha256"] == LOCK,
                "result identity")
        lives = result["lives"]
        require([life["life"] for life in lives] == spec[phase + "_seeds"], "life schedule")
        for life in lives:
            require(set(life["methods"]) == set(METHODS), "methods")
            for method in METHODS:
                data = life["methods"][method]
                require(data["own_actions"] == sum(r["steps"] for r in data["episodes"])
                        == spec["checkpoints"][-1], "training budget")
                for step in spec["checkpoints"]:
                    cp = data["checkpoints"][str(step)]
                    require(0 < cp["state_bytes"] <= 1024**2, "state size")
                    for layout in LAYOUTS:
                        rows = cp["probes"][layout]["episodes"]
                        require(len(rows) == spec["probe_episodes"] and all(
                            1 <= r["steps"] <= spec["horizon"] and sum(r["actions"]) == r["steps"]
                            and type(r["success"]) is bool for r in rows), "probe rows")
        summary = summarize(lives, spec)
        require(summary == result["summary"] and not summary["primary_criterion"], "summary or criterion")
        require(trace == trace_bytes(lives) and sha(trace) == result["trace_sha256"], "trace binding")
        resources = result["resources"]
        require(0 <= resources["cpu_seconds"] <= 150 and 0 <= resources["wall_seconds"] <= 150
                and 0 < resources["peak_rss_bytes"] <= 512 * 1024**2
                and resources["energy"] == "NOT_MEASURED", "resources")
        body = {"schema": 1, "phase": phase, "lock_sha256": LOCK, "review_sha256": REVIEWS[phase],
                "results_sha256": sha(raw_result), "trace_sha256": sha(trace),
                "gate": "FEASIBLE" if phase == "dev" else "FAIL",
                "dev_receipt_sha256": HASHES["dev"][0] if phase == "test" else None}
        require(json.loads(raw_receipt) == {**body, "receipt_sha256": sha(canonical(body))}, "receipt binding")
    return "PASS: frozen bytes, summaries, trace, receipts and gates; TEST primary FAIL"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=ARCHIVE)
    print(verify(parser.parse_args().evidence))
