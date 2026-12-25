"""Verify the frozen MiniGrid archive without running a world or learner."""

import argparse
import hashlib
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "research/evidence/MINIGRID-PILOT"
MANIFEST = "3c764d8c2ebafb593260823714c3abe1b91367afe3413fd4b6ee3ef390267390"
LOCKS = {
    1: "8ebd25b67b4f404ef739a245e4a74135f9b2374b5ed320c04fc821bc6246d6b6",
    2: "954d8bbe6e130a5f59c2f144d20eeb56dd5f9bc897ce468c3c0c13491ee1801d",
    3: "18cce7b2d7aa459adbba6eef99f86bec083b01f1fea78d9dd321822d02a85434",
}
REVIEWS = {
    2: "b109bc3efa4445ff196cac91a8007bcc42d765c552aadaf894e519d09746d094",
    3: "2dd80ff40ec08b01f45b85efbc55e74db6b5a33aae570ba259e62fbfc0f0d251",
}
METHODS = ("table", "linear", "random")
WORLDS = ("empty", "random_empty")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def source(version):
    return ROOT / ("experiments/minigrid_pilot" + (f"_v{version}" if version != 1 else ""))


def verify_sources():
    for version, digest in LOCKS.items():
        lock = source(version) / "lock.json"
        require(sha(lock.read_bytes()) == digest, "lock hash")
        for name, expected in load(lock)["files"].items():
            require(sha((ROOT / name).read_bytes().replace(b"\r\n", b"\n")) == expected,
                    "source hash: " + name)
    for version, digest in REVIEWS.items():
        review = ROOT / f"research/MINIGRID-PILOT-V{version}-DEV-POPPER.json"
        require(sha(review.read_bytes()) == digest, "review hash")
        r = load(review)
        require(r["lock_sha256"] == LOCKS[version] and r["phases"] == ["dev"]
                and r["decision"] == "PASS" and r["reviewer"] == "POPPER", "review scope")


def recompute(lives, spec):
    curves = {}
    for step in spec["checkpoints"]:
        key = str(step)
        curves[key] = {}
        for method in METHODS:
            curves[key][method] = {}
            for world in WORLDS:
                rows = [r for life in lives
                        for r in probe_rows(life, method, key, world)]
                wins = [r["steps"] for r in rows if r["success"]]
                curves[key][method][world] = {
                    "success_rate": len(wins) / len(rows),
                    "mean_success_steps": sum(wins) / len(wins) if wins else None,
                    "mean_capped_steps": sum(r["steps"] if r["success"] else spec["horizon"] + 1
                                             for r in rows) / len(rows),
                }
    final = str(spec["checkpoints"][-1])
    gains = []
    for life in lives:
        a = probe_rows(life, "table", final, "empty")
        b = probe_rows(life, "random", final, "empty")
        gains.append(sum(r["success"] for r in a) / len(a)
                     - sum(r["success"] for r in b) / len(b))
    rng = random.Random(77191)
    n = len(gains)
    draws = sorted(sum(rng.choice(gains) for _ in range(n)) / n for _ in range(2000))
    interval = [draws[49], draws[1949]]
    gain = sum(gains) / n
    return {"curves": curves, "per_life_gain": gains, "fixed_table_random_gain": gain,
            "bootstrap_95": interval, "criterion": (
                curves[final]["table"]["empty"]["success_rate"] >= .5
                and gain >= .15 and interval[0] > 0)}


def probe_rows(life, method, step, world):
    data = life["methods"][method]
    probes = data[step] if method == "random" else data["checkpoints"][step]["probes"]
    return probes[world]["episodes"]


def verify_rows(lives, spec):
    require([life["life"] for life in lives] == spec["dev_seeds"], "life schedule")
    for life in lives:
        require(set(life["methods"]) == set(METHODS), "methods")
        for method in METHODS[:2]:
            data = life["methods"][method]
            episodes = data["episodes"]
            position = 0
            for i, row in enumerate(episodes):
                require(row["episode"] == i and row["seed"] == life["life"] * 10000 + i
                        and row["start_step"] == position and 1 <= row["steps"] <= spec["horizon"]
                        and 0 <= row["explore_steps"] <= row["steps"], "training row")
                position += row["steps"]
            require(position == data["training_steps"] == spec["checkpoints"][-1], "training steps")
            wins = [r["episode"] for r in episodes if r["success"]]
            require(data["first_success_episode"] == (wins[0] if wins else None)
                    and data["success_count"] == len(wins), "training successes")
            for step in spec["checkpoints"]:
                cp = data["checkpoints"][str(step)]
                require(cp["updates"] == 2 * step - cp["pending"]
                        and 0 < cp["state_bytes"] <= 1024**2, "checkpoint accounting")
        for method in METHODS:
            for step in spec["checkpoints"]:
                for world, offset in zip(WORLDS, (5000, 6000)):
                    rows = probe_rows(life, method, str(step), world)
                    require(len(rows) == spec["probe_episodes"], "probe count")
                    for i, row in enumerate(rows):
                        require(row["episode"] == i and row["seed"] == life["life"] * 10000 + offset + i
                                and 1 <= row["steps"] <= spec["horizon"]
                                and type(row["success"]) is bool
                                and (row["reward"] > 0) == row["success"], "probe row")


def verify_compact(raw, result, spec):
    """Check selected episodes against rows. RGB stream digests remain opaque."""
    lives = {life["life"]: life["methods"] for life in result["lives"]}
    expected = set()
    for life, methods in lives.items():
        for method in METHODS:
            for step in spec["checkpoints"]:
                for world in WORLDS:
                    expected.add(("probe", life, method, step, world))
        for method in METHODS[:2]:
            data = methods[method]
            for row in data["episodes"]:
                start, end = row["start_step"], row["start_step"] + row["steps"]
                if (start == 0 or start <= spec["checkpoints"][-1] // 2 < end
                        or end == spec["checkpoints"][-1]
                        or row["episode"] == data["first_success_episode"]):
                    expected.add(("training", life, method, row["episode"]))
    seen = set()
    for line in raw.splitlines():
        record = json.loads(line)
        require(set(record) == {"identity", "complete", "steps"}, "compact record fields")
        ident = record["identity"]
        life, method = ident["life"], ident["method"]
        steps = record["steps"]
        if ident["kind"] == "probe":
            key = ("probe", life, method, ident["checkpoint"], ident["environment"])
            require(set(ident) == {"kind", "life", "method", "checkpoint", "environment",
                                   "episode", "seed"} and ident["episode"] == 0, "probe identity")
            row = probe_rows({"methods": lives[life]}, method, str(ident["checkpoint"]),
                             ident["environment"])[0]
            done = True
        else:
            key = ("training", life, method, ident["episode"])
            require(set(ident) == {"kind", "life", "method", "episode", "seed", "start_step",
                                   "selection"} and ident["kind"] == "training", "training identity")
            row = lives[life][method]["episodes"][ident["episode"]]
            require(ident["start_step"] == row["start_step"], "training start")
            done = row["done"]
        require(key in expected and key not in seen, "compact identity")
        seen.add(key)
        require(ident["seed"] == row["seed"] and len(steps) == row["steps"]
                and record["complete"] is done, "compact episode")
        require(abs(sum(s["reward"] for s in steps) - row["reward"]) < 1e-12, "compact reward")
        for i, s in enumerate(steps, 1):
            fields = {"step", "action", "reward", "terminated", "truncated"}
            if ident["kind"] == "training":
                fields.add("action_mode")
                require(s["action_mode"] in ("explore", "greedy"), "action mode")
            require(set(s) == fields and s["step"] == i and 0 <= s["action"] < 7
                    and type(s["terminated"]) is bool and type(s["truncated"]) is bool,
                    "compact step")
            if i < len(steps):
                require(not (s["terminated"] or s["truncated"]), "early termination")
        require(bool(steps[-1]["terminated"] or steps[-1]["truncated"]) == done,
                "compact termination")
        if ident["kind"] == "training":
            require(sum(s["action_mode"] == "explore" for s in steps) == row["explore_steps"],
                    "exploration count")
    require(seen == expected, "compact coverage")
    require(len(seen) == result["trace"]["episodes"], "compact count")


def verify(archive=ARCHIVE):
    require(sha((archive / "manifest.json").read_bytes()) == MANIFEST, "manifest hash")
    manifest = load(archive / "manifest.json")
    actual = {p.relative_to(archive).as_posix() for p in archive.rglob("*") if p.is_file()}
    require(actual == set(manifest["files"]) | {"manifest.json"}, "archive file set")
    for name, digest in manifest["files"].items():
        require(sha((archive / name).read_bytes()) == digest, "evidence hash: " + name)
    verify_sources()
    for version in (2, 3):
        folder = archive / f"v{version}"
        result = load(folder / "results.json")
        receipt = load(folder / "receipt.json")
        spec = load(source(version) / "spec.json")
        require(result["phase"] == "dev" and result["status"] == "COMPLETE"
                and result["lock_sha256"] == LOCKS[version], "result identity")
        verify_rows(result["lives"], spec)
        summary = recompute(result["lives"], spec)
        require(summary == result["summary"] and summary["criterion"] is (version == 2),
                "summary or decision")
        resources = result["resources"]
        require(resources["cpu_seconds"] <= 150 and resources["wall_seconds"] <= 150
                and resources["peak_rss_bytes"] <= 512 * 1024**2
                and resources["energy"] == "NOT_MEASURED", "resources")
        trace = result["trace"]
        require(trace["bytes"] <= 64 * 1024**2 and (folder / "results.json").stat().st_size <= 8 * 1024**2,
                "storage limits")
        if version == 2:
            omitted = load(folder / "trace-manifest.json")
            require(omitted["disposition"] == "OMITTED_RGB_LOCAL_ONLY"
                    and all(omitted[k] == trace[k] for k in ("sha256", "bytes", "episodes")),
                    "omitted trace manifest")
        else:
            raw = (folder / "trace.jsonl").read_bytes()
            require(sha(raw) == trace["sha256"] and len(raw) == trace["bytes"], "trace binding")
            verify_compact(raw, result, spec)
        body = {"schema": version, "phase": "dev", "lock_sha256": LOCKS[version],
                "review_sha256": REVIEWS[version], "results_sha256": sha((folder / "results.json").read_bytes()),
                "trace_sha256": trace["sha256"], "gate": "PASS" if summary["criterion"] else "FAIL",
                "dev_receipt_sha256": None}
        require(receipt == {**body, "receipt_sha256": sha(canonical(body))}, "receipt binding")
    return "PASS: source and released byte hashes, row summaries and gates; V2 trace requires local original"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=ARCHIVE)
    print(verify(parser.parse_args().evidence))
