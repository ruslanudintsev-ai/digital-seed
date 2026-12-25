"""Verify the frozen V2 archive using recorded data only. No worlds or learners run."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "research/evidence/DS-CONTEXT-EVIDENCE-GATE-V2"
SOURCE = ROOT / "experiments/DS-CONTEXT-EVIDENCE-GATE-V2"
V1 = ROOT / "experiments/DS-CONTEXT-EVIDENCE-GATE"
MANIFEST_HASH = "06f093aff83f3a1473f76029e8d59b0aefca755ff1f9f2cecc8a76d3a25ce236"
V1_HASH = "5ca7a61a80f344ea271a542f0d2c6d327e2671463041f1dd9524040b5c55e145"
V2_HASH = "fd8b1a126aac99648e01874acb9c9a9a0058e6b1b5e0e48eb21826288dc56b1e"
METHODS = ("gate", "cusum", "saved_off", "forget", "sign", "fresh")
REGIMES = ("switch_cue", "switch_ambiguous", "stationary", "noise")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def equal(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    if type(a) in (int, float) and type(b) in (int, float):
        return math.isclose(a, b, rel_tol=0, abs_tol=1e-12)
    return type(a) is type(b) and a == b


def verify_lock(source, digest):
    require(sha((source / "lock.json").read_bytes()) == digest, "lock hash")
    for name, expected in load(source / "lock.json")["files"].items():
        require(sha((source / name).read_bytes()) == expected, "source hash: " + name)


def paired(values, config):
    require(len(values) >= 2, "independent seeds")
    rng = random.Random(config["bootstrap_seed"])
    n = len(values)
    draws = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n
                   for _ in range(config["bootstrap"]))
    return dict(mean=sum(values) / n, lo=draws[int(.025 * (len(draws) - 1))],
                hi=draws[int(.975 * (len(draws) - 1))], n=n)


def recompute(rows, config):
    """Independently aggregate recorded per-life metrics and apply the frozen rule."""
    out = {}
    for regime in REGIMES:
        lives = [r["methods"] for r in rows if r["regime"] == regime]
        p = {}
        for control in ("cusum", "forget", "sign", "saved_off", "fresh"):
            for phase in ("1", "2"):
                if control == "fresh" and phase == "1":
                    continue
                for metric in ("early", "after_feedback"):
                    p[f"{control}_minus_gate_{metric}_{phase}"] = paired([
                        v[control]["phases"][phase][metric] -
                        v["gate"]["phases"][phase][metric] for v in lives], config)
        for phase, bank in (("0", "active"), ("1", "saved")):
            values = [v["gate"]["frozen"][phase]["0"][bank] for v in lives]
            p[f"gate_A_{phase}_{bank}"] = (
                paired(values, config) if all(x is not None for x in values) else None)
        rates = {k: paired([v[k]["switches"] / v[k]["updates"] for v in lives], config)
                 for k in ("gate", "cusum")}
        methods = {}
        for kind in METHODS:
            phases = lives[0][kind]["phases"]
            methods[kind] = dict(phases={
                phase: {metric: sum(v[kind]["phases"][phase][metric] for v in lives) / len(lives)
                        for metric in ("mse", "early", "first", "after_feedback", "late")}
                for phase in phases},
                cpu_s=sum(v[kind]["cpu_s"] for v in lives),
                wall_s=sum(v[kind]["wall_s"] for v in lives),
                state_bytes=max(v[kind]["state_bytes"] for v in lives))
        out[regime] = dict(paired=p, switch_rate=rates, methods=methods)
    p = out["switch_ambiguous"]["paired"]
    wins = [p[f"{k}_minus_gate_after_feedback_{phase}"]
            for k in ("cusum", "forget") for phase in ("1", "2")]
    wins += [p[f"{k}_minus_gate_after_feedback_2"] for k in ("saved_off", "fresh")]
    quality = [p["gate_A_0_active"], p["gate_A_1_saved"]]
    stationary = out["stationary"]["paired"]
    out["decision"] = dict(supported=(
        all(v["mean"] >= .15 and v["lo"] > 0 for v in wins)
        and all(v is not None and v["hi"] <= .1725 for v in quality)
        and all(out[r]["switch_rate"]["gate"]["hi"] <= .10 for r in ("noise", "stationary"))
        and all(stationary[f"forget_minus_gate_after_feedback_{p}"]["lo"] >= -.15
                for p in ("1", "2"))))
    return out


def verify_rows(rows, scope, config):
    expected = [(seed, regime) for seed in config[scope + "_seeds"] for regime in REGIMES]
    require([(r["seed"], r["regime"]) for r in rows] == expected, "row identities")
    for row in rows:
        require(set(row["methods"]) == set(METHODS), "method set")
        for kind, method in row["methods"].items():
            phases = ("2",) if kind == "fresh" else ("0", "1", "2")
            length = config["phase_length"]
            require(set(method["phases"]) == set(phases) == set(method["frozen"]), "phases")
            require(method["updates"] == length * len(phases), "updates")
            require(method["switches"] == sum(p["switches"] for p in method["phases"].values()),
                    "switch count")
            for phase in phases:
                p = method["phases"][phase]
                require(p["opportunities"] == length and sum(p["prediction_sources"].values()) == length,
                        "prediction count")
                events = p["events"]
                indices = [e["after_event"] for e in events]
                require(indices == sorted(set(indices)) and all(1 <= i <= length for i in indices)
                        and len(events) == p["switches"], "event indices")
                require(all(e["source"] in ("fast", "saved") for e in events), "event sources")
                first = next((e["after_event"] for e in events if e["source"] == "saved"), None)
                require(first == p["first_saved_after_event"], "saved event")
                first_prediction = p["first_saved_prediction"]
                require(first_prediction is None or 1 <= first_prediction <= length, "saved latency")
                n = config["early"]
                require(equal(p["early"], (p["first"] + (n - 1) * p["after_feedback"]) / n),
                        "early decomposition")
                require(set(method["frozen"][phase]) == {"0", "1"}, "frozen probes")


def verify(archive=ARCHIVE):
    require(sha((archive / "manifest.json").read_bytes()) == MANIFEST_HASH, "manifest hash")
    manifest = load(archive / "manifest.json")
    require(manifest["registration_sha256"] == V2_HASH, "registration hash")
    for name, digest in manifest["files"].items():
        require(sha((archive / name).read_bytes()) == digest, "evidence hash: " + name)
    verify_lock(V1, V1_HASH)
    verify_lock(SOURCE, V2_HASH)
    config = load(SOURCE / "config.json")
    require(len(set(config["dev_seeds"] + config["test_seeds"])) == 18, "seed separation")
    gate = load(archive / "gate.json")
    dev = load(archive / "dev/result.json")
    r = dev["resources"]
    scale = len(config["test_seeds"]) / len(config["dev_seeds"])
    forecast = {k: r[k] * (1 + config["margin"] * scale) for k in ("cpu_s", "wall_s")}
    forecast.update({k: r[k] * config["margin"] for k in ("rss_bytes", "state_bytes")})
    limits = dict(cpu_s=config["cpu_seconds"], wall_s=config["wall_seconds"],
                  rss_bytes=config["rss_bytes"], state_bytes=config["state_bytes"])
    require(equal(gate, dict(registration_sha256=V2_HASH,
                             dev_sha256=sha((archive / "dev/result.json").read_bytes()),
                             forecast=forecast, limits=limits,
                             **{"pass": all(forecast[k] <= limits[k] for k in limits)}))
            and gate["pass"], "resource gate")
    gate_hash = sha((archive / "gate.json").read_bytes())
    for scope in ("dev", "test"):
        result = load(archive / scope / "result.json")
        receipt = load(ROOT / f"research/DS-CONTEXT-EVIDENCE-GATE-V2-{scope.upper()}-POPPER.json")
        keys = {"role", "reviewer", "independent", "decision", "scope", "registration_sha256"}
        if scope == "test":
            keys.add("gate_sha256")
        require(set(receipt) == keys and receipt["role"] == "POPPER"
                and receipt["independent"] is True and receipt["decision"] == "PASS"
                and isinstance(receipt["reviewer"], str) and bool(receipt["reviewer"].strip())
                and receipt["scope"] == scope.upper() and receipt["registration_sha256"] == V2_HASH
                and (scope == "dev" or receipt["gate_sha256"] == gate_hash), "receipt scope")
        require(result["receipt"] == receipt and result["scope"] == scope.upper()
                and result["status"] == "COMPLETE" and result["registration_sha256"] == V2_HASH
                and result["gate"] == (gate if scope == "test" else None)
                and result["energy"] == "NOT_MEASURED", "result identity")
        for file, field in (("rows.jsonl", "rows_sha256"), ("summary.json", "summary_sha256")):
            require(sha((archive / scope / file).read_bytes()) == result[field], "result binding")
        rows = [json.loads(line) for line in (archive / scope / "rows.jsonl").read_bytes().splitlines()]
        require(result["life_count"] == len(rows), "life count")
        verify_rows(rows, scope, config)
        summary = recompute(rows, config)
        require(equal(summary, load(archive / scope / "summary.json")), "summary recalculation")
        if scope == "test":
            require(summary["decision"]["supported"] is False, "final decision")
    return "PASS: frozen hashes, scopes, gate, recorded metrics and decision"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=ARCHIVE)
    print(verify(parser.parse_args().evidence))
