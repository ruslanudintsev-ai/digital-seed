"""Verify the audited v2 archive without generating worlds or training learners."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "research/evidence/DS-CONTEXT-ABA-V2"
SOURCE = ROOT / "experiments/DS-CONTEXT-ABA-V2"
MANIFEST_HASH = "739660e70da696da0fe410386b6f363e375448ba809e8e6f0c986c43e8f999f3"
V1_LOCK_HASH = "8d1c5639db288290fb3cb2a9031aeb69420db5d02f13e6f85bf00d80f9ede0aa"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_lock(source, expected):
    require(sha((source / "lock.json").read_bytes()) == expected, "lock hash")
    for name, digest in load(source / "lock.json")["files"].items():
        require(sha((source / name).read_bytes()) == digest, "source hash: " + name)


def equal(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    if type(a) in (int, float) and type(b) in (int, float):
        return math.isclose(a, b, rel_tol=0, abs_tol=1e-12)
    return type(a) is type(b) and a == b


def paired(values, config):
    rng = random.Random(config["bootstrap_seed"])
    n = len(values)
    draws = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n
                   for _ in range(config["bootstrap"]))
    return dict(mean=sum(values) / n, lo=draws[int(.025 * (len(draws) - 1))],
                hi=draws[int(.975 * (len(draws) - 1))], n=n)


def verify_pairs(rows, summary, config):
    for regime in ("cue", "ambiguous"):
        lives = [r["methods"] for r in rows if r["regime"] == regime]
        contrasts = {}
        for control in ("cumulative", "forget", "equal"):
            contrasts["return_vs_" + control] = [
                v[control]["frozen"]["1"]["A"] - v["select"]["frozen"]["1"]["A"] for v in lives]
        for phase, control in (("1", "forget"), ("2", "fresh")):
            contrasts["early_phase_" + phase + "_vs_" + control] = [
                v[control]["phases"][phase]["early_mse"] - v["select"]["phases"][phase]["early_mse"]
                for v in lives]
        contrasts["frozen_A_after_B_vs_sign"] = [
            v["sign"]["frozen"]["1"]["A"] - v["select"]["frozen"]["1"]["A"] for v in lives]
        contrasts["early_return_vs_sign"] = [
            v["sign"]["phases"]["2"]["early_mse"] - v["select"]["phases"]["2"]["early_mse"]
            for v in lives]
        contrasts["select_A_loss_during_B"] = [
            v["select"]["frozen"]["1"]["A"] - v["select"]["frozen"]["0"]["A"] for v in lives]
        require(equal({k: paired(v, config) for k, v in contrasts.items()},
                      summary[regime]["paired"]), "paired metrics: " + regime)
    rates = []
    for row in rows:
        if row["regime"] == "noise":
            phases = row["methods"]["select"]["phases"].values()
            rates.append(sum(p["route_switches"] for p in phases) /
                         max(1, sum(p["switch_opportunities"] for p in phases)))
    require(equal(paired(rates, config), summary["noise"]["select_false_switch_rate"]),
            "noise paired metric")


def verify(archive=ARCHIVE):
    require(sha((archive / "manifest.json").read_bytes()) == MANIFEST_HASH, "manifest hash")
    manifest = load(archive / "manifest.json")
    for name, digest in manifest["files"].items():
        require(sha((archive / name).read_bytes()) == digest, "evidence hash: " + name)
    verify_lock(SOURCE, manifest["registration_sha256"])
    verify_lock(ROOT / "experiments/DS-CONTEXT-ABA", V1_LOCK_HASH)
    # The registered summarizer is pure on recorded rows. No world or learner is run.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(SOURCE))
    try:
        from experiment import summarize
        from guards import make_gate, receipt_check
    finally:
        sys.path.pop(0)
    config = load(SOURCE / "config.json")
    gate = load(archive / "gate.json")
    reg = manifest["registration_sha256"]
    dev = load(archive / "dev/result.json")
    require(equal(gate, make_gate(dev, sha((archive / "dev/result.json").read_bytes()), config, reg)),
            "resource gate")
    for scope in ("dev", "test"):
        result = load(archive / scope / "result.json")
        require(result["status"] == "COMPLETE" and result["scope"] == scope.upper()
                and result["registration_sha256"] == reg, "result identity")
        gate_hash = sha((archive / "gate.json").read_bytes()) if scope == "test" else None
        receipt_check(result["receipt"], scope.upper(), reg, gate_hash)
        require(result["gate"] == (gate if scope == "test" else None), "result gate")
        for name in ("rows", "summary"):
            suffix = "jsonl" if name == "rows" else "json"
            require(result[name + "_sha256"] == sha((archive / scope / (name + "." + suffix)).read_bytes()),
                    "result evidence binding")
        rows = [json.loads(line) for line in (archive / scope / "rows.jsonl").read_bytes().splitlines()]
        expected = [(seed, regime) for seed in config[scope + "_seeds"]
                    for regime in ("cue", "ambiguous", "noise")]
        require([(r["seed"], r["regime"]) for r in rows] == expected, "row identities")
        require(result["life_count"] == len(rows), "row count")
        for row in rows:
            require(set(row["methods"]) == {"cumulative", "forget", "equal", "sign", "select", "fresh"},
                    "method set")
        summary = load(archive / scope / "summary.json")
        require(equal(summarize(rows, config), summary), "summary recalculation")
        verify_pairs(rows, summary, config)
    return "PASS: hashes, locks, receipts, gate, summaries and paired metrics"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=ARCHIVE)
    print(verify(parser.parse_args().evidence))
