"""Synthetic evaluator. Phase and seed never enter Learner."""
import math
import random
import time

from learner import Learner
from guards import ROOT, authorize, read

METHODS = ("cumulative", "forget", "equal", "sign", "select", "fresh")
REGIMES = ("cue", "ambiguous", "noise")


def world(seed, regime, c, *, scope, receipt_path, gate_path=None, dev_path=None):
    # Check admission before creating an RNG or drawing any registered sample.
    authorize(scope, receipt_path, gate_path, dev_path)
    registered = read(ROOT / "config.json")
    if c != registered or seed not in registered[scope.lower() + "_seeds"] or regime not in REGIMES:
        raise ValueError("world outside authorized registration scope")
    rng = random.Random(seed)
    angle = rng.uniform(0, 2 * math.pi)
    w = (1.5 * math.cos(angle), 1.5 * math.sin(angle))
    orientation = rng.choice((-1, 1))

    def draw(phase):
        u, v = rng.gauss(0, 1), rng.gauss(0, 1)
        sign = -1 if phase == 1 else 1
        if regime == "cue":
            z = rng.gauss(orientation * sign * c["cue_mean"], c["cue_sd"])
        else:
            z = rng.gauss(0, 1)
        x = (u, v, z, 1.0)
        if regime == "noise":
            y = rng.gauss(0, math.sqrt(2.25 + c["noise_sd"] ** 2))
        else:
            y = sign * (w[0] * u + w[1] * v) + rng.gauss(0, c["noise_sd"])
        return x, y

    phases = [[draw(p) for _ in range(c["phase_length"])] for p in range(3)]
    probes = [[draw(p) for _ in range(c["probe_count"])] for p in range(2)]
    # Identical inputs and state for the two counterfactual rules.
    pairs = []
    if regime == "ambiguous":
        for _ in range(c["probe_count"]):
            u, v, z = (rng.gauss(0, 1) for _ in range(3))
            pairs.append(((u, v, z, 1.0), w[0] * u + w[1] * v))
    return phases, probes, pairs


def mse(model, samples):
    return sum((model.predict(x) - y) ** 2 for x, y in samples) / len(samples)


def ambiguity(model, pairs):
    if not pairs:
        return None
    bound = sum(y * y for _, y in pairs) / len(pairs)
    risk = sum(((model.predict(x) - y) ** 2 + (model.predict(x) + y) ** 2) / 2
               for x, y in pairs) / len(pairs)
    return {"paired_mse": risk, "irreducible_paired_mse": bound}


def speed(errors):
    # Two consecutive nonoverlapping blocks below the preregistered target.
    previous = False
    for start in range(0, len(errors) - 15, 16):
        good = sum(errors[start:start + 16]) / 16 <= 0.25
        if good and previous:
            return start + 16
        previous = good
    return None


def evaluate(kind, phases, probes, pairs, c, check_budget=lambda: None):
    start_cpu, start_wall = time.process_time(), time.perf_counter()
    model = Learner("select" if kind == "fresh" else kind, c)
    result = {"phases": {}, "frozen": {}, "ambiguity": {}, "state_bytes": 0}
    for phase, samples in enumerate(phases):
        if kind == "fresh" and phase < 2:
            continue
        errors, switches, last = [], 0, None
        for i, (x, y) in enumerate(samples):
            check_budget()
            route = model.route(x)
            if last is not None and route != last:
                switches += 1
            last = route
            prediction = model.predict(x)
            errors.append((prediction - y) ** 2)
            model.observe(x, y)
            result["state_bytes"] = max(result["state_bytes"], model.state_bytes())
            if result["state_bytes"] > c["state_bytes"]:
                raise RuntimeError("learner state ceiling exceeded")
        n = c["early"]
        result["phases"][str(phase)] = {
            "first_mse": errors[0],
            "early_mse": sum(errors[:n]) / n,
            "late_mse": sum(errors[-n:]) / n,
            "mse": sum(errors) / len(errors),
            "to_target": speed(errors),
            "route_switches": switches,
            "switch_opportunities": max(0, len(samples) - 1),
        }
        result["frozen"][str(phase)] = {"A": mse(model, probes[0]), "B": mse(model, probes[1])}
        result["ambiguity"][str(phase)] = ambiguity(model, pairs)
    result["cpu_s"] = time.process_time() - start_cpu
    result["wall_s"] = time.perf_counter() - start_wall
    return result


def run_world(seed, regime, c, check_budget, **authorization):
    phases, probes, pairs = world(seed, regime, c, **authorization)
    return {kind: evaluate(kind, phases, probes, pairs, c, check_budget) for kind in METHODS}


def paired_ci(values, c):
    rng = random.Random(c["bootstrap_seed"])
    n = len(values)
    if n < 2:
        raise ValueError("at least two independent lives required")
    draws = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n
                   for _ in range(c["bootstrap"]))
    return {"mean": sum(values) / n, "lo": draws[int(0.025 * (len(draws) - 1))],
            "hi": draws[int(0.975 * (len(draws) - 1))], "n": n}


def summarize(rows, c):
    out = {}
    for regime in REGIMES:
        lives = [row["methods"] for row in rows if row["regime"] == regime]
        if not lives:
            continue
        contrasts = {}
        if regime != "noise":
            for control in ("cumulative", "forget", "equal"):
                # Frozen A after B, before any return feedback.
                contrasts["return_vs_" + control] = paired_ci([
                    v[control]["frozen"]["1"]["A"] - v["select"]["frozen"]["1"]["A"]
                    for v in lives], c)
            for phase, control in (("1", "forget"), ("2", "fresh")):
                contrasts["early_phase_" + phase + "_vs_" + control] = paired_ci([
                    v[control]["phases"][phase]["early_mse"] -
                    v["select"]["phases"][phase]["early_mse"] for v in lives], c)
            contrasts["frozen_A_after_B_vs_sign"] = paired_ci([
                v["sign"]["frozen"]["1"]["A"] - v["select"]["frozen"]["1"]["A"]
                for v in lives], c)
            contrasts["early_return_vs_sign"] = paired_ci([
                v["sign"]["phases"]["2"]["early_mse"] - v["select"]["phases"]["2"]["early_mse"]
                for v in lives], c)
            contrasts["select_A_loss_during_B"] = paired_ci([
                v["select"]["frozen"]["1"]["A"] - v["select"]["frozen"]["0"]["A"]
                for v in lives], c)
        out[regime] = {"paired": contrasts}
        out[regime]["methods"] = {}
        for method in METHODS:
            phases = {}
            for phase in lives[0][method]["phases"]:
                records = [v[method]["phases"][phase] for v in lives]
                phases[phase] = {
                    key: sum(r[key] for r in records) / len(records)
                    for key in ("first_mse", "early_mse", "late_mse", "mse")
                }
                phases[phase]["target_reached"] = sum(r["to_target"] is not None for r in records)
                phases[phase]["target_events"] = [r["to_target"] for r in records]
                phases[phase]["route_switch_rate"] = sum(r["route_switches"] for r in records) / max(
                    1, sum(r["switch_opportunities"] for r in records))
                phases[phase]["frozen_A"] = sum(v[method]["frozen"][phase]["A"] for v in lives) / len(lives)
                phases[phase]["frozen_B"] = sum(v[method]["frozen"][phase]["B"] for v in lives) / len(lives)
                if regime == "ambiguous":
                    phases[phase]["paired_excess"] = sum(
                        v[method]["ambiguity"][phase]["paired_mse"] -
                        v[method]["ambiguity"][phase]["irreducible_paired_mse"]
                        for v in lives) / len(lives)
            out[regime]["methods"][method] = phases
        if regime == "cue":
            primary = [contrasts["return_vs_" + k] for k in ("cumulative", "forget", "equal")]
            out[regime]["baseline_supported"] = all(v["mean"] >= 0.15 and v["lo"] > 0 for v in primary)
            sign_primary = [contrasts[k] for k in ("frozen_A_after_B_vs_sign", "early_return_vs_sign")]
            out[regime]["primary_supported"] = all(v["mean"] >= 0.15 and v["lo"] > 0 for v in sign_primary)
            out[regime]["sign_equivalent"] = all(v["lo"] >= -0.15 and v["hi"] <= 0.15 for v in sign_primary)
            loss = contrasts["select_A_loss_during_B"]
            b = contrasts["early_phase_1_vs_forget"]
            fresh = contrasts["early_phase_2_vs_fresh"]
            out[regime]["retention_and_adaptation_supported"] = (
                out[regime]["primary_supported"] and out[regime]["baseline_supported"] and loss["hi"] <= 0.15
                and b["lo"] >= -0.15 and fresh["mean"] >= 0.15 and fresh["lo"] > 0)
        if regime == "noise":
            rates = []
            for life in lives:
                records = life["select"]["phases"].values()
                rates.append(sum(r["route_switches"] for r in records) /
                             max(1, sum(r["switch_opportunities"] for r in records)))
            out[regime]["select_false_switch_rate"] = paired_ci(rates, c)
            out[regime]["noise_guardrail_pass"] = out[regime]["select_false_switch_rate"]["hi"] <= 0.10
    return out
