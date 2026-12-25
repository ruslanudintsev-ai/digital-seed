"""Evaluator only. Registered worlds require scoped authorization before RNG use."""
import math
import random
import time

from guards import authorize, read, ROOT
from learner import Evidence, create

METHODS = ("gate", "cusum", "saved_off", "forget", "sign", "fresh")
REGIMES = ("switch_cue", "switch_ambiguous", "stationary", "noise")


def world(seed, regime, c, *, scope, receipt_path, gate_path=None, dev_path=None):
    authorize(scope, receipt_path, gate_path, dev_path)
    registered = read(ROOT / "config.json")
    if c != registered or seed not in registered[scope.lower() + "_seeds"] or regime not in REGIMES:
        raise ValueError("world outside authorized registration")
    rng = random.Random(seed)
    angle = rng.uniform(0, 2 * math.pi)
    w = (1.5 * math.cos(angle), 1.5 * math.sin(angle))
    orientation = rng.choice((-1, 1))

    def draw(phase):
        sign = -1 if regime.startswith("switch") and phase == 1 else 1
        u, v = rng.gauss(0, 1), rng.gauss(0, 1)
        z = (rng.gauss(orientation * sign * c["cue_mean"], c["cue_sd"])
             if regime == "switch_cue" else rng.gauss(0, 1))
        y = (rng.gauss(0, math.sqrt(2.25 + c["noise_sd"] ** 2)) if regime == "noise"
             else sign * (w[0] * u + w[1] * v) + rng.gauss(0, c["noise_sd"]))
        return (u, v, z, 1.0), y

    phases = [[draw(p) for _ in range(c["phase_length"])] for p in range(3)]
    probes = [[draw(p) for _ in range(c["probe_count"])] for p in range(2)]
    return phases, probes


def frozen(model, samples):
    active = sum((model.predict(x) - y) ** 2 for x, y in samples) / len(samples)
    saved = None
    if isinstance(model, Evidence) and model.saved is not None:
        saved = sum((model.saved.predict(x) - y) ** 2 for x, y in samples) / len(samples)
    return {"active": active, "saved": saved}


def evaluate(kind, phases, probes, c, check=lambda: None):
    start_cpu, start_wall = time.process_time(), time.perf_counter()
    model = create(kind, c)
    result = {"phases": {}, "frozen": {}, "state_bytes": 0, "updates": 0,
              "fast_updates": 0, "trial_predictions": 0, "switches": 0}
    source = "initial"
    for phase, samples in enumerate(phases):
        if kind == "fresh" and phase < 2:
            continue
        if kind == "saved_off" and phase == 2:
            # Same history as gate up to this boundary. Keep storage and forecasts.
            model.saved_enabled = False
            model.adv[1] = 0.0
            model.runs[1] = 0
        errors, events, sources = [], [], {}
        first_saved_prediction = None
        for index, (x, y) in enumerate(samples, 1):
            check()
            if kind == "sign":
                source = "sign_" + str(model.route(x))
            elif kind == "forget":
                source = "single"
            if source == "saved" and first_saved_prediction is None:
                first_saved_prediction = index
            sources[source] = sources.get(source, 0) + 1
            if isinstance(model, Evidence):
                forecast = model.forecast(x)
                result["trial_predictions"] += 1 + int(forecast[2] is not None)
                prediction = forecast[0]
                selected = model.observe(x, y, forecast)
                result["fast_updates"] += 1
                if selected is not None:
                    events.append({"after_event": index, "source": selected})
                    source = selected
            else:
                prediction = model.predict(x)
                model.observe(x, y)
            errors.append((prediction - y) ** 2)
            result["updates"] += 1
            size = model.state_bytes()
            result["state_bytes"] = max(result["state_bytes"], size)
            if size > c["state_bytes"]:
                raise RuntimeError("learner state ceiling exceeded")
        n = c["early"]
        if not 1 < n <= len(errors):
            raise ValueError("invalid early window")
        first_saved = next((e["after_event"] for e in events if e["source"] == "saved"), None)
        result["phases"][str(phase)] = {
            "mse": sum(errors) / len(errors), "early": sum(errors[:n]) / n,
            "first": errors[0], "after_feedback": sum(errors[1:n]) / (n - 1),
            "late": sum(errors[-n:]) / n, "opportunities": len(errors),
            "switches": len(events), "events": events, "prediction_sources": sources,
            "first_saved_after_event": first_saved,
            "first_saved_prediction": first_saved_prediction}
        result["switches"] += len(events)
        result["frozen"][str(phase)] = {str(p): frozen(model, samples)
                                       for p, samples in enumerate(probes)}
    result["cpu_s"] = time.process_time() - start_cpu
    result["wall_s"] = time.perf_counter() - start_wall
    return result


def run_world(seed, regime, c, check_budget, **authorization):
    phases, probes = world(seed, regime, c, **authorization)
    return {kind: evaluate(kind, phases, probes, c, check_budget) for kind in METHODS}


def paired_ci(values, c):
    if len(values) < 2:
        raise ValueError("at least two independent lives required")
    rng = random.Random(c["bootstrap_seed"])
    n = len(values)
    draws = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n
                   for _ in range(c["bootstrap"]))
    return {"mean": sum(values) / n, "lo": draws[int(.025 * (len(draws) - 1))],
            "hi": draws[int(.975 * (len(draws) - 1))], "n": n}


def summarize(rows, c):
    output = {}
    for regime in REGIMES:
        lives = [r["methods"] for r in rows if r["regime"] == regime]
        if not lives:
            continue
        contrasts = {}
        for control in ("cusum", "forget", "sign", "saved_off", "fresh"):
            for phase in ("1", "2"):
                if control == "fresh" and phase == "1":
                    continue
                for metric in ("early", "after_feedback"):
                    contrasts[f"{control}_minus_gate_{metric}_{phase}"] = paired_ci([
                        v[control]["phases"][phase][metric] - v["gate"]["phases"][phase][metric]
                        for v in lives], c)
        for phase, bank in (("0", "active"), ("1", "saved")):
            values = [v["gate"]["frozen"][phase]["0"][bank] for v in lives]
            contrasts[f"gate_A_{phase}_{bank}"] = (
                paired_ci(values, c) if all(x is not None for x in values) else None)
        rates = {kind: paired_ci([v[kind]["switches"] / v[kind]["updates"] for v in lives], c)
                 for kind in ("gate", "cusum")}
        methods = {}
        for kind in METHODS:
            phases = lives[0][kind]["phases"]
            methods[kind] = {"phases": {p: {metric: sum(v[kind]["phases"][p][metric]
                for v in lives) / len(lives) for metric in
                ("mse", "early", "first", "after_feedback", "late")} for p in phases},
                "cpu_s": sum(v[kind]["cpu_s"] for v in lives),
                "wall_s": sum(v[kind]["wall_s"] for v in lives),
                "state_bytes": max(v[kind]["state_bytes"] for v in lives)}
        output[regime] = {"paired": contrasts, "switch_rate": rates, "methods": methods}
    if all(r in output for r in REGIMES):
        p = output["switch_ambiguous"]["paired"]
        wins = [p[f"{k}_minus_gate_after_feedback_{phase}"]
                for k in ("cusum", "forget") for phase in ("1", "2")]
        wins += [p[f"{k}_minus_gate_after_feedback_2"] for k in ("saved_off", "fresh")]
        quality = [p["gate_A_0_active"], p["gate_A_1_saved"]]
        stationary = output["stationary"]["paired"]
        output["decision"] = {"supported":
            all(v["mean"] >= .15 and v["lo"] > 0 for v in wins)
            and all(v is not None and v["hi"] <= .1725 for v in quality)
            and all(output[r]["switch_rate"]["gate"]["hi"] <= .10 for r in ("noise", "stationary"))
            and all(stationary[f"forget_minus_gate_after_feedback_{p}"]["lo"] >= -.15
                    for p in ("1", "2"))}
    return output
