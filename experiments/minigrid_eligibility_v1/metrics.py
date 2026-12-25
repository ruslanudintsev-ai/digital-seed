"""Recompute metrics and check phase evidence without constructing a world."""
import math
import random

from .engine import METHODS, LAYOUTS, STATE_LIMIT, seed_for
from .scope import is_hash


def interval(values):
    rng = random.Random(77191)
    n = len(values)
    samples = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n
                     for _ in range(2000))
    return [samples[49], samples[1949]]


def summarize(lives, spec):
    curves = {}
    for step in spec["checkpoints"]:
        curves[str(step)] = {}
        for method in METHODS:
            curves[str(step)][method] = {}
            for layout in LAYOUTS:
                rows = [life["methods"][method]["checkpoints"][str(step)]["probes"][layout]["episodes"]
                        for life in lives]
                flat = [r for group in rows for r in group]
                wins = [r for r in flat if r["success"]]
                first = [next((i + 1 for i, r in enumerate(group) if r["success"]), None)
                         for group in rows]
                curves[str(step)][method][layout] = {
                    "success_rate": len(wins) / len(flat),
                    "first_success_episode_by_life": first,
                    "repeat_successes": sum(max(0, sum(r["success"] for r in group) - 1)
                                            for group in rows),
                    "mean_capped_episode_steps": sum(r["steps"] for r in flat) / len(flat),
                    "own_actions": sum(r["steps"] for r in flat),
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
            "primary_criterion": criterion,
            "table_superiority": comparisons["table"]["bootstrap_95"][0] > 0}


def validate(lives, seeds, spec):
    if [life["life"] for life in lives] != seeds:
        raise ValueError("life schedule mismatch")
    def row_check(row):
        if (type(row["steps"]) is not int or not 1 <= row["steps"] <= spec["horizon"]
                or type(row["success"]) is not bool
                or not isinstance(row["actions"], list) or len(row["actions"]) != 7
                or any(type(n) is not int or n < 0 for n in row["actions"])
                or sum(row["actions"]) != row["steps"]
                or not isinstance(row["reward"], (int, float)) or not math.isfinite(row["reward"])):
            raise ValueError("invalid episode metrics")
    for life in lives:
        if set(life["methods"]) != set(METHODS):
            raise ValueError("method mismatch")
        for method in METHODS:
            data = life["methods"][method]
            if (data["own_actions"] != spec["checkpoints"][-1]
                    or not is_hash(data["trace_sha256"])
                    or not math.isfinite(data["cpu_seconds"]) or data["cpu_seconds"] < 0
                    or not math.isfinite(data["wall_seconds"]) or data["wall_seconds"] < 0):
                raise ValueError("training budget mismatch")
            total, completed, first, wins = 0, [], None, 0
            for index, row in enumerate(data["episodes"]):
                row_check(row)
                if (row["seed"] != seed_for(life["life"], "train", index)
                        or type(row["complete"]) is not bool
                        or (not row["complete"] and index != len(data["episodes"]) - 1)
                        or (row["success"] and not row["complete"])):
                    raise ValueError("training episode mismatch")
                total += row["steps"]
                if row["complete"]:
                    completed.append(total)
                if row["success"]:
                    wins += 1
                    if first is None:
                        first = {"episode": index + 1, "action_step": total}
            if (total != data["own_actions"] or data["first_success"] != first
                    or data["success_count"] != wins or data["repeat_successes"] != max(0, wins - 1)
                    or set(data["checkpoints"]) != set(map(str, spec["checkpoints"]))):
                raise ValueError("training summary mismatch")
            for step in spec["checkpoints"]:
                cp = data["checkpoints"][str(step)]
                ended = [t for t in completed if t <= step]
                pending = step - (ended[-1] if ended else 0)
                q_pending = pending if method == "table" and step != spec["checkpoints"][-1] else 0
                updates = (len(ended) if method == "eligibility" else
                           2 * step - q_pending if method == "table" else 0)
                if (not is_hash(cp["state_sha256"]) or not 0 < cp["state_bytes"] <= STATE_LIMIT
                        or cp["updates"] != updates or cp["pending_q_transitions"] != q_pending
                        or set(cp["probes"]) != set(LAYOUTS)):
                    raise ValueError("checkpoint mismatch")
                for layout in LAYOUTS:
                    p = cp["probes"][layout]
                    if (not is_hash(p["trace_sha256"])
                            or [r["seed"] for r in p["episodes"]] != [
                                seed_for(life["life"], layout, i)
                                for i in range(spec["probe_episodes"])]):
                        raise ValueError("probe schedule mismatch")
                    for row in p["episodes"]:
                        row_check(row)
