"""Continuous lives and bounded aggregates. Factories are injectable for fixtures."""
import hashlib
import math
import pickle
import random
import time

from experiments.minigrid_seed_bridge.bridge import advance
from experiments.minigrid_seed_bridge.policy import PixelEligibilityPolicy
from experiments.minigrid_eligibility_v2.engine import LAYOUTS, make_env, sample

METHODS = ("eligibility", "random")


def train_seed(spec, slot, episode):
    if not 0 <= episode <= spec["checkpoints"][-1]:
        raise ValueError("training seed block exhausted")
    return spec["train_seed_base"] + slot * spec["train_stride"] + episode


def probe_seed(spec, slot, layout, episode):
    return (spec["probe_seed_base"] + slot * spec["probe_stride"]
            + LAYOUTS.index(layout) * 100 + episode)


def digest(value):
    return hashlib.sha256(pickle.dumps(value, protocol=5)).hexdigest()


def entropy(p):
    return -sum(float(x) * math.log(float(x)) for x in p if x > 0)


def empty_stats():
    return {"episodes": 0, "wins": 0, "completed_steps": 0, "reward": 0.0,
            "actions": [0] * 7, "first": None, "second": None}


def finish_episode(stats, won, steps, reward, action_step):
    stats["episodes"] += 1
    stats["completed_steps"] += steps
    stats["reward"] += reward
    if won:
        stats["wins"] += 1
        key = {1: "first", 2: "second"}.get(stats["wins"])
        if key:
            stats[key] = {"episode": stats["episodes"], "action_step": action_step}


class Capture:
    def __init__(self, env):
        self.env, self.action = env, None

    def step(self, action):
        self.action = action
        return self.env.step(action)


class Life:
    def __init__(self, spec, slot, method, factory):
        self.spec, self.slot, self.method = spec, slot, method
        life_id = spec["life_ids"][slot]
        self.policy = PixelEligibilityPolicy(life_id ^ 0x7341) if method == "eligibility" else None
        self.rng = random.Random(life_id ^ 0x1234)
        self.env = factory("fixed", spec["horizon"])
        self.bridge_env = Capture(self.env)
        self.image = None
        self.steps = self.ep_steps = 0
        self.ep_reward = 0.0
        self.stats = empty_stats()

    def advance_to(self, target, budget):
        if target < self.steps:
            raise ValueError("cannot rewind a life")
        while self.steps < target:
            if self.steps % 128 == 0:
                budget.check()
            if self.image is None:
                self.image = self.env.reset(train_seed(self.spec, self.slot, self.stats["episodes"]))
                self.ep_steps, self.ep_reward = 0, 0.0
            if self.policy is not None:
                # The unchanged bridge owns act/observe and terminal updates.
                tr = advance(self.bridge_env, self.policy, self.image)
                action = self.bridge_env.action
            else:
                action = self.rng.randrange(7)
                tr = self.env.step(action)
            self.steps += 1
            self.ep_steps += 1
            self.ep_reward += tr.reward
            self.stats["actions"][action] += 1
            self.image = tr.observation
            if tr.done:
                finish_episode(self.stats, tr.outcome == "success", self.ep_steps,
                               self.ep_reward, self.steps)
                self.image = None

    def snapshot(self):
        import copy
        state = pickle.dumps((self.policy, self.rng), protocol=5)
        if len(state) > 1024**2:
            raise ValueError("serialized policy and RNG exceed 1 MiB")
        return {"own_actions": self.steps, "training": copy.deepcopy(self.stats),
                "partial_episode_steps": self.ep_steps if self.image is not None else 0,
                "policy_rng_sha256": hashlib.sha256(state).hexdigest(),
                "policy_rng_bytes": len(state),
                "updates": self.policy.updates if self.policy else 0}

    def close(self):
        self.env.close()


def probe(life, layout, factory, budget):
    before = digest((life.policy, life.rng))
    spec = life.spec
    env = factory(layout, spec["horizon"])
    stats = empty_stats()
    entropy_sum = 0.0
    action_step = 0
    try:
        for index in range(spec["probe_episodes"]):
            budget.check()
            seed = probe_seed(spec, life.slot, layout, index)
            rng = random.Random(seed ^ 0x5A17)
            image = env.reset(seed)
            total = 0.0
            for step in range(1, spec["horizon"] + 1):
                if life.policy is None:
                    action = rng.randrange(7)
                    entropy_sum += math.log(7)
                else:
                    p = life.policy.probabilities(image)
                    entropy_sum += entropy(p)
                    action = sample(p, rng)
                tr = env.step(action)
                stats["actions"][action] += 1
                action_step += 1
                total += tr.reward
                image = tr.observation
                if tr.done:
                    finish_episode(stats, tr.outcome == "success", step, total, action_step)
                    break
            else:
                raise ValueError("probe exceeded horizon")
    finally:
        env.close()
    if before != digest((life.policy, life.rng)):
        raise ValueError("probe mutated policy or training RNG")
    return {**stats, "success_rate": stats["wins"] / stats["episodes"],
            "mean_episode_steps": stats["completed_steps"] / stats["episodes"],
            "mean_policy_entropy_nats": entropy_sum / action_step,
            "repeat_successes": max(0, stats["wins"] - 1)}


def interval(values, spec):
    rng = random.Random(spec["bootstrap_seed"])
    n = len(values)
    samples = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n
                     for _ in range(spec["bootstrap_samples"]))
    return [samples[49], samples[1949]]


def summarize(rows, spec):
    result = {}
    for layout in LAYOUTS:
        rates = {method: [row[method]["probes"][layout]["success_rate"] for row in rows]
                 for method in METHODS}
        diff = [a - b for a, b in zip(rates["eligibility"], rates["random"])]
        result[layout] = {
            method: {"per_life": values, "mean": sum(values) / len(values),
                     "bootstrap_95": interval(values, spec)}
            for method, values in rates.items()}
        result[layout]["paired_gain"] = {
            "per_life": diff, "mean": sum(diff) / len(diff),
            "bootstrap_95": interval(diff, spec)}
    return result


def saturated(previous, current, spec):
    """Only evaluated at 100k against 10k; all lives and both layouts must qualify."""
    for layout in LAYOUTS:
        now = current[layout]
        values = now["eligibility"]["per_life"]
        old = previous[layout]["eligibility"]["per_life"]
        if (min(values) < spec["saturation_rate"]
                or max(abs(a - b) for a, b in zip(values, old)) > spec["plateau_max_life_change"]
                or now["paired_gain"]["bootstrap_95"][0] <= 0):
            return False
    return True


def change_from_zero(summary, baseline, spec):
    for layout in LAYOUTS:
        current = summary[layout]["paired_gain"]["per_life"]
        initial = baseline[layout]["paired_gain"]["per_life"]
        changes = [a - b for a, b in zip(current, initial)]
        summary[layout]["gain_change_from_zero"] = {
            "per_life": changes, "mean": sum(changes) / len(changes),
            "bootstrap_95": interval(changes, spec)}


def stage(lives, target, spec, factory, budget):
    start = time.monotonic()
    rows = []
    for slot, pair in enumerate(lives):
        row = {"life_id": spec["life_ids"][slot]}
        for method, life in pair.items():
            life.advance_to(target, budget)
            row[method] = {**life.snapshot(),
                           "probes": {layout: probe(life, layout, factory, budget)
                                      for layout in LAYOUTS}}
        rows.append(row)
    budget.check()
    return {"own_actions_per_life_method": target, "lives": rows,
            "summary": summarize(rows, spec), "stage_wall_seconds": time.monotonic() - start}
