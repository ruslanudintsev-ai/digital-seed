"""Continuous, in-memory lives. Environment metadata never enters the policy."""
import copy
import hashlib
import math
import random
import time

from experiments.minigrid_seed_bridge.bridge import advance
from experiments.minigrid_seed_bridge.policy import PixelEligibilityPolicy
from experiments.minigrid_eligibility_v2.engine import make_env, sample
from experiments.minigrid_exposure_scale.engine import digest, empty_stats, finish_episode, entropy

EMPTY_LAYOUTS = ("fixed", "varied_start_same_layout")
DOOR = "doorkey"


def factory(layout, horizon):
    if layout == DOOR:
        from experiments.minigrid_preparation.adapter import MiniGridAdapter
        return MiniGridAdapter("doorkey", horizon)
    return make_env(layout, horizon)


def train_seed(spec, slot, phase, episode):
    if phase not in (0, 1) or not 0 <= episode < spec["train_stride"]:
        raise ValueError("training seed block exhausted")
    return spec["train_seed_base"] + (slot * 2 + phase) * spec["train_stride"] + episode


def probe_seed(spec, slot, layout, index):
    layouts = (*EMPTY_LAYOUTS, DOOR)
    return (spec["probe_seed_base"] + slot * spec["probe_stride"]
            + layouts.index(layout) * 100 + index)


class Capture:
    def __init__(self, env):
        self.env = env
        self.action = None
        self.boundary = False

    def step(self, action):
        self.action = action
        tr = self.env.step(action)
        if self.boundary and not tr.done:
            # External phase time limit. Preserve the environment reward.
            return BoundaryTransition(tr)
        return tr


class BoundaryTransition:
    def __init__(self, tr):
        self.observation = tr.observation
        self.reward = tr.reward
        self.terminated = False
        self.truncated = True
        self.done = True
        self.outcome = "timeout"


class Life:
    def __init__(self, spec, slot, method, make):
        self.spec, self.slot, self.method, self.make = spec, slot, method, make
        life = spec["life_ids"][slot]
        self.policy = None if method == "random" else PixelEligibilityPolicy(life ^ 0x7341)
        self.rng = random.Random(life ^ 0x1234)
        self.phase = None
        self.env = self.capture = self.image = None
        self.steps = self.ep_steps = 0
        self.ep_reward = 0.0
        self.stats = empty_stats()

    def begin(self, phase):
        if self.phase is not None:
            if phase != self.phase + 1 or self.image is not None:
                raise ValueError("phase transition requires completed boundary episode")
            self.env.close()
        elif phase not in (0, 1) or (self.method == "novice" and phase != 1):
            raise ValueError("invalid initial phase")
        self.phase = phase
        self.env = self.make("fixed" if phase == 0 else DOOR, self.spec["horizon"])
        self.capture = Capture(self.env)
        self.steps = self.ep_steps = 0
        self.ep_reward = 0.0
        self.stats = empty_stats()

    def advance_to(self, target, budget):
        if target < self.steps or target > self.spec["checkpoints"][-1]:
            raise ValueError("invalid target")
        while self.steps < target:
            if self.steps % 128 == 0:
                budget.check()
            if self.image is None:
                seed = train_seed(self.spec, self.slot, self.phase, self.stats["episodes"])
                self.image = self.env.reset(seed)
                self.ep_steps, self.ep_reward = 0, 0.0
            self.capture.boundary = self.steps + 1 == self.spec["checkpoints"][-1]
            if self.policy is None:
                action = self.rng.randrange(7)
                tr = self.capture.step(action)
            else:
                tr = advance(self.capture, self.policy, self.image)
                action = self.capture.action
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
        return {"phase_actions": self.steps, "training": copy.deepcopy(self.stats),
                "partial_episode_steps": self.ep_steps if self.image is not None else 0,
                "policy_rng_sha256": digest((self.policy, self.rng)),
                "updates": self.policy.updates if self.policy else 0}

    def close(self):
        if self.env is not None:
            self.env.close()


def probe(life, layout, make, budget):
    before = digest((life.policy, life.rng))
    spec = life.spec
    env = make(layout, spec["horizon"])
    stats = empty_stats()
    entropy_sum = 0.0
    actions = 0
    initial_images = set()
    initial_digest = hashlib.sha256()
    try:
        for index in range(spec["probe_episodes"]):
            budget.check()
            seed = probe_seed(spec, life.slot, layout, index)
            rng = random.Random(seed ^ 0x5A17)
            image = env.reset(seed)
            image_hash = hashlib.sha256(image.tobytes()).digest()
            initial_images.add(image_hash)
            initial_digest.update(image_hash)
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
                actions += 1
                total += tr.reward
                image = tr.observation
                if tr.done:
                    finish_episode(stats, tr.outcome == "success", step, total, actions)
                    break
            else:
                raise ValueError("probe exceeded horizon")
    finally:
        env.close()
    if before != digest((life.policy, life.rng)):
        raise ValueError("probe mutated learner or training RNG")
    return {**stats, "success_rate": stats["wins"] / stats["episodes"],
            "mean_capped_steps": stats["completed_steps"] / stats["episodes"],
            "repeat_successes": max(0, stats["wins"] - 1),
            "distinct_initial_rgb": len(initial_images),
            "initial_rgb_sequence_sha256": initial_digest.hexdigest(),
            "mean_policy_entropy_nats": entropy_sum / actions}


def interval(values, spec):
    rng = random.Random(spec["bootstrap_seed"])
    n = len(values)
    samples = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n
                     for _ in range(spec["bootstrap_samples"]))
    return [samples[49], samples[1949]]


def estimate(values, spec):
    return {"per_life": values, "mean": sum(values) / len(values),
            "bootstrap_95": interval(values, spec)}


def summarize(rows, layouts, methods, spec):
    result = {}
    for layout in layouts:
        metrics = {}
        for metric in ("success_rate", "mean_capped_steps"):
            values = {m: [row[m]["probes"][layout][metric] for row in rows] for m in methods}
            metrics[metric] = {m: estimate(v, spec) for m, v in values.items()}
            pairs = [("experienced", "random")]
            if "novice" in methods:
                pairs += [("experienced", "novice"), ("novice", "random")]
            for a, b in pairs:
                metrics[metric][a + "_minus_" + b] = estimate(
                    [x - y for x, y in zip(values[a], values[b])], spec)
        result[layout] = metrics
    return result


def stage(lives, phase, target, spec, make, budget):
    start = time.monotonic()
    methods = ("experienced", "random") if phase == "empty" else (
        ("experienced", "novice", "random") if phase == "door" else ("experienced", "random"))
    layouts = (DOOR,) if phase == "door" else EMPTY_LAYOUTS
    rows = []
    for slot, group in enumerate(lives):
        row = {"life_id": spec["life_ids"][slot]}
        for method in methods:
            life = group[method]
            if phase != "return":
                life.advance_to(target, budget)
            row[method] = {**life.snapshot(),
                           "probes": {layout: probe(life, layout, make, budget) for layout in layouts}}
        for layout in layouts:
            hashes = {row[m]["probes"][layout]["initial_rgb_sequence_sha256"] for m in methods}
            if len(hashes) != 1:
                raise ValueError("paired probe initial observations differ")
        rows.append(row)
    budget.check()
    return {"phase": phase, "own_actions_in_phase": target, "lives": rows,
            "summary": summarize(rows, layouts, methods, spec),
            "stage_wall_seconds": time.monotonic() - start}


def transfer_auc(door_stages, spec):
    curves = [s["summary"][DOOR]["success_rate"]["experienced_minus_novice"]["per_life"]
              for s in door_stages]
    xs = [s["own_actions_in_phase"] for s in door_stages]
    values = [sum((xs[i] - xs[i - 1]) * (curves[i][slot] + curves[i - 1][slot]) / 2
                  for i in range(1, len(xs))) / xs[-1] for slot in range(len(curves[0]))]
    return estimate(values, spec)


def retention(before, after, spec):
    result = {}
    for layout in EMPTY_LAYOUTS:
        result[layout] = {}
        for metric in ("success_rate", "mean_capped_steps"):
            a = before["summary"][layout][metric]["experienced"]["per_life"]
            b = after["summary"][layout][metric]["experienced"]["per_life"]
            result[layout][metric] = estimate([y - x for x, y in zip(a, b)], spec)
    return result
