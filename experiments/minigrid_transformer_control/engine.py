"""Own-action lives; only the environment boundary supplies transitions."""
import copy
import math
import pickle
import time

from experiments.minigrid_exposure_scale import engine as scale
from experiments.minigrid_eligibility_v2.engine import LAYOUTS, make_env
from .model import Transformer


class Life:
    def __init__(self, spec, slot, factory):
        self.spec, self.slot = spec, slot
        self.policy = Transformer(spec["life_ids"][slot] ^ 0x7341)
        self.rng = self.policy.rng
        self.env = factory("fixed", spec["horizon"])
        self.image = None
        self.images, self.actions = [], []
        self.steps = 0
        self.stats = scale.empty_stats()
        self.entropy_sum = 0.0

    def advance(self, target, budget):
        if target < self.steps:
            raise ValueError("cannot rewind")
        while self.steps < target:
            if self.steps % 32 == 0:
                budget.check()
            if self.image is None:
                self.image = self.env.reset(scale.train_seed(
                    self.spec, self.slot, self.stats["episodes"]))
            p = self.policy.probabilities(self.image)
            action = self.policy.sample(p)
            tr = self.env.step(action)
            if tr.reward and not tr.done:
                raise ValueError("nonterminal reward")
            self.entropy_sum += scale.entropy(p)
            self.images.append(self.image)
            self.actions.append(action)
            self.steps += 1
            self.stats["actions"][action] += 1
            self.image = tr.observation
            if tr.done:
                self.policy.update(self.images, self.actions, tr.reward)
                scale.finish_episode(self.stats, tr.outcome == "success",
                                     len(self.actions), tr.reward, self.steps)
                self.images, self.actions, self.image = [], [], None
            elif len(self.actions) >= self.spec["horizon"]:
                raise ValueError("environment exceeded horizon")

    def snapshot(self):
        return {"own_actions": self.steps, "training": copy.deepcopy(self.stats),
                "partial_episode_steps": len(self.actions),
                "mean_policy_entropy_nats": self.entropy_sum / self.steps if self.steps else None,
                "policy_optimizer_rng_sha256": self.policy.state_hash(),
                "updates": self.policy.updates, "parameters": self.policy.parameters}

    def local_state(self, phase):
        # Environment state is not included. This is an inspection snapshot, not resume.
        return {"phase": phase, "slot": self.slot, "steps": self.steps,
                "policy": self.policy, "stats": self.stats, "images": self.images,
                "actions": self.actions, "image": self.image, "resume": "NOT_SUPPORTED"}

    def close(self):
        self.env.close()


def compare(rows, reference, stage, spec):
    result = {}
    for layout in LAYOUTS:
        key = "fixed" if layout == "fixed" else "varied"
        current = [row["probes"][layout]["success_rate"] for row in rows]
        methods = {}
        for method in ("eligibility", "random"):
            saved = reference["stages"][str(stage)][method][key]
            values = [n / spec["probe_episodes"] for n in saved["wins"]]
            diff = [a-b for a, b in zip(current, values)]
            methods[method] = {"reference_per_life": values, "difference_per_life": diff,
                               "mean_difference": sum(diff)/len(diff),
                               "bootstrap_95": scale.interval(diff, spec)}
            for metric, probe_key in (("mean_steps", "mean_episode_steps"),
                                      ("entropy", "mean_policy_entropy_nats")):
                delta = [row["probes"][layout][probe_key] - value
                         for row, value in zip(rows, saved[metric])]
                methods[method][metric] = {"reference_per_life": saved[metric],
                                           "difference_per_life": delta,
                                           "mean_difference": sum(delta)/len(delta),
                                           "bootstrap_95": scale.interval(delta, spec)}
        result[layout] = {"transformer_per_life": current, "paired_vs": methods}
    return result


def stage(lives, target, spec, reference, budget, factory):
    start = time.monotonic()
    rows = []
    for life in lives:
        life.advance(target, budget)
        probes = {layout: scale.probe(life, layout, factory, budget) for layout in LAYOUTS}
        rows.append({"life_id": spec["life_ids"][life.slot], **life.snapshot(),
                     "probes": probes})
    budget.check()
    return {"own_actions_per_life": target, "lives": rows,
            "comparison": compare(rows, reference, target, spec),
            "stage_wall_seconds": time.monotonic() - start}
