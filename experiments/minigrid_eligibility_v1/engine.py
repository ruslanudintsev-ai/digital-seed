"""Isolated own-action lives. The factory is injected only for synthetic tests."""
import os

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import copy
import hashlib
import pickle
import random
import struct
import time

import numpy as np

from experiments.minigrid_seed_bridge.policy import PixelEligibilityPolicy
from .q_control import TableQ, encode, greedy, replay

METHODS = ("eligibility", "table", "random")
LAYOUTS = ("fixed", "varied_start_same_layout")
STATE_LIMIT = 1024**2


def state_bytes(state):
    return pickle.dumps(state, protocol=5)


def state_hash(state):
    return hashlib.sha256(state_bytes(state)).hexdigest()


def sample(probabilities, rng):
    return min(int(np.searchsorted(np.cumsum(probabilities), rng.random(), side="right")), 6)


def trace_step(digest, image, action, transition):
    digest.update(image.tobytes())
    digest.update(struct.pack("<Bd??", action, transition.reward,
                              transition.terminated, transition.truncated))
    digest.update(transition.observation.tobytes())


def seed_for(life, kind, index):
    offset = {"train": 0, "fixed": 5000, "varied_start_same_layout": 6000}[kind]
    return life * 10000 + offset + index


def epsilon(step, spec):
    f = min(step / spec["epsilon_decay_steps"], 1.0)
    return spec["epsilon_start"] + f * (spec["epsilon_end"] - spec["epsilon_start"])


def make_env(layout, horizon):
    from experiments.minigrid_preparation.adapter import MiniGridAdapter
    if layout == "fixed":
        return MiniGridAdapter("empty", horizon)
    if layout != "varied_start_same_layout":
        raise ValueError("unknown layout")
    import gymnasium as gym
    import minigrid  # noqa: F401
    from minigrid.wrappers import RGBImgPartialObsWrapper
    env = MiniGridAdapter.__new__(MiniGridAdapter)
    base = gym.make("MiniGrid-Empty-Random-5x5-v0", render_mode=None, max_steps=horizon)
    base.unwrapped.see_through_walls = False
    env._env = RGBImgPartialObsWrapper(base, tile_size=8)
    env._active = False
    return env


def probe(method, agent, life, layout, spec, factory, budget):
    # The learner's RNG is never consumed by evaluation.
    before = state_hash(agent)
    frozen = copy.deepcopy(agent)
    env = factory(layout, spec["horizon"])
    digest = hashlib.sha256()
    episodes = []
    try:
        for i in range(spec["probe_episodes"]):
            seed = seed_for(life, layout, i)
            rng = random.Random(seed ^ 0x5A17)
            image = env.reset(seed)
            digest.update(struct.pack("<I", seed))
            counts, total = [0] * 7, 0.0
            for step in range(1, spec["horizon"] + 1):
                budget.check()
                if method == "eligibility":
                    action = sample(frozen.probabilities(image), rng)
                elif method == "table":
                    action = greedy(frozen.values(encode(image)), rng)
                else:
                    action = rng.randrange(7)
                tr = env.step(action)
                trace_step(digest, image, action, tr)
                counts[action] += 1
                total += tr.reward
                image = tr.observation
                if tr.done:
                    break
            else:
                raise ValueError("probe exceeded horizon")
            episodes.append({"seed": seed, "steps": step, "reward": total,
                             "success": tr.outcome == "success", "actions": counts})
    finally:
        env.close()
    if state_hash(agent) != before or state_hash(frozen) != before:
        raise ValueError("frozen probe mutated learner")
    return {"episodes": episodes, "trace_sha256": digest.hexdigest()}


def train(method, life, spec, factory, budget):
    agent = (PixelEligibilityPolicy(life ^ 0x7341) if method == "eligibility"
             else TableQ() if method == "table" else None)
    rng = random.Random(life ^ 0x1234)
    pending, episodes, checkpoints = [], [], {}
    digest = hashlib.sha256()
    env = factory("fixed", spec["horizon"])
    image = None
    first_success = None
    last = spec["checkpoints"][-1]
    try:
        for step in range(last + 1):
            budget.check()
            if step == last and method == "table":
                replay([agent], pending)
            if step in spec["checkpoints"]:
                state = (agent, pending, rng)
                size = len(state_bytes(state))
                if size > STATE_LIMIT:
                    raise ValueError("serialized learner state exceeds 1 MiB")
                checkpoints[str(step)] = {
                    "state_sha256": state_hash(state), "state_bytes": size,
                    "updates": agent.updates if agent is not None else 0,
                    "pending_q_transitions": len(pending),
                    "probes": {layout: probe(method, agent, life, layout, spec, factory, budget)
                               for layout in LAYOUTS},
                }
            if step == last:
                break
            if image is None:
                index = len(episodes)
                seed = seed_for(life, "train", index)
                image = env.reset(seed)
                digest.update(struct.pack("<I", seed))
                counts, total, length = [0] * 7, 0.0, 0
            if method == "eligibility":
                action = agent.act(image)
            elif method == "table":
                action = (rng.randrange(7) if rng.random() < epsilon(step, spec)
                          else greedy(agent.values(encode(image)), rng))
            else:
                action = rng.randrange(7)
            tr = env.step(action)
            if method == "eligibility":
                agent.observe(action, tr.reward, tr.observation, tr.terminated, tr.truncated)
            elif method == "table":
                x, nxt = encode(image), encode(tr.observation)
                agent.update(x, action, tr.reward, nxt, tr.done)
                pending.append((x, action, tr.reward, nxt, tr.done))
                if tr.done:
                    replay([agent], pending)
            trace_step(digest, image, action, tr)
            counts[action] += 1
            length += 1
            total += tr.reward
            image = tr.observation
            if tr.done or step + 1 == last:
                won = tr.done and tr.outcome == "success"
                if won and first_success is None:
                    first_success = {"episode": index + 1, "action_step": step + 1}
                episodes.append({"seed": seed, "steps": length, "reward": total,
                                 "complete": tr.done, "success": won, "actions": counts})
                image = None
    finally:
        env.close()
    wins = sum(e["success"] for e in episodes)
    return {"own_actions": last, "first_success": first_success,
            "repeat_successes": max(0, wins - 1), "success_count": wins,
            "episodes": episodes, "trace_sha256": digest.hexdigest(),
            "checkpoints": checkpoints}


def life_run(life, spec, factory, budget):
    methods = {}
    for method in METHODS:
        cpu, wall = time.process_time(), time.monotonic()
        methods[method] = train(method, life, spec, factory, budget)
        methods[method]["cpu_seconds"] = time.process_time() - cpu
        methods[method]["wall_seconds"] = time.monotonic() - wall
    return {"life": life, "methods": methods}


def trace_rows(lives):
    """Only digests and action histograms are exported, never RGB or action streams."""
    for life in lives:
        for method in METHODS:
            data = life["methods"][method]
            yield {"life": life["life"], "method": method, "kind": "train",
                   "trace_sha256": data["trace_sha256"],
                   "actions": [sum(e["actions"][a] for e in data["episodes"]) for a in range(7)]}
            for step in sorted(data["checkpoints"], key=int):
                checkpoint = data["checkpoints"][step]
                for layout in LAYOUTS:
                    p = checkpoint["probes"][layout]
                    yield {"life": life["life"], "method": method, "kind": layout,
                           "checkpoint": int(step), "trace_sha256": p["trace_sha256"],
                           "actions": [sum(e["actions"][a] for e in p["episodes"])
                                       for a in range(7)]}
