"""Training and evaluator boundaries. A session owns one fresh life."""
import hashlib
import copy
import math
import random
import struct

from .adapter import Crafter
from .policy import ACTIONS, Policy
from .state import canonical, policy_state, restore_policy, tuples


def seed_for(slot, episode, probe=False):
    if not 0 <= slot < 3 or not 0 <= episode < 1000001:
        raise ValueError("seed index out of range")
    return (200000000 + slot * 1000 + episode if probe else
            100000000 + slot * 1000001 + episode)


def draw(probabilities, rng):
    u = rng.random()
    total = 0.0
    for i, p in enumerate(probabilities):
        total += float(p)
        if u < total:
            return i
    return ACTIONS - 1


def chain(previous, action, tr):
    h = hashlib.sha256(bytes.fromhex(previous))
    h.update(struct.pack("<Bd??", action, tr.reward, tr.terminated, tr.truncated))
    h.update(tr.image.tobytes())
    h.update(canonical(tr.achievements))
    return h.hexdigest()


def empty_stats():
    return {"steps": 0, "reward": 0.0, "reward_min": None, "reward_max": None,
            "episodes": 0, "survival_steps": 0, "deaths": 0, "timeouts": 0,
            "actions": [0] * ACTIONS, "entropy_sum": 0.0, "achievements": {}}


def record(stats, action, entropy, tr, length):
    stats["steps"] += 1
    stats["reward"] += tr.reward
    stats["reward_min"] = tr.reward if stats["reward_min"] is None else min(stats["reward_min"], tr.reward)
    stats["reward_max"] = tr.reward if stats["reward_max"] is None else max(stats["reward_max"], tr.reward)
    stats["actions"][action] += 1
    stats["entropy_sum"] += entropy
    if tr.terminated or tr.truncated:
        stats["episodes"] += 1
        stats["survival_steps"] += length
        stats["deaths"] += int(tr.terminated)
        stats["timeouts"] += int(tr.truncated)
        for key, value in tr.achievements.items():
            if value:
                stats["achievements"][key] = stats["achievements"].get(key, 0) + 1


def entropy(p):
    return -sum(float(v) * math.log(float(v)) for v in p if v > 0)


class Session:
    def __init__(self, slot, method, factory=Crafter):
        if method not in ("eligibility", "random"):
            raise ValueError("unknown method")
        self.slot, self.method, self.factory = slot, method, factory
        self.policy = Policy(700001 + slot) if method == "eligibility" else None
        self.rng = random.Random(800001 + slot)
        self.stats = empty_stats()
        self.probes = {}
        self.env = self.image = None
        self.actions = []
        self.digest = None

    def start(self):
        self.env = self.factory(seed_for(self.slot, self.stats["episodes"]))
        self.image = self.env.reset()
        self.digest = hashlib.sha256(self.image.tobytes()).hexdigest()

    def step(self):
        if self.env is None:
            self.start()
        if self.policy:
            p = self.policy.probabilities(self.image)
            action = self.policy.act(self.image)
        else:
            p = [1 / ACTIONS] * ACTIONS
            action = self.rng.randrange(ACTIONS)
        tr = self.env.step(action)
        if self.policy:
            self.policy.observe(action, tr.reward, tr.image, tr.terminated, tr.truncated)
        self.actions.append(action)
        self.digest = chain(self.digest, action, tr)
        record(self.stats, action, entropy(p), tr, len(self.actions))
        self.image = tr.image
        if tr.terminated or tr.truncated:
            self.env = self.image = None
            self.actions = []
            self.digest = None

    def state(self):
        return {"slot": self.slot, "method": self.method, "stats": self.stats,
                "probes": self.probes, "policy": policy_state(self.policy) if self.policy else None,
                "rng": self.rng.getstate(), "actions": self.actions, "digest": self.digest}

    @classmethod
    def restore(cls, data, factory=Crafter, check=lambda: None):
        obj = cls(data["slot"], data["method"], factory)
        if obj.policy is not None:
            obj.policy = restore_policy(data["policy"])
        elif data["policy"] is not None:
            raise ValueError("unexpected policy")
        obj.rng.setstate(tuples(data["rng"]))
        obj.stats, obj.probes = copy.deepcopy(data["stats"]), copy.deepcopy(data["probes"])
        actions = data["actions"]
        if len(actions) >= 10000 or any(type(a) is not int or not 0 <= a < ACTIONS for a in actions):
            raise ValueError("invalid replay actions")
        if obj.policy and (obj.policy.episode_steps != len(actions)
                           or obj.policy.episodes != obj.stats["episodes"]):
            raise ValueError("policy and environment counters disagree")
        if actions:
            obj.start()
            for action in actions:
                check()
                tr = obj.env.step(action)
                if tr.terminated or tr.truncated:
                    raise ValueError("replay ended before snapshot")
                obj.digest = chain(obj.digest, action, tr)
                obj.image = tr.image
            obj.actions = actions.copy()
            if obj.digest != data["digest"]:
                raise ValueError("environment replay mismatch; refusing resume")
        elif data["digest"] is not None:
            raise ValueError("unexpected replay digest")
        return obj


def probe(session, count, check, factory=Crafter):
    """Frozen policy, independent RNG and fresh worlds; never update the session."""
    rows = []
    for i in range(count):
        seed = seed_for(session.slot, i, probe=True)
        env = factory(seed)
        image = env.reset()
        rng = random.Random(seed ^ 0x5A17)
        stats = empty_stats()
        for length in range(1, 10001):
            check()
            p = session.policy.probabilities(image) if session.policy else [1 / ACTIONS] * ACTIONS
            action = draw(p, rng) if session.policy else rng.randrange(ACTIONS)
            tr = env.step(action)
            record(stats, action, entropy(p), tr, length)
            image = tr.image
            if tr.terminated or tr.truncated:
                break
        else:
            raise ValueError("environment exceeded horizon")
        rows.append(stats)
    return rows
