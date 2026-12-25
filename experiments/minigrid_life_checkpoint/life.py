"""A resumable isolated life for the unchanged pixel policy or random control."""
import random

from experiments.minigrid_seed_bridge.policy import PixelEligibilityPolicy
from .codec import (fields, integer, number, policy_state, restore_policy, restore_rng,
                    require, rng_state)
from .environment import EnvironmentCursor


def life_config(config):
    fields(config, "id environment horizon method seed")
    require(type(config["id"]) is str and 0 < len(config["id"]) <= 80, "invalid life id")
    require(config["environment"] in ("empty", "doorkey"), "invalid environment")
    integer(config["horizon"], 1, 1000)
    require(config["method"] in ("eligibility", "random"), "invalid method")
    integer(config["seed"], 0, 2**32 - 1)
    return dict(config)


class Life:
    """Reset explicitly with the next environment seed, then call advance once per action."""
    def __init__(self, config):
        self.config = life_config(config)
        self.env = EnvironmentCursor(config["environment"], config["horizon"])
        self.policy = PixelEligibilityPolicy(config["seed"]) if config["method"] == "eligibility" else None
        self.rng = random.Random(config["seed"])
        self.stats = {"steps": 0, "episodes": 0, "wins": 0, "completed_steps": 0,
                      "completed_reward": 0.0, "actions": [0] * 7}
        self._busy = False
        self._failed = False

    def reset(self, seed):
        require(not self._busy and not self._failed, "life unavailable")
        return self.env.reset(seed)

    def advance(self):
        require(not self._busy and not self._failed and self.env.phase == "active",
                "active life required")
        self._busy = True
        try:
            action = (self.policy.act(self.env.image) if self.policy is not None
                      else self.rng.randrange(7))
            tr = self.env.step(action)
            if self.policy is not None:
                self.policy.observe(action, tr.reward, tr.observation, tr.terminated, tr.truncated)
            s = self.stats
            s["steps"] += 1
            s["actions"][action] += 1
            if tr.done:
                s["episodes"] += 1
                s["wins"] += int(tr.outcome == "success")
                s["completed_steps"] += self.env.steps
                s["completed_reward"] += self.env._state["reward"]
            return action, tr
        except BaseException:
            self._failed = True
            raise
        finally:
            self._busy = False

    def state(self):
        require(not self._busy and not self._failed, "life is not at a safe boundary")
        result = {"config": dict(self.config), "environment": self.env.state(),
                  "policy": policy_state(self.policy) if self.policy is not None else None,
                  "rng": rng_state(self.rng), "stats": dict(self.stats, actions=list(self.stats["actions"]))}
        validate_life(result, self.config)
        return result

    @classmethod
    def restore(cls, data, config, check=lambda: None):
        validate_life(data, config)
        obj = cls(config)
        try:
            obj.env.close()
            obj.env = EnvironmentCursor.restore(data["environment"], config["environment"], config["horizon"], check)
            obj.policy = restore_policy(data["policy"]) if data["policy"] is not None else None
            obj.rng = restore_rng(data["rng"])
            obj.stats = dict(data["stats"], actions=list(data["stats"]["actions"]))
            return obj
        except BaseException:
            obj.close()
            raise

    def close(self):
        self.env.close()


def validate_life(data, config):
    config = life_config(config)
    fields(data, "config environment policy rng stats")
    require(data["config"] == config and type(data["config"]) is dict, "life identity mismatch")
    life_config(data["config"])
    restore_rng(data["rng"])
    policy = restore_policy(data["policy"]) if config["method"] == "eligibility" else None
    if policy is None:
        require(data["policy"] is None, "unexpected policy")
    e = data["environment"]
    fields(e, "environment horizon phase journal image")
    require(e["environment"] == config["environment"] and type(e["horizon"]) is int
            and e["horizon"] == config["horizon"] and e["phase"] in ("idle", "active", "ended"),
            "life environment mismatch")
    s = data["stats"]
    fields(s, "steps episodes wins completed_steps completed_reward actions")
    steps = integer(s["steps"])
    episodes = integer(s["episodes"], 0, steps)
    integer(s["wins"], 0, episodes)
    completed = integer(s["completed_steps"], episodes, min(steps, episodes * config["horizon"]))
    number(s["completed_reward"], -episodes, episodes)
    require(type(s["actions"]) is list and len(s["actions"]) == 7, "invalid action counts")
    for count in s["actions"]:
        integer(count, 0, steps)
    require(sum(s["actions"]) == steps, "action count mismatch")
    j = e["journal"]
    current = 0
    if e["phase"] != "idle":
        fields(j, "seed actions digest reward last_reward terminated truncated outcome")
        require(type(j["actions"]) is list and len(j["actions"]) <= config["horizon"], "invalid journal")
        for a in j["actions"]:
            integer(a, 0, 6)
        current = len(j["actions"])
        require(all(j["actions"].count(i) <= s["actions"][i] for i in range(7)), "journal count mismatch")
        if e["phase"] == "ended":
            require(episodes > 0 and current <= completed, "invalid completed episode")
    else:
        require(j is None and steps == 0, "invalid idle life")
    partial = current if e["phase"] == "active" else 0
    require(steps == completed + partial, "step accounting mismatch")
    if policy is not None:
        require(policy.episodes == episodes and policy.episode_steps == partial, "policy counter mismatch")
        require(policy.return_sum == (number(j["reward"], -partial, partial) if partial else 0),
                "policy reward mismatch")
