"""Synthetic interface fixture, unrelated to MiniGrid or registered seeds."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Step:
    observation: np.ndarray
    reward: float
    terminated: bool
    truncated: bool
    outcome: str

    @property
    def done(self):
        return self.terminated or self.truncated


class Fixture:
    def __init__(self, name, horizon):
        self.name = name
        self.horizon = horizon
        self.closed = False

    def frame(self):
        return np.full((56, 56, 3), (self.seed + self.t) % 256, dtype=np.uint8)

    def reset(self, seed):
        self.seed, self.t = seed, 0
        return self.frame()

    def step(self, action):
        self.t += 1
        reward = float(self.t == self.horizon and action == self.seed % 7)
        done = self.t == self.horizon
        return Step(self.frame(), reward, done and reward > 0, done and reward == 0,
                    "success" if reward else ("timeout" if done else "ongoing"))

    def close(self):
        self.closed = True


def fixture_smoke():
    from .runner import Budget, run_life
    spec = {"horizon": 4, "checkpoints": [0, 4, 16], "probe_episodes": 2}
    record = {}
    run_life(11, spec, Fixture, Budget(), record)
    return {"mode": "synthetic_fixture", "training_steps": record["training_steps"],
            "final_agents": record["checkpoints"]["16"]["agents"]}
