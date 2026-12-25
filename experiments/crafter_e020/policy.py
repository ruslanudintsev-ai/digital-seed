"""Dimension-only port of the MiniGrid eligibility policy."""
import math
import random

import numpy as np

SHAPE = (64, 64, 3)
ACTIONS = 17
FEATURES = 8 * 8 * 3 + 1
HORIZON = 10000
DECAY = 0.9
RATE = 0.12


def features(image):
    if not isinstance(image, np.ndarray) or image.shape != SHAPE or image.dtype != np.uint8:
        raise ValueError("expected uint8 RGB with shape (64, 64, 3)")
    pooled = image.reshape(8, 8, 8, 8, 3).mean(axis=(1, 3))
    x = np.concatenate(((pooled.reshape(-1) / 127.5 - 1), [1.0]))
    return x / np.linalg.norm(x)


class Policy:
    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.weights = np.zeros((ACTIONS, FEATURES), dtype=np.float64)
        self.trace = np.zeros_like(self.weights)
        self.baseline = 0.0
        self.return_sum = 0.0
        self.episode_steps = 0
        self.episodes = 0
        self.updates = 0
        self._pending = None

    def _probabilities(self, x):
        logits = self.weights @ x
        p = np.exp(logits - logits.max())
        p /= p.sum()
        return p

    def probabilities(self, image):
        return self._probabilities(features(image))

    def act(self, image):
        if self._pending is not None:
            raise RuntimeError("observe the previous action first")
        if self.episode_steps >= HORIZON:
            raise ValueError("episode exceeded the declared limit")
        x = features(image)
        p = self._probabilities(x)
        u = self.rng.random()
        action = min(int(np.searchsorted(np.cumsum(p), u, side="right")), ACTIONS - 1)
        gradient = -p.copy()
        gradient[action] += 1.0
        self._pending = (action, gradient[:, None] * x[None, :])
        return action

    def observe(self, action, reward, next_image, terminated, truncated):
        if self._pending is None:
            raise RuntimeError("act before observe")
        if type(action) is not int or action != self._pending[0]:
            raise ValueError("action does not match the pending action")
        if type(reward) not in (int, float) or not math.isfinite(reward):
            raise ValueError("reward must be finite")
        if type(terminated) is not bool or type(truncated) is not bool:
            raise ValueError("termination flags must be bool")
        if (not isinstance(next_image, np.ndarray) or next_image.shape != SHAPE
                or next_image.dtype != np.uint8):
            raise ValueError("expected uint8 RGB with shape (64, 64, 3)")
        done = terminated or truncated
        if self.episode_steps + 1 == HORIZON and not done:
            raise ValueError("last allowed step must end the episode")
        self.trace *= DECAY
        self.trace += self._pending[1]
        self.return_sum += reward
        self.episode_steps += 1
        if done:
            advantage = self.return_sum - self.baseline
            self.weights += RATE * advantage * self.trace
            np.clip(self.weights, -6.0, 6.0, out=self.weights)
            self.baseline += 0.05 * (self.return_sum - self.baseline)
            self.episodes += 1
            self.updates += 1
            self.trace.fill(0.0)
            self.return_sum = 0.0
            self.episode_steps = 0
        self._pending = None
