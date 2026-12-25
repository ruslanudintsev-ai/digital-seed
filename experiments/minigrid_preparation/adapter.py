"""Headless, pixel-only MiniGrid boundary for future isolated experiments."""
from dataclasses import dataclass
import os

# Keep the smoke command's stdout machine-readable.
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import gymnasium as gym
import numpy as np
import minigrid  # noqa: F401  Registers MiniGrid environments with Gymnasium.
from minigrid.wrappers import RGBImgPartialObsWrapper


ENV_IDS = {"empty": "MiniGrid-Empty-5x5-v0", "doorkey": "MiniGrid-DoorKey-5x5-v0"}
ACTION_COUNT = 7
TILE_SIZE = 8
OBS_SHAPE = (7 * TILE_SIZE, 7 * TILE_SIZE, 3)


@dataclass(frozen=True)
class Transition:
    observation: np.ndarray
    reward: float
    terminated: bool
    truncated: bool
    outcome: str

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated


def pixels(obs: dict) -> np.ndarray:
    """Discard every upstream field except the rendered partial RGB raster."""
    image = obs["image"]
    if not isinstance(image, np.ndarray) or image.shape != OBS_SHAPE or image.dtype != np.uint8:
        raise ValueError("Unexpected MiniGrid RGB observation")
    result = image.copy()
    result.flags.writeable = False
    return result


class MiniGridAdapter:
    """Owns only the environment. Reset never receives or resets a learner."""

    def __init__(self, environment: str, episode_limit: int | None = None):
        if environment not in ENV_IDS:
            raise ValueError("Unknown environment")
        if episode_limit is not None and (type(episode_limit) is not int or not 1 <= episode_limit <= 1000):
            raise ValueError("episode_limit must be an integer in 1..1000")
        kwargs = {} if episode_limit is None else {"max_steps": episode_limit}
        base = gym.make(ENV_IDS[environment], render_mode=None, **kwargs)
        # Empty defaults to see_through_walls=True upstream. Enforce occlusion.
        base.unwrapped.see_through_walls = False
        self._env = RGBImgPartialObsWrapper(base, tile_size=TILE_SIZE)
        self._active = False

    def reset(self, seed: int) -> np.ndarray:
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("seed must be an integer in 0..2**32-1")
        obs, _info = self._env.reset(seed=seed)
        image = pixels(obs)
        self._active = True
        return image

    def step(self, action: int) -> Transition:
        if not self._active:
            raise RuntimeError("reset required before step")
        if type(action) is not int or not 0 <= action < ACTION_COUNT:
            raise ValueError("action must be an integer in 0..6")
        obs, reward, terminated, truncated, _info = self._env.step(action)
        terminated, truncated = bool(terminated), bool(truncated)
        self._active = not (terminated or truncated)
        outcome = ("success" if reward > 0 else "terminated") if terminated else (
            "timeout" if truncated else "ongoing")
        return Transition(pixels(obs), float(reward), terminated, truncated, outcome)

    def close(self) -> None:
        self._active = False
        self._env.close()
