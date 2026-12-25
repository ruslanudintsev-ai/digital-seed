"""The only module importing Crafter. Metadata stays on the evaluator side."""
from dataclasses import dataclass

import numpy as np

from .policy import ACTIONS, HORIZON, SHAPE


def world_pixels(image):
    """Remove the renderer's bottom two HUD rows and padding by geometry only."""
    if not isinstance(image, np.ndarray) or image.shape != SHAPE or image.dtype != np.uint8:
        raise ValueError("unexpected native RGB")
    # Default view 9x9, 16 inventory slots in ceil(16/9)=2 rows,
    # tile size floor(64/9)=7. Crafter transposes the rendered canvas.
    rows = np.arange(64) * 49 // 64
    cols = np.arange(64) * 63 // 64
    return image[rows[:, None], cols[None, :], :]


@dataclass
class Transition:
    image: object
    reward: float
    terminated: bool
    truncated: bool
    achievements: dict


class Crafter:
    def __init__(self, seed):
        from crafter import Env

        class StableOrderEnv(Env):
            def _balance_object(self, chunk, objs, *args, **kwargs):
                # Stock Crafter iterates an identity-hashed set here. Stable ordering
                # makes its uniform random candidate index replayable across processes.
                ordered = sorted(objs, key=lambda obj: tuple(obj.pos))
                return super()._balance_object(chunk, ordered, *args, **kwargs)

        self.env = StableOrderEnv(seed=seed, reward=True, length=HORIZON)
        if self.env.action_space.n != ACTIONS or tuple(self.env.observation_space.shape) != SHAPE:
            raise ValueError("unexpected Crafter API dimensions")
        self.steps = 0

    def reset(self):
        self.steps = 0
        return world_pixels(self.env.reset())

    def step(self, action):
        if type(action) is not int or not 0 <= action < ACTIONS:
            raise ValueError("invalid action")
        image, reward, done, info = self.env.step(action)
        self.steps += 1
        # Crafter's old API merges death and time limit. discount is evaluator-only.
        dead = bool(done and info["discount"] == 0)
        return Transition(world_pixels(image), float(reward), dead, bool(done and not dead),
                          dict(info["achievements"]))
