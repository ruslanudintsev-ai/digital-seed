"""Replay only the environment from a bounded reset/action journal."""
import base64
import binascii

from experiments.minigrid_preparation.adapter import MiniGridAdapter, OBS_SHAPE
from .codec import canonical, fields, hash_string, integer, number, require, sha

IMAGE_BYTES = int(OBS_SHAPE[0] * OBS_SHAPE[1] * OBS_SHAPE[2])


class EnvironmentCursor:
    """An owned adapter; callers must never step or mutate its private environment."""
    def __init__(self, environment, horizon):
        require(environment in ("empty", "doorkey"), "unsupported environment")
        self.environment = environment
        self.horizon = integer(horizon, 1, 1000)
        self._env = MiniGridAdapter(environment, horizon)
        self._state = None
        self.image = None
        self.failed = False

    @property
    def phase(self):
        if self._state is None:
            return "idle"
        return "ended" if self._state["terminated"] or self._state["truncated"] else "active"

    @property
    def steps(self):
        return len(self._state["actions"]) if self._state is not None else 0

    def reset(self, seed):
        require(not self.failed and self.phase in ("idle", "ended"), "reset at invalid boundary")
        integer(seed, 0, 2**32 - 1)
        try:
            self.image = self._env.reset(seed)
            digest = sha(canonical([self.environment, self.horizon, seed]) + self.image.tobytes())
            self._state = {"seed": seed, "actions": [], "digest": digest, "reward": 0.0,
                           "last_reward": 0.0, "terminated": False, "truncated": False,
                           "outcome": "ongoing"}
        except BaseException:
            self.failed = True
            raise
        return self.image

    def step(self, action):
        require(not self.failed and self.phase == "active", "active episode required")
        integer(action, 0, 6)
        try:
            tr = self._env.step(action)
            state = self._state
            record = [action, tr.reward, tr.terminated, tr.truncated, tr.outcome]
            state["digest"] = sha(bytes.fromhex(state["digest"]) + canonical(record)
                                  + tr.observation.tobytes())
            state["actions"].append(action)
            state["reward"] += tr.reward
            state["last_reward"] = tr.reward
            state["terminated"], state["truncated"] = tr.terminated, tr.truncated
            state["outcome"] = tr.outcome
            self.image = tr.observation
            require(self.steps <= self.horizon and (self.steps < self.horizon or tr.done),
                    "environment exceeded horizon")
            return tr
        except BaseException:
            self.failed = True
            raise

    def state(self):
        require(not self.failed, "failed environment cannot be saved")
        if self._state is None:
            return {"environment": self.environment, "horizon": self.horizon,
                    "phase": "idle", "journal": None, "image": None}
        journal = dict(self._state, actions=list(self._state["actions"]))
        return {"environment": self.environment, "horizon": self.horizon, "phase": self.phase,
                "journal": journal, "image": base64.b64encode(self.image.tobytes()).decode("ascii")}

    @classmethod
    def restore(cls, data, environment, horizon, check=lambda: None):
        fields(data, "environment horizon phase journal image")
        require(data["environment"] == environment and type(data["horizon"]) is int
                and data["horizon"] == horizon, "environment identity mismatch")
        require(data["phase"] in ("idle", "active", "ended"), "invalid environment phase")
        if data["phase"] == "idle":
            require(data["journal"] is None and data["image"] is None, "invalid idle state")
        else:
            j = data["journal"]
            fields(j, "seed actions digest reward last_reward terminated truncated outcome")
            integer(j["seed"], 0, 2**32 - 1)
            require(type(j["actions"]) is list and len(j["actions"]) <= horizon, "journal too long")
            for action in j["actions"]:
                integer(action, 0, 6)
            hash_string(j["digest"])
            number(j["reward"], -horizon, horizon)
            number(j["last_reward"], -1, 1)
            require(type(j["terminated"]) is bool and type(j["truncated"]) is bool
                    and j["outcome"] in ("ongoing", "success", "terminated", "timeout"),
                    "invalid transition flags")
            require(type(data["image"]) is str and len(data["image"]) == 4 * ((IMAGE_BYTES + 2) // 3),
                    "invalid image length")
            try:
                image = base64.b64decode(data["image"], validate=True)
            except (ValueError, binascii.Error) as exc:
                raise ValueError("invalid image encoding") from exc
            require(len(image) == IMAGE_BYTES, "invalid image size")
        obj = cls(environment, horizon)
        try:
            if data["phase"] != "idle":
                obj.reset(data["journal"]["seed"])
                for index, action in enumerate(data["journal"]["actions"]):
                    if index % 32 == 0:
                        check()
                    obj.step(action)
            require(canonical(obj.state()) == canonical(data), "environment replay mismatch")
            return obj
        except BaseException:
            obj.close()
            raise

    def close(self):
        self._env.close()
