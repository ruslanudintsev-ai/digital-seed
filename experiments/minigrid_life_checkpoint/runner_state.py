"""Runner state container. Scheduling and scientific decisions belong to the caller."""
import random

from .codec import (canonical, fields, hash_string, integer, number, restore_rng,
                    require, rng_state, sha)
from .environment import EnvironmentCursor
from .life import Life, life_config, validate_life


def json_value(value, depth=0):
    """Bound opaque runner-owned results to plain, finite JSON."""
    require(depth <= 12, "JSON nesting limit")
    if value is None or type(value) is bool:
        return
    if type(value) is str:
        require(len(value) <= 65536, "JSON string limit")
    elif type(value) in (int, float):
        number(value, -2**53, 2**53)
    elif type(value) is list:
        require(len(value) <= 10000, "JSON list limit")
        for item in value:
            json_value(item, depth + 1)
    elif type(value) is dict:
        require(len(value) <= 1000, "JSON object limit")
        for key, item in value.items():
            require(type(key) is str and len(key) <= 256, "invalid JSON key")
            json_value(item, depth + 1)
    else:
        raise ValueError("non-JSON runner state")


def validate_spec(spec):
    fields(spec, "lives targets budget probes driver_seed evaluator_seed parameters")
    require(type(spec["lives"]) is list and 1 <= len(spec["lives"]) <= 32, "invalid lives")
    configs = [life_config(c) for c in spec["lives"]]
    require(len({c["id"] for c in configs}) == len(configs), "duplicate life id")
    targets = spec["targets"]
    require(type(targets) is list and 1 <= len(targets) <= 100, "invalid targets")
    for i, target in enumerate(targets):
        integer(target)
        require(i == 0 or target > targets[i - 1], "targets must increase")
    integer(spec["budget"], 0)
    require(type(spec["probes"]) is list and 1 <= len(spec["probes"]) <= 10000, "invalid probes")
    for probe in spec["probes"]:
        fields(probe, "environment horizon")
        require(probe["environment"] in ("empty", "doorkey"), "invalid probe environment")
        integer(probe["horizon"], 1, 1000)
    integer(spec["driver_seed"], 0, 2**32 - 1)
    integer(spec["evaluator_seed"], 0, 2**32 - 1)
    json_value(spec["parameters"])
    require(len(canonical(spec)) <= 65536, "spec size limit")
    worst_actions = len(configs) * (targets[-1] + len(targets) * sum(p["horizon"] for p in spec["probes"]))
    require(worst_actions <= spec["budget"], "budget below worst-case training and evaluation")
    require(sum(c["horizon"] for c in configs) + max(p["horizon"] for p in spec["probes"]) <= 8192,
            "spec exceeds replay budget")
    return sha(canonical(spec))


def stage_record(target, payload):
    json_value(payload)
    raw = canonical([target, payload])
    require(len(raw) <= 1024**2, "stage result size limit")
    return {"target": target, "payload": payload, "sha256": sha(raw)}


class Runner:
    """All mutable scheduling state is explicit. Use one owner and checkpoint between steps."""
    def __init__(self, spec):
        import copy
        self.spec = copy.deepcopy(spec)
        self.spec_sha256 = validate_spec(self.spec)
        self.lives = [Life(c) for c in self.spec["lives"]]
        self.driver_rng = random.Random(self.spec["driver_seed"])
        self.evaluator_rng = random.Random(self.spec["evaluator_seed"])
        self.cursor = {"stage_index": 0, "life_index": 0, "phase": "train",
                       "probe_index": 0, "evaluation_steps": 0}
        self.evaluation = None
        self.scratch = {}
        self.stages = []
        self.probe_steps = []
        self._checkpoint_token = None
        self._failed = False

    @property
    def budget_used(self):
        return sum(l.stats["steps"] for l in self.lives) + self.cursor["evaluation_steps"]

    def advance_life(self):
        c = self.cursor
        require(not self._failed and c["phase"] == "train" and self.budget_used < self.spec["budget"], "training unavailable")
        life = self.lives[c["life_index"]]
        require(life.stats["steps"] < self.spec["targets"][c["stage_index"]], "target reached")
        return life.advance()

    def start_training_episode(self, seed):
        c = self.cursor
        require(not self._failed and c["phase"] == "train"
                and self.lives[c["life_index"]].stats["steps"] < self.spec["targets"][c["stage_index"]],
                "training unavailable")
        return self.lives[c["life_index"]].reset(seed)

    def finish_training(self):
        c = self.cursor
        require(c["phase"] == "train" and self.lives[c["life_index"]].stats["steps"]
                == self.spec["targets"][c["stage_index"]], "training target not reached")
        c["phase"] = "evaluate"

    def finish_life(self):
        c = self.cursor
        require(c["phase"] == "evaluate" and self.evaluation is None
                and c["probe_index"] == len(self.spec["probes"]), "probes not finished")
        c["life_index"] += 1
        c["probe_index"] = 0
        c["phase"] = "commit" if c["life_index"] == len(self.lives) else "train"

    def start_evaluation(self, seed):
        c = self.cursor
        require(not self._failed and c["phase"] == "evaluate" and self.evaluation is None
                and c["probe_index"] < len(self.spec["probes"]), "evaluation unavailable")
        config = self.spec["probes"][c["probe_index"]]
        cursor = EnvironmentCursor(config["environment"], config["horizon"])
        try:
            image = cursor.reset(seed)
        except BaseException:
            cursor.close()
            raise
        self.evaluation = cursor
        return image

    def advance_evaluation(self, action):
        require(not self._failed and self.cursor["phase"] == "evaluate" and self.evaluation is not None
                and self.budget_used < self.spec["budget"], "evaluation unavailable")
        try:
            tr = self.evaluation.step(action)
            self.cursor["evaluation_steps"] += 1
            return tr
        except BaseException:
            self._failed = True
            raise

    def evaluate_step(self):
        """Sample a frozen policy or random control and step as one transaction."""
        require(not self._failed and self.cursor["phase"] == "evaluate"
                and self.evaluation is not None and self.evaluation.phase == "active"
                and self.budget_used < self.spec["budget"], "evaluation unavailable")
        try:
            life = self.lives[self.cursor["life_index"]]
            if life.policy is None:
                action = self.evaluator_rng.randrange(7)
            else:
                import numpy as np
                p = life.policy.probabilities(self.evaluation.image)
                action = min(int(np.searchsorted(np.cumsum(p), self.evaluator_rng.random(),
                                                  side="right")), 6)
            return action, self.advance_evaluation(action)
        except BaseException:
            self._failed = True
            raise

    def finish_evaluation_episode(self):
        require(self.evaluation is not None and self.evaluation.phase == "ended", "probe not ended")
        self.probe_steps.append(self.evaluation.steps)
        self.evaluation.close()
        self.evaluation = None
        self.cursor["probe_index"] += 1

    def commit_stage(self, payload):
        c = self.cursor
        require(c["phase"] == "commit" and self.evaluation is None, "stage not ready")
        target = self.spec["targets"][c["stage_index"]]
        require(all(l.stats["steps"] == target for l in self.lives), "unfinished training")
        import copy
        self.stages.append(stage_record(target, copy.deepcopy(payload)))
        c["stage_index"] += 1
        c["life_index"] = c["probe_index"] = 0
        c["phase"] = "complete" if c["stage_index"] == len(self.spec["targets"]) else "train"
        self.scratch = {}

    def state(self):
        import copy
        require(not self._failed, "runner is not at a safe boundary")
        result = {"spec_sha256": self.spec_sha256, "lives": [l.state() for l in self.lives],
                  "driver_rng": rng_state(self.driver_rng), "evaluator_rng": rng_state(self.evaluator_rng),
                  "cursor": copy.deepcopy(self.cursor), "budget_used": self.budget_used,
                  "evaluation": self.evaluation.state() if self.evaluation else None,
                  "scratch": copy.deepcopy(self.scratch), "stages": copy.deepcopy(self.stages),
                  "probe_steps": list(self.probe_steps)}
        validate_runner(result, self.spec)
        return result

    @classmethod
    def restore(cls, state, spec, check=lambda: None):
        validate_runner(state, spec)
        obj = cls(spec)
        try:
            for life in obj.lives:
                life.close()
            obj.lives = []
            for data, config in zip(state["lives"], spec["lives"]):
                check()
                obj.lives.append(Life.restore(data, config, check))
            obj.driver_rng = restore_rng(state["driver_rng"])
            obj.evaluator_rng = restore_rng(state["evaluator_rng"])
            import copy
            obj.cursor = copy.deepcopy(state["cursor"])
            obj.scratch = copy.deepcopy(state["scratch"])
            obj.stages = copy.deepcopy(state["stages"])
            obj.probe_steps = list(state["probe_steps"])
            if state["evaluation"] is not None:
                config = spec["probes"][obj.cursor["probe_index"]]
                obj.evaluation = EnvironmentCursor.restore(state["evaluation"], config["environment"],
                                                            config["horizon"], check)
            return obj
        except BaseException:
            obj.close()
            raise

    def close(self):
        for life in self.lives:
            life.close()
        if self.evaluation is not None:
            self.evaluation.close()
            self.evaluation = None


def validate_runner(state, spec):
    identity = validate_spec(spec)
    fields(state, "spec_sha256 lives driver_rng evaluator_rng cursor budget_used evaluation scratch stages probe_steps")
    require(state["spec_sha256"] == identity, "spec identity mismatch")
    restore_rng(state["driver_rng"])
    restore_rng(state["evaluator_rng"])
    lives = state["lives"]
    require(type(lives) is list and len(lives) == len(spec["lives"]), "missing life")
    for life, config in zip(lives, spec["lives"]):
        validate_life(life, config)
    c = state["cursor"]
    fields(c, "stage_index life_index phase probe_index evaluation_steps")
    n, total = len(lives), len(spec["targets"])
    stage = integer(c["stage_index"], 0, total)
    index = integer(c["life_index"], 0, n)
    phase = c["phase"]
    require(phase in ("train", "evaluate", "commit", "complete"), "invalid runner phase")
    require((phase == "complete") == (stage == total), "invalid stage phase")
    require((phase in ("train", "evaluate") and index < n) or
            (phase == "commit" and index == n) or (phase == "complete" and index == 0),
            "invalid life cursor")
    probe = integer(c["probe_index"], 0, len(spec["probes"]))
    require(phase == "evaluate" or probe == 0, "probe cursor outside evaluation")
    evsteps = integer(c["evaluation_steps"], 0, spec["budget"])
    used = integer(state["budget_used"], 0, spec["budget"])
    steps = [l["stats"]["steps"] for l in lives]
    require(used == sum(steps) + evsteps, "budget accounting mismatch")
    if phase == "complete":
        require(all(s == spec["targets"][-1] for s in steps), "incomplete lives")
    else:
        target = spec["targets"][stage]
        previous = spec["targets"][stage - 1] if stage else 0
        for i, step in enumerate(steps):
            if phase == "commit" or i < index or (phase == "evaluate" and i == index):
                require(step == target, "life has not reached target")
            elif i == index:
                require(previous <= step <= target, "invalid active life progress")
            else:
                require(step == previous, "future life progress mismatch")
    evaluation = state["evaluation"]
    if evaluation is not None:
        require(phase == "evaluate" and probe < len(spec["probes"]), "unexpected evaluation")
        config = spec["probes"][probe]
        fields(evaluation, "environment horizon phase journal image")
        require(evaluation["environment"] == config["environment"] and
                type(evaluation["horizon"]) is int and evaluation["horizon"] == config["horizon"]
                and evaluation["phase"] in ("active", "ended"), "evaluation identity mismatch")
        fields(evaluation["journal"], "seed actions digest reward last_reward terminated truncated outcome")
        require(type(evaluation["journal"]["actions"]) is list and
                len(evaluation["journal"]["actions"]) <= evsteps, "invalid evaluation progress")
    horizons = [p["horizon"] for p in spec["probes"]]
    completed_lives = stage * n + index
    finished_probes = completed_lives * len(horizons) + probe
    current_steps = len(evaluation["journal"]["actions"]) if evaluation is not None else 0
    receipts = state["probe_steps"]
    require(type(receipts) is list and len(receipts) == finished_probes, "missing probe receipts")
    for i, steps_taken in enumerate(receipts):
        integer(steps_taken, 1, horizons[i % len(horizons)])
    require(evsteps == sum(receipts) + current_steps, "evaluation accounting mismatch")
    replay_steps = sum(len(l["environment"]["journal"]["actions"])
                       for l in lives if l["environment"]["journal"] is not None)
    if evaluation is not None:
        replay_steps += len(evaluation["journal"]["actions"])
    require(replay_steps <= 8192, "replay budget exceeded")
    json_value(state["scratch"])
    require(type(state["scratch"]) is dict and len(canonical(state["scratch"])) <= 1024**2,
            "scratch size limit")
    stages = state["stages"]
    require(type(stages) is list and len(stages) == stage, "missing stage results")
    for i, record in enumerate(stages):
        fields(record, "target payload sha256")
        integer(record["target"])
        hash_string(record["sha256"])
        require(record == stage_record(spec["targets"][i], record["payload"]), "stage digest mismatch")
