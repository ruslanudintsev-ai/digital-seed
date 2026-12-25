"""Resumable transfer schedule. Only completed action/observe transactions are saved."""
import copy
import hashlib
import math
import random

from experiments.minigrid_doorkey_transfer import engine as old
from experiments.minigrid_life_checkpoint.codec import (
    canonical, fields, integer, number, policy_state, restore_policy, restore_rng,
    require, rng_state, sha, hash_string,
)
from experiments.minigrid_life_checkpoint.environment import EnvironmentCursor
from experiments.minigrid_seed_bridge.policy import PixelEligibilityPolicy
from experiments.minigrid_eligibility_v2.engine import sample

METHODS = ("experienced", "novice", "random")
ZERO = "0" * 64


def chain(previous, value):
    return sha(bytes.fromhex(previous) + canonical(value))


class Cursor(EnvironmentCursor):
    """EnvironmentCursor journal with the existing varied-start adapter included."""
    def __init__(self, layout, horizon, make):
        self.environment = layout
        self.horizon = horizon
        self._env = make(layout, horizon)
        self._state = self.image = None
        self.failed = False

    @classmethod
    def restore_at(cls, data, layout, horizon, make, check=lambda: None):
        fields(data, "environment horizon phase journal image")
        require(data["environment"] == layout and data["horizon"] == horizon,
                "cursor identity mismatch")
        require(data["phase"] in ("active", "ended"), "invalid cursor phase")
        j = data["journal"]
        fields(j, "seed actions digest reward last_reward terminated truncated outcome")
        integer(j["seed"], 0, 2**32 - 1)
        require(type(j["actions"]) is list and len(j["actions"]) <= horizon, "invalid journal")
        obj = cls(layout, horizon, make)
        try:
            obj.reset(j["seed"])
            for index, action in enumerate(j["actions"]):
                if index % 32 == 0:
                    check()
                obj.step(integer(action, 0, 6))
            require(canonical(obj.state()) == canonical(data), "environment replay mismatch")
            return obj
        except BaseException:
            obj.close()
            raise


class Life:
    def __init__(self, spec, slot, method):
        self.slot, self.method = slot, method
        seed = spec["life_ids"][slot]
        self.policy = None if method == "random" else PixelEligibilityPolicy(seed ^ 0x7341)
        self.rng = random.Random(seed ^ 0x1234)
        self.phase = None
        self.steps = self.total_steps = self.episodes = 0
        self.stats = old.empty_stats()
        self.env = None
        self.trace = ZERO

    def begin(self, phase):
        if self.phase == phase:
            return
        require(self.env is None and (self.phase is None or (self.phase == 0 and phase == 1)),
                "invalid phase boundary")
        require(phase in (0, 1) and (self.method != "novice" or phase == 1), "invalid phase")
        self.phase, self.steps, self.stats = phase, 0, old.empty_stats()

    def step(self, spec, make):
        require(self.phase in (0, 1), "life not started")
        if self.env is None:
            self.env = Cursor("fixed" if self.phase == 0 else old.DOOR, spec["horizon"], make)
            self.env.reset(old.train_seed(spec, self.slot, self.phase, self.stats["episodes"]))
        image = self.env.image
        action = self.policy.act(image) if self.policy else self.rng.randrange(7)
        tr = self.env.step(action)
        boundary = self.steps + 1 == spec["checkpoints"][-1] and not tr.done
        if self.policy:
            self.policy.observe(action, tr.reward, tr.observation, tr.terminated, tr.truncated or boundary)
        self.steps += 1
        self.total_steps += 1
        self.stats["actions"][action] += 1
        self.trace = chain(self.trace, [action, tr.reward, tr.terminated, tr.truncated or boundary,
                                        sha(tr.observation.tobytes())])
        if tr.done or boundary:
            s = self.env._state
            old.finish_episode(self.stats, tr.outcome == "success", self.env.steps, s["reward"], self.steps)
            self.episodes += 1
            self.env.close()
            self.env = None

    def snapshot(self):
        p = policy_state(self.policy) if self.policy else None
        return {"phase_actions": self.steps, "training": copy.deepcopy(self.stats),
                "partial_episode_steps": self.env.steps if self.env else 0,
                "policy_rng_sha256": sha(canonical([p, rng_state(self.rng)])),
                "updates": self.policy.updates if self.policy else 0}

    def state(self):
        return {"phase": self.phase, "steps": self.steps, "total_steps": self.total_steps,
                "episodes": self.episodes, "stats": copy.deepcopy(self.stats), "trace": self.trace,
                "policy": policy_state(self.policy) if self.policy else None,
                "rng": rng_state(self.rng), "env": self.env.state() if self.env else None}

    def close(self):
        if self.env:
            self.env.close()

    @classmethod
    def restore(cls, data, spec, slot, method, make, check=lambda: None):
        fields(data, "phase steps total_steps episodes stats trace policy rng env")
        obj = cls(spec, slot, method)
        require(data["phase"] in (None, 0, 1), "invalid life phase")
        obj.phase = data["phase"]
        obj.steps = integer(data["steps"], 0, spec["checkpoints"][-1])
        obj.total_steps = integer(data["total_steps"], obj.steps, 2 * spec["checkpoints"][-1])
        obj.episodes = integer(data["episodes"], 0, obj.total_steps)
        obj.stats = validate_stats(data["stats"], obj.steps, spec["horizon"])
        obj.trace = hash_string(data["trace"])
        obj.rng = restore_rng(data["rng"])
        if method == "random":
            require(data["policy"] is None, "unexpected policy")
        else:
            obj.policy = restore_policy(data["policy"])
            require(obj.policy.episodes == obj.episodes, "policy episode mismatch")
        if data["env"] is not None:
            require(obj.phase is not None, "unstarted life has environment")
            layout = "fixed" if obj.phase == 0 else old.DOOR
            obj.env = Cursor.restore_at(data["env"], layout, spec["horizon"], make, check)
            require(obj.env.phase == "active" and obj.env.steps > 0, "invalid partial episode")
            require(obj.env._state["seed"] == old.train_seed(spec, slot, obj.phase, obj.stats["episodes"]),
                    "training seed mismatch")
        partial = obj.env.steps if obj.env else 0
        require(obj.stats["completed_steps"] + partial == obj.steps, "life step mismatch")
        if obj.policy:
            require(obj.policy.episode_steps == partial, "policy trace cursor mismatch")
            require(obj.policy.return_sum == (obj.env._state["reward"] if obj.env else 0),
                    "policy reward mismatch")
        return obj


def validate_stats(s, steps, horizon):
    fields(s, "episodes wins completed_steps reward actions first second")
    episodes = integer(s["episodes"], 0, steps)
    wins = integer(s["wins"], 0, episodes)
    integer(s["completed_steps"], episodes, min(steps, episodes * horizon))
    number(s["reward"], -steps, steps)
    require(type(s["actions"]) is list and len(s["actions"]) == 7, "invalid histogram")
    require(sum(integer(x, 0, steps) for x in s["actions"]) == steps, "histogram mismatch")
    for i, key in enumerate(("first", "second"), 1):
        if wins < i:
            require(s[key] is None, "unexpected success")
        else:
            fields(s[key], "episode action_step")
            integer(s[key]["episode"], i, episodes)
            integer(s[key]["action_step"], i, steps)
    return copy.deepcopy(s)


def validate_rows(rows, spec, phase, target, completed=None):
    """Check aggregate shape and accounting before accepting saved result records."""
    ms, ls = methods(phase), layouts(phase)
    require(type(rows) is list and len(rows) <= len(spec["life_ids"]), "invalid result rows")
    for slot, row in enumerate(rows):
        expected = list(ms) if completed is None else completed.get(slot, [])
        require(type(row) is dict and set(row) == {"life_id", *expected}
                and row["life_id"] == spec["life_ids"][slot], "result row identity mismatch")
        for method in expected:
            item = row[method]
            fields(item, "phase_actions training partial_episode_steps policy_rng_sha256 updates probes")
            steps = spec["checkpoints"][-1] if phase == "return" else target
            require(item["phase_actions"] == steps, "result training target mismatch")
            validate_stats(item["training"], steps, spec["horizon"])
            integer(item["partial_episode_steps"], 0, min(steps, spec["horizon"] - 1))
            hash_string(item["policy_rng_sha256"])
            integer(item["updates"], 0, 2 * spec["checkpoints"][-1])
            probes = item["probes"]
            require(type(probes) is dict and set(probes) <= set(ls), "invalid result probes")
            if completed is None:
                require(set(probes) == set(ls), "missing result probes")
            for result in probes.values():
                fields(result, "episodes wins completed_steps reward actions first second success_rate "
                       "mean_capped_steps repeat_successes distinct_initial_rgb "
                       "initial_rgb_sequence_sha256 mean_policy_entropy_nats")
                stats = {k: result[k] for k in ("episodes", "wins", "completed_steps", "reward",
                                               "actions", "first", "second")}
                n = sum(integer(x) for x in stats["actions"])
                validate_stats(stats, n, spec["horizon"])
                require(stats["episodes"] == spec["probe_episodes"] and stats["completed_steps"] == n,
                        "incomplete result probe")
                require(result["success_rate"] == stats["wins"] / stats["episodes"]
                        and result["mean_capped_steps"] == n / stats["episodes"]
                        and result["repeat_successes"] == max(0, stats["wins"] - 1),
                        "probe metric mismatch")
                integer(result["distinct_initial_rgb"], 1, spec["probe_episodes"])
                hash_string(result["initial_rgb_sequence_sha256"])
                number(result["mean_policy_entropy_nats"], 0, 2)


def schedule(spec):
    return [(phase, target) for phase in ("empty", "door", "return")
            for target in (spec["checkpoints"] if phase != "return" else [0])]


def methods(phase):
    return ("experienced", "novice", "random") if phase == "door" else ("experienced", "random")


def layouts(phase):
    return (old.DOOR,) if phase == "door" else old.EMPTY_LAYOUTS


class Transfer:
    def __init__(self, spec, make=old.factory):
        self.spec, self.make = copy.deepcopy(spec), make
        self.schedule = schedule(spec)
        self.tasks = [(i, slot, method) for i, (phase, _) in enumerate(self.schedule)
                      for slot in range(len(spec["life_ids"])) for method in methods(phase)]
        self.lives = {(slot, method): Life(spec, slot, method)
                      for slot in range(len(spec["life_ids"])) for method in METHODS}
        self.task = self.layout = self.evaluation_steps = 0
        self.mode = "train"
        self.rows, self.stages = [], []
        self.probe = None
        self.probe_env = self.probe_rng = None
        self.trace = ZERO
        self.token = None
        self._start()

    @property
    def complete(self):
        return self.task == len(self.tasks)

    @property
    def budget_used(self):
        return sum(l.total_steps for l in self.lives.values()) + self.evaluation_steps

    def _start(self):
        if self.complete:
            self.mode = "complete"
            self.layout = 0
            return
        i, slot, method = self.tasks[self.task]
        phase, target = self.schedule[i]
        if not self.rows or self.rows[-1]["life_id"] != self.spec["life_ids"][slot]:
            self.rows.append({"life_id": self.spec["life_ids"][slot]})
        if phase != "return":
            self.lives[slot, method].begin(0 if phase == "empty" else 1)
        self.mode, self.layout = "train", 0

    def tick(self):
        """Advance one action or one scheduling boundary. Returns a test trace event."""
        if self.complete:
            return None
        i, slot, method = self.tasks[self.task]
        phase, target = self.schedule[i]
        life = self.lives[slot, method]
        if self.mode == "train":
            if phase != "return" and life.steps < target:
                life.step(self.spec, self.make)
                event = ["train", i, slot, method, life.trace]
                self.trace = chain(self.trace, event)
                return event
            self.rows[-1][method] = {**life.snapshot(), "probes": {}}
            self.mode = "probe"
            return ["probe-start", i, slot, method]
        layout = layouts(phase)[self.layout]
        if self.probe is None:
            self.probe = {"stats": old.empty_stats(), "entropy": 0.0, "images": [],
                          "episode": 0, "steps": 0, "reward": 0.0}
        p = self.probe
        if self.probe_env is None:
            seed = old.probe_seed(self.spec, slot, layout, p["episode"])
            self.probe_rng = random.Random(seed ^ 0x5A17)
            self.probe_env = Cursor(layout, self.spec["horizon"], self.make)
            image = self.probe_env.reset(seed)
            p["images"].append(sha(image.tobytes()))
        image = self.probe_env.image
        if life.policy is None:
            action = self.probe_rng.randrange(7)
            p["entropy"] += math.log(7)
        else:
            probabilities = life.policy.probabilities(image)
            p["entropy"] += old.entropy(probabilities)
            action = sample(probabilities, self.probe_rng)
        tr = self.probe_env.step(action)
        p["steps"] += 1
        p["reward"] += tr.reward
        p["stats"]["actions"][action] += 1
        self.evaluation_steps += 1
        event = ["probe", i, slot, method, layout, action, tr.reward, tr.terminated,
                 tr.truncated, sha(tr.observation.tobytes())]
        self.trace = chain(self.trace, event)
        if tr.done:
            old.finish_episode(p["stats"], tr.outcome == "success", p["steps"],
                               p["reward"], self.evaluation_steps - sum(self._prior_probe_counts()))
            p["episode"] += 1
            p["steps"], p["reward"] = 0, 0.0
            self.probe_env.close()
            self.probe_env = self.probe_rng = None
            if p["episode"] == self.spec["probe_episodes"]:
                n = sum(p["stats"]["actions"])
                h = hashlib.sha256()
                for image_hash in p["images"]:
                    h.update(bytes.fromhex(image_hash))
                stats = p["stats"]
                result = {**stats, "success_rate": stats["wins"] / stats["episodes"],
                          "mean_capped_steps": stats["completed_steps"] / stats["episodes"],
                          "repeat_successes": max(0, stats["wins"] - 1),
                          "distinct_initial_rgb": len(set(p["images"])),
                          "initial_rgb_sequence_sha256": h.hexdigest(),
                          "mean_policy_entropy_nats": p["entropy"] / n}
                self.rows[-1][method]["probes"][layout] = result
                self.probe = None
                self.layout += 1
                if self.layout == len(layouts(phase)):
                    self.task += 1
                    if self.complete or self.tasks[self.task][0] != i:
                        self._commit(i)
                    self._start()
        return event

    def _prior_probe_counts(self):
        for stage in self.stages:
            for row in stage["payload"]["lives"]:
                for method in methods(stage["payload"]["phase"]):
                    for result in row[method]["probes"].values():
                        yield sum(result["actions"])
        for row in self.rows:
            for method in METHODS:
                if method in row:
                    for result in row[method]["probes"].values():
                        yield sum(result["actions"])

    def _commit(self, i):
        phase, target = self.schedule[i]
        for row in self.rows:
            for layout in layouts(phase):
                require(len({row[m]["probes"][layout]["initial_rgb_sequence_sha256"]
                             for m in methods(phase)}) == 1, "unpaired probes")
        data = {"phase": phase, "own_actions_in_phase": target, "lives": self.rows,
                "summary": old.summarize(self.rows, layouts(phase), methods(phase), self.spec)}
        if phase == "return":
            door = [s["payload"] for s in self.stages if s["payload"]["phase"] == "door"]
            before = next(s["payload"] for s in reversed(self.stages) if s["payload"]["phase"] == "empty")
            data["retention_after_minus_before"] = old.retention(before, data, self.spec)
            data["transfer_auc"] = old.transfer_auc(door, self.spec)
            lo, hi = data["transfer_auc"]["bootstrap_95"]
            data["transfer_verdict"] = "POSITIVE" if lo > 0 else "NEGATIVE" if hi < 0 else "INCONCLUSIVE"
        self.stages.append({"payload": data, "sha256": sha(canonical(data))})
        self.rows = []

    def state(self):
        return {"task": self.task, "mode": self.mode, "layout": self.layout,
                "evaluation_steps": self.evaluation_steps, "budget_used": self.budget_used,
                "lives": [self.lives[k].state() for k in self.lives], "rows": copy.deepcopy(self.rows),
                "stages": copy.deepcopy(self.stages), "probe": copy.deepcopy(self.probe),
                "probe_env": self.probe_env.state() if self.probe_env else None,
                "probe_rng": rng_state(self.probe_rng) if self.probe_rng else None, "trace": self.trace}

    @classmethod
    def restore(cls, state, spec, make=old.factory, check=lambda: None):
        fields(state, "task mode layout evaluation_steps budget_used lives rows stages probe probe_env probe_rng trace")
        obj = cls(spec, make)
        try:
            obj.task = integer(state["task"], 0, len(obj.tasks))
            obj.mode = state["mode"]
            require(obj.mode in ("train", "probe", "complete") and
                    (obj.mode == "complete") == obj.complete, "invalid schedule cursor")
            obj.layout = integer(state["layout"], 0, 1)
            obj.evaluation_steps = integer(state["evaluation_steps"])
            obj.trace = hash_string(state["trace"])
            require(type(state["lives"]) is list and len(state["lives"]) == len(obj.lives), "missing lives")
            for (slot, method), data in zip(obj.lives, state["lives"]):
                check()
                obj.lives[slot, method] = Life.restore(data, spec, slot, method, make, check)
            obj.rows = copy.deepcopy(state["rows"])
            obj.stages = copy.deepcopy(state["stages"])
            obj.probe = copy.deepcopy(state["probe"])
            obj._validate_schedule()
            if state["probe_env"] is not None:
                require(obj.mode == "probe" and obj.probe is not None, "unexpected probe environment")
                i, _, _ = obj.tasks[obj.task]
                layout = layouts(obj.schedule[i][0])[obj.layout]
                obj.probe_env = Cursor.restore_at(state["probe_env"], layout, spec["horizon"], make, check)
                require(obj.probe_env.phase == "active" and obj.probe_env.steps == obj.probe["steps"],
                        "probe cursor mismatch")
                _, slot, _ = obj.tasks[obj.task]
                seed = old.probe_seed(spec, slot, layout, obj.probe["episode"])
                require(obj.probe_env._state["seed"] == seed, "probe seed mismatch")
                obj.probe_rng = restore_rng(state["probe_rng"])
            else:
                require(state["probe_rng"] is None, "unexpected probe RNG")
                require(obj.probe is None or obj.probe["steps"] == 0, "missing active probe environment")
            require(obj.budget_used == state["budget_used"], "action budget mismatch")
            return obj
        except BaseException:
            obj.close()
            raise

    def _validate_schedule(self):
        i = len(self.schedule) if self.complete else self.tasks[self.task][0]
        require(type(self.stages) is list and len(self.stages) == i, "stage count mismatch")
        for j, record in enumerate(self.stages):
            fields(record, "payload sha256")
            data = record["payload"]
            require(record["sha256"] == sha(canonical(data)) and
                    (data["phase"], data["own_actions_in_phase"]) == self.schedule[j], "stage digest mismatch")
            require(len(data["lives"]) == len(self.spec["life_ids"]), "missing stage lives")
            validate_rows(data["lives"], self.spec, *self.schedule[j])
        expected = {k: [None, 0, 0] for k in self.lives}
        for ti, (stage, slot, method) in enumerate(self.tasks[:self.task + 1]):
            phase, target = self.schedule[stage]
            if phase == "return":
                continue
            p = 0 if phase == "empty" else 1
            e = expected[slot, method]
            if e[0] != p:
                e[0], e[1] = p, 0
            if ti < self.task or self.mode == "probe":
                e[2] += target - e[1]
                e[1] = target
            else:
                life = self.lives[slot, method]
                require(e[1] <= life.steps <= target, "invalid training progress")
                e[2] += life.steps - e[1]
                e[1] = life.steps
        for k, (phase, steps, total) in expected.items():
            life = self.lives[k]
            require((life.phase, life.steps, life.total_steps) == (phase, steps, total),
                    "life schedule mismatch")
        require(type(self.rows) is list and len(self.rows) <= len(self.spec["life_ids"]), "invalid rows")
        if self.complete:
            require(not self.rows and self.probe is None and self.mode == "complete", "invalid completion")
        else:
            phase = self.schedule[i][0]
            require(self.layout < len(layouts(phase)), "invalid layout cursor")
            if self.mode == "train":
                require(self.layout == 0 and self.probe is None, "unexpected probe")
            _, slot, method = self.tasks[self.task]
            require(len(self.rows) == slot + 1, "incomplete current rows")
            current = {}
            first = self.task
            while first > 0 and self.tasks[first - 1][0] == i:
                first -= 1
            for _, s, m in self.tasks[first:self.task + int(self.mode == "probe")]:
                current.setdefault(s, []).append(m)
            validate_rows(self.rows, self.spec, *self.schedule[i], completed=current)
            for _, s, m in self.tasks[first:self.task]:
                require(set(self.rows[s][m]["probes"]) == set(layouts(phase)), "unfinished task")
            if self.mode == "probe":
                require(set(self.rows[slot][method]["probes"]) == set(layouts(phase)[:self.layout]),
                        "probe layout cursor mismatch")
        counts = sum(self._prior_probe_counts())
        if self.probe is not None:
            require(self.mode == "probe", "probe outside evaluation")
            p = self.probe
            fields(p, "stats entropy images episode steps reward")
            integer(p["episode"], 0, self.spec["probe_episodes"] - 1)
            integer(p["steps"], 0, self.spec["horizon"])
            number(p["entropy"], 0, self.spec["probe_episodes"] * self.spec["horizon"] * 2)
            number(p["reward"], -p["steps"], p["steps"])
            require(type(p["images"]) is list and len(p["images"]) == p["episode"] + int(p["steps"] > 0),
                    "invalid probe images")
            for h in p["images"]:
                hash_string(h)
            n = sum(p["stats"]["actions"])
            validate_stats(p["stats"], n, self.spec["horizon"])
            require(p["stats"]["episodes"] == p["episode"] and
                    n == p["stats"]["completed_steps"] + p["steps"], "probe accounting mismatch")
            counts += n
        require(counts == self.evaluation_steps, "evaluation budget mismatch")

    def close(self):
        for life in self.lives.values():
            life.close()
        if self.probe_env:
            self.probe_env.close()
