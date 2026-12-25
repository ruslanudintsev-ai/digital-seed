"""Synthetic engineering fixtures only. No registered experiment seed schedules."""
import copy
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.minigrid_seed_bridge.policy import PixelEligibilityPolicy, SHAPE
from . import storage
from .codec import canonical, parse, policy_state, restore_policy, sha
from .environment import EnvironmentCursor
from .runner_state import Runner


def fixture_spec():
    return {"lives": [
        {"id": "fixture-a", "environment": "empty", "horizon": 4,
         "method": "eligibility", "seed": 4000000101},
        {"id": "fixture-b", "environment": "doorkey", "horizon": 6,
         "method": "random", "seed": 4000000102}],
        "targets": [7, 13], "budget": 200,
        "probes": [{"environment": "empty", "horizon": 4},
                   {"environment": "doorkey", "horizon": 6}],
        "driver_seed": 4000000103, "evaluator_seed": 4000000104,
        "parameters": {"purpose": "synthetic checkpoint engineering fixture"}}


def tick(runner):
    """A deterministic sample driver. Its progress is entirely in the runner."""
    c = runner.cursor
    if c["phase"] == "complete":
        return None
    if c["phase"] == "train":
        life = runner.lives[c["life_index"]]
        if life.stats["steps"] == runner.spec["targets"][c["stage_index"]]:
            runner.finish_training()
            return ["phase", "evaluate"]
        if life.env.phase in ("idle", "ended"):
            runner.start_training_episode(4000000000 + runner.driver_rng.randrange(100000))
        action, tr = runner.advance_life()
    elif c["phase"] == "evaluate":
        if runner.evaluation is not None and runner.evaluation.phase == "ended":
            runner.finish_evaluation_episode()
            return ["probe-finished"]
        if c["probe_index"] == len(runner.spec["probes"]):
            runner.finish_life()
            return ["life-finished"]
        if runner.evaluation is None:
            runner.start_evaluation(4000000000 + runner.driver_rng.randrange(100000))
        action, tr = runner.evaluate_step()
        scratch = runner.scratch
        scratch["probe_steps"] = scratch.get("probe_steps", 0) + 1
        scratch["probe_reward"] = scratch.get("probe_reward", 0.0) + tr.reward
        scratch["probe_wins"] = scratch.get("probe_wins", 0) + int(tr.outcome == "success")
    else:
        runner.commit_stage(copy.deepcopy(runner.scratch))
        return ["committed"]
    return [action, tr.reward, tr.terminated, tr.truncated, tr.outcome, sha(tr.observation.tobytes())]


def finish(runner):
    events = []
    for _ in range(300):
        event = tick(runner)
        if event is None:
            return {"events": sha(canonical(events)), "state": sha(canonical(runner.state()))}
        events.append(event)
    raise AssertionError("fixture exceeded bound")


def worker(directory):
    runner = storage.load(directory, fixture_spec())
    try:
        print(canonical(finish(runner)).decode())
    finally:
        runner.close()


def policy_future(policy):
    image = np.zeros(SHAPE, dtype=np.uint8)
    events = []
    for i in range(5):
        action = policy.act(image)
        policy.observe(action, 0.2, image, i % 2 == 0, False)
        events.append([action, sha(canonical(policy_state(policy)))])
    return events


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name) / "local-state"
        self.runner = Runner(fixture_spec())
        self.addCleanup(self.runner.close)

    def advance_to_partial(self):
        for _ in range(6):
            tick(self.runner)
        life = self.runner.lives[0]
        self.assertEqual(life.stats["steps"], 6)
        self.assertEqual(life.policy.episode_steps, 2)
        self.assertTrue(life.policy.trace.any())

    def compare_process(self):
        storage.save(self.runner, self.directory)
        completed = subprocess.run([sys.executable, "-B", "-m",
                                    "experiments.minigrid_life_checkpoint.test_checkpoint",
                                    "--worker", str(self.directory)], capture_output=True, text=True,
                                   check=True, timeout=90)
        self.assertEqual(parse(completed.stdout), finish(self.runner))

    def test_partial_training_new_process(self):
        self.advance_to_partial()
        self.compare_process()

    def test_partial_evaluation_new_process(self):
        for _ in range(40):
            tick(self.runner)
            if (self.runner.evaluation is not None and self.runner.evaluation.phase == "active"
                    and self.runner.evaluation.steps == 2):
                break
        else:
            self.fail("no partial evaluation")
        self.compare_process()

    def test_policy_nonzero_state_and_pending(self):
        p = PixelEligibilityPolicy(4000000201)
        image = np.zeros(SHAPE, dtype=np.uint8)
        action = p.act(image)
        with self.assertRaises(ValueError):
            policy_state(p)
        p.observe(action, 0.75, image, True, False)
        self.assertTrue(p.weights.any())
        action = p.act(image)
        p.observe(action, 0.1, image, False, False)
        q = restore_policy(policy_state(p))
        self.assertEqual(policy_state(p), policy_state(q))
        # The saved fixture has nonzero weights, baseline, trace and return.
        path = Path(self.temp.name) / "synthetic-policy.json"
        path.write_bytes(canonical(policy_state(p)))
        completed = subprocess.run([sys.executable, "-B", "-m",
                                    "experiments.minigrid_life_checkpoint.test_checkpoint",
                                    "--policy-worker", str(path)], capture_output=True, text=True,
                                   check=True, timeout=30)
        expected = policy_future(p)
        self.assertEqual(parse(completed.stdout), expected)
        self.assertEqual(policy_future(q), expected)
        self.assertEqual(policy_state(p), policy_state(q))

    def test_environment_replay_both_worlds_and_terminal(self):
        for name in ("empty", "doorkey"):
            cursor = EnvironmentCursor(name, 3)
            self.addCleanup(cursor.close)
            cursor.reset(4000000301)
            for action in (0, 1, 2):
                cursor.step(action)
                restored = EnvironmentCursor.restore(cursor.state(), name, 3)
                self.assertEqual(restored.state(), cursor.state())
                restored.close()
            self.assertEqual(cursor.phase, "ended")

    def test_corruption_and_identity(self):
        self.advance_to_partial()
        storage.save(self.runner, self.directory)
        target = self.directory / "checkpoint.json"
        original = target.read_bytes()
        for raw in (b"{", original[:100], b'{"x":1,"x":2}', b'{"x":NaN}'):
            target.write_bytes(raw)
            with self.assertRaises(ValueError):
                storage.load(self.directory, fixture_spec())
        for mutate in (
            lambda x: x["state"]["lives"][0]["policy"]["weights"][0].__setitem__(0, float("nan")),
            lambda x: x["state"]["lives"][0]["policy"].pop("trace"),
            lambda x: x["state"]["lives"][0]["policy"].__setitem__("pending", 1),
            lambda x: x["state"]["lives"][0]["environment"]["journal"].__setitem__("digest", "0"*64),
            lambda x: x["state"]["lives"][0]["environment"].__setitem__("image", "A"*12544),
            lambda x: x["state"]["lives"][0]["environment"]["journal"].__setitem__("terminated", True),
            lambda x: x["state"]["lives"].pop(),
            lambda x: x["state"]["cursor"].__setitem__("stage_index", 2),
            lambda x: x.__setitem__("lock_sha256", "0"*64),
            lambda x: x["state"]["driver_rng"][1].pop(),
        ):
            obj = parse(original)
            mutate(obj)
            obj.pop("sha256")
            try:
                obj["sha256"] = sha(canonical(obj))
                raw = canonical(obj)
            except ValueError:
                raw = __import__("json").dumps(obj).encode()
            target.write_bytes(raw)
            with self.assertRaises(ValueError):
                storage.load(self.directory, fixture_spec())
        target.write_bytes(original)
        spec = fixture_spec()
        spec["parameters"]["different"] = True
        with self.assertRaises(ValueError):
            storage.load(self.directory, spec)

    def test_atomic_failure_and_explicit_previous(self):
        self.advance_to_partial()
        storage.save(self.runner, self.directory)
        target = self.directory / "checkpoint.json"
        original = target.read_bytes()
        tick(self.runner)
        replace = os.replace

        def fail_target(src, dst):
            if Path(dst).name == "checkpoint.json":
                raise OSError("injected replace failure")
            return replace(src, dst)

        with patch("digital_seed.lifelong.os.replace", side_effect=fail_target):
            with self.assertRaises(OSError):
                storage.save(self.runner, self.directory)
        self.assertEqual(target.read_bytes(), original)
        self.assertEqual((self.directory / "checkpoint.previous.json").read_bytes(), original)
        self.assertFalse(list(self.directory.glob(".pending-*")))
        storage.save(self.runner, self.directory)
        target.write_bytes(b"truncated")
        with self.assertRaises(ValueError):
            storage.load(self.directory, fixture_spec())
        with self.assertRaises(ValueError):
            storage.save(self.runner, self.directory)
        previous = storage.load(self.directory, fixture_spec(), previous=True)
        try:
            self.assertEqual(previous.lives[0].stats["steps"], 6)
        finally:
            previous.close()

    def test_fsync_failure_and_budget(self):
        self.advance_to_partial()
        storage.save(self.runner, self.directory)
        original = (self.directory / "checkpoint.json").read_bytes()
        tick(self.runner)
        with patch("digital_seed.lifelong.os.fsync", side_effect=OSError("injected fsync failure")):
            with self.assertRaises(OSError):
                storage.save(self.runner, self.directory)
        self.assertEqual((self.directory / "checkpoint.json").read_bytes(), original)
        self.assertFalse(list(self.directory.glob(".pending-*")))
        with patch("experiments.minigrid_eligibility_v2.runtime.process_usage",
                   return_value=(0, 513 * 1024**2)):
            with self.assertRaises(ValueError):
                storage.save(self.runner, self.directory)

    def test_stage_digest_and_accounting(self):
        finish(self.runner)
        state = self.runner.state()
        state["stages"][0]["payload"]["changed"] = True
        with self.assertRaises(ValueError):
            Runner.restore(state, fixture_spec())
        state = self.runner.state()
        state["cursor"]["evaluation_steps"] += 1
        state["budget_used"] += 1
        # A bounded count can still be plausible without the historical probe results.
        state["budget_used"] += 1000
        state["cursor"]["evaluation_steps"] += 1000
        with self.assertRaises(ValueError):
            Runner.restore(state, fixture_spec())

    def test_path_and_writer_lock(self):
        with self.assertRaises(ValueError):
            storage.save(self.runner, storage.ROOT / "forbidden-checkpoint-test")
        storage.save(self.runner, self.directory)
        restored = storage.load(self.directory)
        try:
            self.assertEqual(restored.spec, fixture_spec())
        finally:
            restored.close()
        with storage.writer_lock(self.directory):
            with self.assertRaises(OSError):
                storage.load(self.directory, fixture_spec())


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        worker(sys.argv[2])
    elif len(sys.argv) == 3 and sys.argv[1] == "--policy-worker":
        policy = restore_policy(parse(Path(sys.argv[2]).read_bytes()))
        print(canonical(policy_future(policy)).decode())
    else:
        unittest.main()
