"""Deterministic engineering checks; evaluator fixtures never enter the agent."""
import json
import subprocess
import sys
import unittest

import numpy as np
from minigrid.core.world_object import Ball

from experiments.minigrid_preparation.adapter import MiniGridAdapter, OBS_SHAPE, pixels
from experiments.minigrid_preparation.smoke import RandomNonlearningAgent, run_smoke


class AdapterTests(unittest.TestCase):
    def make_env(self, name, limit=None):
        env = MiniGridAdapter(name, limit)
        self.addCleanup(env.close)
        return env

    def test_pixel_boundary_and_copy(self):
        source = np.zeros(OBS_SHAPE, dtype=np.uint8)
        result = pixels({"image": source, "mission": "secret", "direction": 3, "other": 42})
        source[:] = 255
        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(result.shape, OBS_SHAPE)
        self.assertEqual(result.dtype, np.uint8)
        self.assertFalse(result.flags.writeable)
        self.assertFalse(result.any())
        for image in (np.zeros((7, 7, 3), dtype=np.uint8), np.zeros(OBS_SHAPE)):
            with self.assertRaises(ValueError):
                pixels({"image": image})

    def test_seeded_reset_and_trace(self):
        for name in ("empty", "doorkey"):
            with self.subTest(name=name):
                env = self.make_env(name, 4)
                agent = RandomNonlearningAgent(19)
                first = run_smoke(env, agent, 19, 12)
                second = run_smoke(env, RandomNonlearningAgent(19), 19, 12)
                self.assertEqual(first, second)
                self.assertEqual(first["episodes_started"], 3)
                a = env.reset(19)
                b = env.reset(19)
                np.testing.assert_array_equal(a, b)

    def test_doorkey_seed_variation(self):
        env = self.make_env("doorkey")
        frames = {env.reset(seed).tobytes() for seed in range(8)}
        self.assertGreater(len(frames), 1)

    def test_occluded_world_change_is_not_observed(self):
        env = self.make_env("doorkey")
        before = env.reset(7)
        # Evaluator-only fixture. The goal is behind the locked dividing wall.
        world = env._env.unwrapped
        self.assertEqual(world.grid.get(3, 3).type, "goal")
        world.grid.set(3, 3, Ball("red"))
        after = pixels(env._env.observation({}))
        np.testing.assert_array_equal(before, after)

    def test_success_and_timeout(self):
        env = self.make_env("empty")
        env.reset(1)
        # Evaluator fixture for the fixed upstream Empty-5x5 layout.
        for action in (2, 2, 1, 2, 2):
            transition = env.step(action)
        self.assertTrue(transition.terminated)
        self.assertFalse(transition.truncated)
        self.assertEqual(transition.outcome, "success")
        self.assertGreater(transition.reward, 0)
        with self.assertRaises(RuntimeError):
            env.step(0)
        timed = self.make_env("doorkey", 2)
        timed.reset(1)
        self.assertFalse(timed.step(0).done)
        end = timed.step(0)
        self.assertTrue(end.truncated)
        self.assertEqual((end.outcome, end.reward), ("timeout", 0.0))
        with self.assertRaises(RuntimeError):
            timed.step(0)

    def test_reset_does_not_touch_agent(self):
        class StatefulProbe:
            def __init__(self):
                self.calls = 0

            def act(self, observation):
                self.calls += 1
                return 0

            def reset(self):
                raise AssertionError("Learner reset is forbidden")

        env = self.make_env("empty", 2)
        agent = StatefulProbe()
        env.reset(3)
        self.assertEqual(agent.calls, 0)
        run_smoke(env, agent, 3, 5)
        self.assertEqual(agent.calls, 5)
        env.reset(4)
        self.assertEqual(agent.calls, 5)

    def test_invalid_inputs_and_lifecycle(self):
        with self.assertRaises(ValueError):
            MiniGridAdapter("other")
        with self.assertRaises(ValueError):
            MiniGridAdapter("empty", 0)
        env = self.make_env("empty")
        with self.assertRaises(RuntimeError):
            env.step(0)
        for seed in (-1, True, 2**32):
            with self.assertRaises(ValueError):
                env.reset(seed)
        env.reset(0)
        for action in (-1, 7, True, 1.0, "2"):
            with self.assertRaises(ValueError):
                env.step(action)
        for steps in (0, 65, True):
            with self.assertRaises(ValueError):
                run_smoke(env, RandomNonlearningAgent(0), 0, steps)

    def test_cli_entry_point(self):
        for name in ("empty", "doorkey"):
            command = [sys.executable, "-m", "experiments.minigrid_preparation.smoke",
                       "--env", name, "--seed", "7", "--steps", "12", "--episode-limit", "4"]
            first = subprocess.run(command, check=True, capture_output=True, text=True, timeout=30)
            second = subprocess.run(command, check=True, capture_output=True, text=True, timeout=30)
            self.assertEqual(first.stdout, second.stdout)
            row = json.loads(first.stdout)
            self.assertEqual(row["environment"], name)
            self.assertEqual(row["observation_shape"], [56, 56, 3])
            self.assertEqual(row["agent"], "random-nonlearning")
            self.assertEqual(row["episodes_started"], 3)


if __name__ == "__main__":
    unittest.main()
