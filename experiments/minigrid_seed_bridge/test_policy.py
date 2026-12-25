"""Synthetic interface and arithmetic fixtures only. No MiniGrid worlds."""
import random
import unittest
from types import SimpleNamespace

import numpy as np

from .policy import ACTIONS, DECAY, FEATURES, RATE, SHAPE, PixelEligibilityPolicy, features
from .bridge import advance


class PolicyFixtures(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros(SHAPE, dtype=np.uint8)
        self.other = self.image.copy()
        self.other[0:7, 0:7, 0] = 255

    def test_features_are_bounded_and_sensitive_to_pixels(self):
        x, y = features(self.image), features(self.other)
        self.assertEqual(x.shape, (FEATURES,))
        self.assertAlmostEqual(float(x @ x), 1.0)
        self.assertFalse(np.array_equal(x, y))
        for bad in (self.image.astype(float), self.image[:, :, 0], None):
            with self.assertRaises(ValueError):
                features(bad)

    def test_terminal_modulation_and_trace(self):
        p = PixelEligibilityPolicy(5)
        a = p.act(self.image)
        first = p._pending[1].copy()
        p.observe(a, 0.0, self.other, False, False)
        np.testing.assert_array_equal(p.weights, 0)
        b = p.act(self.other)
        second = p._pending[1].copy()
        p.observe(b, 1.0, self.image, True, False)
        np.testing.assert_allclose(p.weights, RATE * (DECAY * first + second))
        np.testing.assert_array_equal(p.trace, 0)
        self.assertEqual((p.episodes, p.updates, p.episode_steps), (1, 1, 0))
        self.assertAlmostEqual(p.baseline, 0.05)

    def test_episode_continuity_and_seeded_actions(self):
        a, b = PixelEligibilityPolicy(7), PixelEligibilityPolicy(7)
        expected_rng = random.Random(7)
        for _ in range(3):
            for p in (a, b):
                action = p.act(self.image)
                p.observe(action, 1.0, self.other, False, True)
            expected_rng.random()
            np.testing.assert_array_equal(a.weights, b.weights)
            self.assertEqual(a.rng.getstate(), expected_rng.getstate())
        self.assertEqual(a.episodes, 3)
        self.assertTrue(np.any(a.weights))
        self.assertEqual(a.weights.shape, (ACTIONS, FEATURES))

    def test_invalid_lifecycle_and_no_partial_update(self):
        p = PixelEligibilityPolicy(0)
        with self.assertRaises(RuntimeError):
            p.observe(0, 0.0, self.image, True, False)
        a = p.act(self.image)
        with self.assertRaises(RuntimeError):
            p.act(self.image)
        for args in (((a + 1) % ACTIONS, 0.0, self.image, True, False),
                     (a, float("nan"), self.image, True, False),
                     (a, 0.0, self.image[:, :, 0], True, False),
                     (a, 0.0, self.image, 1, False)):
            with self.assertRaises(ValueError):
                p.observe(*args)
        self.assertEqual(p.episodes, 0)
        p.observe(a, 0.0, self.image, True, False)

    def test_bridge_uses_only_transition_fields(self):
        class Fixture:
            def step(inner, action):
                self.assertTrue(0 <= action < ACTIONS)
                return SimpleNamespace(observation=self.other, reward=1.0,
                                       terminated=True, truncated=False)

        policy = PixelEligibilityPolicy(9)
        transition = advance(Fixture(), policy, self.image)
        self.assertIs(transition.observation, self.other)
        self.assertEqual(policy.episodes, 1)
        state = policy.rng.getstate()
        self.assertAlmostEqual(float(policy.probabilities(self.image).sum()), 1.0)
        self.assertEqual(policy.rng.getstate(), state)


if __name__ == "__main__":
    unittest.main()
