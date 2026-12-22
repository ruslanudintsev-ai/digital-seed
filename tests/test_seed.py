import tempfile
import unittest
from pathlib import Path
from digital_seed.learner import Seed
from digital_seed.session import apply, digest, load, new_state, rebuild, save


class TestSeed(unittest.TestCase):
    def test_blank_and_explicit_learning(self):
        seed = Seed()
        self.assertIsNone(seed.predict("x").text)
        seed.learn("x", "y")
        self.assertEqual(seed.predict("x").text, "y")
        self.assertIsNone(seed.predict("z").text)

    def test_prediction_before_feedback_and_replay(self):
        state = new_state()
        self.assertIsNone(apply(state, observation="a")["text"])
        apply(state, feedback="b")
        self.assertEqual(apply(state, observation="a")["text"], "b")
        before = digest(state)
        self.assertEqual(rebuild(state)[0].predict("a").text, "b")
        self.assertEqual(digest(state), before)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "state.json"
            save(p, state)
            self.assertEqual(digest(load(p)), before)

    def test_no_feedback_without_observation(self):
        with self.assertRaises(ValueError):
            apply(new_state(), feedback="b")

    def test_bounded_memory(self):
        seed = Seed()
        for i in range(1100):
            seed.learn(str(i), "q")
        self.assertEqual(len(seed.memory), 1024)
        self.assertIsNone(seed.predict("0").text)

    def test_observation_cannot_be_execute_command(self):
        state = new_state()
        self.assertIsNone(apply(state, observation="{'feedback':'abc'}")["text"])
        self.assertEqual(len(rebuild(state)[0].memory), 0)

    def test_limits(self):
        with self.assertRaises(ValueError):
            Seed().predict("x" * 513)
