from pathlib import Path
import pickle
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1] / "experiments" / "DS-LIFE003"
sys.path.insert(0, str(ROOT))
from learners import Q, Model
from world import World, Stream
from run import Session, restart_check, validate_world, rss_peak


class InteractiveTests(unittest.TestCase):
    def test_world_and_cycles(self):
        for seed in (11, 12, 13):
            validate_world(seed)
            w = World(seed)
            s = Stream(w, "C", seed, "test")
            self.assertEqual(set(s.next() for _ in range(16)), set(w.starts["C"]))
            self.assertEqual(set(s.next() for _ in range(16)), set(w.starts["C"]))

    def test_delayed_planning(self):
        model = Model(1)
        model.observe(10, 0, 0, 20)
        model.observe(10, 1, 0, 21)
        model.observe(20, 0, 1, None)
        model.observe(21, 0, 0, None)
        self.assertEqual(model.values(10), (0.95, 0.0))
        model.nearest = True
        self.assertEqual(model.values(10), (0.0, 0.0))

    def test_q_bootstrap_and_terminal(self):
        q = Q(1)
        q.observe(20, 1, 1, None)
        q.observe(10, 0, 0, 20)
        self.assertAlmostEqual(q.values(20)[1], .2)
        self.assertAlmostEqual(q.values(10)[0], .2 * .95 * .2)

    def test_frozen_and_restart(self):
        s = Session(Q(1), World(2), 3)
        s.begin("A", "test")
        before = pickle.dumps(s.policy.table)
        s.step(False)
        self.assertEqual(before, pickle.dumps(s.policy.table))
        restart_check()
        self.assertGreater(rss_peak(), 0)


if __name__ == "__main__":
    unittest.main()
