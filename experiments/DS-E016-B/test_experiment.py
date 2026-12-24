"""Unit checks on development-only worlds; no held-out seeds."""
import importlib.util
from pathlib import Path
import unittest

p = Path(__file__).with_name("run.py")
spec = importlib.util.spec_from_file_location("ds_e016b", p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class ExperimentTests(unittest.TestCase):
    def test_checkpoint_continuation_all_methods(self):
        stream = m.World(m.DEV).stream()
        for method in m.METHODS:
            with self.subTest(method=method):
                learner = m.Learner(method)
                for pair in stream[0][:20]:
                    learner.observe_pair(*pair)
                pair, label = stream[1][0][0][0]
                learner.observe_pair(*pair, label)
                restored = m.Learner.restore(learner.state())
                self.assertEqual(learner.state(), restored.state())
                for pair, label in stream[1][0][1][:3]:
                    self.assertEqual(learner.observe_pair(*pair, label),
                                     restored.observe_pair(*pair, label))
                self.assertEqual(learner.state(), restored.state())

    def test_no_feedback_no_examples_and_probes_do_not_train(self):
        stream = m.World(m.DEV).stream()
        model = m.Learner("temporal")
        for pair in stream[0][:20]:
            model.observe_pair(*pair)
        self.assertFalse(model.examples)
        before = model.state()
        m.score(model, stream[2][2])
        self.assertEqual(before, model.state())

    def test_stream_and_outcome_budget(self):
        passive, groups, probes = m.World(m.DEV).stream()
        self.assertEqual(len(passive), 256)
        self.assertEqual([sum(map(len, g)) for g in groups], [32, 32, 32])
        labels = [set(y for rows in g for _, y in rows) for g in groups]
        self.assertEqual([len(s) for s in labels], [8, 8, 8])
        self.assertFalse(labels[0] & labels[1] or labels[1] & labels[2] or labels[0] & labels[2])
        self.assertEqual([len(p) for p in probes], [64, 64, 64])

    def test_temporal_update_uses_pairs_not_outcomes(self):
        stream = m.World(m.DEV).stream()
        a, b = m.Learner("temporal"), m.Learner("temporal")
        pair = stream[0][0]
        a.observe_pair(*pair, 10)
        b.observe_pair(*pair, 11)
        self.assertTrue(m.np.array_equal(a.stat, b.stat))
        self.assertNotEqual(a.examples[0][1], b.examples[0][1])


if __name__ == "__main__":
    unittest.main()
