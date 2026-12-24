"""Targeted checks for the diagnostic experiment only."""
import importlib.util
import sys
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location('e014e', Path(__file__).with_name('experiment.py'))
e = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = e
spec.loader.exec_module(e)


class DiagnosticTests(unittest.TestCase):
    def test_dev_structure(self):
        e.sanity()

    def test_matched_target_and_independent_source(self):
        prior, train, probes = e.shared(e.DEV[0], False)
        other_prior, other_train, other_probes = e.shared(e.DEV[0], True)
        self.assertEqual(train, other_train)
        self.assertEqual(probes, other_probes)
        self.assertEqual([t.obs for t in prior], [t.obs for t in other_prior])
        self.assertNotEqual([t.mode for t in prior], [t.mode for t in other_prior])

    def test_observation_boundary(self):
        self.assertEqual(tuple(e.d.worlds.Observation.__slots__), ('a', 'b', 'z1', 'z2'))
        for name in e.DIAGNOSTIC:
            model = e.d.factory(name)
            obs = e.d.worlds.Observation(0, 1, 2, 0)
            p = model.predict(obs)
            self.assertAlmostEqual(sum(p), 1)
            e.d.finish(model, obs, 2, True)
            p = model.predict(obs)
            self.assertTrue(all(0 <= x <= 1 for x in p))
            e.d.finish(model, obs, None, False)


if __name__ == '__main__':
    unittest.main()
