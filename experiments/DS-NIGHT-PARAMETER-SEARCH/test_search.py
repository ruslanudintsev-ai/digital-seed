"""Small synthetic checks; no registered DEV or validation worlds."""
import importlib.util
from pathlib import Path
import sys
import unittest
import numpy as np
import model as m
import run as r

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("original", ROOT/"experiments/DS-E016-B/run.py")
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)


class SearchTests(unittest.TestCase):
    def test_original_equivalence(self):
        rng = np.random.default_rng(789)
        a = m.Learner(m.BASE)
        b = original.Learner("temporal")
        for i in range(75):
            x, y = rng.normal(size=(2, m.D))
            label = int(rng.integers(4)) if i % 3 else None
            a.observe(x, y, label)
            b.observe_pair(x, y, label)
            if i > 0:
                np.testing.assert_allclose(a.basis @ a.basis.T, b.basis @ b.basis.T,
                                           atol=1e-9, rtol=1e-9)
                q = rng.normal(size=(5, m.D))
                self.assertEqual(a.predict(q).tolist(), [b.predict(x) for x in q])

    def test_no_label_no_memory(self):
        for method in ("temporal", "raw_nn", "raw_ridge", "temporal_ridge"):
            model = m.Learner((3,.01,4,0,32,method))
            for i in range(9):
                model.observe(np.ones(m.D)*i, np.ones(m.D))
            self.assertEqual(model.n, 0)
            self.assertEqual(model.predict(np.ones((2,m.D))).tolist(), [-1,-1])

    def test_plan_limits(self):
        self.assertEqual(len(r.stage1()), len(set(r.stage1())))
        self.assertTrue(all(c[3] in r.BUDGETS for c in r.stage1()))
        self.assertEqual(set(m.DEV) & set(m.VALID), set())


if __name__ == "__main__":
    unittest.main()
