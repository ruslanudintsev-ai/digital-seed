import unittest

import run
import numpy as np


class Checks(unittest.TestCase):
    def test_split(self):
        self.assertFalse(set(run.DEV) & set(run.TEST))
        self.assertEqual(run.BUDGETS, (0, 60, 240))
        self.assertEqual(len(set(run.LABELS.tolist())), 10)

    def test_statistics_continue(self):
        f = np.random.default_rng(7).normal(size=(100, 144))
        a, b = run.Projector(), run.Projector()
        a.update(f)
        b.update(f[:60])
        b.update(f[60:])
        self.assertEqual(b.n, 100)
        np.testing.assert_allclose(a.sum, b.sum, atol=1e-12)
        np.testing.assert_allclose(a.xx, b.xx, atol=1e-12)
        np.testing.assert_allclose(a.dd, b.dd, atol=1e-12)

    def test_rank_failure(self):
        with self.assertRaisesRegex(RuntimeError, "rank"):
            run.Projector().update(np.zeros((60, 144)))

    def test_auc_ties(self):
        self.assertEqual(run.auc(np.array([1, 2]), np.array([1, 1])), .75)

    def test_known_labels(self):
        self.assertEqual(run.known_labels(3), {0, 1, 2, 4, 5, 6})
        self.assertEqual(run.known_labels(4, True), {0, 1, 2, 3})


if __name__ == "__main__":
    unittest.main()
