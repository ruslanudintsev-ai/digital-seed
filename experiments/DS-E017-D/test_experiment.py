import unittest
import run


class Checks(unittest.TestCase):
    def test_seeds(self):
        self.assertFalse(set(run.DEV) & set(run.TEST))

    def test_metric(self):
        import numpy as np
        self.assertEqual(run.balanced(np.array([0, 0, 1, 1]),
                                      np.array([0, -1, 1, -1])), .5)

    def test_alignment(self):
        import numpy as np
        a = run.frame(np.random.default_rng(19), 0, 10, 21)
        b = run.align(a)
        self.assertEqual(b.shape, (32, 32))
        self.assertLess(b[16, 16], 100)
