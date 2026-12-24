"""Parity against the unmodified production implementation."""
import math
import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from mixture import SparseMixture
from digital_seed.local_mixture import LocalMixture


class Parity(unittest.TestCase):
    def compare(self, a, b):
        if isinstance(a, dict):
            self.assertEqual(set(a), set(b))
            for k in a:
                self.compare(a[k], b[k])
        elif isinstance(a, (list, tuple)):
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self.compare(x, y)
        elif isinstance(a, float):
            self.assertTrue(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12), (a, b))
        else:
            self.assertEqual(a, b)

    def test_parity(self):
        rng = random.Random(72999)
        old, new = LocalMixture(), SparseMixture(9, 3)
        for _ in range(1000):
            x, y, z1, z2 = rng.randrange(9), rng.randrange(3), rng.randrange(3), rng.randrange(3)
            p = old.predict(SimpleNamespace(a=x//3, b=x%3, z1=z1, z2=z2))
            new.predict(x, z1, z2)
            self.compare(p, [new.probability(i) for i in range(3)])
            self.assertEqual(max(range(3), key=p.__getitem__), new.prediction())
            old.feedback(y)
            new.feedback(y)
            self.compare(old.state(), new.dense_state())


if __name__ == "__main__":
    unittest.main()
