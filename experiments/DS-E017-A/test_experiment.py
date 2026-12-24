import importlib.util
from pathlib import Path
import unittest
import numpy as np

p = Path(__file__).with_name("run.py")
spec = importlib.util.spec_from_file_location("pixel_lesson", p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

class Tests(unittest.TestCase):
    def test_sensor(self):
        p = m.render(np.random.default_rng(1), 0)
        self.assertEqual(m.sensor(p).shape, (48,))
        self.assertTrue(np.all(abs(m.sensor(p)) <= 1))
        with self.assertRaises(ValueError):
            m.sensor(dict(p, width=3))

    def test_feedback_and_restore(self):
        model = m.Learner("temporal")
        p = m.render(np.random.default_rng(2), 0)
        model.observe(p)
        self.assertIsNone(model.respond(1))
        model.feedback("arbitrary")
        clone = m.Learner.restore(model.snapshot())
        self.assertEqual(clone.snapshot(), model.snapshot())
        self.assertEqual(clone.respond(0), "arbitrary")
        self.assertIsNone(clone.respond(-1))

    def test_pair_and_shuffle(self):
        a = m.Learner("temporal")
        m.pretrain(a, m.DEV, "warm")
        b = m.Learner("shuffled")
        m.pretrain(b, m.DEV, "warm")
        self.assertEqual(a.n, 128)
        np.testing.assert_allclose(a.cov, b.cov, atol=1e-10)
        self.assertFalse(np.allclose(a.cross, b.cross))

if __name__ == "__main__":
    unittest.main()
