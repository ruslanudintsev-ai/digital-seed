import unittest
import run as r
import numpy as np

class Checks(unittest.TestCase):
    def test_seeds(self):
        self.assertFalse(set(r.DEV)&set(r.TEST))
    def test_trajectory_distance(self):
        p,d,t,g=r.choose(np.array([[0.],[2.]]), [0,1], np.array([[.1],[.2],[.1],[.2]]), 1)
        self.assertEqual(p[0],0)
        self.assertGreater(g,0)
    def test_continuation(self):
        x=np.random.default_rng(1).normal(size=(80,144))
        a,b=r.e.Projector(),r.e.Projector()
        a.update(x)
        b.update(x[:40])
        b.update(x[40:])
        np.testing.assert_allclose(a.dd,b.dd,atol=1e-12)
        self.assertEqual(b.n,80)

if __name__=="__main__":
    unittest.main()
