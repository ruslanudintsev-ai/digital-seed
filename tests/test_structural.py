import unittest
import numpy as np
from digital_seed.structural import *
class StructuralTests(unittest.TestCase):
    def test_budget_and_fixed(self):
        r=np.random.default_rng(1);l=RewireLayer(16,14,r,'rewire');pre=np.zeros((100,16),np.float32);pre[:,0:4]=1
        post=np.ones((100,14),np.float32)
        for _ in range(40):
            l.learn(pre,post);self.assertTrue(np.all(l.mask.sum(axis=1)==8));self.assertTrue(np.all(l.w[~l.mask]==0));self.assertTrue(np.allclose(l.w.sum(axis=1),1));self.assertEqual(l.births,l.deaths)
        self.assertGreater(l.births,0)
