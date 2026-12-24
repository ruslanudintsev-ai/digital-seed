import unittest
import numpy as np
from digital_seed.context_stability import Stable
from digital_seed.context_coverage import Covered
class StabilityTests(unittest.TestCase):
    def test_baseline_parity(self):
        a,b=Stable(1,'threshold'),Covered(1,'threshold')
        for seq in ([(0,1),(40,2),(80,3)],[(0,4),(40,2),(80,5)],[]):
            np.testing.assert_array_equal(a.run(seq,learn=True),b.run(seq,learn=True))
            np.testing.assert_array_equal(a.wo,b.wo)
            np.testing.assert_array_equal(a.theta,b.theta)
    def test_frozen_probe(self):
        for mode in ('meta','consolidation','slow_meta'):
            a=Stable(1,mode)
            a.run([(0,1),(40,2),(80,3)],learn=True)
            fields=('wi','wo','theta','meta','slow')
            copies=[getattr(a,k).copy() for k in fields]
            a.run([(0,1),(40,2)])
            for k,v in zip(fields,copies):np.testing.assert_array_equal(getattr(a,k),v)
    def test_local_metaplastic_state_bounded(self):
        a=Stable(1,'meta')
        for _ in range(20):a.run([(0,1),(40,2),(80,3)],learn=True)
        self.assertTrue(np.all(a.meta>=0))
        self.assertTrue(np.all(a.meta<=1))
        self.assertTrue(np.any(a.meta>0))
