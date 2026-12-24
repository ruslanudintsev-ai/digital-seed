import unittest,numpy as np
from digital_seed.context_selectivity import Selective,P,H
from digital_seed.context_stability import Stable
class SelectivityTests(unittest.TestCase):
    def test_baseline_parity(self):
        a,b=Selective(1,'baseline'),Stable(1,'threshold')
        for seq in ([(0,1),(40,2),(80,3)],[(0,4),(40,2),(80,5)],[]):
            np.testing.assert_array_equal(a.run(seq,learn=True),b.run(seq,learn=True))
            np.testing.assert_array_equal(a.wo,b.wo)
            np.testing.assert_array_equal(a.theta,b.theta)
    def test_frozen_probes(self):
        n=Selective(1,'all')
        n.run([(0,1),(40,2),(80,3)],learn=True)
        old=[n.wo.copy(),n.wi.copy(),n.theta.copy(),n.inh.copy()]
        n.run([(0,1),(40,2)])
        for a,b in zip(old,(n.wo,n.wi,n.theta,n.inh)):np.testing.assert_array_equal(a,b)
    def test_competition_budget(self):
        n=Selective(1,'competition');n.wo.fill(4)
        n.run([],learn=True)
        self.assertTrue(np.all(n.wo.sum(axis=0)<=6.00001))
        self.assertTrue(np.all(n.wo>0))
    def test_inhibition_bounded(self):
        n=Selective(1,'inhibition')
        for _ in range(20):n.run([(0,1),(40,2),(80,3),(80,4)],learn=True)
        self.assertTrue(np.any(n.inh>0));self.assertTrue(np.all(n.inh<=.4));self.assertFalse(np.diag(n.inh).any())
