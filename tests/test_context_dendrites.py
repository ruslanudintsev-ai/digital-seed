import unittest,numpy as np
from digital_seed.context_dendrites import Dendritic
class DendriteTests(unittest.TestCase):
 def test_linear_matches_point(self):
    a,b=Dendritic(1,'point'),Dendritic(1,'linear')
    for seq in ([(0,1),(40,2),(80,3)],[(0,4),(40,5),(80,6)],[]):
        np.testing.assert_array_equal(a.run(seq,learn=True),b.run(seq,learn=True))
        np.testing.assert_allclose(a.wo,b.wo)
 def test_branch_budget(self):
    n=Dendritic(1,'branch_plastic')
    old=n.wi.copy()
    for _ in range(20):n.run([(0,1),(40,2),(80,3)],learn=True)
    self.assertFalse(np.array_equal(old,n.wi))
    for h in range(12):
        for k in range(3):self.assertAlmostEqual(float(n.wi[h,n.branches[h]==k].sum()),float(n.initial_budget[h,k]),places=4)
    old=n.wi.copy();n.run([(0,1),(40,2)])
    np.testing.assert_array_equal(n.wi,old)
