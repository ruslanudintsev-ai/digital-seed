import unittest,numpy as np
from digital_seed.context_coverage import Covered
class CoverageTests(unittest.TestCase):
 def test_frozen(self):
    n=Covered(1,'both');w=n.wi.copy();t=n.theta.copy();n.run([(0,1),(40,2)])
    np.testing.assert_array_equal(w,n.wi);np.testing.assert_array_equal(t,n.theta)
 def test_homeostasis(self):
    n=Covered(1,'both');w=n.wi.copy();n.run([],learn=True)
    self.assertTrue(np.all(n.theta<0));self.assertTrue(np.all(n.wi>=w))

