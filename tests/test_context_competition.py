import unittest
import numpy as np
from digital_seed.context_competition import *
class CompTests(unittest.TestCase):
 def test_frozen(self):
    n=Net(1,'adaptive');w=n.wo.copy();h=n.wi.copy();n.run([(0,1),(40,2)])
    np.testing.assert_array_equal(w,n.wo);np.testing.assert_array_equal(h,n.wi)
 def test_single_silent(self):
    for mode in MODES:
        n=Net(1,mode);self.assertFalse(n.run([(0,1)])[:,P:].any())
 def test_competition(self):
    n=Net(2,'adaptive');s=n.run([(0,1),(40,2),(80,3)],learn=True)
    self.assertTrue(np.max(s[:,P:].sum(axis=1))<=1)
    self.assertTrue(np.all(np.isfinite(n.wi)))

