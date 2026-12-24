import unittest
import numpy as np
from digital_seed.context_conjunction import *
class ConjunctionTests(unittest.TestCase):
 def test_no_single_hidden(self):
    for mode in MODES:
        n=Net(1,mode);s=n.run([(0,2)]);self.assertFalse(s[:,12:].any())
 def test_probe_immutable(self):
    n=Net(2,'local');b=n.wo.copy();n.run([(0,1),(40,2),(80,3)],learn=False);np.testing.assert_array_equal(b,n.wo)

