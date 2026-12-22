import unittest
import numpy as np
from digital_seed.context_sequence import *
class ContextTests(unittest.TestCase):
 def test_fixed_frozen(self):
    for mode in MODES:
        n=ContextNet(1,mode);before=n.w.copy();n.run([(0,1),(40,2)],1.,False);np.testing.assert_array_equal(before,n.w)
 def test_no_input(self):
    for mode in MODES:
        n=ContextNet(2,mode);self.assertFalse(n.run([],1.,True).any())
 def test_shared_middle(self):
    t=trial(3,'fixed',1.);self.assertEqual(t['patterns'][0][0][1],t['patterns'][0][1][1]);self.assertNotEqual(t['patterns'][0][0][2],t['patterns'][0][1][2])

