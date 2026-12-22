import unittest
import numpy as np
from digital_seed.event_sequence import *
class SequenceTests(unittest.TestCase):
 def test_freeze(self):
    for mode in MODES:
        n=SequenceNet(1,mode);w=n.w.copy();m=n.meta.copy();sp=n.run([(0,1),(40,2)])
        np.testing.assert_array_equal(w,n.w);np.testing.assert_array_equal(m,n.meta);self.assertTrue(sp[:,1].any())
 def test_causal_no_input(self):
    n=SequenceNet(2,'stdp');assert not n.run([],learn=True).any()
 def test_weights_bounded(self):
    n=SequenceNet(3,'stdp')
    for _ in range(64):n.run([(0,1),(40,2)],learn=True)
    self.assertGreater(n.w[2,1],n.w[1,2]);self.assertTrue(np.all((n.w>=0)&(n.w<=5)));self.assertEqual(float(np.trace(n.w)),0)

