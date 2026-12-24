import unittest
import numpy as np
from digital_seed.vision import *
class VisionTests(unittest.TestCase):
    def test_budget_and_locality(self):
        a=VisualNet(1,'local-fixed');b=VisualNet(1,'local-adapt')
        self.assertEqual(a.edges,4096);self.assertEqual(a.state(),b.state())
        self.assertTrue(np.all(a.nbr!=np.arange(NOUT)[:,None]))
        for row in a.inputs:self.assertEqual(len(set(row)),FANIN)
    def test_frozen_and_learning(self):
        a=VisualNet(1,'local-adapt');x=np.ones(NPIX,np.float32);before=a.state();a.run(x);self.assertEqual(before,a.state())
        a.run(x,learn=True);self.assertTrue(np.allclose(a.w.sum(axis=1),1))
        self.assertNotEqual(before,a.state())
    def test_probe_only(self):
        a=VisualNet(1,'local-hebb');before=a.state();t=tuning(a,1);self.assertEqual(before,a.state());self.assertEqual(len(t['osi']),128)

