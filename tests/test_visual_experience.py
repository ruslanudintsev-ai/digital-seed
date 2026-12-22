import unittest
import numpy as np
from digital_seed.visual_experience import *
class LongVisionTests(unittest.TestCase):
    def test_stream_reproducible(self):
        a=np.random.default_rng(9);b=np.random.default_rng(9)
        for i in range(20):
            x=scene(a);self.assertTrue(np.array_equal(x,scene(b)));self.assertEqual(x.shape,(256,));self.assertTrue(0<=x.min()<=x.max()<=1)
    def test_independent_probe(self):
        r,t=shape_probes(3);self.assertEqual(len(r),80);self.assertEqual(len(t),240)
        n=VisualNet(3,'local-inhibit');before=n.state();m,*_=measurements(n,r,t[:6]+t[24:30],1.)
        self.assertEqual(before,n.state());self.assertEqual(m['clean']['total'],6)

