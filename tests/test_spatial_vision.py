import unittest
from digital_seed.spatial_vision import *
class SpatialTests(unittest.TestCase):
 def test_corpus_and_factors(self):
    tr,ref,te=corpus(1);self.assertEqual(len(tr),4);self.assertEqual(len(ref),16)
    for k in STAGES:
        self.assertEqual(len(te[k]),96)
    for s in STAGES:
        for _ in range(20):
            dx,dy,z,a,t=params(np.random.default_rng(_),s,False)
            if s!='shift':self.assertEqual((dx,dy),(0,0))
            if s!='scale':self.assertEqual(z,14)
            if s!='rotate':self.assertEqual(a,0)
 def test_frozen(self):
    n=FastVisualNet(1);tr,r,t=corpus(2);before=n.state();evaluate(n,r,{k:v[:4] for k,v in t.items()},1.,None);self.assertEqual(before,n.state())

