import unittest
import numpy as np
from digital_seed.vision import VisualNet
from digital_seed.vision_accel import FastVisualNet
from digital_seed.temporal_vision import trajectory,stream_block,object_probes
class TemporalTests(unittest.TestCase):
    def test_accel_parity(self):
        for dt in (1.,.5):
            n=VisualNet(42,'local-inhibit');f=FastVisualNet(42)
            x,_=trajectory(np.random.default_rng(33))
            for z in x:
                a,s=n.run(z,dt,True);b,t=f.run(z,dt,True)
                np.testing.assert_array_equal(s,t)
                np.testing.assert_allclose(n.w,f.w,rtol=1e-6,atol=1e-7)
    def test_same_multiset(self):
        x,p=stream_block(42,0);self.assertEqual(x.shape,(4096,256));np.testing.assert_array_equal(np.sort(p),np.arange(4096))
        y,q=stream_block(42,0);np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(p,q)

