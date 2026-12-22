import unittest
import numpy as np
from digital_seed.continuous_vision import ContinuousNet
from digital_seed.vision_accel import FastVisualNet
class ContinuousTests(unittest.TestCase):
    def test_reset_matches(self):
        a=FastVisualNet(1);b=ContinuousNet(1,'reset');x=np.ones(256,np.float32)
        for _ in range(4):
            np.testing.assert_array_equal(a.run(x,learn=True)[1],b.run(x,learn=True)[1]);np.testing.assert_array_equal(a.w,b.w)
    def test_decay_and_frozen(self):
        for mode in ('continuous','trace20','trace100','trace500'):
            a=ContinuousNet(2,mode);x=np.ones(256,np.float32)
            a.run(x,learn=True);s=a.state();a.run(x);self.assertEqual(s,a.state())
            z=np.zeros(256,np.float32)
            for _ in range(30):a.advance(z,1,False)
            self.assertTrue(np.max(np.abs(a.v))<1e-6);self.assertTrue(np.max(np.abs(a.cur))<1e-6);self.assertTrue(np.max(a.posttrace)<.01)
            self.assertEqual(a.edges,4096)
    def test_trace_effect(self):
        a=ContinuousNet(2,'trace100');b=ContinuousNet(2,'continuous');x=np.ones(256,np.float32)
        a.run(x,learn=True);b.run(x,learn=True);self.assertFalse(np.array_equal(a.w,b.w))

