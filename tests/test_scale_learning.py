import unittest
import numpy as np
from digital_seed.scale_learning import *
from digital_seed.sparse_scale import simulate
class ScaleTests(unittest.TestCase):
    def test_size_depth(self):
        for n in SIZES:
            for depth in DEPTHS:
                e=ScaledNet(n,depth,'fixed',1)
                self.assertEqual(D+sum(x.w.shape[0] for x in e.layers),n)
    def test_frozen_and_budget(self):
        n=ScaledNet(32,2,'learn',1);tr,*_=dataset(1);before=n.state()
        n.run(tr[0][0][-1]);self.assertEqual(before,n.state())
        for row in tr[0][:10]:n.run(row[-1],learn=True)
        for l in n.layers:self.assertTrue(np.allclose(l.w.sum(axis=1),1))
    def test_sparse_real_updates(self):
        a=simulate(100,steps=120);b=simulate(100,steps=120,plastic=False)
        self.assertGreater(a['spikes'],0);self.assertGreater(a['deliveries'],0)
        self.assertGreater(a['changed_updates'],0);self.assertEqual(b['changed_updates'],0)
        self.assertEqual(a['edges'],3200);self.assertNotEqual(a['weight_mean'],15)
