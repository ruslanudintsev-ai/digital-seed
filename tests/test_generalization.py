import unittest
import numpy as np
from digital_seed.generalization import *
class GeneralizationTests(unittest.TestCase):
    def test_splits(self):
        train,ref,test,_,_=environment(SEEDS[0])
        self.assertEqual({k for phase in train for _,k,_ in phase},{0,1})
        self.assertEqual({k for _,k,_ in ref},{0,1})
        self.assertEqual({k for _,k,_,_ in test},{2,3})
        self.assertEqual(len(test),144)
        self.assertFalse({tuple(x) for phase in train for _,_,x in phase}&{tuple(x) for _,_,_,x in test})
    def test_frozen(self):
        e=InvariantEncoder(SEEDS[0],'adapted',True,.1)
        tr,ref,te,_,_=environment(SEEDS[0]);e.train(tr[0][0][-1]);before=e.state()
        observe(e,te[:2]);self.assertEqual(before,e.state())
    def test_positive_rate_and_budget(self):
        e=InvariantEncoder(SEEDS[0],'adapted')
        tr,*_=environment(SEEDS[0])
        for a in tr[0]:e.train(a[-1])
        self.assertTrue(np.allclose(e.w.sum(axis=1),1));self.assertTrue(np.all(.06/(1+2*e.meta)>0))
    def test_abstain_zero(self):
        self.assertIsNone(predict(np.zeros(6),{0:np.ones(6),1:np.ones(6)}))
