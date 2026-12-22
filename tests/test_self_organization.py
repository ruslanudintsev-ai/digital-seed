import unittest
import numpy as np
from digital_seed.self_organization import *
class OrganizationTests(unittest.TestCase):
    def test_environment(self):
        phases,tests,p=environment(SEEDS[0]);self.assertEqual([len(x) for x in phases],[64,32]);self.assertEqual(len(tests),36)
    def test_no_learning_during_probe(self):
        n=Encoder(SEEDS[0],'meta',True,.1);x=environment(SEEDS[0])[0][0][0][1];before=n.state();a,net=n.response(x);self.assertEqual(before,n.state());self.assertEqual(net.n,14);self.assertTrue(np.any(a>=0))
    def test_local_budget(self):
        n=Encoder(SEEDS[0],'meta');x=environment(SEEDS[0])[0][0][0][1]
        for _ in range(20):n.train(x)
        self.assertTrue(np.allclose(n.w.sum(axis=1),1));self.assertTrue(np.all(n.w>0));self.assertTrue(np.all(.12/(1+3*n.meta)>0))
    def test_fixed(self):
        n=Encoder(SEEDS[0],'fixed');a=n.state();n.train(np.ones(D));self.assertEqual(a,n.state())
    def test_zero_codes_incorrect(self):
        rows=[dict(label=i,response=[0]*M) for i in range(3) for _ in range(2)]
        self.assertEqual(metrics(rows)['correct'],0)
