import unittest,numpy as np
from digital_seed.human_reference import measure
from digital_seed.official_b001 import run,rest_state
class BioReferenceTests(unittest.TestCase):
    def test_passive_units(self):
        dt=.1;n=10000;i=np.zeros(n);i[100:8100]=-100
        v=np.full(n,-65.);v[100:8100]=-65-10*(1-np.exp(-np.arange(8000)*dt/20))
        r=measure(v,i,10000.)
        self.assertAlmostEqual(r['resistance_MOhm'],100.,places=4)
        self.assertAlmostEqual(r['tau_ms'],20.,places=1)
        self.assertEqual(r['count'],0)
    def test_repeat(self):
        r=rest_state('hh',.01)
        a=run('hh',.01,[(20,10),(20,0)],r)
        b=run('hh',.01,[(20,10),(20,0)],r)
        for x,y in zip(a,b):np.testing.assert_array_equal(x,y)
