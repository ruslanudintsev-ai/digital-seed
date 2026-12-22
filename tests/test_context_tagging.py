import unittest,numpy as np
from digital_seed.context_tagging import Tagged
from digital_seed.context_selectivity import Selective
class TagTests(unittest.TestCase):
 def test_parity(self):
    a,b=Tagged(1,'competition'),Selective(1,'competition')
    for _ in range(8):
        seq=[(0,1),(40,2),(80,3)]
        np.testing.assert_array_equal(a.run(seq,learn=True),b.run(seq,learn=True))
        np.testing.assert_array_equal(a.wo,b.wo)
        np.testing.assert_array_equal(a.theta,b.theta)
 def test_local_state(self):
    a=Tagged(1,'capture')
    for _ in range(20):a.run([(0,1),(40,2),(80,3)],learn=True)
    self.assertTrue(np.any(a.tag>0));self.assertTrue(np.all(a.tag<=1))
    self.assertTrue(np.all(a.wo.sum(axis=0)<=6.00001))
    old=[getattr(a,k).copy() for k in ('tag','meta','slow','wo','theta')]
    a.run([(0,1),(40,2)])
    for k,o in zip(('tag','meta','slow','wo','theta'),old):np.testing.assert_array_equal(getattr(a,k),o)
