import unittest,numpy as np
from digital_seed.context_field import Field,field_step,neighborhood
from digital_seed.context_modulation import Modulated
class FieldTests(unittest.TestCase):
    def test_diffusion_conserves_mass_except_decay(self):
        adj=neighborhood(1);c=np.zeros(12,np.float32);c[0]=1
        u=np.zeros_like(c);v=field_step(c,u,adj,.1)
        self.assertAlmostEqual(float(v.sum()),.98,places=6)
        self.assertEqual(np.count_nonzero(v),5)
        self.assertTrue(np.all(v>=0))
        np.testing.assert_allclose(field_step(np.ones(12)*.5,np.ones(12)*.5,adj,.4),.5)
    def test_isolated_equivalent(self):
        a,b=Field(1,'isolated'),Modulated(1,'pre')
        for _ in range(10):
            seq=[(0,1),(40,2),(80,3)]
            np.testing.assert_array_equal(a.run(seq,learn=True),b.run(seq,learn=True))
            np.testing.assert_allclose(a.wo,b.wo,atol=1e-6,rtol=1e-6)
    def test_frozen(self):
        a=Field(1,'local');a.run([(0,1),(40,2),(80,3)],learn=True);old=a.c.copy()
        a.run([(0,1),(40,2)])
        np.testing.assert_array_equal(old,a.c)
