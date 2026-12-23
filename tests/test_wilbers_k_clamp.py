import unittest
import numpy as np
from digital_seed.wilbers_k_clamp import ratios

class KClampTests(unittest.TestCase):
    def test_normalization_and_finite(self):
        v=np.full(2000,-80.)
        v[100:120]=40.
        v[1200:1220]=40.
        peaks=np.array([110,1210])
        for model in ("HH","human"):
            a=ratios(v,peaks,.008,model)
            self.assertEqual(a[0],1.)
            self.assertTrue(all(np.isfinite(a)))
if __name__=="__main__":unittest.main()