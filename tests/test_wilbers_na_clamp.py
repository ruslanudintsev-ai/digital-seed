import unittest
import numpy as np
from digital_seed.wilbers_na_clamp import relative_currents


class WilbersClampTests(unittest.TestCase):
    def test_relative_current_first_is_one_and_reversal_sensitivity(self):
        v=np.r_[np.full(1000,-80.),np.tile(np.r_[np.full(50,10.),np.full(100,-65.)],3)]
        r=relative_currents(v,.02,[1025,1175,1325],"human")
        self.assertEqual(r["53"][0],1.)
        self.assertEqual(r["141"][0],1.)
        self.assertEqual(len(r["53"]),3)
        self.assertTrue(np.all(np.isfinite(r["53"])))
