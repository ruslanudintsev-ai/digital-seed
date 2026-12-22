import unittest
import numpy as np
from digital_seed.allen_pilot_replay import density,observe
class ReplayTests(unittest.TestCase):
    def test_current_density(self):
        self.assertEqual(density(240,2000),12)
        self.assertEqual(density(240,10000),2.4)
        with self.assertRaises(ValueError):density(240,0)
    def test_peak_window(self):
        v=np.full(300,-70.)
        v[70]=25.
        v[150]=25.
        self.assertEqual(observe(v,1000,100,200)["detected_peaks"],1)
        self.assertEqual(observe(v,1000,100,200)["first_peak_ms"],50)
