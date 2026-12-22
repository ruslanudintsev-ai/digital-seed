import unittest
import numpy as np
from digital_seed.allen_protocol import segments, identify

class AllenProtocolTests(unittest.TestCase):
    def test_preserve_probe_and_main(self):
        a=np.r_[np.zeros(5),np.full(10,50.),np.zeros(1005),
                np.full(1000,80.),np.zeros(100)]
        parts=segments(a,1000)
        self.assertEqual(len(parts),5)
        p=identify(parts,"C1LSFINEST150112_DA_0")
        self.assertEqual(p["main"]["duration_ms"],1000.)
        self.assertEqual(p["main"]["start_ms"],1020.)
        self.assertEqual(p["prepulse"]["current_pA"],50.)
    def test_short_vs_long_and_unsupported(self):
        a=np.r_[np.zeros(5),np.full(10,50.),np.zeros(1005),np.full(3,850.),np.zeros(100)]
        parts=segments(a,1000)
        self.assertIsNotNone(identify(parts,"C1SSFINEST150112_DA_0"))
        self.assertIsNone(identify(parts,"C1LSFINEST150112_DA_0"))
        self.assertIsNone(identify(parts,"Rheobase_finder_DA_0"))
    def test_nonconstant_and_nonfinite_rejected(self):
        with self.assertRaises(ValueError):segments(np.array([0.,np.nan]),1000)
        with self.assertRaises(ValueError):segments(np.linspace(0,.1,101),1000)
