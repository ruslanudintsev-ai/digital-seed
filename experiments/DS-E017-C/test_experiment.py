import importlib.util
from pathlib import Path
import unittest
import numpy as np

spec = importlib.util.spec_from_file_location("experiment", Path(__file__).with_name("run.py"))
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)

class ExperimentTests(unittest.TestCase):
    def test_alignment_translation(self):
        x = np.full((24,24,3),220,dtype=np.uint8)
        x[7:11,8:12] = 30
        y = np.roll(x,(3,2),axis=(0,1))
        np.testing.assert_array_equal(e.align(x),e.align(y))
    def test_threshold_and_auc(self):
        rows = [[.1,0,True,True],[.2,1,True,False],[.8,2,False,False],[.9,3,False,False]]
        self.assertEqual(e.auc(rows),1)
        self.assertEqual(e.rates(rows,e.threshold(rows))["false_accept"],0)
    def test_local_and_pairing(self):
        x = e.render(np.random.default_rng(1),0)
        self.assertEqual(e.patches(x).shape[1],75)
        b,t = e.local_models(123)
        self.assertEqual(b.shape,(75,16))
        self.assertEqual(t["local_temporal"][1].shape,(16,8))
        self.assertTrue(np.isfinite(e.features(x,"local_temporal",(b,t))).all())
    def test_seed_separation(self):
        self.assertFalse(set(e.DEV)&set(e.TEST))
