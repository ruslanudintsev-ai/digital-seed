import unittest
from digital_seed.k_recovery_train_sensitivity import simulate

class RecoveryTrainTests(unittest.TestCase):
    def test_long_recovery_and_conditioning_history(self):
        a=simulate([50,150,7538.671875],2,25)
        b=simulate([50,150,7538.671875],10,25)
        self.assertTrue(0<b[0]<b[1]<b[2]<=1.01)
        self.assertGreater(a[0],b[0])
        self.assertGreater(b[-1],.97)
    def test_refinement(self):
        a=simulate([50,150,7538.671875],5,25)
        b=simulate([50,150,7538.671875],5,25,.0625)
        self.assertLess(max(abs(x-y) for x,y in zip(a,b)),.001)