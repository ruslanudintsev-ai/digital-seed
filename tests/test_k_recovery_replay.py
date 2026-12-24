import unittest
from digital_seed.k_recovery_replay import gates, advance, replay

class KRecoveryReplayTests(unittest.TestCase):
    def test_equilibrium_and_bounds(self):
        for v in (-120,-80,40):
            initial=gates(v)
            self.assertEqual(advance(initial,v,5000,"human"),initial)
            vals=advance(gates(-120),v,100,"human")
            self.assertTrue(all(0<=x<=1 for x in vals))
    def test_recovery_shape_and_refinement(self):
        delays=[50,150,7500]
        h=replay(delays,.125,"human")
        self.assertTrue(h[0]<h[1]<h[2])
        hh=replay(delays,.125,"HH")
        self.assertLess(abs(hh[0]/hh[-1]-1),.0001)
        coarse=replay(delays,.25,"human")
        self.assertLess(max(abs(x/h[-1]-y/coarse[-1]) for x,y in zip(h,coarse)),.001)
if __name__=="__main__": unittest.main()