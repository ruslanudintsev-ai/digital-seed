import unittest
import numpy as np
from digital_seed.allen_na_clamp import gates,clamp,run


class NaClampTests(unittest.TestCase):
    def test_equilibrium_constant_voltage(self):
        for model in ("hh","human","human_m","human_h"):
            x=clamp(np.full(100,-75.),.02,model)
            m,_,h,_=gates(-75.,model)
            np.testing.assert_allclose(x[:,0],m)
            np.testing.assert_allclose(x[:,1],h)
            self.assertTrue(np.all((x[:,:2]>=0)&(x[:,:2]<=1)))

    def test_history_and_recovery(self):
        v=np.r_[np.full(100,-80.),np.full(100,10.),np.full(1000,-80.)]
        for model in ("hh","human"):
            x=clamp(v,.02,model)
            self.assertLess(x[199,1],x[99,1])
            self.assertGreater(x[-1,1],x[199,1])
            self.assertLess(x[-1,1],x[99,1])

    def test_identical_repeated_pulses_with_history(self):
        v=np.r_[np.full(1000,-80.),np.tile(np.r_[np.full(50,10.),np.full(100,-65.)],3)]
        r=run(v,.02,[1025,1175,1325],"human")
        self.assertEqual(r[0]["relative_peak"],1)
        self.assertLess(r[-1]["relative_peak"],1)
