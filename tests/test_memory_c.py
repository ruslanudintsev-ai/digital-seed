import unittest
from digital_seed.memory_c import *
class ScalingTest(unittest.TestCase):
    def test_local_budget(self):
        net=build_c(SEEDS_C[0],'hebb',.1)
        for k,r in enumerate(net.rules[:30]):r.w=250
        exposure_c(net,())
        for j in range(6):
            self.assertLessEqual(sum(net.rules[k].w for k,e in enumerate(net.edges) if e.target==j and e.source<6),BUDGET+1e-8)
        self.assertTrue(net.scaling)
        self.assertEqual(weights(net)[30:],weights(build_c(SEEDS_C[0],'hebb',.1))[30:])
