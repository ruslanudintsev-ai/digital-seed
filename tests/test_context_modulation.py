import unittest,numpy as np
from digital_seed.context_modulation import Modulated
from digital_seed.context_selectivity import Selective
class ModulationTests(unittest.TestCase):
    def test_baseline(self):
        a,b=Modulated(1,'baseline'),Selective(1,'competition')
        for seq in ([(0,1),(40,2),(80,3)],[],[(0,4),(40,5),(80,6)]):
            np.testing.assert_array_equal(a.run(seq,learn=True),b.run(seq,learn=True))
            np.testing.assert_array_equal(a.wo,b.wo)
    def test_resource(self):
        a=Modulated(1,'resource')
        for _ in range(30):a.run([(0,1),(40,2),(80,3)],learn=True)
        self.assertTrue(np.any(a.resource<1));self.assertTrue(np.all(a.resource>=.15))
        old=[a.wo.copy(),a.resource.copy(),a.activity.copy()];a.run([(0,1),(40,2)])
        for x,y in zip(old,(a.wo,a.resource,a.activity)):np.testing.assert_array_equal(x,y)
