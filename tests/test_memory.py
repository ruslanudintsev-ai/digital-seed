import unittest
from digital_seed.memory import *

class MemoryTests(unittest.TestCase):
    def test_design_unbiased(self):
        p,e=design(SEEDS[0])
        self.assertEqual(len(e),30)
        self.assertEqual(len(set(p['A']) & set(p['B'])),0)
        self.assertEqual(len(set(p['C']) & set(p['A'])),2)
        self.assertTrue(all(90<=x.weight_pa<=110 for x in e))
    def test_frozen_probe(self):
        net=build(SEEDS[0],'hebb',.1)
        p,_=design(SEEDS[0])
        exposure(net,p['A'])
        before=weights(net);time=net.time
        test=frozen_probe(net,p['A'][:2])
        self.assertEqual(weights(net),before)
        self.assertEqual(net.time,time)
        self.assertAlmostEqual(test.time,100,places=8)
        self.assertEqual(test.inputs[0],stimulus(p['A'][:2]))
        self.assertTrue(all(not v for row in test.inputs[120:] for v in row))
    def test_fixed(self):
        net=build(SEEDS[0],'fixed',.1);before=weights(net)
        exposure(net,design(SEEDS[0])[0]['A'])
        self.assertEqual(before,weights(net))
    def test_score_offtarget(self):
        class Probe: spikes=[[1],[1],[1],[],[1],[]]
        s=score(Probe(),(0,1,2),(0,1))
        self.assertEqual(s['missing_recalled'],1)
        self.assertEqual(s['extra'],[4])
        self.assertFalse(s['exact'])
if __name__=='__main__':unittest.main()
