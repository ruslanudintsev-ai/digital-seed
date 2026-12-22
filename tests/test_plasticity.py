import math,unittest
from digital_seed.plasticity import PairRule,PlasticNetwork
from digital_seed.synapse import Edge,Network
class PlasticTests(unittest.TestCase):
    def test_stdp_exact_sign_and_ties(self):
        p=PairRule(250);p.event('pre',10);p.event('post',20);self.assertAlmostEqual(p.w,250+15*math.exp(-.5))
        q=PairRule(250);q.event('post',10);q.event('pre',20);self.assertAlmostEqual(q.w,250-18*math.exp(-.5))
        for order in [('post','pre'),('pre','post')]:
            q=PairRule(250);q.event(order[0],10);q.event(order[1],10);self.assertEqual(q.w,250)
    def test_hebb_and_bounds(self):
        for rule in ('stdp','hebb','fixed'):
            p=PairRule(250,rule)
            for i in range(100):p.event('post',i*100);p.event('pre',i*100+5)
            self.assertGreaterEqual(p.w,0);self.assertLessEqual(p.w,500)
            self.assertTrue(p.w<250 if rule=='stdp' else p.w>250 if rule=='hebb' else p.w==250)
    def test_off_parity_and_frozen_probe(self):
        e=[Edge(0,1,250,5,20)];a=Network(2,e);b=PlasticNetwork(2,e,rule='fixed');a.run(12,[400,0]).run(88,[0,0]);b.run(12,[400,0]).run(88,[0,0]);self.assertEqual(a.spikes,b.spikes);self.assertEqual(a.currents,b.currents);self.assertEqual(b.rules[0].w,250)
        b=PlasticNetwork(2,e);b.learning=False;b.run(12,[400,0]).run(88,[0,0]);self.assertEqual(b.rules[0].log,[]);self.assertEqual(b.rules[0].w,250)
