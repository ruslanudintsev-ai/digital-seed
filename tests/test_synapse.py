import unittest,math
from digital_seed.synapse import Network,Edge

class SynapseTests(unittest.TestCase):
    def test_delay_exact_and_control(self):
        n=Network(2,[Edge(0,1,100,5,5)],.05);n.run(12,[400,0]).run(40,[0,0])
        self.assertEqual(len(n.spikes[0]),1);self.assertEqual(len(n.events),1)
        e=n.events[0];self.assertAlmostEqual(e['arrival_ms'],n.spikes[0][0]+5,places=9)
        self.assertAlmostEqual(e['delivered_ms'],e['arrival_ms'],places=9)
        self.assertTrue(all(r['voltage_mv'][1]==-65 for r in n.rows if r['t_ms']<e['arrival_ms']))
        self.assertGreater(max(r['voltage_mv'][1] for r in n.rows),-65)
        z=Network(2,[Edge(0,1,0)],.05);z.run(12,[400,0]).run(40,[0,0]);self.assertFalse(z.events)
        self.assertTrue(all(r['voltage_mv'][1]==-65 for r in z.rows))
    def test_sign_and_exact_decay(self):
        for w in (100,-100):
            n=Network(2,[Edge(0,1,w)],.025);n.run(12,[400,0]).run(40,[0,0])
            a=n.events[0]['arrival_ms'];self.assertAlmostEqual(n.currents[0],w*math.exp(-(n.time-a)/5),places=9)
            for r in n.rows:
                t=max(0,r['t_ms']-a);dv=.1*w*5/(5-20)*(math.exp(-t/5)-math.exp(-t/20))
                self.assertAlmostEqual(r['voltage_mv'][1],-65+dv,delta=.001)
    def test_replay_and_bounds(self):
        def go():return Network(2,[Edge(0,1,-100)]).run(20,[400,190]).snapshot()
        self.assertEqual(go(),go());self.assertRaises(ValueError,Network,2,[Edge(1,0,100)])
        self.assertRaises(ValueError,Network,2,[Edge(0,1,100,0)])
        self.assertRaises(ValueError,Network(2,[]).step,[float('nan'),0])
