import unittest
from digital_seed.synapse import Edge, Network

class RecurrenceTests(unittest.TestCase):
    def test_recurrence_opt_in_and_delay(self):
        edges=[Edge(0,1,500,5,20),Edge(1,0,500,5,20)]
        with self.assertRaises(ValueError):Network(2,edges)
        n=Network(2,edges,.025,recurrent=True).run(12,[400,0]).run(38,[0,0])
        self.assertTrue(n.spikes[1]);self.assertTrue(any(e['edge']==1 for e in n.events))
        for e in n.events:self.assertAlmostEqual(e['delivered_ms'],e['sent_ms']+5,places=8)
    def test_permutation_and_silence(self):
        edges=[Edge(0,1,500,5,20),Edge(1,0,500,5,20)]
        a=Network(2,edges,.025,recurrent=True).run(12,[400,0]).run(38,[0,0])
        b=Network(2,edges,.025,recurrent=True).run(12,[0,400]).run(38,[0,0])
        self.assertEqual(a.spikes[0],b.spikes[1]);self.assertEqual(a.spikes[1],b.spikes[0])
        z=Network(2,edges,.025,recurrent=True).run(100,[0,0]);self.assertEqual(z.spikes,[[],[]]);self.assertFalse(z.events)
    def test_drive_cap_records_runaway(self):
        n=Network(2,[Edge(0,1,500,5,20),Edge(1,0,500,5,20)],.025,recurrent=True).run(12,[400,0])
        with self.assertRaisesRegex(ArithmeticError,'network drive cap'):n.run(88,[0,0])
        self.assertGreater(len(n.events),0)
        self.assertLess(n.time,100)
    def test_invalid_recurrent_edges(self):
        with self.assertRaises(ValueError):Network(2,[Edge(0,0,50)],recurrent=True)
        with self.assertRaises(ValueError):Network(2,[Edge(0,1,50),Edge(0,1,50)],recurrent=True)
        with self.assertRaises(ValueError):Network(2,[Edge(1,0,50,0)],recurrent=True)
