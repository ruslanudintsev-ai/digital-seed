import unittest
from digital_seed.context_capacity import patterns,trial
class CapacityTests(unittest.TestCase):
    def test_cohorts_distinct(self):
        c=patterns(1)
        self.assertEqual(len({(a,b) for g in c for a,b,z in g}),12)
        for g in c:
            self.assertEqual(len({a for a,b,z in g}),2)
            self.assertEqual(len({b for a,b,z in g}),2)
            for a in {a for a,b,z in g}:self.assertEqual(len({z for x,b,z in g if x==a}),2)
            for b in {b for a,b,z in g}:self.assertEqual(len({z for a,x,z in g if x==b}),2)
    def test_capacity_run(self):
        r=trial(1,'ltd_competition',1.)
        self.assertEqual(len(r['training']),1536)
        self.assertEqual(len(r['stages']),4)
        for s in r['stages']:
            self.assertEqual(len(s['raw']),180)
            self.assertTrue(0<=s['reuse']<=s['used']<=12)
            self.assertTrue(all(x['total']==20 for x in s['per']))
