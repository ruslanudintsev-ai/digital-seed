import unittest
from digital_seed.context_savings import trial,patterns,schedule,CHECKS
class SavingsTests(unittest.TestCase):
    def test_schedule(self):
        p=patterns(1)[0];s=schedule(1,p,0)
        self.assertEqual(len(s),512)
        for v in p:self.assertEqual(sum(x[:3]==v for x in s),128)
    def test_naive_matches_familiar(self):
        a=trial(1,'naive',1.);b=trial(1,'familiar',1.)
        self.assertEqual([r['per'] for r in a['stages']],[r['per'] for r in b['stages'] if r['phase']=='first'])
    def test_no_learning_control(self):
        a=trial(1,'no_exposure',1.)
        p=[r for r in a['stages'] if r['phase']=='probe']
        self.assertEqual(p[0]['per'],p[1]['per'])
        self.assertEqual(p[0]['wo'],p[1]['wo'])
