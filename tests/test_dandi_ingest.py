import unittest
from digital_seed.dandi_ingest import digest,ROOT
import json
class CohortTests(unittest.TestCase):
    def test_partition(self):
        d=json.loads((ROOT/'experiments/DS-B001/cohort-split.json').read_text())
        self.assertEqual(len(d['catalog']),457)
        self.assertEqual(len(d['subjects']),98)
        for a in d['catalog']:self.assertEqual(a['partition'],d['subjects'][a['path'].split('/')[0]])
        self.assertEqual(sum(x=='holdout' for x in d['subjects'].values()),24)
