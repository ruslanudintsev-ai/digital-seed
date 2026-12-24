import unittest
from digital_seed.dandi_age_coverage import coverage
class AgeCoverageTests(unittest.TestCase):
    def test_frozen_donors_counts_and_conflicts(self):
        split={"subjects":{"a":"development","b":"holdout","c":"holdout"},
               "catalog":[{"path":f"{d}/x"} for d in ("a","a","b","c")]}
        out=coverage(split,[{"path":"a/x","age":"P20Y"},{"path":"b/x","age":"P2Y"}],
                     [{"donor":"b","age":["P15Y"]}])
        by={(r["partition"],r["age_group"]):r for r in out["rows"]}
        self.assertEqual(out["known"],1)
        self.assertEqual(by["development","young_adulthood"]["catalog_files"],2)
        self.assertEqual(by["holdout","conflict"]["donors"],1)
        self.assertEqual(by["holdout","unknown"]["donors"],1)
