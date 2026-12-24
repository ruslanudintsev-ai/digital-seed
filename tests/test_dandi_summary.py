import unittest
from digital_seed.dandi_summary import age_group, summarize, describe

class SummaryTests(unittest.TestCase):
    def test_age_groups(self):
        for age, expected in (("P83D","infant"), ("P1.0Y","early_childhood"),
          ("P7Y","late_childhood"), ("P13Y","adolescence"), ("P20Y","young_adulthood"),
          ("P40Y","middle_adulthood"), ("P60Y","late_adulthood"),
          ("P11M","infant"), (None,"unknown"), ("P","unknown")):
            self.assertEqual(age_group(age), expected)
    def test_quantiles(self):
        self.assertEqual(describe([1,2,3])["median"],2)
        self.assertEqual(describe([1,2,3])["q25"],1.5)
        self.assertEqual(describe([None,float("nan")]),{"n":0})
    def test_donor_balance_and_no_holdout_leak(self):
        catalog=[dict(asset_id=str(i),path=f"sub-{donor}/cell{i}.nwb",size=1,
                      partition=part) for i,(donor,part) in enumerate(
                          [(1,"development"),(1,"development"),(2,"development"),(3,"holdout")])]
        rows=[dict(**a,age="P35Y",unit_metadata=[dict(unit="volts",conversion=1e-12,offset=0)])
              for a in catalog]
        for a,baseline in zip(rows,[-60,-60,-90]):
            a["exploratory_features"]=[dict(amp_pA=-100,duration_ms=800,count=0,baseline_mv=baseline)]
        report=summarize(catalog,rows)
        d=report["development_exploratory"]["young_adulthood"]["metrics"]["baseline_mv"]
        self.assertEqual(d["cell"]["mean"],-70)
        self.assertEqual(d["donor_equal_weight"]["mean"],-75)
        self.assertEqual(report["suspicious_conversion_by_partition"]["holdout"],1)
        self.assertEqual(report["completed_assets"],4)
        rows[-1]["exploratory_features"]=[]
        with self.assertRaises(ValueError):summarize(catalog,rows)
    def test_missing_and_identity(self):
        a=dict(asset_id="x",path="sub-a/x.nwb",size=3,partition="development")
        self.assertEqual(summarize([a],[])["missing_assets"],["x"])
        with self.assertRaises(ValueError):summarize([a],[dict(a,size=2)])
