import tempfile
from pathlib import Path
import unittest
from digital_seed.ion_reference import ap_summary, na_summary, verified_rows

class IonReferenceTests(unittest.TestCase):
    def test_checksum_gate(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"data_fig1.xlsx"
            p.write_bytes(b"not the archived workbook")
            with self.assertRaisesRegex(ValueError,"checksum"):
                verified_rows(p)
    def test_paired_ratios_and_species(self):
        base={"species(H=human,M=mouse)":"H","frequencyofstimulation,Hz":"10",
              "upstroke_1(mV/ms)":"100","upstroke_20":"80"}
        result=ap_summary([dict(base,filename="a"),dict(base,filename="b",upstroke_20="100"),
                           dict(base,filename="mouse",**{"species(H=human,M=mouse)":"M"})])
        self.assertEqual(result["recording_ids"],2)
        self.assertEqual(result["frequencies"][0]["ap20_to_ap1_pct"]["mean"],90)
        with self.assertRaises(ValueError): ap_summary([dict(base,filename="a")]*2)
    def test_na_missing_is_not_zero(self):
        r=na_summary([{"Filename":"H01","relative_amp_Hnarrow_200":"0.8"},
                      {"Filename":"H02","relative_amp_Hnarrow_200":"NaN"},
                      {"Filename":"M01","relative_amp_Hnarrow_200":"0.5"}])
        self.assertEqual(r["H"]["relative_current"]["200"]["n"],1)
        self.assertEqual(r["H"]["relative_current"]["200"]["mean"],.8)
        self.assertEqual(r["M"]["relative_current"]["200"]["mean"],.5)
