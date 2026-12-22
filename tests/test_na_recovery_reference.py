import math
import unittest
from digital_seed.na_recovery_reference import (
    stable_rate, human_reference, hh_reference, recovery_fraction, analyze)


class RecoveryTests(unittest.TestCase):
    def test_removable_limit(self):
        self.assertAlmostEqual(stable_rate(-70,-70,.02,5),.1)
        self.assertAlmostEqual(stable_rate(-70+1e-8,-70,.02,5),.1,places=8)

    def test_reference_temperature_and_recovery(self):
        r=human_reference(-75)
        self.assertAlmostEqual(r["tau_ms"],17.55511662861066)
        self.assertAlmostEqual(r["tau_ms"]/human_reference(-75,35)["tau_ms"],2.3)
        self.assertAlmostEqual(recovery_fraction(r["tau_ms"],r["tau_ms"]),1-math.exp(-1))
        self.assertLess(hh_reference(-75)["tau_ms"],r["tau_ms"])

    def test_quality_filter_and_extended_range(self):
        rows=[{"Filename":"H1","RsComp":"60","ia_volt_1":"-75","ia_tau_h_rec_1":"10","ia_gof_h_rec_1":".95",
               "ia_volt_2":"-70","ia_tau_h_rec_2":"11","ia_gof_h_rec_2":".99"},
              {"Filename":"H2","RsComp":"40","ia_volt_1":"-75","ia_tau_h_rec_1":"20","ia_gof_h_rec_1":".95"}]
        a,b=analyze(rows)
        self.assertEqual(a["measured"]["H"]["all"]["n"],2)
        self.assertEqual(a["measured"]["H"]["numeric_qc"]["mean"],10)
        self.assertTrue(a["within_original_plot_voltage_range"])
        self.assertFalse(b["within_original_plot_voltage_range"])
