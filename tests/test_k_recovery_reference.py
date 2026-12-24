import unittest
from digital_seed.k_recovery_reference import analyze, human_rates

class KRecoveryTests(unittest.TestCase):
    def test_published_rates_finite(self):
        for v in (-80,-29.961798016904638,29.961798016904638,0,60):
            rates=human_rates(v)
            self.assertTrue(all(x>0 for x in rates.values()))
            self.assertLess(rates["availability_inf"],1)
    def test_recovery_group_and_missing(self):
        rows=[{"Species":"Human","rec_tau1":"250","rec_tau2":"","recdelay_1":"50","amp1torec_1":".4","volt_act_1":"0","tau_act_1":"2","gof_act_1":".95"},
              {"Species":"Human","rec_tau1":"300","rec_tau2":"2000","recdelay_1":"50","amp1torec_1":".6","volt_act_1":"0","tau_act_1":"99","gof_act_1":".8"}]
        d=analyze(rows)
        r=d["recovery"][0]
        self.assertEqual(r["recordings"],2)
        self.assertEqual(r["recovery_fits"]["rec_tau2"]["n"],1)
        self.assertAlmostEqual(r["observed_recovery"][0]["mean"],.5)
        self.assertEqual(d["activation"][0]["human_measured_current_fit_tau_ms"]["mean"],2)
        self.assertEqual(d["hh_default_minus80"]["inactivation_recovery"],"not represented")

if __name__=="__main__":unittest.main()